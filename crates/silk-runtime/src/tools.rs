// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The tools a run is given (§4.1 `ToolCatalog`, §9.1–§9.3).
//!
//! This is a **catalog, not a second tool layer**: the native factory is
//! `silk_tools::file_tools`, `ripgrep_search` (the set `silk-acp` used to build
//! privately) and `silk_tools::web_tools` (R7's six in-process web tools), a
//! WASM component is whatever `silk_tools::ToolLoader` compiles through a pin,
//! and the per-run
//! [`ToolBox`](silk_core::toolbox) — approval policy, grants, spill — is still
//! `silk-core`'s. What lives here is the *identity* of the catalog: which pins,
//! which native factories, and which components a person has loaded, so that
//! one process has one answer to "what can these agents call".
//!
//! **What is cached here is only what a sandbox cannot change.** The catalog
//! remembers the components a person loaded, by name and where they came from;
//! the compiled form (the wasmtime `InstancePre`, which is the expensive part)
//! lives in the loader, keyed by name *and* digest; and the directories a run
//! may see are bound from that run's own [`Sandbox`] when its tools are built
//! (§9.3: a fresh `Store` per call, built from the calling agent's grants).
//!
//! That split is not tidiness. Caching a *loaded* component by name — which is
//! what this did — kept the first sandbox's preopens and handed them to every
//! later run: a read-only session on project B got a component preopened
//! read-write on project A, and a cache hit skipped the pin and quarantine
//! checks D3 and D77 require. Every load now re-reads the bytes and re-checks
//! them against the pin, and a component whose bytes, approval or quarantine
//! changed stops being served to the next run.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use silk_core::toolbox::{ApprovalPolicy, GrantStore, Tool, ToolBox};
use silk_sandbox::pins::PinStore;
use silk_sandbox::Sandbox;
use silk_tools::wasm::{LoadedComponent, ToolLoader};

/// Makes a run's native tools over its sandbox. `silk-acp` used this shape
/// privately before the runtime owned it.
pub type ToolFactory = Arc<dyn Fn(Arc<Sandbox>) -> Vec<Arc<dyn Tool>> + Send + Sync>;

/// The sixteen file tools, `ripgrep_search` and the six web tools — §9.2's
/// first tier, twenty-three native tools, and the set every front end starts
/// from.
///
/// The web six are `gossamer-web`'s library in this process (R7), so they are
/// not behind a feature: a runtime that was built at all can search, probe,
/// inspect, extract and download, and each call still goes through the
/// `Floor::External` approval, the SSRF guard and the sandbox.
pub fn default_native() -> ToolFactory {
    Arc::new(|sandbox: Arc<Sandbox>| {
        let mut tools = silk_tools::file_tools(sandbox.clone());
        tools.push(silk_tools::ripgrep_search(sandbox.clone()));
        tools.extend(silk_tools::web_tools(sandbox));
        tools.push(silk_tools::ask_user());
        tools
    })
}

/// What this process can call: the native factories, the pin-checked loader,
/// and which components a person loaded.
pub struct ToolCatalog {
    native: ToolFactory,
    loader: ToolLoader,
    /// name -> the file it was loaded from. Nothing about a sandbox.
    loaded: Mutex<BTreeMap<String, PathBuf>>,
    /// Loaded once, refused now: the reason, so a disappearing tool is
    /// explained rather than silent (D3, D77).
    refused: Mutex<BTreeMap<String, String>>,
}

impl std::fmt::Debug for ToolCatalog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolCatalog")
            .field("loaded", &self.loaded())
            .field("refused", &self.refused())
            .field("pins", &self.loader.pins.path)
            .finish_non_exhaustive()
    }
}

impl ToolCatalog {
    /// The default native set, over `pins` (D3's store).
    pub fn new(pins: PinStore) -> Self {
        ToolCatalog::with_native(pins, default_native())
    }

    /// A catalog with its own native factories (a graph's recipe, a test).
    pub fn with_native(pins: PinStore, native: ToolFactory) -> Self {
        ToolCatalog {
            native,
            loader: ToolLoader::new(pins),
            loaded: Mutex::new(BTreeMap::new()),
            refused: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn loader(&self) -> &ToolLoader {
        &self.loader
    }

    /// The native tools for one sandbox.
    pub fn native_tools(&self, sandbox: Arc<Sandbox>) -> Vec<Arc<dyn Tool>> {
        (self.native)(sandbox)
    }

    /// Load (or re-load) the pin-checked component `name` at `path` (§9.3),
    /// bound to `sandbox`. The catalog remembers that a person loaded it; the
    /// compiled bytes it does not keep, and every call re-checks them.
    pub fn load(&self, name: &str, path: &Path, sandbox: &Sandbox) -> Result<Arc<LoadedComponent>, String> {
        let component = self.loader.load(name, path, sandbox)?;
        self.loaded.lock().unwrap_or_else(|e| e.into_inner()).insert(name.to_string(), path.into());
        self.refused.lock().unwrap_or_else(|e| e.into_inner()).remove(name);
        Ok(component)
    }

    /// The names of the components a person loaded, sorted. Loaded once means
    /// listed here; a quarantine or a re-pin still refuses it per
    /// [`components`](Self::components).
    pub fn loaded(&self) -> Vec<String> {
        self.loaded.lock().unwrap_or_else(|e| e.into_inner()).keys().cloned().collect()
    }

    /// The components that are in the catalog but could not be bound to the
    /// last sandbox asked for: `name: reason`, sorted.
    pub fn refused(&self) -> Vec<String> {
        self.refused
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(name, reason)| format!("{name}: {reason}"))
            .collect()
    }

    /// Every component the catalog holds, bound to *this* sandbox.
    ///
    /// A component that cannot be bound — its bytes changed under the pin, a
    /// person quarantined it — is left out and its reason recorded, so a run
    /// never receives tools built for somebody else's directories.
    pub fn components(&self, sandbox: &Sandbox) -> Vec<Arc<LoadedComponent>> {
        let specs: Vec<(String, PathBuf)> = self
            .loaded
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(n, p)| (n.clone(), p.clone()))
            .collect();
        let mut bound = Vec::with_capacity(specs.len());
        let mut refused = BTreeMap::new();
        for (name, path) in specs {
            match self.loader.load(&name, &path, sandbox) {
                Ok(component) => bound.push(component),
                Err(reason) => {
                    refused.insert(name, reason);
                }
            }
        }
        *self.refused.lock().unwrap_or_else(|e| e.into_inner()) = refused;
        bound
    }

    /// Everything a run of `sandbox` may call: the native factories' tools and
    /// each component's functions, bound to that sandbox.
    pub fn tools(&self, sandbox: Arc<Sandbox>) -> Vec<Arc<dyn Tool>> {
        let components = self.components(&sandbox);
        let mut tools = self.native_tools(sandbox);
        for component in components {
            tools.extend(component.tools());
        }
        tools
    }

    /// The `ToolBox` a run gets: [`tools`](Self::tools), plus the approval
    /// policy and the standing grants (D35, D77).
    pub fn toolbox(
        &self,
        sandbox: Arc<Sandbox>,
        approval: ApprovalPolicy,
        grants: Arc<GrantStore>,
    ) -> ToolBox {
        let mut tools = ToolBox::new();
        for tool in self.tools(sandbox) {
            tools.add(tool);
        }
        tools.approval = approval;
        tools.grants = grants;
        tools
    }
}
