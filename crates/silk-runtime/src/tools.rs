// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The tools a run is given (§4.1 `ToolCatalog`, §9.1–§9.3).
//!
//! This is a **catalog, not a second tool layer**: the native factory is
//! `silk_tools::file_tools` plus `ripgrep_search` (the set `silk-acp` used to
//! build privately), a WASM component is whatever `silk_tools::ToolLoader`
//! compiles through a pin, and the per-run
//! [`ToolBox`](silk_core::toolbox) — approval policy, grants, spill — is still
//! `silk-core`'s. What lives here is the *identity* of the catalog: which pins,
//! which native factories, and which components a person has loaded, so that
//! one process has one answer to "what can these agents call".
//!
//! Loaded components are cached by name: compiling a `weave:fn` component costs
//! a wasmtime `Component::new`, and §4.2's rule that a manager's state be
//! reportable is what `status` needs. Nothing else about the loader changes —
//! a load still demands a pin covering these exact bytes, and the person still
//! pins it (§8.5, D77: the `Load` floor is nobody's to lower).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use silk_core::toolbox::{ApprovalPolicy, GrantStore, Tool, ToolBox};
use silk_sandbox::pins::PinStore;
use silk_sandbox::Sandbox;
use silk_tools::wasm::{LoadedComponent, ToolLoader};

/// Makes a run's native tools over its sandbox. `silk-acp` used this shape
/// privately before the runtime owned it.
pub type ToolFactory = Arc<dyn Fn(Arc<Sandbox>) -> Vec<Arc<dyn Tool>> + Send + Sync>;

/// The sixteen file tools and `ripgrep_search` — §9.2's first tier, and the
/// set every front end starts from.
pub fn default_native() -> ToolFactory {
    Arc::new(|sandbox: Arc<Sandbox>| {
        let mut tools = silk_tools::file_tools(sandbox.clone());
        tools.push(silk_tools::ripgrep_search(sandbox));
        tools
    })
}

/// What this process can call: the native factories, the pin-checked loader,
/// and the components already compiled.
pub struct ToolCatalog {
    native: ToolFactory,
    loader: ToolLoader,
    loaded: Mutex<BTreeMap<String, Arc<LoadedComponent>>>,
}

impl std::fmt::Debug for ToolCatalog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolCatalog")
            .field("loaded", &self.loaded().len())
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
        ToolCatalog { native, loader: ToolLoader::new(pins), loaded: Mutex::new(BTreeMap::new()) }
    }

    pub fn loader(&self) -> &ToolLoader {
        &self.loader
    }

    /// The native tools for one sandbox.
    pub fn native_tools(&self, sandbox: Arc<Sandbox>) -> Vec<Arc<dyn Tool>> {
        (self.native)(sandbox)
    }

    /// Load (or hand back) the pin-checked component `name` at `path` (§9.3).
    /// A component compiled once is not compiled again while the process lives.
    pub fn load(&self, name: &str, path: &Path, sandbox: &Sandbox) -> Result<Arc<LoadedComponent>, String> {
        if let Some(loaded) = self.loaded.lock().unwrap_or_else(|e| e.into_inner()).get(name) {
            return Ok(loaded.clone());
        }
        let component = self.loader.load(name, path, sandbox)?;
        self.loaded.lock().unwrap_or_else(|e| e.into_inner()).insert(name.to_string(), component.clone());
        Ok(component)
    }

    /// The names of the components compiled so far, sorted.
    pub fn loaded(&self) -> Vec<String> {
        self.loaded.lock().unwrap_or_else(|e| e.into_inner()).keys().cloned().collect()
    }

    /// Everything a run of `sandbox` may call: the native factories' tools and
    /// every loaded component's functions.
    pub fn tools(&self, sandbox: Arc<Sandbox>) -> Vec<Arc<dyn Tool>> {
        let mut tools = self.native_tools(sandbox);
        let loaded: Vec<Arc<LoadedComponent>> =
            self.loaded.lock().unwrap_or_else(|e| e.into_inner()).values().cloned().collect();
        for component in loaded {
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
