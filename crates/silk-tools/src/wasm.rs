// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The WASM ToolLoader (§8.4): `weave:fn` components as tools.
//!
//! One contract serves Weave's `WasmFunctionNode` and this loader
//! (`contracts/weave-fn/1.0`, vendored), on the same wasmtime as Weave
//! (`cargo xtask pins`). A component is loaded only when a person pinned
//! exactly its bytes ([`PinStore`]); the bytes checked are the bytes
//! compiled, read once. The agent never pins: [`ToolLoader::approve`] is
//! the approval surface's call.
//!
//! Every call gets a fresh store and instance, so nothing an earlier call
//! left in memory is seen, under these limits:
//!
//! * WASI 0.2 with an empty environment, no arguments and no network
//!   (sockets and name lookup off);
//! * the directories the sandbox grants, as uniform preopens
//!   ([`silk_sandbox::reach`]): the root is `/project`, and a directory
//!   with a narrower grant inside it is split, never widened;
//! * a linear-memory cap (64 MiB) that traps on growth, and a wall-clock
//!   budget enforced by epoch interruption, which also stops a call when
//!   the run is stopped with force.
//!
//! A function's floor is `ReadOnly` when it declares no side effects and
//! every preopen is read-only, else `Mutating`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::{Map, Value as J};
use silk_core::{Floor, StopLevel, Tool, ToolCtx};
use silk_sandbox::pins::{digest_bytes, PinStatus, PinStore};
use silk_sandbox::{preopens, Mode, Preopen, Sandbox};
use wasmtime::component::{Component, Linker, ResourceTable};
use wasmtime::{Config, Engine, Store, StoreLimits, StoreLimitsBuilder, UpdateDeadline};
use wasmtime_wasi::{FsPerms, WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};

mod bindings {
    wasmtime::component::bindgen!({
        path: "../../contracts/weave-fn/1.0",
        world: "tool-component",
    });
}

pub const CONTRACT: &str = "weave-fn 1.0";

/// How often the epoch advances (and a stop is looked at).
pub const TICK: Duration = Duration::from_millis(10);

/// What one call may use.
#[derive(Clone, Copy, Debug)]
pub struct FnLimits {
    pub time: Duration,
    pub memory: usize,
}

impl Default for FnLimits {
    fn default() -> Self {
        FnLimits { time: Duration::from_secs(30), memory: 64 << 20 }
    }
}

/// One function a component offers (`fn-decl`).
#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    pub name: String,
    pub description: String,
    pub params_schema: String,
    pub returns_schema: String,
    pub side_effects: bool,
}

fn engine() -> &'static Engine {
    static E: OnceLock<Engine> = OnceLock::new();
    E.get_or_init(|| {
        let mut c = Config::new();
        c.wasm_component_model(true);
        c.epoch_interruption(true);
        let engine = Engine::new(&c).expect("a wasmtime engine");
        let weak = engine.weak();
        std::thread::Builder::new()
            .name("silk-wasm-epoch".into())
            .spawn(move || loop {
                std::thread::sleep(TICK);
                match weak.upgrade() {
                    Some(e) => e.increment_epoch(),
                    None => return,
                }
            })
            .expect("the epoch thread");
        engine
    })
}

struct GuestState {
    table: ResourceTable,
    wasi: WasiCtx,
    limits: TrackedLimits,
}

impl GuestState {
    /// The store's resource limiter.
    fn store_limits(&mut self) -> &mut TrackedLimits {
        &mut self.limits
    }

    /// Whether the memory cap refused growth during this call.
    fn memory_exceeded(&self) -> bool {
        self.limits.memory_exceeded()
    }
}

impl WasiView for GuestState {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView { ctx: &mut self.wasi, table: &mut self.table }
    }
}

fn guest(dirs: &[Preopen], memory: usize) -> Result<GuestState, String> {
    let mut b = WasiCtxBuilder::new();
    for d in dirs {
        let perms = if d.mode == Mode::ReadWrite { FsPerms::ReadWrite } else { FsPerms::ReadOnly };
        b.preopened_dir(&d.host, &d.guest, perms).map_err(|e| format!("{}: {e:#}", d.host.display()))?;
    }
    b.allow_ip_name_lookup(false);
    b.allow_tcp(false);
    b.allow_udp(false);
    b.socket_addr_check(|_, _| Box::pin(async { false }));
    Ok(GuestState { table: ResourceTable::new(), wasi: b.build(), limits: TrackedLimits::new(memory) })
}

/// What a host itself stops a call for: a typed cause in the error's chain,
/// so [`classify_error`] reads it with a downcast and never with a string
/// match on the trap's text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HostAbort {
    /// The caller raised the call's cancel flag.
    Cancelled,
    /// The call outlived its wall-clock budget.
    TimeBudgetExceeded,
}

impl std::fmt::Display for HostAbort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            HostAbort::Cancelled => CANCELLED,
            HostAbort::TimeBudgetExceeded => TIME_BUDGET_EXCEEDED,
        })
    }
}

impl std::error::Error for HostAbort {}

/// The outcome texts `weave:fn@1.0`'s `conformance.json` holds both hosts to;
/// Silk meters no fuel, so the two stops it makes are these.
const CANCELLED: &str = "cancelled";
const TIME_BUDGET_EXCEEDED: &str = "time budget exceeded";
const MEMORY_BUDGET_EXCEEDED: &str = "memory budget exceeded";
/// The third of those texts, which Silk never produces itself and still has to
/// recognise: `weave-provider` reports an exhausted fuel budget as this, and two
/// hosts of one contract may not disagree about what a stop is called (N17).
const FUEL_BUDGET_EXCEEDED: &str = "fuel budget exceeded";

/// A store's resource limiter: [`StoreLimits`], plus whether linear memory was
/// refused since the last [`TrackedLimits::reset`].
///
/// The record is what makes a memory stop name itself. With
/// `trap_on_grow_failure` a denied growth traps, but the trap is whatever the
/// guest got up to when its allocation failed (an allocator aborting is a bare
/// `unreachable`), and without the flag `memory.grow` merely answers -1.
/// Neither text says "the budget"; this flag does.
#[derive(Debug)]
struct TrackedLimits {
    inner: StoreLimits,
    memory_exceeded: Arc<AtomicBool>,
}

impl TrackedLimits {
    /// A limiter of *memory* bytes per instance, with nothing refused yet.
    fn new(memory: usize) -> TrackedLimits {
        TrackedLimits {
            inner: StoreLimitsBuilder::new().memory_size(memory).trap_on_grow_failure(true).build(),
            memory_exceeded: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Whether linear memory was refused since the last
    /// [`TrackedLimits::reset`].
    fn memory_exceeded(&self) -> bool {
        self.memory_exceeded.load(Ordering::Relaxed)
    }

    /// Start a call: no denial from an earlier one carries over.
    fn reset(&self) {
        self.memory_exceeded.store(false, Ordering::Relaxed);
    }

    fn refuse(&self) {
        self.memory_exceeded.store(true, Ordering::Relaxed);
    }
}

impl wasmtime::ResourceLimiter for TrackedLimits {
    fn memory_growing(
        &mut self,
        current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        match self.inner.memory_growing(current, desired, maximum) {
            Ok(true) => Ok(true),
            Ok(false) => {
                self.refuse();
                Ok(false)
            }
            Err(e) => {
                self.refuse();
                Err(e)
            }
        }
    }

    fn memory_grow_failed(&mut self, error: wasmtime::Error) -> wasmtime::Result<()> {
        self.inner.memory_grow_failed(error)
    }

    fn table_growing(
        &mut self,
        current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        self.inner.table_growing(current, desired, maximum)
    }

    fn table_grow_failed(&mut self, error: wasmtime::Error) -> wasmtime::Result<()> {
        self.inner.table_grow_failed(error)
    }

    fn instances(&self) -> usize {
        wasmtime::ResourceLimiter::instances(&self.inner)
    }

    fn tables(&self) -> usize {
        wasmtime::ResourceLimiter::tables(&self.inner)
    }

    fn memories(&self) -> usize {
        wasmtime::ResourceLimiter::memories(&self.inner)
    }
}

/// Why a call failed, as the contract names it: the host's own reason first (a
/// [`HostAbort`] anywhere in the chain), then a refused memory growth, then the
/// guest's trap, then whatever is left as a trap.
///
/// The memory check comes before the trap's because a guest whose allocation was
/// refused usually traps *because* of the cap, and reporting the trap would name
/// the symptom instead of the budget. "Usually" is not "always": a guest may
/// handle a failed `memory.grow` itself — falling back to a smaller buffer is
/// legitimate — and then trap for an unrelated reason in the same call. So the
/// budget is the answer only when the trap is one an allocation failure produces
/// (an allocator aborting is a bare `unreachable`); any other trap is reported
/// as itself, with the earlier refusal noted beside it (F1).
///
/// One case it cannot tell apart, by design of the trap (P14): a Rust panic is
/// *also* `unreachable`. A guest that recovers from a refused `memory.grow` and
/// later panics — an `unwrap` on the fallback buffer, an out-of-bounds index —
/// is therefore reported as [`MEMORY_BUDGET_EXCEEDED`], not as a trap. Wasmtime
/// sees the same instruction either way; an allocator's abort and a panic are
/// one `unreachable` in the compiled module, and separating them needs something
/// from the guest — a panic hook that reports itself to the host before
/// unwinding, or a `no_std` abort handler that grows a marker — which a guest
/// compiled from ordinary Rust does not carry. So the budget is named, because it
/// is the likelier of the two in a call that already hit the cap, and a guest
/// that recovers without panicking is classified correctly either way.
fn classify_error(e: &wasmtime::Error, memory_exceeded: bool) -> String {
    for cause in e.chain() {
        match cause.downcast_ref::<HostAbort>() {
            Some(HostAbort::Cancelled) => return CANCELLED.to_string(),
            Some(HostAbort::TimeBudgetExceeded) => return TIME_BUDGET_EXCEEDED.to_string(),
            None => {}
        }
    }
    // The guest's trap, which a component call may wrap in contexts.
    let trap = e.chain().find_map(|c| c.downcast_ref::<wasmtime::Trap>());
    if memory_exceeded {
        return match trap {
            // No trap at all, or the one an aborting allocator leaves: the
            // growth that was refused is what ended the call. A Rust panic
            // compiles to the same `unreachable`, so it lands here too — see
            // above for why nothing on the host can separate them (P14).
            None | Some(wasmtime::Trap::UnreachableCodeReached) => MEMORY_BUDGET_EXCEEDED.to_string(),
            // Fuel is its own budget, and running out of it is not the memory
            // growth that may have been refused earlier in the same call.
            Some(wasmtime::Trap::OutOfFuel) => FUEL_BUDGET_EXCEEDED.to_string(),
            Some(trap) => {
                format!("the component trapped: {trap} (memory growth was refused earlier in this call)")
            }
        };
    }
    match trap {
        Some(wasmtime::Trap::OutOfFuel) => FUEL_BUDGET_EXCEEDED.to_string(),
        Some(trap) => format!("the component trapped: {trap}"),
        None => format!("the component trapped: {e:#}"),
    }
}

/// A loaded, pinned component in a sandbox.
///
/// Two things, deliberately separate, because only one of them is about the
/// sandbox: [`CompiledComponent`] — the bytes, the pin's digest, the functions,
/// the `InstancePre` — is the same for every project, and is what costs a
/// wasmtime `Component::new`; the preopens here are what one run of it may see.
/// A compiled component is cached per `(name, digest)`; a binding is made for
/// the sandbox a run is using, and thrown away with it (§9.3, D3).
pub struct LoadedComponent {
    compiled: Arc<CompiledComponent>,
    dirs: Vec<Preopen>,
}

impl std::fmt::Debug for LoadedComponent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedComponent")
            .field("name", &self.compiled.name)
            .field("digest", &self.compiled.digest)
            .field("preopens", &self.dirs)
            .finish_non_exhaustive()
    }
}

impl LoadedComponent {
    pub fn name(&self) -> &str {
        &self.compiled.name
    }

    pub fn source(&self) -> &Path {
        &self.compiled.source
    }

    /// The SHA-256 the pin was checked against (D3).
    pub fn digest(&self) -> &str {
        &self.compiled.digest
    }

    pub fn functions(&self) -> &[Function] {
        &self.compiled.functions
    }

    /// The directories its calls see.
    pub fn preopens(&self) -> &[Preopen] {
        &self.dirs
    }

    /// Call *name* with *args_json* in a fresh instance.
    pub fn call(
        &self,
        name: &str,
        args_json: &str,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<String, String> {
        if !self.compiled.functions.iter().any(|f| f.name == name) {
            let names: Vec<&str> = self.compiled.functions.iter().map(|f| f.name.as_str()).collect();
            let has = if names.is_empty() { "none".to_string() } else { names.join(", ") };
            return Err(format!("the component has no function {name:?}; it has {has}"));
        }
        self.with_instance(cancel, |inst, store| inst.call_call(store, name, args_json))?
    }

    fn with_instance<T>(
        &self,
        cancel: Option<Arc<AtomicBool>>,
        f: impl FnOnce(&bindings::ToolComponent, &mut Store<GuestState>) -> wasmtime::Result<T>,
    ) -> Result<T, String> {
        in_instance(&self.compiled.pre, &self.dirs, self.compiled.limits, cancel, f)
    }

    /// One tool per function.
    pub fn tools(self: &Arc<Self>) -> Vec<Arc<dyn Tool>> {
        let writable = self.dirs.iter().any(|d| d.mode == Mode::ReadWrite);
        self.compiled
            .functions
            .iter()
            .map(|f| {
                let params = serde_json::from_str::<J>(&f.params_schema)
                    .ok()
                    .filter(J::is_object)
                    .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}}));
                Arc::new(WasmTool {
                    component: self.clone(),
                    function: f.name.clone(),
                    description: f.description.clone(),
                    params,
                    floor: if f.side_effects || writable { Floor::Mutating } else { Floor::ReadOnly },
                    timeout: self.compiled.limits.time + Duration::from_secs(5),
                }) as Arc<dyn Tool>
            })
            .collect()
    }
}

/// One call into an instantiated component, under the limits (§9.3): a fresh
/// `Store` per call, the preopens of the sandbox it is bound to, the memory cap
/// and the epoch deadline that enforces the time budget and answers a force
/// stop.
fn in_instance<T>(
    pre: &bindings::ToolComponentPre<GuestState>,
    dirs: &[Preopen],
    limits: FnLimits,
    cancel: Option<Arc<AtomicBool>>,
    f: impl FnOnce(&bindings::ToolComponent, &mut Store<GuestState>) -> wasmtime::Result<T>,
) -> Result<T, String> {
    let mut store = Store::new(engine(), guest(dirs, limits.memory)?);
    // A store is fresh per call, so nothing was refused yet; clearing anyway
    // keeps a reused store honest.
    store.data_mut().limits.reset();
    store.limiter(|s| s.store_limits());
    let deadline = Instant::now() + limits.time;
    store.epoch_deadline_callback(move |_| {
        if cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(wasmtime::Error::new(HostAbort::Cancelled));
        }
        if Instant::now() >= deadline {
            return Err(wasmtime::Error::new(HostAbort::TimeBudgetExceeded));
        }
        Ok(UpdateDeadline::Continue(1))
    });
    store.set_epoch_deadline(1);
    let inst = match pre.instantiate(&mut store) {
        Ok(inst) => inst,
        Err(e) => return Err(classify_error(&e, store.data().memory_exceeded())),
    };
    match f(&inst, &mut store) {
        Ok(answer) => Ok(answer),
        Err(e) => Err(classify_error(&e, store.data().memory_exceeded())),
    }
}

/// A component that has been compiled, with the pin's digest it was compiled
/// from. Nothing here knows which project will call it, which is exactly why it
/// can be shared by all of them.
pub struct CompiledComponent {
    pub name: String,
    pub source: PathBuf,
    pub digest: String,
    pre: bindings::ToolComponentPre<GuestState>,
    limits: FnLimits,
    functions: Vec<Function>,
}

impl std::fmt::Debug for CompiledComponent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledComponent")
            .field("name", &self.name)
            .field("digest", &self.digest)
            .field("functions", &self.functions.len())
            .finish_non_exhaustive()
    }
}

impl CompiledComponent {
    /// Compile *bytes* (already checked against the pin) and list the
    /// component's functions.
    fn compile(name: &str, source: &Path, bytes: &[u8], limits: FnLimits) -> Result<Self, String> {
        let engine = engine();
        let component = Component::new(engine, bytes).map_err(|e| format!("{}: {e:#}", source.display()))?;
        let mut linker: Linker<GuestState> = Linker::new(engine);
        wasmtime_wasi::p2::add_to_linker_sync(&mut linker).map_err(|e| format!("{e:#}"))?;
        let ip = linker.instantiate_pre(&component).map_err(|e| format!("{}: {e:#}", source.display()))?;
        let pre = bindings::ToolComponentPre::new(ip)
            .map_err(|e| format!("{}: not a {CONTRACT} component: {e:#}", source.display()))?;
        let mut c = CompiledComponent {
            name: name.into(),
            source: source.into(),
            digest: digest_bytes(bytes),
            pre,
            limits,
            functions: vec![],
        };
        // Listing the functions is a call, so it gets a store: with no
        // preopens, because `list-functions` may not see a directory (the
        // contract says so). A component that reached for one would fail here,
        // once, rather than in the first run that called it.
        c.functions = in_instance(&c.pre, &[], limits, None, |inst, store| {
            Ok(inst
                .call_list_functions(store)?
                .into_iter()
                .map(|d| Function {
                    name: d.name,
                    description: d.description,
                    params_schema: d.params_schema_json,
                    returns_schema: d.returns_schema_json,
                    side_effects: d.side_effects,
                })
                .collect())
        })?;
        Ok(c)
    }

    pub fn functions(&self) -> &[Function] {
        &self.functions
    }

    /// Bind to the directories one run may see (§9.3: a fresh `Store` per call,
    /// built from the calling agent's `FileGrants`).
    pub fn bind(self: &Arc<Self>, dirs: Option<&Sandbox>) -> Arc<LoadedComponent> {
        Arc::new(LoadedComponent { compiled: self.clone(), dirs: dirs.map(preopens).unwrap_or_default() })
    }
}

/// One function of a component, as a tool.
pub struct WasmTool {
    component: Arc<LoadedComponent>,
    function: String,
    description: String,
    params: J,
    floor: Floor,
    timeout: Duration,
}

#[async_trait]
impl Tool for WasmTool {
    fn name(&self) -> &str {
        &self.function
    }
    fn description(&self) -> &str {
        &self.description
    }
    fn parameters(&self) -> J {
        self.params.clone()
    }
    fn floor(&self) -> Floor {
        self.floor
    }
    fn timeout(&self) -> Option<Duration> {
        Some(self.timeout)
    }
    async fn call(&self, args: Map<String, J>, ctx: &ToolCtx) -> Result<String, String> {
        let cancel = Arc::new(AtomicBool::new(false));
        let watch = {
            let (cancel, control) = (cancel.clone(), ctx.control.clone());
            tokio::spawn(async move {
                loop {
                    control.stopped().await;
                    if control.stop_level() == StopLevel::Force {
                        cancel.store(true, Ordering::Relaxed);
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            })
        };
        let (c, name, json) = (self.component.clone(), self.function.clone(), J::Object(args).to_string());
        let flag = cancel.clone();
        let out = tokio::task::spawn_blocking(move || c.call(&name, &json, Some(flag)))
            .await
            .map_err(|e| format!("the call failed: {e}"))?;
        watch.abort();
        out
    }
}

/// Loads pinned components.
///
/// It holds two kinds of state, and keeping them apart is the point:
///
/// * **what was compiled** — one [`CompiledComponent`] per `(name, digest)` for
///   the life of the process, because compiling is what costs, and it does not
///   depend on who calls;
/// * **who loaded it** — the pins and the quarantine list, both consulted on
///   *every* load (D3, §8.5). A compiled component is never a shortcut past an
///   approval: a re-pinned file has a new digest and a new compile, and a
///   component approved once and quarantined later stops loading at once.
pub struct ToolLoader {
    pub pins: PinStore,
    quarantine: Mutex<BTreeSet<String>>,
    pub limits: FnLimits,
    compiled: Mutex<BTreeMap<(String, String), Arc<CompiledComponent>>>,
}

impl ToolLoader {
    pub fn new(pins: PinStore) -> Self {
        ToolLoader {
            pins,
            quarantine: Mutex::new(BTreeSet::new()),
            limits: FnLimits::default(),
            compiled: Mutex::new(BTreeMap::new()),
        }
    }

    /// A person's approval of the component now at *path* (the approval
    /// surface calls this; no tool does).
    pub fn approve(&self, name: &str, path: &Path, by: &str, note: &str) -> Result<(), String> {
        match self.pins.pin(name, path, by, note)? {
            Some(_) => Ok(()),
            None => Err(format!("nothing to pin at '{}'", path.display())),
        }
    }

    /// D77: take these components out of service until a person approves them
    /// again. Replaces the set; the next `load` of one refuses, compiled or
    /// not.
    pub fn quarantine<I, S>(&self, names: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut q = self.quarantine.lock().unwrap_or_else(|e| e.into_inner());
        *q = names.into_iter().map(Into::into).collect();
    }

    /// The components a person has taken out of service, sorted.
    pub fn quarantined(&self) -> Vec<String> {
        self.quarantine.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect()
    }

    /// What has been compiled, as `name@digest` — the cache, reported rather
    /// than guessed at.
    pub fn compiled(&self) -> Vec<(String, String)> {
        self.compiled.lock().unwrap_or_else(|e| e.into_inner()).keys().cloned().collect()
    }

    /// The bytes at *path*, if and only if a person pinned exactly them: the
    /// check every load makes, so that a cache can never stand in for an
    /// approval.
    fn verified(&self, name: &str, path: &Path) -> Result<(Vec<u8>, String), String> {
        if self.quarantine.lock().unwrap_or_else(|e| e.into_inner()).contains(name) {
            return Err(format!("'{name}' is quarantined; a person has to approve it again"));
        }
        let Some(pin) = self.pins.get(name) else {
            return Err(format!("'{name}' is not approved; a person has to pin it before it can load"));
        };
        let bytes = std::fs::read(path).map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
        let file = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let digest = digest_bytes(&bytes);
        if pin.digests.len() != 1 || pin.digests.get(&file) != Some(&digest) {
            let status =
                if pin.digests.contains_key(&file) { PinStatus::Changed } else { PinStatus::Missing };
            return Err(format!(
                "'{name}' is pinned, but not to these bytes ({}); a person has to approve it again",
                status.as_str()
            ));
        }
        Ok((bytes, digest))
    }

    /// Compile `name` from these bytes once per `(name, digest)`, and bind the
    /// result to *sb*.
    pub fn load(&self, name: &str, path: &Path, sb: &Sandbox) -> Result<Arc<LoadedComponent>, String> {
        let (bytes, digest) = self.verified(name, path)?;
        let key = (name.to_string(), digest);
        let compiled = {
            let known = self.compiled.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned();
            match known {
                Some(compiled) => compiled,
                None => {
                    let compiled = Arc::new(CompiledComponent::compile(name, path, &bytes, self.limits)?);
                    self.compiled.lock().unwrap_or_else(|e| e.into_inner()).insert(key, compiled.clone());
                    compiled
                }
            }
        };
        Ok(compiled.bind(Some(sb)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// F1: a refused `memory.grow` is the answer only when the trap fits an
    /// allocation failure. A guest that handled the refusal itself and later
    /// trapped for an unrelated reason keeps its own trap, with the refusal
    /// noted beside it — otherwise every later trap in that call reads as a
    /// memory stop, and the reader chases a budget that was not the cause.
    #[test]
    fn a_recovered_memory_refusal_does_not_colour_a_later_trap() {
        // The allocator aborting after a refused growth: the budget.
        let aborting = wasmtime::Error::from(wasmtime::Trap::UnreachableCodeReached);
        assert_eq!(classify_error(&aborting, true), MEMORY_BUDGET_EXCEEDED);
        assert_eq!(classify_error(&aborting, false), format!("the component trapped: {aborting}"));
        // A refusal with no trap in the chain at all: still the budget.
        assert_eq!(classify_error(&wasmtime::Error::msg("grew too far"), true), MEMORY_BUDGET_EXCEEDED);
        // A refusal *and* an unrelated trap: the trap is reported, and the
        // refusal is not hidden.
        let interrupt = wasmtime::Error::from(wasmtime::Trap::Interrupt);
        let said = classify_error(&interrupt, true);
        assert!(said.contains("memory growth was refused earlier in this call"), "{said}");
        assert!(!said.starts_with(MEMORY_BUDGET_EXCEEDED), "{said}");
        // And the host's own stops still win over everything.
        let cancelled = wasmtime::Error::from(HostAbort::Cancelled);
        assert_eq!(classify_error(&cancelled, true), CANCELLED);
        let timed = wasmtime::Error::from(HostAbort::TimeBudgetExceeded);
        assert_eq!(classify_error(&timed, true), TIME_BUDGET_EXCEEDED);
    }

    /// N17: fuel is classified the way `weave-provider` classifies it, with or
    /// without a memory refusal earlier in the call — Silk meters no fuel today,
    /// and two hosts of one contract may not name the same stop differently if
    /// it ever does.
    #[test]
    fn a_fuel_stop_is_named_the_way_weave_names_it() {
        let out_of_fuel = wasmtime::Error::from(wasmtime::Trap::OutOfFuel);
        assert_eq!(classify_error(&out_of_fuel, false), FUEL_BUDGET_EXCEEDED);
        assert_eq!(classify_error(&out_of_fuel, true), FUEL_BUDGET_EXCEEDED);
        assert_eq!(FUEL_BUDGET_EXCEEDED, "fuel budget exceeded");
    }
}
