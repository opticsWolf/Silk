// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk-onnx-serve` sidecars: one process per **resolved** device, refcounted
//! (SILK_RUST_PLAN §4.1 `OnnxSidecarManager`, §4.2, §11.2).
//!
//! `silk-onnx-serve` is the only process in the stack that links ONNX Runtime,
//! so this manager owns its lifetime the way `LlamaPoolManager` owns a
//! `llama-server`'s: nothing else spawns one, and a sidecar never outlives the
//! Silk that started it: the child is created suspended, put in a Job Object on
//! Windows or its own process group elsewhere and only then resumed
//! (`silk_sandbox::process`, A5.4), so nothing it forks can escape the tree.
//!
//! ```text
//! ensure_model(req)  ─┬─► the sidecar for req.device (started when none is up)
//!                     │       POST /admin/load  {model_id, …, dim, max_length,
//!                     │                          partner_max_length}
//!                     └─► OnnxModelLease { endpoint, handle_id, space, … }
//! ensure_converter(d) ────► OnnxConverterLease { base_url, convert_url }
//! release()          ─┬─► POST /admin/unload { handle_id }
//!                     └─► the last lease arms the manager's idle timer
//! ```
//!
//! A vision slot's `partner_max_length` is the one field that is *not* its own:
//! its image vectors are published in its text partner's space, and that space
//! is only the right one when it is the ceiling the text lease actually serves.
//! So this manager keeps the pins each host holds (`Pin`) and fills the field
//! in from the text lease it already pinned when the caller names none —
//! `/admin/load`'s own auto-alignment then answers a space text and images
//! share, which is exactly what `ExternalVision` compares against.
//!
//! Four rules decide the shape, each from a way it goes wrong:
//!
//! 1. **A sidecar is keyed by the device it really landed on.** `--device auto`
//!    is a *request*, not an identity: the first `auto` starts a host, reads
//!    `"device"` from `GET /health` (`cuda`, `dml` or `cpu`), remembers it in a
//!    [`OnceLock`] and files the process under that device. Every later `auto`
//!    request — and every explicit `cuda`/`dml`/`cpu` one — shares that process.
//!    The cold `auto` is serialized, so the resolution happens once however
//!    many requests race for it, and a host is always filed under the device
//!    *it* landed on: at most one sidecar per resolved device, and never a
//!    `cpu` host answering the `cuda` requests.
//!
//!    A slot is `Empty`, `Starting`, `Ready` or `Draining`, and a start holds
//!    the slot in `Starting` — *not* its lock — so a status snapshot and the
//!    teardown's own drain answer while a host is still coming up. A start in
//!    flight belongs to the caller that claimed it; every other caller waits
//!    on that slot's change signal, and a claimed start whose task went away
//!    is taken over rather than waited on for ever.
//! 2. **The executable is pinned by what it says, not by where it is.** A
//!    discovered binary runs `--version` first and must report
//!    `embroider 0.16.1` ([`EXPECTED_EMBROIDER_VERSION`]); after the start its
//!    `/health` must agree. A host built against another embroider serves
//!    other vectors, and every `space` a graph pinned would be a lie.
//! 3. **The manager owns the idle timer, and the host owns nothing.** Hosts
//!    are started with `--idle 0`, so `silk-onnx-serve` never unloads a view or
//!    exits behind the manager's back. The count that matters is the lease
//!    count here: the last release arms `onnx_idle`, and the next `ensure_*`
//!    cancels it.
//! 4. **A stop is announced, then enforced — inside one budget.** `Ready ->
//!    Draining` under the slot lock (a caller arriving now waits, then starts
//!    fresh), then `POST /admin/shutdown` for about a second, then `child.wait()`
//!    for the rest of [`SIDECARS_SHUTDOWN`], and then the kill and the reap.
//!    The reserve is what keeps the kill inside §4.1's bound; a bound that runs
//!    out anyway is cleared by a force kill, so no `Draining` slot keeps a
//!    process alive. A lease dropped without `release()` still gives its pin
//!    back: the [`Drop`] fallback runs the same release on the manager's runtime.
//!
//! 5. **A shutdown closes the door behind it.** The first `shutdown()` sets the
//!    closing flag, and from then on every new lease fails with
//!    [`OnnxError::ShuttingDown`] and every start in flight is cancelled and
//!    killed: a host started after step 4 of the teardown would be one nothing
//!    ever stops.

mod client;
mod discovery;
mod supervisor;
mod types;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::runtime::Handle;
use tokio::sync::{watch, Mutex};

use self::client::{number, text};
use self::supervisor::{aligned_to_partner, Sidecar, Slot, SlotState};
pub use self::types::{
    ConvertRequest, ConvertResponse, OnnxConfig, OnnxDevice, OnnxDevicePolicy, OnnxError, OnnxModelRequest,
    OnnxSidecarStatus,
};

/// The embroider build a host must be, or its vectors (and so every `space` a
/// graph pinned) belong to another engine. Kept beside the `=0.16.1` pin in
/// the workspace `Cargo.toml` and `silk-onnx-serve`'s own `ENGINE_VERSION`.
pub const EXPECTED_EMBROIDER_VERSION: &str = "0.16.1";

/// The executable, without the platform's suffix.
pub const BINARY_NAME: &str = "silk-onnx-serve";

/// How long a spawned host gets to announce its URL and answer `/health`.
/// `--version` links ONNX Runtime and a start initialises it: neither is
/// instant, and a bound that is too short turns a start into a flake.
pub const START_TIMEOUT: Duration = Duration::from_secs(60);
/// How long the `--version` probe gets.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(30);
/// How long `/admin/load` gets: opening a model can download weights.
pub const LOAD_TIMEOUT: Duration = Duration::from_secs(600);
/// How long `/health` gets on a snapshot (§17.3 must not wait on a host).
pub const HEALTH_TIMEOUT: Duration = Duration::from_secs(2);
/// How long one `/v1/convert` gets: converting a scanned book is minutes, and a
/// bound that is too short turns a conversion into a failure.
pub const CONVERT_TIMEOUT: Duration = Duration::from_secs(1800);

/// The time a sidecar teardown step gets (§4.1). The number lives here, beside
/// the manager that spends it; `silk-runtime`'s `Limits` re-exports it so the
/// workspace still has one bound and not two.
pub const SIDECARS_SHUTDOWN: Duration = Duration::from_secs(5);

/// How long a host may sit with no lease before the manager stops it. The
/// manager owns the idle timer — a host started with `--idle 0` never unloads
/// on its own — so this is the only place the number is read.
pub const ONNX_IDLE: Duration = Duration::from_secs(600);

/// How often a start looks for `/health` before its bound runs out.
const POLL: Duration = Duration::from_millis(20);

/// How much of a stop's budget `/admin/shutdown` may use. The announcement is
/// a courtesy — a host that answers it is gone in milliseconds — and the kill
/// is the promise, so the courtesy is the part that is bounded tightly.
const ADMIN_SHUTDOWN: Duration = Duration::from_secs(1);

/// Held back from a stop's budget so the kill and the reap always run inside
/// it. `SIDECARS_SHUTDOWN` is the *whole* stop (§4.1), not one step of it.
const KILL_RESERVE: Duration = Duration::from_millis(250);

/// How many stderr lines are kept for a failure report.
const TAIL_LINES: usize = 40;

/// A model pinned on one host: everything a caller needs to call it, and the
/// pin it gives back.
///
/// `endpoint` is `http://127.0.0.1:<port>/views/<handle_id>/v1`, which is
/// exactly what okfgraph's lane B takes as `endpoint_url`: a graph pins the
/// vectors this host serves, not a second runtime.
///
/// Dropping it without [`release`](Self::release) still gives the pin back —
/// the release runs on the manager's runtime — so a caller that forgets, or a
/// prompt future that is dropped mid-call, cannot leak a view.
pub struct OnnxModelLease {
    /// `http://127.0.0.1:<port>`: the host, for the unscoped routes.
    pub base_url: String,
    /// `{base_url}/views/{handle_id}/v1`: the scoped routes, ready for lane B.
    pub endpoint: String,
    pub handle_id: String,
    pub model_id: String,
    pub kind: String,
    pub dim: usize,
    pub max_length: usize,
    pub precision: String,
    pub revision: String,
    /// The device the vectors land on: `cpu`, `cuda` or `dml`.
    pub device: String,
    /// The vector-space pin (`embroider/<model>@<rev>:<precision>:…:v1`).
    /// Empty for a kind that has no space (a reranker, a classifier).
    pub space: String,
    release: Option<Release>,
}

/// A converter lease: bobine's `/v1/convert` needs no `/admin/load`, so this
/// holds a host warm and nothing else.
///
/// The lease carries the HTTP client as well as the routes, because a caller
/// holding it is the caller that converts: [`convert`](Self::convert) and
/// [`list_models`](Self::list_models) are the two calls bobine's wire answers,
/// and neither needs a model loaded first.
pub struct OnnxConverterLease {
    /// `http://127.0.0.1:<port>`.
    pub base_url: String,
    /// `{base_url}/v1/convert`.
    pub convert_url: String,
    client: reqwest::Client,
    release: Option<Release>,
}

impl std::fmt::Debug for OnnxModelLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxModelLease")
            .field("model_id", &self.model_id)
            .field("handle_id", &self.handle_id)
            .field("device", &self.device)
            .field("endpoint", &self.endpoint)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for OnnxConverterLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxConverterLease")
            .field("base_url", &self.base_url)
            .field("convert_url", &self.convert_url)
            .finish_non_exhaustive()
    }
}

impl OnnxModelLease {
    /// Give the pin back: `POST /admin/unload`, then one lease less. The last
    /// lease arms the manager's idle timer.
    pub async fn release(mut self) {
        if let Some(release) = self.release.take() {
            release.unload().await;
        }
    }
}

impl OnnxConverterLease {
    /// One lease less; the last one arms the idle timer.
    pub async fn release(mut self) {
        if let Some(release) = self.release.take() {
            release.unload().await;
        }
    }
}

impl Drop for OnnxModelLease {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            release.detached();
        }
    }
}

impl Drop for OnnxConverterLease {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            release.detached();
        }
    }
}

/// What a lease's end has to do. One per lease; taken by `release()` or, when
/// a lease is dropped instead, handed to a task.
struct Release {
    manager: OnnxSidecarManager,
    sidecar: Arc<Sidecar>,
    /// The pin to give back, `None` for a converter (it pinned nothing).
    handle_id: Option<String>,
}

impl Release {
    /// The work itself: unload the pin (if any), then count the lease away.
    async fn unload(self) {
        if let Some(handle_id) = self.handle_id.as_deref() {
            let _ = self
                .manager
                .admin(
                    &self.sidecar,
                    "/admin/unload",
                    json!({ "handle_id": handle_id }),
                    self.manager.inner.config.shutdown_timeout,
                )
                .await;
            // The host no longer serves it, so it can no longer be the lease a
            // vision slot aligns to.
            self.sidecar.pins.remove(handle_id);
        }
        self.manager.release_lease(&self.sidecar).await;
    }

    /// The [`Drop`] path: the caller went away, so the release does too — on
    /// the manager's runtime, where a leak would otherwise become a view that
    /// never unloads and a host that never idles out.
    fn detached(self) {
        if let Some(handle) = self.manager.handle() {
            handle.spawn(async move { self.unload().await });
        }
    }
}

/// The manager: cheap to clone, one per Silk process.
#[derive(Clone)]
pub struct OnnxSidecarManager {
    inner: Arc<Inner>,
}

struct Inner {
    /// How long a host with no lease stays up (`onnx_idle`).
    idle: Duration,
    config: OnnxConfig,
    client: reqwest::Client,
    /// The device the first `auto` host landed on. Set once, from `/health`.
    resolved_auto: OnceLock<OnnxDevice>,
    /// Serializes the cold `auto` resolution: one start decides the device for
    /// the life of the process, so two requests racing for it cannot both
    /// spawn a host — or file one under the device the other landed on.
    cold_auto: Mutex<()>,
    /// One slot per **resolved** device. Never `Auto`.
    slots: Mutex<BTreeMap<OnnxDevice, Arc<Slot>>>,
    /// The teardown's own flag, set once by [`OnnxSidecarManager::shutdown`].
    /// A `watch` and not an `AtomicBool` alone, because a caller waiting for a
    /// start has to be woken by it.
    closing: watch::Sender<bool>,
    /// The probed executable: discovery and `--version` happen once.
    exe: Mutex<Option<PathBuf>>,
    /// Where releases and idle timers run when nobody is inside this manager.
    handle: OnceLock<Handle>,
    /// Distinguishes the tokens of two hosts (see [`OnnxSidecarManager::token`]).
    tokens: AtomicU64,
}

impl std::fmt::Debug for OnnxSidecarManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxSidecarManager")
            .field("idle", &self.inner.idle)
            .field("resolved_auto", &self.inner.resolved_auto.get())
            .field("exe", &self.inner.config.exe)
            .finish_non_exhaustive()
    }
}

impl Default for OnnxSidecarManager {
    fn default() -> Self {
        OnnxSidecarManager::new(ONNX_IDLE)
    }
}

impl OnnxSidecarManager {
    /// A manager with `idle` and Silk's own discovery (§11.2).
    pub fn new(idle: Duration) -> OnnxSidecarManager {
        OnnxSidecarManager::with_config(idle, OnnxConfig::default())
    }

    /// A manager with the caller's own knobs (a test's exact binary).
    pub fn with_config(idle: Duration, config: OnnxConfig) -> OnnxSidecarManager {
        OnnxSidecarManager {
            inner: Arc::new(Inner {
                idle: config.idle.unwrap_or(idle),
                client: reqwest::Client::builder()
                    .connect_timeout(Duration::from_secs(5))
                    .build()
                    .unwrap_or_default(),
                resolved_auto: OnceLock::new(),
                cold_auto: Mutex::new(()),
                slots: Mutex::new(BTreeMap::new()),
                closing: watch::Sender::new(false),
                exe: Mutex::new(None),
                handle: OnceLock::new(),
                tokens: AtomicU64::new(0),
                config,
            }),
        }
    }

    /// The runtime releases (and idle timers) run on: the runtime's own, so a
    /// lease dropped outside async code still counts away.
    pub fn with_handle(self, handle: Handle) -> Self {
        let _ = self.inner.handle.set(handle);
        self
    }

    pub fn config(&self) -> &OnnxConfig {
        &self.inner.config
    }

    /// How long a host with no lease stays warm.
    pub fn idle(&self) -> Duration {
        self.inner.idle
    }

    /// The device the first `auto` host landed on, once one has started.
    pub fn resolved_auto(&self) -> Option<OnnxDevice> {
        self.inner.resolved_auto.get().copied()
    }

    /// Whether [`shutdown`](Self::shutdown) has begun. From then on this
    /// manager starts no host: a lease it is asked for is
    /// [`OnnxError::ShuttingDown`], and a start already in flight is cancelled
    /// and killed.
    pub fn is_closing(&self) -> bool {
        *self.inner.closing.borrow()
    }

    fn handle(&self) -> Option<Handle> {
        self.inner.handle.get().cloned().or_else(|| Handle::try_current().ok())
    }

    /// A model on the host for `req.device`: the pin and everything a caller
    /// needs to call it.
    pub async fn ensure_model(&self, req: OnnxModelRequest) -> Result<OnnxModelLease, OnnxError> {
        let sidecar = self.lease_sidecar(req.device).await?;
        let req = aligned_to_partner(&sidecar, req);
        match self.load(&sidecar, &req).await {
            Ok(answer) => {
                let handle_id = text(&answer, "handle_id");
                Ok(OnnxModelLease {
                    endpoint: format!("{}/views/{handle_id}/v1", sidecar.base_url),
                    base_url: sidecar.base_url.clone(),
                    handle_id: handle_id.clone(),
                    model_id: text(&answer, "model_id"),
                    kind: text(&answer, "kind"),
                    dim: number(&answer, "dim"),
                    max_length: number(&answer, "max_length"),
                    precision: text(&answer, "precision"),
                    revision: text(&answer, "revision"),
                    device: text(&answer, "device"),
                    space: text(&answer, "space"),
                    release: Some(Release { manager: self.clone(), sidecar, handle_id: Some(handle_id) }),
                })
            }
            Err(err) => {
                // This call holds a lease it will not use.
                self.release_lease(&sidecar).await;
                Err(err)
            }
        }
    }

    /// A host warm for bobine's `/v1/convert`. No `/admin/load`: the converter
    /// pool is the host's own.
    pub async fn ensure_converter(&self, device: OnnxDevicePolicy) -> Result<OnnxConverterLease, OnnxError> {
        let sidecar = self.lease_sidecar(device).await?;
        Ok(OnnxConverterLease {
            convert_url: format!("{}/v1/convert", sidecar.base_url),
            base_url: sidecar.base_url.clone(),
            client: self.inner.client.clone(),
            release: Some(Release { manager: self.clone(), sidecar, handle_id: None }),
        })
    }

    /// One row per live host, for `silk.runtime.status` (§17.3).
    pub async fn status(&self) -> Vec<OnnxSidecarStatus> {
        let slots: Vec<Arc<Slot>> = self.inner.slots.lock().await.values().cloned().collect();
        let mut out = Vec::new();
        for slot in slots {
            let (sidecar, draining) = {
                let state = slot.state.lock().await;
                match &*state {
                    // A host that has not announced itself yet has no row: a
                    // snapshot reports what is up, not what is coming up.
                    SlotState::Empty | SlotState::Starting(_) => continue,
                    SlotState::Ready(sidecar) => (sidecar.clone(), false),
                    SlotState::Draining(sidecar) => (sidecar.clone(), true),
                }
            };
            // A snapshot refreshes the host's own numbers; a host that does not
            // answer keeps its last ones, and never holds the caller longer
            // than `HEALTH_TIMEOUT`.
            if !draining {
                if let Ok(health) = self.health(&sidecar.base_url).await {
                    if let Some(views) = health.get("views").and_then(Value::as_array) {
                        sidecar.views.store(views.len(), Ordering::SeqCst);
                    }
                }
            }
            out.push(sidecar.status(draining));
        }
        out.sort_by(|left, right| left.device.cmp(&right.device));
        out
    }

    /// Every host stopped, bounded by `bound`: the number that went.
    ///
    /// The closing flag goes up first, so a lease asked for during or after
    /// this call starts nothing (§4.1 step 4 is the last word on sidecars).
    /// One wedged host does not hold another's stop: the drains run together,
    /// each bounded by its own stop budget, and the whole by `bound`. What the
    /// bound cut anyway is killed outright — a process left in a `Draining`
    /// slot would outlive the Silk that owns it.
    pub async fn shutdown(&self, bound: Duration) -> usize {
        self.inner.closing.send_replace(true);
        let devices: Vec<OnnxDevice> = self.inner.slots.lock().await.keys().copied().collect();
        if devices.is_empty() {
            return 0;
        }
        let drains = async {
            let mut set = tokio::task::JoinSet::new();
            for device in devices {
                let manager = self.clone();
                set.spawn(async move { manager.drain(device, None).await });
            }
            let mut stopped = 0;
            while let Some(joined) = set.join_next().await {
                if joined.unwrap_or(false) {
                    stopped += 1;
                }
            }
            stopped
        };
        let stopped = tokio::time::timeout(bound, drains).await.unwrap_or(0);
        stopped + self.kill_all().await
    }

    /// The fallback §4.1's bound owes the machine: kill every process still in
    /// a slot, and clear the slot it sat in.
    ///
    /// A drain cut by the bound leaves its process behind in `Draining`, and a
    /// `Starting` slot whose task was dropped leaves one in flight; neither
    /// can be reached by the polite path any more, so this one does not
    /// announce and does not wait.
    async fn kill_all(&self) -> usize {
        let slots: Vec<Arc<Slot>> = self.inner.slots.lock().await.values().cloned().collect();
        let mut killed = 0;
        for slot in slots {
            let sidecar = {
                let mut state = slot.state.lock().await;
                let sidecar = match &*state {
                    SlotState::Empty => continue,
                    // Nothing to kill yet: the start's own task owns the child,
                    // and `closing` is what stops it.
                    SlotState::Starting(_) => None,
                    SlotState::Ready(current) | SlotState::Draining(current) => Some(current.clone()),
                };
                *state = SlotState::Empty;
                sidecar
            };
            slot.changed.send_modify(|generation| *generation += 1);
            let Some(sidecar) = sidecar else { continue };
            let Some(mut process) = sidecar.process.lock().await.take() else { continue };
            process.child.kill_and_wait().await;
            killed += 1;
        }
        killed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::Path;
    use std::process::Stdio;
    use std::sync::atomic::AtomicUsize;

    use super::client::read_announcement;
    use super::discovery::embroider_version;
    use super::supervisor::{text_partner, Incoming, Pin, Pins};

    #[test]
    fn a_version_is_compared_whole_not_as_a_prefix() {
        assert_eq!(embroider_version("silk-onnx-serve 0.2.0-dev (embroider 0.16.1)\n"), Some("0.16.1"));
        assert_eq!(embroider_version("silk-onnx-serve 0.2.0-dev (embroider 0.16.10)"), Some("0.16.10"));
        assert_eq!(embroider_version("nothing here"), None);
        assert_ne!(embroider_version("embroider 0.16.10"), Some(EXPECTED_EMBROIDER_VERSION));
    }

    #[test]
    fn a_token_is_sixty_four_hex_characters_and_never_repeats() {
        let manager = OnnxSidecarManager::new(Duration::from_secs(600));
        let first = manager.token();
        let second = manager.token();
        assert_eq!(first.len(), 64, "{first}");
        assert!(first.chars().all(|c| c.is_ascii_hexdigit()), "{first}");
        assert_ne!(first, second, "no two hosts may share an admin token");
    }

    #[test]
    fn the_device_words_round_trip_and_auto_is_never_a_device() {
        for device in [OnnxDevice::Cpu, OnnxDevice::Cuda, OnnxDevice::Dml] {
            assert_eq!(OnnxDevice::parse(device.as_str()), Some(device));
            assert_ne!(device.as_str(), "auto");
        }
        assert_eq!(OnnxDevice::parse("auto"), None, "auto is a policy, not a device");
        assert_eq!(OnnxDevicePolicy::parse("auto").and_then(OnnxDevicePolicy::fixed), None);
        assert_eq!(OnnxDevicePolicy::Auto.fixed(), None);
        assert_eq!(OnnxDevicePolicy::from(OnnxDevice::Cuda).fixed(), Some(OnnxDevice::Cuda));
    }

    /// A host with no process behind it: the slot protocol is what these tests
    /// are about, and `Process` is only ever touched by a stop.
    fn host(device: OnnxDevice, base_url: &str) -> Arc<Sidecar> {
        Arc::new(Sidecar {
            base_url: base_url.to_string(),
            pid: None,
            token: "0123456789abcdef".to_string(),
            device,
            requested: "auto",
            engine_version: EXPECTED_EMBROIDER_VERSION.to_string(),
            leases: AtomicUsize::new(0),
            pins: Pins::default(),
            views: AtomicUsize::new(0),
            process: Mutex::new(None),
        })
    }

    /// M1: a host that just started is filed under **its own** device, not
    /// under the one another request resolved. The loser of a cold `auto` race
    /// is a CPU host; putting it in the CUDA slot would answer every later
    /// CUDA request with CPU vectors, and the graph's `space` with them.
    #[tokio::test]
    async fn a_host_is_filed_under_the_device_it_landed_on() {
        let manager = OnnxSidecarManager::new(Duration::from_secs(600));
        // The shape of the race: `resolved_auto` already says `cuda` — some
        // other request got there first — and the host that just came up is a
        // CPU host.
        let _ = manager.inner.resolved_auto.set(OnnxDevice::Cuda);
        let lease = manager
            .lease_on(Incoming::Fresh(host(OnnxDevice::Cpu, "http://127.0.0.1:9")))
            .await
            .expect("the host is adopted");

        assert_eq!(
            lease.device,
            OnnxDevice::Cpu,
            "the lease is the host it got, not the slot it was asked for"
        );
        assert!(
            manager.find_slot(OnnxDevice::Cuda).await.is_none(),
            "a CPU host must not fill the CUDA slot"
        );
        let cpu = manager.find_slot(OnnxDevice::Cpu).await.expect("the sidecar is filed under `cpu`");
        assert!(
            matches!(&*cpu.state.lock().await, SlotState::Ready(current) if current.device == OnnxDevice::Cpu),
            "the `cpu` slot holds the host that landed there"
        );
    }

    /// A stand-in host that announces and then prints one more line before it
    /// exits: what a real sidecar does when it logs, and what a parent that
    /// stopped reading at the first line turns into a broken pipe.
    #[cfg(windows)]
    fn chatty_script(dir: &Path) -> PathBuf {
        let path = dir.join("chatty.cmd");
        std::fs::write(
            &path,
            "@echo off\r\necho {\"url\":\"http://127.0.0.1:9\"}\r\nping -n 2 127.0.0.1 >NUL\r\n\
             echo late\r\n",
        )
        .expect("the fake host script");
        path
    }

    #[cfg(unix)]
    fn chatty_script(dir: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join("chatty");
        std::fs::write(&path, "#!/bin/sh\necho '{\"url\":\"http://127.0.0.1:9\"}'\nsleep 1\necho late\n")
            .expect("the fake host script");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("executable");
        path
    }

    /// M2: the parent keeps reading a host's stdout after the announcement. A
    /// host that prints a second line is writing into that pipe, and a parent
    /// that dropped it would break the pipe (SIGPIPE on Unix, a broken-pipe
    /// error on Windows) and could take a healthy sidecar down with it.
    #[tokio::test]
    async fn the_hosts_stdout_is_drained_after_the_announcement() {
        let tmp = tempfile::tempdir().unwrap();
        let mut command = tokio::process::Command::new(chatty_script(tmp.path()));
        command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
        let mut child = command.spawn().expect("the fake host runs");
        let (line, tail) = read_announcement(child.stdout.take()).await.expect("its first line");
        assert!(line.contains("url"), "{line}");

        // The second line comes a moment later: only a parent that kept
        // reading ever sees it.
        tokio::time::sleep(Duration::from_millis(2500)).await;
        assert!(
            tail.text().contains("late"),
            "the rest of stdout is read, not left to fill: {:?}",
            tail.text()
        );
        let _ = child.start_kill();
        let _ = child.wait().await;
    }

    // -- the converter wire, against a local host --------------------------

    /// A loopback host that answers every request with one body and records
    /// what it was asked: enough to prove `convert` and `list_models` speak the
    /// routes `silk-onnx-serve` serves, with no weights and no ONNX Runtime.
    struct FakeHost {
        base: String,
        asked: Arc<std::sync::Mutex<Vec<String>>>,
        task: tokio::task::JoinHandle<()>,
    }

    impl Drop for FakeHost {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    impl FakeHost {
        async fn start(body: &'static str) -> FakeHost {
            let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
            let port = listener.local_addr().expect("the bound address").port();
            let asked = Arc::new(std::sync::Mutex::new(Vec::new()));
            let recorded = Arc::clone(&asked);
            let task = tokio::spawn(async move {
                loop {
                    let Ok((mut stream, _)) = listener.accept().await else { return };
                    let recorded = Arc::clone(&recorded);
                    tokio::spawn(async move {
                        use tokio::io::{AsyncReadExt, AsyncWriteExt};
                        let mut raw = Vec::new();
                        let mut chunk = [0u8; 4096];
                        let head_end = loop {
                            let Ok(read) = stream.read(&mut chunk).await else { return };
                            if read == 0 {
                                return;
                            }
                            raw.extend_from_slice(&chunk[..read]);
                            if let Some(at) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                break at;
                            }
                        };
                        let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
                        // Read the rest of the body the request declared.
                        let length: usize = head
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse().ok())?
                            })
                            .unwrap_or(0);
                        while raw.len() < head_end + 4 + length {
                            let Ok(read) = stream.read(&mut chunk).await else { return };
                            if read == 0 {
                                break;
                            }
                            raw.extend_from_slice(&chunk[..read]);
                        }
                        let body_text = String::from_utf8_lossy(&raw[head_end + 4..]).into_owned();
                        recorded
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(format!("{head}\n\n{body_text}"));
                        let answer = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\n\
                             Connection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(answer.as_bytes()).await;
                        let _ = stream.shutdown().await;
                    });
                }
            });
            FakeHost { base: format!("http://127.0.0.1:{port}"), asked, task }
        }

        fn lease(&self) -> OnnxConverterLease {
            OnnxConverterLease {
                convert_url: format!("{}/v1/convert", self.base),
                base_url: self.base.clone(),
                client: reqwest::Client::new(),
                release: None,
            }
        }

        fn asked(&self, index: usize) -> String {
            self.asked.lock().unwrap_or_else(|e| e.into_inner()).get(index).cloned().unwrap_or_default()
        }
    }

    /// What `POST /v1/convert` answers for one page: a progress line, then the
    /// result line `silk-onnx-serve` writes (`convert::result_line`).
    const CONVERTED: &str = "{\"page\":1,\"total\":2}\n{\"page\":2,\"total\":2}\n\
         {\"md_path\":\"/out/paper.md\",\"image_dir\":\"/out/_assets\",\"page_count\":2,\
         \"image_count\":3,\"data_files\":[\"/out/paper.json\"],\"document\":true,\
         \"describe\":{\"device_requested\":\"auto\"}}\n";

    #[tokio::test]
    async fn a_conversion_is_the_document_the_last_line_names() {
        let host = FakeHost::start(CONVERTED).await;
        let lease = host.lease();
        let request = ConvertRequest::new("/in/paper.pdf", "/out")
            .settings(serde_json::json!({ "routing_mode": "never", "render_dpi": 150 }));
        let converted = lease.convert(&request).await.expect("a converted document");

        assert_eq!(converted.md_path, PathBuf::from("/out/paper.md"));
        assert_eq!(converted.image_dir, PathBuf::from("/out/_assets"));
        assert_eq!(converted.page_count, 2);
        assert_eq!(converted.image_count, 3);
        assert_eq!(converted.data_files, vec![PathBuf::from("/out/paper.json")]);
        assert_eq!(converted.describe["device_requested"], "auto");

        let asked = host.asked(0);
        assert!(asked.starts_with("POST /v1/convert HTTP/1.1"), "{asked}");
        assert!(asked.contains("\"path\":\"/in/paper.pdf\""), "{asked}");
        assert!(asked.contains("\"output_dir\":\"/out\""), "{asked}");
        assert!(asked.contains("\"routing_mode\":\"never\""), "the settings travel: {asked}");
    }

    #[tokio::test]
    async fn a_conversion_the_host_refuses_is_the_hosts_sentence() {
        let host = FakeHost::start(
            "{\"page\":1,\"total\":1}\n\
             {\"error\":\"bad settings: routing_mode\",\"path\":\"/in/paper.pdf\"}\n",
        )
        .await;
        let error = host.lease().convert(&ConvertRequest::new("/in/paper.pdf", "/out")).await.unwrap_err();
        match error {
            OnnxError::Admin { call, detail, .. } => {
                assert!(call.ends_with("/v1/convert"), "{call}");
                assert!(call.starts_with("POST http://127.0.0.1:"), "the route it called: {call}");
                assert_eq!(detail, "bad settings: routing_mode", "the host's words, not ours");
            }
            other => panic!("expected the host's refusal, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_conversion_with_no_document_says_what_came_back() {
        let host = FakeHost::start("{\"page\":1,\"total\":4}\n").await;
        let error = host.lease().convert(&ConvertRequest::new("/in/paper.pdf", "/out")).await.unwrap_err();
        let OnnxError::Admin { detail, .. } = error else { panic!("expected an admin error") };
        assert!(detail.contains("carried no document"), "{detail}");
        assert!(detail.contains("\"page\":1"), "the answer is quoted for the reader: {detail}");
    }

    #[tokio::test]
    async fn a_model_list_is_what_the_host_can_serve() {
        let host = FakeHost::start(
            "{\"object\":\"list\",\"data\":[{\"id\":\"google/embeddinggemma-2\",\"kind\":\"embed\"}]}",
        )
        .await;
        let models = host.lease().list_models().await.expect("a model list");
        assert_eq!(models.len(), 1);
        assert_eq!(models[0]["id"], "google/embeddinggemma-2");
        assert!(host.asked(0).starts_with("GET /v1/models HTTP/1.1"), "{}", host.asked(0));
        // A host that answers no `data` is an empty list, not a failure.
        let empty = FakeHost::start("{}").await;
        assert!(empty.lease().list_models().await.expect("an empty list").is_empty());
    }

    // -- the vision partner ceiling ---------------------------------------

    const TEXT: &str = "google/embeddinggemma-2";
    const VISION: &str = "google/embeddinggemma-2-vision";
    /// Jina's image slot: a partner it does not fuse onto, so no alignment.
    const JINA: &str = "jina-v5-omni-nano-retrieval-vision";

    /// What `silk-onnx-serve`'s `/admin/load` answers for a text pin.
    const LOADED_TEXT: &str = "{\"ok\":true,\"handle_id\":\"view-1\",\
         \"model_id\":\"google/embeddinggemma-2\",\"kind\":\"embed\",\"dim\":768,\
         \"max_length\":4096,\"precision\":\"fp32\",\"revision\":\"abc\",\"device\":\"cpu\",\
         \"space\":\"embroider/google/embeddinggemma-2@abc:fp32:768:4096:text_embed:v1\"}";

    /// What it answers for a vision pin: a vision slot's own ceiling is the
    /// prompt budget, not a token count.
    const LOADED_VISION: &str = "{\"ok\":true,\"handle_id\":\"view-2\",\
         \"model_id\":\"google/embeddinggemma-2-vision\",\"kind\":\"vision\",\"dim\":768,\
         \"max_length\":0,\"precision\":\"fp32\",\"revision\":\"abc\",\"device\":\"cpu\",\
         \"space\":\"embroider/google/embeddinggemma-2-vision@abc:fp32:768:0:vision:v1\"}";

    /// A pin as one `/admin/load` records it.
    fn pin(handle_id: &str, model_id: &str, pinned: Option<usize>, max_length: usize) -> Pin {
        Pin { handle_id: handle_id.to_string(), model_id: model_id.to_string(), pinned, max_length }
    }

    /// `/admin/load`'s `partner_max_length` is forwarded, and the pin it leaves
    /// behind is what a later vision lease aligns to.
    #[tokio::test]
    async fn a_pinned_partner_ceiling_travels_in_the_load_body() {
        let host = FakeHost::start(LOADED_VISION).await;
        let manager = OnnxSidecarManager::new(Duration::from_secs(600));
        let sidecar = self::host(OnnxDevice::Cpu, &host.base);

        let request = OnnxModelRequest::new(VISION).partner_max_length(4096);
        let answer = manager.load(&sidecar, &request).await.expect("the host pins the slot");
        assert_eq!(text(&answer, "handle_id"), "view-2");
        let asked = host.asked(0);
        assert!(asked.starts_with("POST /admin/load HTTP/1.1"), "{asked}");
        assert!(asked.contains("\"partner_max_length\":4096"), "the ceiling did not travel: {asked}");
        let held = sidecar.pins.held();
        assert_eq!(held.len(), 1, "one pin per handle");
        assert_eq!(
            (held[0].handle_id.as_str(), held[0].model_id.as_str(), held[0].pinned, held[0].max_length),
            ("view-2", VISION, None, 0),
            "the pin records the vision view the host opened"
        );
    }

    /// A caller that names no partner ceiling sends the body it always sent.
    #[tokio::test]
    async fn a_load_without_a_partner_ceiling_sends_the_body_it_always_sent() {
        let host = FakeHost::start(LOADED_TEXT).await;
        let manager = OnnxSidecarManager::new(Duration::from_secs(600));
        let sidecar = self::host(OnnxDevice::Cpu, &host.base);

        let request = OnnxModelRequest::new(TEXT).max_length(4096);
        manager.load(&sidecar, &request).await.expect("the host pins the text lease");
        let asked = host.asked(0);
        assert!(asked.contains("\"max_length\":4096"), "{asked}");
        assert!(!asked.contains("partner_max_length"), "an unnamed ceiling must not travel: {asked}");
        let held = sidecar.pins.held();
        assert_eq!(held.len(), 1);
        assert_eq!(
            (held[0].handle_id.as_str(), held[0].model_id.as_str(), held[0].pinned, held[0].max_length),
            ("view-1", TEXT, Some(4096), 4096)
        );
    }

    /// The alignment itself: a vision request that names no partner ceiling
    /// takes the one the text lease on the same host already serves, so the
    /// image lane publishes exactly the space its text vectors are in.
    #[test]
    fn a_vision_request_aligns_to_the_text_lease_the_host_already_pins() {
        let sidecar = host(OnnxDevice::Cpu, "http://127.0.0.1:9");
        // The image lane pinned the text lease it compares against at 4096.
        sidecar.pins.insert(pin("view-1", TEXT, Some(4096), 4096));
        assert_eq!(
            aligned_to_partner(&sidecar, OnnxModelRequest::new(VISION)).partner_max_length,
            Some(4096),
            "the image lane must align to the text lease it will be compared with"
        );

        // A caller that names the ceiling keeps it: `/admin/load`'s field is
        // that caller's word about the space its graph pins.
        assert_eq!(
            aligned_to_partner(&sidecar, OnnxModelRequest::new(VISION).partner_max_length(2048))
                .partner_max_length,
            Some(2048)
        );
    }

    /// The lookup is the image model's *own* registry partner, and it only
    /// follows a lease that pinned a ceiling: a text lease at its registry
    /// ceiling, or a pin on another family's text model, aligns nothing.
    #[test]
    fn a_text_lease_at_its_own_ceiling_aligns_nothing() {
        let sidecar = host(OnnxDevice::Cpu, "http://127.0.0.1:9");
        sidecar.pins.insert(pin("view-1", TEXT, None, 8192));
        assert_eq!(aligned_to_partner(&sidecar, OnnxModelRequest::new(VISION)).partner_max_length, None);

        // A host with no pins at all: nothing to align.
        let bare = host(OnnxDevice::Cpu, "http://127.0.0.1:10");
        assert_eq!(aligned_to_partner(&bare, OnnxModelRequest::new(VISION)).partner_max_length, None);
        assert_eq!(text_partner(TEXT), None, "a text model has no partner");

        // Jina's image slot fuses onto its own nano text tower, so
        // EmbeddingGemma's pinned lease is not its ceiling — its own is. (The
        // host publishes no `text_partner_space` for it: only the fused Gemma
        // slot does.)
        assert_eq!(text_partner(JINA), Some("jinaai/jina-embeddings-v5-text-nano-retrieval"));
        assert_eq!(aligned_to_partner(&sidecar, OnnxModelRequest::new(JINA)).partner_max_length, None);
        sidecar.pins.insert(pin("view-2", "jinaai/jina-embeddings-v5-text-nano-retrieval", Some(4096), 4096));
        assert_eq!(aligned_to_partner(&sidecar, OnnxModelRequest::new(JINA)).partner_max_length, Some(4096));
    }

    /// A pin a host no longer serves is no ceiling: the release path drops it,
    /// so a vision lease opened after the text lease ended aligns to nothing.
    #[test]
    fn a_released_pin_is_no_longer_a_ceiling() {
        let sidecar = host(OnnxDevice::Cpu, "http://127.0.0.1:9");
        sidecar.pins.insert(pin("view-1", TEXT, Some(4096), 4096));
        assert_eq!(sidecar.pins.partner_max_length(VISION), Some(4096));
        sidecar.pins.remove("view-1");
        assert!(sidecar.pins.held().is_empty(), "the released pin is gone");
        assert_eq!(sidecar.pins.partner_max_length(VISION), None);
    }
}
