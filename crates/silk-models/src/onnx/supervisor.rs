// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The process lifecycle: one host per resolved device, started, leased, idled
//! out, drained and reaped here.
//!
//! The slots themselves — and every transition between `Empty`, `Starting`,
//! `Ready` and `Draining` — are [`SlotTable`]'s. What is left here is the
//! process: what it takes to make a plugin host (`embroider` or
//! `bobine-plugin`) announce itself and
//! answer `/health`, and what it takes to stop one.

use std::hash::{BuildHasher, Hasher};
use std::path::Path;
use std::process::{ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use silk_sandbox::process::{self, Child, SpawnPolicy};
use tokio::io::AsyncWriteExt;
use tokio::runtime::Handle;
use tokio::sync::{Mutex, MutexGuard};

use super::client::{read_announcement, SidecarClient, Tail};
use super::discovery::{self, BinaryDiscovery};
/// `SlotState` is a lease's own vocabulary — every pass over a slot matches on
/// it — so it is named here as well as in `slots.rs`, where it is defined.
pub(super) use super::slots::SlotState;
use super::slots::{Slot, SlotTable};
use super::{
    OnnxConfig, OnnxDevice, OnnxDevicePolicy, OnnxError, OnnxModelRequest, OnnxSidecarStatus, PluginKind,
    ADMIN_SHUTDOWN, EXPECTED_BOBINE_VERSION, EXPECTED_EMBROIDER_VERSION, KILL_RESERVE, POLL,
};

/// One live plugin host (`embroider` or `bobine-plugin`).
pub(super) struct Sidecar {
    /// Which plugin serves this host.
    pub(super) plugin: PluginKind,
    /// `http://127.0.0.1:<port>`, no trailing slash.
    pub(super) base_url: String,
    pub(super) pid: Option<u32>,
    /// Whether Silk started this process. A joined external host is not ours
    /// to shut down or count as stopped.
    pub(super) owned: bool,
    /// The bearer token the admin routes require. Never logged, never in a
    /// status row. Empty when the host's admin routes are open on loopback and
    /// no token was configured.
    pub(super) token: String,
    /// The device this sidecar is filed under (resolved, never `auto`).
    pub(super) device: OnnxDevice,
    /// The `--device` word it was started with.
    pub(super) requested: &'static str,
    pub(super) engine_version: String,
    /// Leases this manager holds: one per model pin, one per converter.
    pub(super) leases: AtomicUsize,
    /// The model pins this host serves, for the partner alignment a vision
    /// lease needs (`/admin/load`'s `partner_max_length`).
    pub(super) pins: Pins,
    /// The host's own view count, refreshed from `/health`.
    pub(super) views: AtomicUsize,
    /// The process, taken once by the stop sequence.
    pub(super) process: Mutex<Option<Process>>,
}

impl Sidecar {
    pub(super) fn status(&self, draining: bool) -> OnnxSidecarStatus {
        OnnxSidecarStatus {
            plugin: self.plugin.id().to_string(),
            device: self.device.as_str().to_string(),
            requested: self.requested.to_string(),
            url: self.base_url.clone(),
            pid: self.pid,
            state: if draining { "draining" } else { "ready" }.to_string(),
            leases: self.leases.load(Ordering::SeqCst),
            engine_version: self.engine_version.clone(),
            views: self.views.load(Ordering::SeqCst),
        }
    }
}

/// What one `/admin/load` pinned on a host: enough for a later vision lease to
/// find the text lease its image vectors will be compared with.
#[derive(Clone, Debug)]
pub(super) struct Pin {
    pub(super) handle_id: String,
    pub(super) model_id: String,
    /// The ceiling the caller named (`req.max_length`), `None` for the model's
    /// own — the distinction that keeps an unpinned host publishing exactly
    /// what it published before `partner_max_length` existed.
    pub(super) pinned: Option<usize>,
    /// The ceiling the host resolved and reported (`OnnxModelLease::max_length`).
    pub(super) max_length: usize,
}

/// The pins one host serves, in load order.
///
/// It hangs off the `Sidecar` and not the manager because it describes *that
/// host*: a lease on a CUDA host is no ceiling for a vision slot on a CPU one,
/// and when the process goes the pins go with it.
#[derive(Default)]
pub(super) struct Pins(std::sync::Mutex<Vec<Pin>>);

impl Pins {
    /// Record *pin*, replacing any pin of the same handle: one host serves one
    /// view per handle.
    pub(super) fn insert(&self, pin: Pin) {
        let mut pins = self.lock();
        pins.retain(|held| held.handle_id != pin.handle_id);
        pins.push(pin);
    }

    /// Give *handle_id* back.
    pub(super) fn remove(&self, handle_id: &str) {
        self.lock().retain(|held| held.handle_id != handle_id);
    }

    /// The ceiling this host serves *model_id*'s fused text partner at, when it
    /// holds a lease on that partner with an explicit `max_length`.
    ///
    /// `None` for everything that is not a fused image model, and for a partner
    /// held at its registry ceiling: silence there is the answer the host
    /// itself gives (the partner's own space), so an unchanged identity stays
    /// unchanged.
    pub(super) fn partner_max_length(&self, model_id: &str) -> Option<usize> {
        let partner = text_partner(model_id)?;
        // Load order decides when one host serves two ceilings of one partner:
        // the oldest pinned lease, and the same one on every call.
        self.lock()
            .iter()
            .find(|pin| pin.pinned.is_some() && pin.model_id == partner)
            .map(|pin| pin.max_length)
    }

    /// The pins themselves, for tests that assert what a host holds.
    #[cfg(test)]
    pub(super) fn held(&self) -> Vec<Pin> {
        self.lock().clone()
    }

    /// A poisoned lock is still consistent: every mutation here is one step, so
    /// the list is kept rather than taken down with the process.
    pub(super) fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Pin>> {
        self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// The text model a fused image model's vectors land in, from okfgraph's
/// registry (OKF-2) — the same table the ONNX Loader and the Knowledge Graph
/// read, so the manager and the node agree on what a partner is.
pub(super) fn text_partner(model_id: &str) -> Option<&'static str> {
    let model_id = model_id.trim();
    silk_okf::models::vision_models()
        .into_iter()
        .find(|model| model.id == model_id)
        .map(|model| model.text_partner)
        .filter(|partner| !partner.is_empty())
}

/// *req*, with a vision slot's partner ceiling filled in from the text lease
/// *sidecar* already pins.
///
/// A caller that names the ceiling keeps it: `/admin/load`'s field is the
/// caller's word about the space its graph pins. Everyone else gets the ceiling
/// of the text lease on the same host, so the image lane publishes exactly the
/// space its text vectors are in — the mismatch this alignment exists to end.
pub(super) fn aligned_to_partner(sidecar: &Sidecar, mut req: OnnxModelRequest) -> OnnxModelRequest {
    if req.partner_max_length.is_none() {
        req.partner_max_length = sidecar.pins.partner_max_length(&req.model_id);
    }
    req
}

/// A spawned child and the guarantee that it cannot outlive Silk.
///
/// The guarantee is `silk_sandbox::process`'s (A5.4): the host is created
/// suspended, put in its job or process group, and only then resumed, so it
/// cannot fork its way out between the spawn and the assignment. Dropping the
/// handle kills the tree.
pub(super) struct Process {
    pub(super) child: Child,
    /// The child's stdin: bobine reads its token line here, and for both
    /// plugins the pipe stays open for the child's whole life.
    ///
    /// Closing it is EOF, and EOF is how a host learns its parent is gone —
    /// the one answer that works the same on Windows, Linux and macOS.
    /// `PR_SET_PDEATHSIG` could not stand in: on Linux the signal fires when
    /// the OS *thread* that spawned the child exits, and tokio retires a
    /// worker or a blocking thread whenever it likes, which would have sent a
    /// healthy sidecar SIGTERM.
    pub(super) stdin: Option<tokio::process::ChildStdin>,
}

/// How a slot's `Empty` state is filled.
pub(super) enum Incoming {
    /// Start a host with this policy's `--device` word.
    Policy(OnnxDevicePolicy),
    /// A host already started (the first `auto`), to adopt when the slot is
    /// still free and to stop when somebody else got there first.
    Fresh(Arc<Sidecar>),
}

impl Incoming {
    /// The device this lease is for — and therefore the slot it goes in.
    ///
    /// A policy names one (`Auto` has been resolved by then); a host that just
    /// started *is* one. It is deliberately not a parameter of
    /// [`SidecarSupervisor::lease_on`]: the device another request resolved
    /// is not the device a host landed on, and filing the second under the
    /// first is how a CPU host ended up in the CUDA slot.
    pub(super) fn device(&self) -> Option<OnnxDevice> {
        match self {
            Incoming::Policy(policy) => policy.fixed(),
            Incoming::Fresh(sidecar) => Some(sidecar.device),
        }
    }
}

/// The process and lease state machine behind an `OnnxSidecarManager`: the
/// starts and stops that move a host between the slots, and the discovery and
/// HTTP client they need. It owns the [`SlotTable`], so the manager itself is
/// only the public face.
pub(crate) struct SidecarSupervisor {
    /// How long a host with no lease stays up (`onnx_idle`).
    pub(super) idle: Duration,
    pub(super) config: OnnxConfig,
    /// The host's HTTP routes.
    pub(super) client: SidecarClient,
    /// Where the executable is, and whether it is the pinned build.
    pub(super) discovery: BinaryDiscovery,
    /// The device the first `auto` host landed on. Set once, from `/health`.
    pub(super) resolved_auto: OnceLock<OnnxDevice>,
    /// Serializes the cold `auto` resolution: one start decides the device for
    /// the life of the process, so two requests racing for it cannot both
    /// spawn a host — or file one under the device the other landed on.
    cold_auto: Mutex<()>,
    /// One slot per **resolved** device, the closing flag, and the idle timers:
    /// every state transition a lease, a stop or the teardown makes.
    table: SlotTable,
    /// Where releases and idle timers run when nobody is inside this manager.
    pub(super) handle: OnceLock<Handle>,
    /// Distinguishes the tokens of two hosts (see [`SidecarSupervisor::token`]).
    tokens: AtomicU64,
}

impl SidecarSupervisor {
    pub(super) fn new(idle: Duration, config: OnnxConfig) -> SidecarSupervisor {
        SidecarSupervisor {
            idle: config.idle.unwrap_or(idle),
            client: SidecarClient::new(config.load_timeout),
            discovery: BinaryDiscovery::new(&config),
            resolved_auto: OnceLock::new(),
            cold_auto: Mutex::new(()),
            table: SlotTable::new(),
            handle: OnceLock::new(),
            tokens: AtomicU64::new(0),
            config,
        }
    }

    /// Whether the teardown has begun.
    pub(super) fn is_closing(&self) -> bool {
        self.table.is_closing()
    }

    /// The device the first `auto` host landed on, once one has started.
    pub(super) fn resolved_auto(&self) -> Option<OnnxDevice> {
        self.resolved_auto.get().copied()
    }

    /// The runtime releases and idle timers run on.
    pub(super) fn handle(&self) -> Option<Handle> {
        self.handle.get().cloned().or_else(|| Handle::try_current().ok())
    }

    // -- the slot protocol -------------------------------------------------

    /// The slot `device` is filed under, when this manager has one.
    pub(super) async fn find_slot(&self, device: OnnxDevice) -> Option<Arc<Slot>> {
        self.table.find(device).await
    }

    /// One row per live host, for `silk.runtime.status` (§17.3).
    pub(super) async fn status(&self) -> Vec<OnnxSidecarStatus> {
        self.table.status(&self.client).await
    }

    /// Every host stopped, bounded by `bound`: the number that went. See
    /// `OnnxSidecarManager::shutdown`.
    pub(super) async fn shutdown(self: &Arc<Self>, bound: Duration) -> usize {
        let devices = self.table.close().await;
        if devices.is_empty() {
            return 0;
        }
        let drains = async {
            let mut set = tokio::task::JoinSet::new();
            for device in devices {
                let supervisor = Arc::clone(self);
                set.spawn(async move { supervisor.drain(device, None).await });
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
        stopped + self.table.kill_all().await
    }

    /// The host `incoming` names, with one more lease on it: started when none
    /// is up, waited for when a start or a stop is in flight.
    ///
    /// `incoming` is a policy to start, or what a caller already started (the
    /// first `auto`): the second is adopted when the slot is free and stopped
    /// when somebody else got there first, so at most one sidecar per resolved
    /// device stays up. The slot is [`Incoming::device`]'s, never a device the
    /// caller names separately.
    ///
    /// The start is *claimed* under the slot lock and runs outside it: one
    /// process per device stays true (a second caller finds `Starting` and
    /// waits) without a caller's start blocking a status snapshot, a stop, or
    /// the teardown's own drain for as long as a host takes to come up.
    pub(super) async fn lease_on(&self, incoming: Incoming) -> Result<Arc<Sidecar>, OnnxError> {
        let mut incoming = Some(incoming);
        if self.is_closing() {
            return Err(self.closing(incoming.take()).await);
        }
        let Some(device) = incoming.as_ref().and_then(Incoming::device) else {
            // `auto` is resolved by a start, and a start resolves it before it
            // leases: reaching here would mean a lease with no device at all.
            return Err(OnnxError::Start {
                exe: "<none>".to_string(),
                detail: "`--device auto` is resolved by a start, not by a lease".to_string(),
            });
        };
        let slot = self.table.slot(device).await;
        loop {
            if let Some(sidecar) = self.lease_step(&slot, &mut incoming).await? {
                return Ok(sidecar);
            }
        }
    }

    /// One pass over a slot: the host it hands over with one more lease, or
    /// `None` when the caller has to look again (a start or a stop was in
    /// flight, or a host that had died was cleared out of the way).
    async fn lease_step(
        &self,
        slot: &Arc<Slot>,
        incoming: &mut Option<Incoming>,
    ) -> Result<Option<Arc<Sidecar>>, OnnxError> {
        // Subscribed before the state is read: a change that lands between the
        // state this looks at and the wait it starts must not be missed.
        let mut changed = slot.changed.subscribe();
        let state = slot.state.lock().await;
        match &*state {
            SlotState::Ready(sidecar) => {
                let sidecar = Arc::clone(sidecar);
                Ok(self.reuse_running_sidecar(slot, state, sidecar, incoming).await)
            }
            SlotState::Starting(ticket) => {
                let ticket = *ticket;
                drop(state);
                let bound = self.config.start_timeout * 2 + KILL_RESERVE;
                self.table.wait_for_start(slot, ticket, &mut changed, bound).await?;
                Ok(None)
            }
            SlotState::Draining(draining) => {
                let draining = Arc::clone(draining);
                drop(state);
                let bound = self.config.shutdown_timeout * 2;
                self.table.wait_for_drain(slot, &draining, &mut changed, bound).await?;
                Ok(None)
            }
            SlotState::Empty => self.claim_and_start(slot, state, incoming).await,
        }
    }

    /// A `Ready` slot: one more lease on its host, or `None` when the process
    /// behind it is gone and the slot was cleared for the caller to look again.
    async fn reuse_running_sidecar(
        &self,
        slot: &Arc<Slot>,
        mut state: MutexGuard<'_, SlotState>,
        sidecar: Arc<Sidecar>,
        incoming: &mut Option<Incoming>,
    ) -> Option<Arc<Sidecar>> {
        // `Ready` is a claim about a process, and the process can have died: a
        // crashed host is replaced here, not handed out again until its idle
        // timer fires.
        if has_exited(&sidecar).await {
            *state = SlotState::Empty;
            slot.disarm_idle();
            drop(state);
            slot.notify();
            return None;
        }
        sidecar.leases.fetch_add(1, Ordering::SeqCst);
        // Any armed idle timer is stale from here on.
        slot.disarm_idle();
        drop(state);
        if let Some(Incoming::Fresh(duplicate)) = incoming.take() {
            self.stop(&duplicate).await;
        }
        Some(sidecar)
    }

    /// An `Empty` slot: claim the start under the slot lock, run it outside,
    /// and file the host. `None` when the slot was taken over meanwhile and the
    /// caller has to look again.
    async fn claim_and_start(
        &self,
        slot: &Arc<Slot>,
        mut state: MutexGuard<'_, SlotState>,
        incoming: &mut Option<Incoming>,
    ) -> Result<Option<Arc<Sidecar>>, OnnxError> {
        if self.is_closing() {
            drop(state);
            return Err(self.closing(incoming.take()).await);
        }
        let ticket = slot.claim();
        *state = SlotState::Starting(ticket);
        drop(state);
        let sidecar = self.spawn_and_announce(slot, ticket, incoming.take()).await?;
        if self.table.commit(slot, ticket, &sidecar).await {
            return Ok(Some(sidecar));
        }
        // The slot was taken over while this host came up: nobody owns it.
        self.stop(&sidecar).await;
        Ok(None)
    }

    /// The host a claimed start fills its slot with: started from a policy, or
    /// the one the caller already started. A start that fails, or that the
    /// teardown overtook, gives its claim back.
    async fn spawn_and_announce(
        &self,
        slot: &Arc<Slot>,
        ticket: u64,
        incoming: Option<Incoming>,
    ) -> Result<Arc<Sidecar>, OnnxError> {
        let started = match incoming {
            Some(Incoming::Policy(policy)) => self.start(policy).await,
            Some(Incoming::Fresh(sidecar)) => Ok(sidecar),
            // A lease takes its start once, in a branch that returns, so this
            // cannot happen — but guessing `auto` here could file a second
            // host under the wrong device, which is worse than an error.
            None => Err(OnnxError::Start {
                exe: "<none>".to_string(),
                detail: "no host and no policy to start one".to_string(),
            }),
        };
        match started {
            Ok(sidecar) if !self.is_closing() => Ok(sidecar),
            // The teardown began while this host was coming up.
            Ok(sidecar) => {
                self.stop(&sidecar).await;
                self.table.settle(slot, ticket).await;
                Err(OnnxError::ShuttingDown)
            }
            Err(err) => {
                self.table.settle(slot, ticket).await;
                Err(err)
            }
        }
    }

    /// A refusal for a closing manager: a host the caller already started is
    /// stopped rather than left running behind a lease nobody will get.
    pub(super) async fn closing(&self, incoming: Option<Incoming>) -> OnnxError {
        if let Some(Incoming::Fresh(sidecar)) = incoming {
            self.stop(&sidecar).await;
        }
        OnnxError::ShuttingDown
    }

    /// One lease on the host `policy` resolves to.
    pub(super) async fn lease_sidecar(&self, policy: OnnxDevicePolicy) -> Result<Arc<Sidecar>, OnnxError> {
        if self.is_closing() {
            return Err(OnnxError::ShuttingDown);
        }
        // A device already known needs no host to tell us again.
        if let Some(device) = policy.fixed().or_else(|| self.resolved_auto()) {
            return self.lease_on(Incoming::Policy(device.into())).await;
        }
        // The first `auto` of this process: the host decides, `/health` says
        // which device it landed on, and that device is the key from now on.
        // The lock is what makes it the *first* `auto` and not two of them: a
        // second request waits here and then shares the device the first one
        // resolved, instead of starting a host of its own — and, if the two
        // had resolved differently, filing one under the other's device.
        let _cold = self.cold_auto.lock().await;
        if let Some(device) = self.resolved_auto() {
            return self.lease_on(Incoming::Policy(device.into())).await;
        }
        let fresh = self.start(OnnxDevicePolicy::Auto).await?;
        let _ = self.resolved_auto.set(fresh.device);
        // Filed under the device it landed on, which the lock just made the
        // manager's own answer: the two cannot disagree any more.
        self.lease_on(Incoming::Fresh(fresh)).await
    }

    /// Count one lease away; the last one arms the idle timer.
    pub(super) async fn release_lease(self: &Arc<Self>, sidecar: &Arc<Sidecar>) {
        let previous = sidecar.leases.fetch_sub(1, Ordering::SeqCst);
        if previous > 1 {
            return;
        }
        let Some(slot) = self.find_slot(sidecar.device).await else { return };
        self.arm_idle(sidecar.device, &slot);
    }

    /// Arm the idle timer for `device`: when it fires, with no lease and
    /// nobody having asked since it was armed, the host goes.
    pub(super) fn arm_idle(self: &Arc<Self>, device: OnnxDevice, slot: &Arc<Slot>) {
        if self.idle.is_zero() {
            // `onnx_idle = 0` keeps a warm host warm until the shutdown: an
            // idle timer is a choice, and this is the one that says "never".
            return;
        }
        let generation = slot.arm_idle();
        let Some(handle) = self.handle() else { return };
        let supervisor = Arc::clone(self);
        let slot = Arc::clone(slot);
        let idle = self.idle;
        handle.spawn(async move {
            tokio::time::sleep(idle).await;
            if !slot.armed(generation) {
                return;
            }
            supervisor.drain(device, Some(generation)).await;
        });
    }

    /// `Ready -> Draining -> stop -> Empty` for `device`.
    ///
    /// `only_if` is the idle timer's generation: with it, the host goes only
    /// when nobody has asked since the timer was armed *and* no lease is held,
    /// both read under the same lock the lease path counts under.
    pub(super) async fn drain(&self, device: OnnxDevice, only_if: Option<u64>) -> bool {
        let Some((slot, sidecar)) = self.table.begin_drain(device, only_if).await else {
            return false;
        };
        let stopped = self.stop(&sidecar).await;
        self.table.finish_drain(&slot, &sidecar).await;
        stopped
    }

    /// The teardown sequence: announce, wait, then enforce — inside one budget
    /// (§4.1's sidecar step).
    ///
    /// The budget is `shutdown_timeout` **in total**, not per step: the
    /// courtesy call gets about a second of it, and [`KILL_RESERVE`] is held
    /// back so the kill and the reap always happen inside the bound. A host
    /// that ignores `/admin/shutdown` is therefore killed, not abandoned
    /// half-stopped with its process still in a `Draining` slot.
    pub(super) async fn stop(&self, sidecar: &Arc<Sidecar>) -> bool {
        // A joined host is not Silk's to stop; a process-owned host is taken
        // first so two stops cannot both wait on one child.
        if !sidecar.owned {
            return false;
        }
        let Some(mut process) = sidecar.process.lock().await.take() else { return false };
        let budget = self.config.shutdown_timeout;
        let deadline = Instant::now() + budget.saturating_sub(KILL_RESERVE);
        let courtesy = ADMIN_SHUTDOWN.min(budget / 2);
        let _ = self.client.admin(sidecar, "/admin/shutdown", json!({}), courtesy).await;
        // Closing the child's stdin is EOF, which every host reads as "the
        // parent is gone": the portable half of the stop, and the one that
        // reaches a host the courtesy route no longer answers from.
        drop(process.stdin.take());
        let left = deadline.saturating_duration_since(Instant::now());
        let waited = tokio::time::timeout(left, process.child.wait()).await;
        let exited = matches!(waited, Ok(Ok(_)));
        if !exited {
            // The host did not go on its own: the job (or the process group)
            // takes it, and the child is reaped so no zombie is left.
            process.child.kill_and_wait().await;
        }
        true
    }

    // -- starting a host ---------------------------------------------------

    /// Join a healthy plugin another process already started, when its
    /// discovery record names a live pid and its `/health` agrees it is the
    /// build Silk pins and the device `policy` accepts. A joined host is never
    /// stopped by this manager.
    async fn join_running(&self, policy: OnnxDevicePolicy) -> Option<Sidecar> {
        let plugin = self.config.plugin;
        for record in discovery::live_records(&self.config, plugin) {
            let Ok(health) = self.client.health(&record.url).await else { continue };
            let Ok((engine_version, resolved)) = verify_health(plugin, policy, &health) else { continue };
            return Some(Sidecar {
                plugin,
                base_url: record.url.trim_end_matches('/').to_string(),
                pid: Some(record.pid),
                owned: false,
                token: admin_token(plugin, &record.url),
                device: resolved,
                requested: policy.as_str(),
                engine_version,
                leases: AtomicUsize::new(0),
                pins: Pins::default(),
                views: AtomicUsize::new(health_views(plugin, &health)),
                process: Mutex::new(None),
            });
        }
        None
    }

    /// Start or join a host for `policy`'s `--device` word, and wait for a
    /// spawned one to announce itself and answer `/health`.
    pub(super) async fn start(&self, policy: OnnxDevicePolicy) -> Result<Arc<Sidecar>, OnnxError> {
        if let Some(joined) = self.join_running(policy).await {
            return Ok(Arc::new(joined));
        }
        let exe = self.discovery.executable().await?;
        let token = if writes_token_stdin(self.config.plugin) { self.token() } else { String::new() };
        let exe_name = exe.display().to_string();
        let (mut process, tail, pid) = spawn_host(&self.config, &exe, policy, &token).await?;
        let ctx = StartCtx {
            client: &self.client,
            table: &self.table,
            config: &self.config,
            plugin: self.config.plugin,
        };
        let ready = match bring_up(&ctx, policy, &mut process, &tail).await {
            Ok(ready) => ready,
            Err(StartFailure::Detail(detail)) => {
                return Err(killed(OnnxError::Start { exe: exe_name, detail }, process).await)
            }
            Err(StartFailure::As(err)) => return Err(killed(err, process).await),
        };
        // Embroider's admin routes are open on loopback, so a locally spawned
        // host carries the minted token only for bobine (`--token-stdin`) and
        // never sends an ambient `SILK_ONNX_TOKEN` to an unauthenticated spawn.
        let token = spawned_token(self.config.plugin, token);
        Ok(Arc::new(Sidecar {
            plugin: self.config.plugin,
            base_url: ready.base_url,
            pid: ready.pid.or(pid),
            owned: true,
            token,
            device: policy.fixed().unwrap_or(ready.resolved),
            requested: policy.as_str(),
            engine_version: ready.engine_version,
            leases: AtomicUsize::new(0),
            pins: Pins::default(),
            views: AtomicUsize::new(ready.views),
            process: Mutex::new(Some(process)),
        }))
    }

    /// A fresh 64-hex-character bearer token for one host. Never logged and
    /// never in a status row: it guards `/admin/*`, the only way to make a
    /// sidecar load, unload or stop.
    pub(super) fn token(&self) -> String {
        let counter = self.tokens.fetch_add(1, Ordering::SeqCst);
        // `RandomState` is seeded from the OS once per process, so its answer
        // is not guessable from the pid and the clock the way a plain
        // `SystemTime` hash would be.
        let mut random = std::collections::hash_map::RandomState::new().build_hasher();
        random.write_u64(counter);
        random.write_u32(std::process::id());
        random.write_u128(SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |since| since.as_nanos()));
        let mut hasher = Sha256::new();
        hasher.update(random.finish().to_be_bytes());
        hasher.update(counter.to_be_bytes());
        hasher.update(self.idle.as_nanos().to_be_bytes());
        let digest = hasher.finalize();
        let mut token = String::with_capacity(digest.len() * 2);
        for byte in digest {
            token.push_str(&format!("{byte:02x}"));
        }
        token
    }
}

/// Whether the process behind a `Ready` host is gone. `try_wait` reaps an
/// owned child, so a crash leaves no zombie behind; a joined host has no child
/// handle here, so its recorded pid is the liveness check.
async fn has_exited(sidecar: &Sidecar) -> bool {
    let mut process = sidecar.process.lock().await;
    match process.as_mut() {
        Some(process) => matches!(process.child.try_wait(), Ok(Some(_))),
        None => sidecar.pid.is_some_and(|pid| !silk_okf::pid_alive(pid)),
    }
}

/// Spawn `exe` as a host for `policy`, guarded (A5.4), with its stderr drained
/// into a [`Tail`] and `token` already on its stdin.
async fn spawn_host(
    config: &OnnxConfig,
    exe: &Path,
    policy: OnnxDevicePolicy,
    token: &str,
) -> Result<(Process, Tail, Option<u32>), OnnxError> {
    let cache = config.cache_dir.clone();
    let discovery_dir = config.discovery_dir.clone();
    let launch = exe.to_path_buf();
    let build = move || {
        let mut command = tokio::process::Command::new(&launch);
        command.arg("--listen").arg("127.0.0.1:0");
        // The manager owns the idle timer: a host that unloaded a view or
        // exited on its own would take a lease's pin with it.
        command.arg("--idle").arg("0");
        command.arg("--device").arg(policy.as_str());
        if let Some(cache) = &cache {
            command.arg("--cache-dir").arg(cache);
        }
        // Only bobine reads a token from stdin (`--token-stdin`); embroider's
        // loopback admin routes are open, so a local embroider is spawned
        // without the flag. `--reuse` is deliberately never passed with
        // `--token-stdin` (embroider refuses the pair, and this manager checks
        // the discovery record itself before spawning).
        if writes_token_stdin(config.plugin) {
            command.arg("--token-stdin");
        }
        if let Some(dir) = &discovery_dir {
            // Both plugin discovery conventions point at the test's isolated
            // state root: plugin-common (`WEAVE_PLUGINS_STATE_DIR`) writes
            // `<dir>/<name>.json`, bobine (`WEAVE_STATE_DIR`) writes
            // `<dir>/weave-plugins/bobine.json`.
            command.env("WEAVE_PLUGINS_STATE_DIR", dir);
            command.env("WEAVE_STATE_DIR", dir);
        }
        command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        if let Some(parent) = launch.parent() {
            command.current_dir(parent);
        }
        command.kill_on_drop(true);
        process::no_console(&mut command);
        command
    };
    // A managed local sidecar: if this platform cannot guard it, say so once and
    // keep serving vectors (`SpawnPolicy::LogAndContinue`) rather than refuse to
    // start the model (A5.4).
    let mut child =
        process::spawn(SpawnPolicy::LogAndContinue, build, config.plugin.binary()).map_err(|err| {
            OnnxError::Start { exe: exe.display().to_string(), detail: format!("cannot run it: {err}") }
        })?;
    let pid = child.id();
    let tail = Tail::drain(child.take_stderr());
    // For bobine the token goes first, and the pipe *stays open*: the host
    // reads one line and then watches the rest of stdin, where EOF is this
    // process closing — or dying (H2). Embroider writes no token line, and its
    // stdin pipe is still kept open for the same parent-gone signal.
    let mut stdin = child.take_stdin();
    if writes_token_stdin(config.plugin) {
        if let Some(stdin) = stdin.as_mut() {
            let _ = stdin.write_all(format!("{token}\n").as_bytes()).await;
            let _ = stdin.flush().await;
        }
    }
    Ok((Process { child, stdin }, tail, pid))
}

/// Whether this plugin reads its admin token from stdin (`--token-stdin`).
/// Bobine does; embroider's loopback admin is open and takes no token flag.
fn writes_token_stdin(plugin: PluginKind) -> bool {
    matches!(plugin, PluginKind::Bobine)
}

/// The bearer token attached to a locally spawned host: only plugins started
/// with `--token-stdin` receive a token.
fn spawned_token(plugin: PluginKind, minted: String) -> String {
    if writes_token_stdin(plugin) {
        minted
    } else {
        String::new()
    }
}

/// The environment variables a joined or manually started host takes its admin
/// bearer token from, highest precedence first.
fn token_env_vars(plugin: PluginKind) -> &'static [&'static str] {
    match plugin {
        PluginKind::Embroider => &["SILK_ONNX_TOKEN"],
        PluginKind::Bobine => &["BOBINE_PLUGIN_TOKEN", "SILK_ONNX_TOKEN"],
    }
}

/// The first non-blank token among `vars`.
fn token_from(vars: &[&str], get: impl Fn(&str) -> Option<String>) -> Option<String> {
    vars.iter()
        .find_map(|name| get(name).map(|token| token.trim().to_string()).filter(|token| !token.is_empty()))
}

/// The admin bearer token configured for this plugin, if any.
fn configured_token(plugin: PluginKind) -> Option<String> {
    token_from(token_env_vars(plugin), |name| std::env::var(name).ok())
}

/// The bearer token an admin call to `base_url` carries. A configured token is
/// sent for a loopback or non-loopback host alike; with none, a loopback host
/// is called open (and a non-loopback host gets its 401 as the answer).
fn admin_token(plugin: PluginKind, base_url: &str) -> String {
    let configured = configured_token(plugin);
    if configured.is_some() || !is_loopback(base_url) {
        configured.unwrap_or_default()
    } else {
        String::new()
    }
}

/// Whether `base_url` names a loopback host.
fn is_loopback(base_url: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(base_url) else { return false };
    match url.host_str() {
        Some(host) if host.eq_ignore_ascii_case("localhost") => true,
        Some(host) => host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback()),
        None => false,
    }
}

/// Everything a start borrows from the manager: the client its routes go
/// through, the slot table its progress is announced to, and the config — the
/// start's own bound among it — every host is held to.
struct StartCtx<'a> {
    client: &'a SidecarClient,
    table: &'a SlotTable,
    config: &'a OnnxConfig,
    plugin: PluginKind,
}

impl StartCtx<'_> {
    /// How long a host gets from spawn to a `/health` worth filing.
    fn bound(&self) -> Duration {
        self.config.start_timeout
    }
}

/// A host that has announced itself: the child its `/health` is probed on, the
/// url it announced, and the stderr tail that explains it when it dies.
struct HealthWait<'a> {
    child: &'a mut Child,
    base_url: &'a str,
    tail: &'a Tail,
}

impl HealthWait<'_> {
    /// The status the child exited with, when it is already gone. `try_wait`
    /// reaps it too, so a crash leaves no zombie behind.
    fn exited(&mut self) -> Option<ExitStatus> {
        self.child.try_wait().ok().flatten()
    }
}

/// Everything between the spawn and a host worth filing: its announcement, its
/// `/health`, and the two pins that `/health` must agree with.
async fn bring_up(
    ctx: &StartCtx<'_>,
    policy: OnnxDevicePolicy,
    process: &mut Process,
    tail: &Tail,
) -> Result<HostReady, StartFailure> {
    let announcement = await_announcement(ctx, process, tail).await?;
    let Some(base_url) =
        announcement.get("url").and_then(Value::as_str).map(|url| url.trim_end_matches('/').to_string())
    else {
        return Err(StartFailure::Detail(format!("it announced no url: {announcement}")));
    };
    let mut host = HealthWait { child: &mut process.child, base_url: &base_url, tail };
    let health = wait_health_ready(ctx, &mut host).await?;
    let (engine_version, resolved) =
        verify_health(ctx.plugin, policy, &health).map_err(StartFailure::Detail)?;
    Ok(HostReady {
        base_url,
        pid: announcement.get("pid").and_then(Value::as_u64).map(|pid| pid as u32),
        engine_version,
        resolved,
        views: health_views(ctx.plugin, &health),
    })
}

/// How many views or warm converters `/health` reports for this plugin:
/// `embroider` has `views[]`, `bobine-plugin` has `warm_converters[]`.
fn health_views(plugin: PluginKind, health: &Value) -> usize {
    let field = match plugin {
        PluginKind::Embroider => "views",
        PluginKind::Bobine => "warm_converters",
    };
    health.get(field).and_then(Value::as_array).map_or(0, Vec::len)
}

/// The `{url, pid}` line a host prints when it is up, bounded by the start's
/// bound and cut short by the teardown.
async fn await_announcement(
    ctx: &StartCtx<'_>,
    process: &mut Process,
    tail: &Tail,
) -> Result<Value, StartFailure> {
    let bound = ctx.bound();
    let announcement = tokio::select! {
        biased;
        // A start the teardown interrupted is not a start: the host it spawned
        // goes with the answer, so no sidecar is born after §4.1 step 4 has
        // finished.
        _ = ctx.table.closing_signal() => return Err(StartFailure::As(OnnxError::ShuttingDown)),
        announcement = tokio::time::timeout(bound, read_announcement(process.child.take_stdout())) => {
            match announcement {
                Ok(Ok((line, _printed))) => line,
                Ok(Err(err)) => {
                    return Err(StartFailure::Detail(format!("{err}; stderr: {}", tail.text())));
                }
                Err(_) => {
                    return Err(StartFailure::Detail(format!(
                        "it printed no {{url, pid}} line within {} ms; stderr: {}",
                        bound.as_millis(),
                        tail.text()
                    )));
                }
            }
        }
    };
    serde_json::from_str(announcement.trim()).map_err(|err| {
        StartFailure::Detail(format!(
            "its first stdout line is not the {{url, pid}} object ({err}): {announcement}"
        ))
    })
}

/// [`wait_health`], with the reason a start failed: the teardown, or the host's
/// own stderr.
async fn wait_health_ready(ctx: &StartCtx<'_>, host: &mut HealthWait<'_>) -> Result<Value, StartFailure> {
    match wait_health(ctx, host).await {
        Ok(health) => Ok(health),
        Err(_) if ctx.table.is_closing() => Err(StartFailure::As(OnnxError::ShuttingDown)),
        Err(detail) => Err(StartFailure::Detail(format!("{detail}; stderr: {}", host.tail.text()))),
    }
}

/// The host's `/health`, retried until the start's bound: the announcement line
/// is printed after the bind, so the router answers a moment later.
///
/// It gives up early on the two things that are not a slow host: a process that
/// is already gone (a crash deserves a reason now, not the whole `START_TIMEOUT`
/// later) and a manager that is closing.
///
/// The process check happens before every probe **and** right after one that
/// failed: a host that died while it was answering is gone by the time the
/// answer arrives, and sleeping out the retry first would report the crash a
/// poll late — a whole extra probe at a port nothing serves.
async fn wait_health(ctx: &StartCtx<'_>, host: &mut HealthWait<'_>) -> Result<Value, String> {
    let deadline = Instant::now() + ctx.bound();
    loop {
        // A host that died on its way up never answers `/health`, so waiting
        // for the bound would turn a crash into a minute of silence.
        if let Some(status) = host.exited() {
            return Err(format!("it exited ({status}) before answering /health"));
        }
        if ctx.table.is_closing() {
            return Err("the manager began shutting down".to_string());
        }
        match ctx.client.health(host.base_url).await {
            Ok(health) => return Ok(health),
            Err(err) => {
                // The probe's own answer may be the last thing this host did:
                // checked here, a crash ends the wait instead of one more
                // probe at a port nothing serves.
                if let Some(status) = host.exited() {
                    return Err(format!("it exited ({status}) before answering /health"));
                }
                if Instant::now() >= deadline {
                    return Err(err.to_string());
                }
                tokio::time::sleep(POLL).await;
            }
        }
    }
}

/// Report a start that failed, and make sure the process is gone: a
/// half-started host holds a port and a session nobody can reach. A shutdown
/// that cancelled the start still owes the machine its process back, which is
/// why the answer it carries is an `OnnxError` and not a detail string.
async fn killed(err: OnnxError, process: Process) -> OnnxError {
    let Process { mut child, .. } = process;
    child.kill_and_wait().await;
    err
}

/// Why a start that already spawned a process failed: a reason to report as
/// [`OnnxError::Start`], or an answer of its own (the teardown). Either way the
/// process is killed before the caller hears it.
enum StartFailure {
    Detail(String),
    As(OnnxError),
}

/// What a host that came up said about itself.
struct HostReady {
    base_url: String,
    /// The pid it announced, when it announced one.
    pid: Option<u32>,
    engine_version: String,
    /// The device `/health` resolved.
    resolved: OnnxDevice,
    views: usize,
}

/// The post-spawn (or post-discovery) half of the pin: the process must be the
/// embroider the binary claimed at `--version`, on a device this manager knows
/// — and, for an explicit request, on the device it asked for.
///
/// `embroider` reports `engine_version` and `views[]`; `bobine-plugin` has its
/// own `/health` shape: `engine: "bobine"`, `bobine_version` (the linked
/// conversion crate), `embroider_version` (the engine it builds against) and
/// `warm_converters[]`.
fn verify_health(
    plugin: PluginKind,
    policy: OnnxDevicePolicy,
    health: &Value,
) -> Result<(String, OnnxDevice), String> {
    match plugin {
        PluginKind::Embroider => {
            let engine_version = health.get("engine_version").and_then(Value::as_str).unwrap_or_default();
            if engine_version != EXPECTED_EMBROIDER_VERSION {
                return Err(format!(
                    "its /health reports engine_version '{}', and every graph's space needs \
                     embroider {EXPECTED_EMBROIDER_VERSION}",
                    if engine_version.is_empty() { "<missing>" } else { engine_version }
                ));
            }
        }
        PluginKind::Bobine => {
            let engine = health.get("engine").and_then(Value::as_str).unwrap_or_default();
            if !engine.is_empty() && engine != "bobine" {
                return Err(format!("its /health reports engine '{engine}', not 'bobine'"));
            }
            let embroider = health.get("embroider_version").and_then(Value::as_str).unwrap_or_default();
            if embroider != EXPECTED_EMBROIDER_VERSION {
                return Err(format!(
                    "its /health reports embroider_version '{}', and every graph's space needs \
                     embroider {EXPECTED_EMBROIDER_VERSION}",
                    if embroider.is_empty() { "<missing>" } else { embroider }
                ));
            }
            let bobine = health.get("bobine_version").and_then(Value::as_str).unwrap_or_default();
            if bobine != EXPECTED_BOBINE_VERSION {
                return Err(format!(
                    "its /health reports bobine_version '{}', and Silk pins bobine {EXPECTED_BOBINE_VERSION}",
                    if bobine.is_empty() { "<missing>" } else { bobine }
                ));
            }
        }
    }
    let engine_version = EXPECTED_EMBROIDER_VERSION.to_string();
    let health_device = health.get("device").and_then(Value::as_str).unwrap_or_default();
    // A `/health` whose `device` is not a word this manager knows is not a
    // CPU host: guessing `cpu` would file a host whose device nothing
    // checked under a key every graph then trusts.
    let Some(resolved) = OnnxDevice::parse(health_device) else {
        return Err(format!(
            "its /health resolves the unknown device '{}' (one of cpu, cuda, dml)",
            if health_device.is_empty() { "<missing>" } else { health_device }
        ));
    };
    if policy.fixed().is_some_and(|asked| asked != resolved) {
        // An explicit request asked for a device the host did not land on
        // (no CUDA on this machine, no DirectML provider): a host that
        // answers `cpu` for `cuda` would file its vectors under the wrong
        // key, so it is refused with the reason.
        return Err(format!(
            "it was asked for --device {} and /health resolved '{}'",
            policy.as_str(),
            if health_device.is_empty() { "<missing>" } else { health_device }
        ));
    }
    Ok((engine_version, resolved))
}

#[cfg(test)]
mod tests {
    use super::*;

    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct EnvGuard(Vec<(&'static str, Option<std::ffi::OsString>)>);

    impl EnvGuard {
        fn new(keys: &[&'static str]) -> Self {
            EnvGuard(keys.iter().map(|key| (*key, std::env::var_os(key))).collect())
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (key, value) in &self.0 {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }

    #[test]
    fn only_bobine_reads_its_token_from_stdin() {
        assert!(!writes_token_stdin(PluginKind::Embroider));
        assert!(writes_token_stdin(PluginKind::Bobine));
    }

    #[test]
    fn a_locally_spawned_embroider_omits_bearer_even_when_env_token_is_set() {
        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _env = EnvGuard::new(&["SILK_ONNX_TOKEN"]);
        std::env::set_var("SILK_ONNX_TOKEN", "onnx-joined");
        assert_eq!(spawned_token(PluginKind::Embroider, "minted".into()), "");
        assert_eq!(spawned_token(PluginKind::Bobine, "minted".into()), "minted");
    }

    #[test]
    fn a_configured_environment_token_is_the_bearer_for_loopback_and_remote_hosts() {
        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _env = EnvGuard::new(&["SILK_ONNX_TOKEN", "BOBINE_PLUGIN_TOKEN"]);
        std::env::set_var("SILK_ONNX_TOKEN", "onnx-joined");
        std::env::remove_var("BOBINE_PLUGIN_TOKEN");
        assert_eq!(admin_token(PluginKind::Embroider, "http://127.0.0.1:1"), "onnx-joined");
        assert_eq!(admin_token(PluginKind::Bobine, "http://127.0.0.1:1"), "onnx-joined");
        assert_eq!(admin_token(PluginKind::Embroider, "http://10.0.0.5:1"), "onnx-joined");
        std::env::set_var("BOBINE_PLUGIN_TOKEN", "bobine-joined");
        assert_eq!(admin_token(PluginKind::Bobine, "http://127.0.0.1:1"), "bobine-joined");
        assert_eq!(
            admin_token(PluginKind::Embroider, "http://127.0.0.1:1"),
            "onnx-joined",
            "embroider reads only SILK_ONNX_TOKEN"
        );
    }

    #[test]
    fn a_joined_host_takes_its_token_from_the_plugins_environment_variables() {
        assert_eq!(token_env_vars(PluginKind::Embroider), ["SILK_ONNX_TOKEN"]);
        assert_eq!(token_env_vars(PluginKind::Bobine), ["BOBINE_PLUGIN_TOKEN", "SILK_ONNX_TOKEN"]);

        let lookup = |values: &[(&str, &str)]| {
            let values: Vec<(String, String)> =
                values.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            move |name: &str| values.iter().find(|(key, _)| key == name).map(|(_, value)| value.clone())
        };

        let both = lookup(&[("BOBINE_PLUGIN_TOKEN", "bobine-token"), ("SILK_ONNX_TOKEN", "onnx-token")]);
        assert_eq!(
            token_from(token_env_vars(PluginKind::Bobine), &both).as_deref(),
            Some("bobine-token"),
            "BOBINE_PLUGIN_TOKEN wins for bobine"
        );
        assert_eq!(
            token_from(token_env_vars(PluginKind::Embroider), &both).as_deref(),
            Some("onnx-token"),
            "embroider reads only SILK_ONNX_TOKEN"
        );

        let fallback = lookup(&[("SILK_ONNX_TOKEN", " onnx-token ")]);
        assert_eq!(
            token_from(token_env_vars(PluginKind::Bobine), &fallback).as_deref(),
            Some("onnx-token"),
            "bobine falls back to SILK_ONNX_TOKEN and trims it"
        );
        let blank = lookup(&[("BOBINE_PLUGIN_TOKEN", " "), ("SILK_ONNX_TOKEN", "onnx-token")]);
        assert_eq!(
            token_from(token_env_vars(PluginKind::Bobine), &blank).as_deref(),
            Some("onnx-token"),
            "a blank token falls through"
        );
        let none = lookup(&[]);
        assert_eq!(token_from(token_env_vars(PluginKind::Embroider), &none), None);
    }

    #[test]
    fn loopback_addresses_are_recognised() {
        assert!(is_loopback("http://127.0.0.1:8080"));
        assert!(is_loopback("http://[::1]:8080"));
        assert!(is_loopback("http://localhost:8080"));
        assert!(is_loopback("http://LOCALHOST:8080"));
        assert!(!is_loopback("http://192.168.1.5:8080"));
        assert!(!is_loopback("http://example.test:8080"));
    }
}
