// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The slot protocol and the process lifecycle: one host per resolved device,
//! started, leased, idled out, drained and reaped here.

use std::collections::BTreeMap;
use std::hash::{BuildHasher, Hasher};
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use silk_sandbox::process::{self, Child, SpawnPolicy};
use tokio::io::AsyncWriteExt;
use tokio::runtime::Handle;
use tokio::sync::{watch, Mutex, MutexGuard};

use super::client::{read_announcement, SidecarClient, Tail};
use super::discovery::BinaryDiscovery;
use super::{
    OnnxConfig, OnnxDevice, OnnxDevicePolicy, OnnxError, OnnxModelRequest, OnnxSidecarStatus, ADMIN_SHUTDOWN,
    EXPECTED_EMBROIDER_VERSION, KILL_RESERVE, POLL,
};

/// One device's sidecar slot: the process, whether a start or a stop is in
/// flight, and the counter that cancels a stale idle timer.
pub(super) struct Slot {
    /// `Empty`, `Starting`, `Ready(sidecar)` or `Draining(sidecar)`. This lock
    /// is what makes a lease and a stop impossible to interleave wrongly — and
    /// it is never held across a start or a stop, which is what keeps a
    /// snapshot and the teardown from queueing behind one.
    pub(super) state: Mutex<SlotState>,
    /// Bumped whenever the state a waiter is watching changes: a start that
    /// finished, a start that was given up, a drain that finished. Waiting on
    /// this instead of the lock is what makes a slot a queue and not a hotspot.
    pub(super) changed: watch::Sender<u64>,
    /// Distinguishes two starts of one device, so a start that comes back
    /// after its slot was taken over does not adopt its own host into it.
    pub(super) starts: AtomicU64,
    /// Bumped on every lease (acquire and release): an idle timer armed with
    /// an older generation is a no-op.
    pub(super) generation: AtomicU64,
}

impl Slot {
    pub(super) fn new() -> Slot {
        Slot {
            state: Mutex::new(SlotState::Empty),
            changed: watch::Sender::new(0),
            starts: AtomicU64::new(0),
            generation: AtomicU64::new(0),
        }
    }
}

pub(super) enum SlotState {
    /// Nobody has a host up for this device.
    Empty,
    /// A start is under way, claimed by the ticket it carries. A caller that
    /// finds this waits for [`Slot::changed`]; the process is not announced
    /// anywhere until it is `Ready`, so a snapshot has nothing to report yet.
    Starting(u64),
    /// A host serves this device.
    Ready(Arc<Sidecar>),
    /// A stop is in flight. A caller waits, then starts fresh; the process is
    /// still reported (a status row says `draining`) until it is gone.
    Draining(Arc<Sidecar>),
}

/// One live `silk-onnx-serve`.
pub(super) struct Sidecar {
    /// `http://127.0.0.1:<port>`, no trailing slash.
    pub(super) base_url: String,
    pub(super) pid: Option<u32>,
    /// The bearer token the admin routes require. Never logged, never in a
    /// status row.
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
    /// The child's stdin: the token line goes here, and the pipe then stays
    /// open for the child's whole life.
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
/// slots, the closing flag, the idle timers, and the starts and stops that
/// move a host between them. It owns the HTTP client and the binary
/// discovery a start needs, so the manager itself is only the public face.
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
    /// One slot per **resolved** device. Never `Auto`.
    slots: Mutex<BTreeMap<OnnxDevice, Arc<Slot>>>,
    /// The teardown's own flag, set once by [`SidecarSupervisor::shutdown`].
    /// A `watch` and not an `AtomicBool` alone, because a caller waiting for a
    /// start has to be woken by it.
    closing: watch::Sender<bool>,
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
            slots: Mutex::new(BTreeMap::new()),
            closing: watch::Sender::new(false),
            handle: OnceLock::new(),
            tokens: AtomicU64::new(0),
            config,
        }
    }

    /// Whether the teardown has begun.
    pub(super) fn is_closing(&self) -> bool {
        *self.closing.borrow()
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

    pub(super) async fn slot(&self, device: OnnxDevice) -> Arc<Slot> {
        let mut slots = self.slots.lock().await;
        slots.entry(device).or_insert_with(|| Arc::new(Slot::new())).clone()
    }

    pub(super) async fn find_slot(&self, device: OnnxDevice) -> Option<Arc<Slot>> {
        self.slots.lock().await.get(&device).cloned()
    }

    /// Every slot, for a snapshot or the teardown.
    async fn all_slots(&self) -> Vec<Arc<Slot>> {
        self.slots.lock().await.values().cloned().collect()
    }

    /// One row per live host, for `silk.runtime.status` (§17.3).
    pub(super) async fn status(&self) -> Vec<OnnxSidecarStatus> {
        let mut out = Vec::new();
        for slot in self.all_slots().await {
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
                self.refresh_views(&sidecar).await;
            }
            out.push(sidecar.status(draining));
        }
        out.sort_by(|left, right| left.device.cmp(&right.device));
        out
    }

    /// The host's own view count, from `/health`, when it answers.
    async fn refresh_views(&self, sidecar: &Sidecar) {
        if let Ok(health) = self.client.health(&sidecar.base_url).await {
            if let Some(views) = health.get("views").and_then(Value::as_array) {
                sidecar.views.store(views.len(), Ordering::SeqCst);
            }
        }
    }

    /// Every host stopped, bounded by `bound`: the number that went. See
    /// `OnnxSidecarManager::shutdown`.
    pub(super) async fn shutdown(self: &Arc<Self>, bound: Duration) -> usize {
        self.closing.send_replace(true);
        let devices: Vec<OnnxDevice> = self.slots.lock().await.keys().copied().collect();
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
        let mut killed = 0;
        for slot in self.all_slots().await {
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
        let slot = self.slot(device).await;
        loop {
            let mut changed = slot.changed.subscribe();
            let state = slot.state.lock().await;
            let leased = match &*state {
                SlotState::Ready(sidecar) => {
                    let sidecar = sidecar.clone();
                    self.reuse_running_sidecar(&slot, state, sidecar, &mut incoming).await
                }
                SlotState::Starting(ticket) => {
                    let ticket = *ticket;
                    drop(state);
                    self.wait_for_start(&slot, ticket, &mut changed).await?;
                    None
                }
                SlotState::Draining(draining) => {
                    let draining = draining.clone();
                    drop(state);
                    self.wait_for_drain(&slot, &draining, &mut changed).await?;
                    None
                }
                SlotState::Empty => self.claim_and_start(&slot, state, &mut incoming).await?,
            };
            if let Some(sidecar) = leased {
                return Ok(sidecar);
            }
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
        if self.has_exited(&sidecar).await {
            *state = SlotState::Empty;
            slot.generation.fetch_add(1, Ordering::SeqCst);
            drop(state);
            slot.changed.send_modify(|generation| *generation += 1);
            return None;
        }
        sidecar.leases.fetch_add(1, Ordering::SeqCst);
        // Any armed idle timer is stale from here on.
        slot.generation.fetch_add(1, Ordering::SeqCst);
        drop(state);
        if let Some(Incoming::Fresh(duplicate)) = incoming.take() {
            self.stop(&duplicate).await;
        }
        Some(sidecar)
    }

    /// A `Starting` slot: wait for the start to finish.
    ///
    /// A start is at most two bounds (its announcement, then `/health`), so a
    /// waiter that outlives both is looking at one whose caller is gone: it
    /// takes the slot over rather than waiting for ever.
    async fn wait_for_start(
        &self,
        slot: &Arc<Slot>,
        ticket: u64,
        changed: &mut watch::Receiver<u64>,
    ) -> Result<(), OnnxError> {
        let bound = self.config.start_timeout * 2 + KILL_RESERVE;
        match tokio::time::timeout(bound, self.changed_or_closing(changed)).await {
            Ok(waited) => waited,
            Err(_) => {
                self.settle(slot, ticket).await;
                Ok(())
            }
        }
    }

    /// A `Draining` slot: wait for the drain to clear it.
    ///
    /// The drain bumps `changed` after it clears the slot, and a `watch` keeps
    /// the change, so this cannot miss it. Every drain is bounded by the stop
    /// budget, so a waiter that outlives twice that is looking at a drain whose
    /// task was cut (an aborted shutdown step) — and a slot that stayed
    /// `Draining` forever would hang every later request, so this caller takes
    /// it over.
    async fn wait_for_drain(
        &self,
        slot: &Arc<Slot>,
        draining: &Arc<Sidecar>,
        changed: &mut watch::Receiver<u64>,
    ) -> Result<(), OnnxError> {
        let bound = self.config.shutdown_timeout * 2;
        match tokio::time::timeout(bound, self.changed_or_closing(changed)).await {
            Ok(waited) => waited,
            Err(_) => {
                self.abandon(slot, draining).await;
                Ok(())
            }
        }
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
        let ticket = slot.starts.fetch_add(1, Ordering::SeqCst) + 1;
        *state = SlotState::Starting(ticket);
        drop(state);
        let sidecar = self.spawn_and_announce(slot, ticket, incoming.take()).await?;
        Ok(self.commit_lease(slot, ticket, sidecar).await)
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
                self.settle(slot, ticket).await;
                Err(OnnxError::ShuttingDown)
            }
            Err(err) => {
                self.settle(slot, ticket).await;
                Err(err)
            }
        }
    }

    /// File a started host as `Ready` with its first lease — unless the slot
    /// was taken over while the start ran (a waiter gave up on it, or the
    /// teardown cleared it): the host belongs to nobody then, so it goes.
    async fn commit_lease(
        &self,
        slot: &Arc<Slot>,
        ticket: u64,
        sidecar: Arc<Sidecar>,
    ) -> Option<Arc<Sidecar>> {
        let mut state = slot.state.lock().await;
        if !matches!(&*state, SlotState::Starting(current) if *current == ticket) {
            drop(state);
            self.stop(&sidecar).await;
            return None;
        }
        sidecar.leases.store(1, Ordering::SeqCst);
        slot.generation.fetch_add(1, Ordering::SeqCst);
        *state = SlotState::Ready(sidecar.clone());
        drop(state);
        slot.changed.send_modify(|generation| *generation += 1);
        Some(sidecar)
    }

    /// Wait for a slot's next change, and give up when the manager starts
    /// closing: a lease that arrived during a start must not sit out the
    /// teardown it was asked in.
    pub(super) async fn changed_or_closing(
        &self,
        changed: &mut watch::Receiver<u64>,
    ) -> Result<(), OnnxError> {
        tokio::select! {
            _ = self.closing_signal() => Err(OnnxError::ShuttingDown),
            _ = changed.changed() => Ok(()),
        }
    }

    /// The future a wait selects on: it completes once the teardown has begun.
    /// `()` and not the flag, so a waiter never holds the watch's lock across
    /// a wait of its own.
    pub(super) async fn closing_signal(&self) {
        let mut closing = self.closing.subscribe();
        let _ = closing.wait_for(|down| *down).await;
    }

    /// A refusal for a closing manager: a host the caller already started is
    /// stopped rather than left running behind a lease nobody will get.
    pub(super) async fn closing(&self, incoming: Option<Incoming>) -> OnnxError {
        if let Some(Incoming::Fresh(sidecar)) = incoming {
            self.stop(&sidecar).await;
        }
        OnnxError::ShuttingDown
    }

    /// Clear a `Starting` slot whose start never came back, so the next request
    /// starts a host instead of waiting on a task that no longer exists.
    pub(super) async fn settle(&self, slot: &Arc<Slot>, ticket: u64) {
        let mut state = slot.state.lock().await;
        let still = matches!(&*state, SlotState::Starting(current) if *current == ticket);
        if still {
            *state = SlotState::Empty;
        }
        drop(state);
        if still {
            slot.changed.send_modify(|generation| *generation += 1);
        }
    }

    /// Whether the process behind a `Ready` host is gone. `try_wait` reaps it,
    /// so a crash leaves no zombie behind, and a host a stop already took the
    /// process out of counts as gone too.
    pub(super) async fn has_exited(&self, sidecar: &Sidecar) -> bool {
        let mut process = sidecar.process.lock().await;
        match process.as_mut() {
            Some(process) => matches!(process.child.try_wait(), Ok(Some(_))),
            None => true,
        }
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
        let generation = slot.generation.fetch_add(1, Ordering::SeqCst) + 1;
        let Some(handle) = self.handle() else { return };
        let supervisor = Arc::clone(self);
        let slot = slot.clone();
        let idle = self.idle;
        handle.spawn(async move {
            tokio::time::sleep(idle).await;
            if slot.generation.load(Ordering::SeqCst) != generation {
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
        let Some(slot) = self.find_slot(device).await else { return false };
        let sidecar = {
            let mut state = slot.state.lock().await;
            match &*state {
                SlotState::Ready(sidecar) => {
                    if let Some(generation) = only_if {
                        if sidecar.leases.load(Ordering::SeqCst) > 0
                            || slot.generation.load(Ordering::SeqCst) != generation
                        {
                            return false;
                        }
                    }
                    let sidecar = sidecar.clone();
                    *state = SlotState::Draining(sidecar.clone());
                    Some(sidecar)
                }
                _ => None,
            }
        };
        let Some(sidecar) = sidecar else { return false };
        self.stop(&sidecar).await;
        // Only this drain's own entry is cleared: a waiter that outlived the
        // bound may have taken the slot over and started a fresh host, and
        // wiping that would kill a lease's host from behind.
        let mut state = slot.state.lock().await;
        let still = matches!(&*state, SlotState::Draining(current) if Arc::ptr_eq(current, &sidecar));
        if still {
            *state = SlotState::Empty;
        }
        drop(state);
        if still {
            // Everyone who found `Draining` starts fresh from here.
            slot.changed.send_modify(|generation| *generation += 1);
        }
        true
    }

    /// Clear a `Draining` slot whose drain never came back, so the next
    /// request starts a fresh host instead of waiting on a task that no longer
    /// exists. The process is dropped with the entry, and `kill_on_drop` is
    /// what a stop that was interrupted owes the machine.
    pub(super) async fn abandon(&self, slot: &Arc<Slot>, draining: &Arc<Sidecar>) {
        let mut state = slot.state.lock().await;
        let still = matches!(&*state, SlotState::Draining(current) if Arc::ptr_eq(current, draining));
        if still {
            *state = SlotState::Empty;
        }
        drop(state);
        if still {
            slot.changed.send_modify(|generation| *generation += 1);
        }
    }

    /// The teardown sequence: announce, wait, then enforce — inside one budget
    /// (§4.1's sidecar step).
    ///
    /// The budget is `shutdown_timeout` **in total**, not per step: the
    /// courtesy call gets about a second of it, and [`KILL_RESERVE`] is held
    /// back so the kill and the reap always happen inside the bound. A host
    /// that ignores `/admin/shutdown` is therefore killed, not abandoned
    /// half-stopped with its process still in a `Draining` slot.
    pub(super) async fn stop(&self, sidecar: &Arc<Sidecar>) {
        // The process is taken first, so two stops cannot both wait on one
        // child and a second one finds nothing to do.
        let Some(mut process) = sidecar.process.lock().await.take() else { return };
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
    }

    // -- starting a host ---------------------------------------------------

    /// Start a host with `policy`'s `--device` word, and wait for it to
    /// announce itself and answer `/health`.
    pub(super) async fn start(&self, policy: OnnxDevicePolicy) -> Result<Arc<Sidecar>, OnnxError> {
        let exe = self.discovery.executable().await?;
        let token = self.token();
        let exe_name = exe.display().to_string();
        let (mut process, tail, pid) = self.spawn_host(&exe, policy, &token).await?;
        let ready = match self.bring_up(policy, &mut process, &tail).await {
            Ok(ready) => ready,
            Err(StartFailure::Detail(detail)) => return Err(self.failed(exe_name, detail, process).await),
            Err(StartFailure::As(err)) => return Err(self.failed_as(err, process).await),
        };
        Ok(Arc::new(Sidecar {
            base_url: ready.base_url,
            pid: ready.pid.or(pid),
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

    /// Spawn `exe` as a host for `policy`, guarded (A5.4), with its stderr
    /// drained into a [`Tail`] and `token` already on its stdin.
    async fn spawn_host(
        &self,
        exe: &Path,
        policy: OnnxDevicePolicy,
        token: &str,
    ) -> Result<(Process, Tail, Option<u32>), OnnxError> {
        let cache = self.config.cache_dir.clone();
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
            // The token arrives on stdin, never on a command line every
            // process can read.
            command.arg("--token-stdin");
            command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
            if let Some(parent) = launch.parent() {
                command.current_dir(parent);
            }
            command.kill_on_drop(true);
            process::no_console(&mut command);
            command
        };
        // A managed local sidecar: if this platform cannot guard it, say so
        // once and keep serving vectors (`SpawnPolicy::LogAndContinue`) rather
        // than refuse to start the model (A5.4).
        let mut child =
            process::spawn(SpawnPolicy::LogAndContinue, build, "silk-onnx-serve").map_err(|err| {
                OnnxError::Start { exe: exe.display().to_string(), detail: format!("cannot run it: {err}") }
            })?;
        let pid = child.id();
        let tail = Tail::drain(child.take_stderr());
        // The token first, and the pipe *stays open*: the host reads one line
        // and then watches the rest of stdin, where EOF is this process
        // closing — or dying (H2).
        let mut stdin = child.take_stdin();
        if let Some(stdin) = stdin.as_mut() {
            let _ = stdin.write_all(format!("{token}\n").as_bytes()).await;
            let _ = stdin.flush().await;
        }
        Ok((Process { child, stdin }, tail, pid))
    }

    /// Everything between the spawn and a host worth filing: its announcement,
    /// its `/health`, and the two pins that `/health` must agree with.
    async fn bring_up(
        &self,
        policy: OnnxDevicePolicy,
        process: &mut Process,
        tail: &Tail,
    ) -> Result<HostReady, StartFailure> {
        let announcement = self.await_announcement(process, tail).await?;
        let Some(base_url) =
            announcement.get("url").and_then(Value::as_str).map(|url| url.trim_end_matches('/').to_string())
        else {
            return Err(StartFailure::Detail(format!("it announced no url: {announcement}")));
        };
        let health = self.wait_health_ready(&mut process.child, &base_url, tail).await?;
        let (engine_version, resolved) = verify_health(policy, &health)?;
        Ok(HostReady {
            base_url,
            pid: announcement.get("pid").and_then(Value::as_u64).map(|pid| pid as u32),
            engine_version,
            resolved,
            views: health.get("views").and_then(Value::as_array).map_or(0, Vec::len),
        })
    }

    /// The `{url, pid}` line a host prints when it is up, bounded by
    /// `start_timeout` and cut short by the teardown.
    async fn await_announcement(&self, process: &mut Process, tail: &Tail) -> Result<Value, StartFailure> {
        let bound = self.config.start_timeout;
        let announcement = tokio::select! {
            biased;
            // A start the teardown interrupted is not a start: the host it
            // spawned goes with the answer, so no sidecar is born after §4.1
            // step 4 has finished.
            _ = self.closing_signal() => return Err(StartFailure::As(OnnxError::ShuttingDown)),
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

    /// [`wait_health`](Self::wait_health), with the reason a start failed: the
    /// teardown, or the host's own stderr.
    async fn wait_health_ready(
        &self,
        child: &mut Child,
        base_url: &str,
        tail: &Tail,
    ) -> Result<Value, StartFailure> {
        match self.wait_health(child, base_url).await {
            Ok(health) => Ok(health),
            Err(_) if self.is_closing() => Err(StartFailure::As(OnnxError::ShuttingDown)),
            Err(detail) => Err(StartFailure::Detail(format!("{detail}; stderr: {}", tail.text()))),
        }
    }

    /// Report a start that failed, and make sure the process is gone: a
    /// half-started host holds a port and a session nobody can reach.
    pub(super) async fn failed(&self, exe: String, detail: String, process: Process) -> OnnxError {
        self.failed_as(OnnxError::Start { exe, detail }, process).await
    }

    /// [`failed`](Self::failed) for an answer that is not a start failure — a
    /// shutdown that cancelled the start still owes the machine its process
    /// back.
    pub(super) async fn failed_as(&self, err: OnnxError, process: Process) -> OnnxError {
        let Process { mut child, .. } = process;
        child.kill_and_wait().await;
        err
    }

    /// The host's `/health`, retried until `start_timeout`: the announcement
    /// line is printed after the bind, so the router answers a moment later.
    ///
    /// It gives up early on the two things that are not a slow host: a process
    /// that is already gone (a crash deserves a reason now, not the whole
    /// `START_TIMEOUT` later) and a manager that is closing.
    pub(super) async fn wait_health(&self, child: &mut Child, base_url: &str) -> Result<Value, String> {
        let deadline = Instant::now() + self.config.start_timeout;
        let mut closing = self.closing.subscribe();
        loop {
            // A host that died on its way up never answers `/health`, so
            // waiting for the bound would turn a crash into a minute of
            // silence. `try_wait` reaps it too.
            if let Ok(Some(status)) = child.try_wait() {
                return Err(format!("it exited ({status}) before answering /health"));
            }
            let stopping = *closing.borrow_and_update();
            if stopping {
                return Err("the manager began shutting down".to_string());
            }
            match self.client.health(base_url).await {
                Ok(health) => return Ok(health),
                Err(err) => {
                    if Instant::now() >= deadline {
                        return Err(err.to_string());
                    }
                    tokio::time::sleep(POLL).await;
                }
            }
        }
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

/// The post-spawn half of the pin: the process must be the embroider the
/// binary claimed at `--version`, on a device this manager knows — and, for an
/// explicit request, on the device it asked for.
fn verify_health(policy: OnnxDevicePolicy, health: &Value) -> Result<(String, OnnxDevice), StartFailure> {
    let engine_version = health.get("engine_version").and_then(Value::as_str).unwrap_or_default();
    if engine_version != EXPECTED_EMBROIDER_VERSION {
        return Err(StartFailure::Detail(format!(
            "its /health reports engine_version '{}', and every graph's space needs \
             embroider {EXPECTED_EMBROIDER_VERSION}",
            if engine_version.is_empty() { "<missing>" } else { engine_version }
        )));
    }
    let health_device = health.get("device").and_then(Value::as_str).unwrap_or_default();
    // A `/health` whose `device` is not a word this manager knows is not a
    // CPU host: guessing `cpu` would file a host whose device nothing
    // checked under a key every graph then trusts.
    let Some(resolved) = OnnxDevice::parse(health_device) else {
        return Err(StartFailure::Detail(format!(
            "its /health resolves the unknown device '{}' (one of cpu, cuda, dml)",
            if health_device.is_empty() { "<missing>" } else { health_device }
        )));
    };
    if policy.fixed().is_some_and(|asked| asked != resolved) {
        // An explicit request asked for a device the host did not land on
        // (no CUDA on this machine, no DirectML provider): a host that
        // answers `cpu` for `cuda` would file its vectors under the wrong
        // key, so it is refused with the reason.
        return Err(StartFailure::Detail(format!(
            "it was asked for --device {} and /health resolved '{}'",
            policy.as_str(),
            if health_device.is_empty() { "<missing>" } else { health_device }
        )));
    }
    Ok((engine_version.to_string(), resolved))
}
