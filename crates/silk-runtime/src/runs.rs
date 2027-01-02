// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Every run this process is running (SILK_RUST_PLAN §4.2 `RunRegistry`,
//! §6.4.1).
//!
//! A run is an [`AgentLoop`](silk_core::AgentLoop) task with a
//! [`RunControl`]. Silk keeps that control here, keyed by `RunId`, so that
//! anything holding the runtime can find a run by id or by the node that
//! started it and ask it to stop — the node's **Stop** button, `silk.run_action`,
//! `silk.stop_all`, and [`SilkRuntime::shutdown`](crate::SilkRuntime::shutdown)
//! all go through this one map. Nothing else keeps a list of live runs.
//!
//! ```text
//! runs.start(spec) ─► RunRegistration ──► .spawn(lp, input) ─► RunTask
//!        │              │   the control          │               │
//!        │              │   the registry made    │               └─ the loop runs
//!        │              │                        └─ lp.control = this run's control
//!        │              └─ drop: the entry goes
//!        └─ Err(ShuttingDown) once the teardown has begun
//! ```
//!
//! Four rules, each learned from a way the first shape went wrong:
//!
//! * **A run is a control, not a future.** `start` registers the control
//!   before the task exists, so a stop issued while the task is still starting
//!   is not lost (`RunControl::request_stop` before the run can hear it is
//!   remembered, §6.4).
//! * **There is exactly one control per run, and the registry makes it.**
//!   [`RunRegistration::spawn`] is the only way to start a run in this
//!   process, and it writes `lp.control` itself. A caller used to make its own
//!   `RunControl`, give it to the loop and have the registry make a second
//!   one, so `runs.get(id).request_stop()` and a teardown reached nothing and
//!   the run had to be aborted mid-tool (§4.4). Now a mismatch cannot be
//!   written: there is no second control to hand over.
//! * **The run leaves the registry when it ends.** The task `spawn` returns
//!   unregisters the run on its way out, and so does dropping the
//!   [`RunRegistration`] (RAII): a caller that forgets about a run, or a
//!   prompt future that is dropped when a client disconnects, cannot leave a
//!   phantom entry behind for every later teardown to time out on.
//! * **Nothing starts once the teardown has begun.** [`RunRegistry::start`]
//!   refuses ([`RunError::ShuttingDown`]) from the moment
//!   [`begin_shutdown`](RunRegistry::begin_shutdown) runs, and the flag and the
//!   map are behind one lock, so a start either lands before step 1 looks or is
//!   refused. A run registered during the teardown used to be invisible to it
//!   and ran on after the process had said goodbye.
//!
//! **The supervisor owns the abort.** A run that ignores a force stop past its
//! bound is cut with the abort handle its task registered; a cancel that only
//! marked a flag would be exactly the Python behaviour G8 complains about.

use std::collections::BTreeMap;
use std::ops::Deref;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use silk_core::agent_loop::{AgentLoop, RunEvent, RunInput};
use silk_core::control::{RunControl, StopLevel};
use silk_core::outcome::RunOutcome;
use silk_core::toolbox::{GrantStore, RunGrantGuard};
use silk_wire::{NodeUid, RunId};
use tokio::sync::{mpsc, watch};
use tokio::task::{AbortHandle, JoinError, JoinHandle};

/// Why a run could not start (§4.1): the one thing a runtime refuses while it
/// is on its way out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RunError {
    /// The teardown has begun. A run registered after it would escape step 1,
    /// so it is refused instead, and the caller reports it.
    ShuttingDown,
    /// A run under this id is still live. Ids name one run at a time, or a
    /// stop meant for one would reach the other.
    AlreadyRunning,
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RunError::ShuttingDown => {
                write!(f, "Silk is shutting down and takes no new runs")
            }
            RunError::AlreadyRunning => write!(f, "a run with this id is still running"),
        }
    }
}

impl std::error::Error for RunError {}

/// What a caller says about a run before it starts (the command `start` takes).
#[derive(Clone, Debug)]
pub struct RunSpec {
    pub run_id: RunId,
    /// The Weave node that owns the run, when a node does (§15.2).
    pub node: Option<NodeUid>,
    /// The agent's own name, for a status row.
    pub agent: String,
    /// A delegated run's parent control and worker label: the registry makes
    /// the control a `child` of the parent, so stopping the parent reaches
    /// this run and `@worker` can steer or stop it by label.
    pub parent: Option<(RunControl, String)>,
}

impl RunSpec {
    pub fn new(run_id: impl Into<RunId>) -> Self {
        RunSpec { run_id: run_id.into(), node: None, agent: String::new(), parent: None }
    }

    pub fn node(mut self, node: impl Into<NodeUid>) -> Self {
        self.node = Some(node.into());
        self
    }

    pub fn agent(mut self, agent: impl Into<String>) -> Self {
        self.agent = agent.into();
        self
    }

    /// This run is a delegated worker under *parent*, named *label* in the
    /// parent's worker list and stopped with it.
    pub fn child_of(mut self, parent: RunControl, label: impl Into<String>) -> Self {
        self.parent = Some((parent, label.into()));
        self
    }
}

/// One run, as a status row and as the registry's own record.
#[derive(Clone, Debug, Serialize)]
pub struct RunSnapshot {
    pub run_id: String,
    pub node: Option<String>,
    pub agent: String,
    pub stop_level: StopLevel,
    /// How long the run has been going.
    pub elapsed_ms: u64,
    /// Whether an abort handle is attached (a run that can be cut).
    pub abortable: bool,
}

impl RunSnapshot {
    /// One line for a status panel: `agent (node): running, 1.2 s`.
    pub fn describe(&self) -> String {
        let who = match &self.node {
            Some(node) => format!("{node} / {}", self.agent),
            None => self.agent.clone(),
        };
        format!("{}: {}, {:.1} s", who, self.stop_level.as_str(), self.elapsed_ms as f64 / 1000.0)
    }
}

struct Entry {
    run_id: RunId,
    node: Option<NodeUid>,
    agent: String,
    control: RunControl,
    started: Instant,
    abort: Mutex<Option<AbortHandle>>,
}

impl Entry {
    fn snapshot(&self) -> RunSnapshot {
        RunSnapshot {
            run_id: self.run_id.to_string(),
            node: self.node.as_ref().map(|n| n.to_string()),
            agent: self.agent.clone(),
            stop_level: self.control.stop_level(),
            elapsed_ms: self.started.elapsed().as_millis() as u64,
            abortable: self.abort.lock().map(|a| a.is_some()).unwrap_or(false),
        }
    }
}

/// A look at one live run: the control, the row, the abort. Cheap to clone;
/// the registry keeps its own record, so a handle that outlives the run only
/// shows a finished control.
///
/// A handle obtained from [`RunRegistry::get`], [`list`](RunRegistry::list) or
/// [`by_node`](RunRegistry::by_node) *never* unregisters anything: only the
/// [`RunRegistration`] that `start` returned does.
#[derive(Clone)]
pub struct RunHandle {
    entry: Arc<Entry>,
}

impl std::fmt::Debug for RunHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunHandle").field("run_id", &self.entry.run_id).finish_non_exhaustive()
    }
}

impl RunHandle {
    pub fn run_id(&self) -> &RunId {
        &self.entry.run_id
    }

    /// The control this run's loop runs under — the one the registry stops
    /// (§6.4.1).
    pub fn control(&self) -> &RunControl {
        &self.entry.control
    }

    pub fn snapshot(&self) -> RunSnapshot {
        self.entry.snapshot()
    }

    /// Cut the task outright, if one was spawned. Returns whether it did.
    pub fn abort(&self) -> bool {
        match self.entry.abort.lock() {
            Ok(abort) => match abort.as_ref() {
                Some(handle) => {
                    handle.abort();
                    true
                }
                None => false,
            },
            Err(_) => false,
        }
    }

    /// Ask the run to end (§6.4.1: soft finishes the step, force cuts it).
    pub fn request_stop(&self, force: bool) {
        self.entry.control.request_stop(force);
    }
}

/// The caller's ownership of one run: `start` returns this, and nothing else
/// creates one. It is a [`RunHandle`], plus the two things that make a run
/// un-forgettable:
///
/// * [`spawn`](Self::spawn) starts the loop under *this* run's control, so a
///   caller cannot give the loop a control the registry does not have;
/// * dropping it unregisters the run, so no caller can leave an entry behind.
pub struct RunRegistration {
    handle: RunHandle,
    registry: RunRegistry,
    /// D35: the `AllowRun` grants this run was given die with it. It is
    /// dropped after the entry is unregistered, so a late grant cannot be
    /// forgotten twice or outlive its run — and it is
    /// [disarmed](RunGrantGuard::disarm) when the registry reports that this
    /// registration's entry is already gone, because the id then names a
    /// successor. Nothing reads it: it exists for its `Drop`.
    _guard: Option<RunGrantGuard>,
}

impl std::fmt::Debug for RunRegistration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.handle, f)
    }
}

impl Deref for RunRegistration {
    type Target = RunHandle;

    fn deref(&self) -> &RunHandle {
        &self.handle
    }
}

impl RunRegistration {
    /// Run *lp* as this run: its control is set here, its events come back on
    /// the receiver, and the registry's entry goes when the task ends or when
    /// the returned [`RunTask`] is dropped.
    ///
    /// The loop is not started with [`AgentLoop::spawn`](silk_core::AgentLoop)
    /// but around it, for one reason: the registry has to see the run end, and
    /// that is what a teardown waits on instead of timing out.
    pub fn spawn(self, lp: AgentLoop, input: RunInput) -> (RunTask, mpsc::UnboundedReceiver<RunEvent>) {
        self.spawn_holding(lp, input, ())
    }

    /// Like [`spawn`](Self::spawn), and *hold* lives inside the run's task:
    /// it is dropped when the task really ends (or is aborted), never before.
    pub fn spawn_holding<H>(
        self,
        lp: AgentLoop,
        input: RunInput,
        hold: H,
    ) -> (RunTask, mpsc::UnboundedReceiver<RunEvent>)
    where
        H: Send + 'static,
    {
        let registry = self.registry.clone();
        let mut lp = lp;
        // §4.4: one control per run, and it is the registry's. A caller that
        // wanted its own has nothing to set: this line is the only writer.
        lp.control = self.handle.control().clone();
        let (tx, events) = mpsc::unbounded_channel();
        let entry = self.handle.entry.clone();
        let task = tokio::spawn(async move {
            let _hold = hold;
            let mut tx = tx;
            let outcome = lp.run(input, &mut tx).await;
            registry.unregister(&entry);
            (lp, outcome)
        });
        if let Ok(mut abort) = self.handle.entry.abort.lock() {
            *abort = Some(task.abort_handle());
        }
        (RunTask { task: Some(task), registration: self }, events)
    }
}

impl Drop for RunRegistration {
    fn drop(&mut self) {
        // The entry and the run's grants are the same instance's, so the
        // registry's answer about one is the answer about the other: an
        // entry this registration does not own means the run ended earlier
        // and the id may already name a successor, whose grants must stay.
        if !self.registry.unregister(&self.handle.entry) {
            if let Some(guard) = self._guard.take() {
                guard.disarm();
            }
        }
    }
}

/// One running loop, with the registration that keeps its entry alive.
///
/// Await it with [`wait`](Self::wait) for the loop back and how it ended;
/// dropping it instead cuts the run (a caller that has gone away has nobody
/// left to stop it).
pub struct RunTask {
    task: Option<JoinHandle<(AgentLoop, RunOutcome)>>,
    registration: RunRegistration,
}

impl std::fmt::Debug for RunTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.registration.handle, f)
    }
}

impl RunTask {
    pub fn run_id(&self) -> &RunId {
        self.registration.handle.run_id()
    }

    /// The control the loop is running under.
    pub fn control(&self) -> &RunControl {
        self.registration.handle.control()
    }

    /// Wait for the run to end, then hand the loop back with its outcome.
    pub async fn wait(mut self) -> Result<(AgentLoop, RunOutcome), JoinError> {
        let task = self.task.take().expect("a run task is waited on once");
        task.await
    }
}

impl Drop for RunTask {
    fn drop(&mut self) {
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

/// `RunId -> RunHandle` for every run in this process (§4.2).
#[derive(Clone, Default)]
pub struct RunRegistry {
    inner: Arc<Inner>,
}

#[derive(Default)]
struct Inner {
    runs: Mutex<BTreeMap<RunId, Arc<Entry>>>,
    /// How many runs are live, so a teardown waits on a change instead of
    /// polling (§4.1 step 1).
    live: watch::Sender<usize>,
    /// Runs started and finished since this process began, for a status line
    /// that outlives them.
    finished: AtomicUsize,
    /// Set once, at the start of §4.1's teardown. Registration checks it under
    /// the same lock it inserts under, and the teardown sets it under that lock
    /// too, so a start either lands before the teardown sees the map or is
    /// refused — there is no window in between.
    closing: watch::Sender<bool>,
    /// D35: when a registry is given a grant store, every registration holds a
    /// [`RunGrantGuard`] for it, so an `AllowRun` answer never outlives the run
    /// it was given to.
    grants: Option<Arc<GrantStore>>,
}

impl std::fmt::Debug for RunRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunRegistry").field("live", &self.len()).finish_non_exhaustive()
    }
}

impl RunRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// A registry whose runs also hold their `AllowRun` grants (D35): the
    /// registration hands the store a [`RunGrantGuard`], so the run's grants
    /// are forgotten when it ends, errors, cancels or is simply dropped.
    pub fn with_grants(grants: Arc<GrantStore>) -> Self {
        RunRegistry { inner: Arc::new(Inner { grants: Some(grants), ..Inner::default() }) }
    }

    fn map(&self) -> std::sync::MutexGuard<'_, BTreeMap<RunId, Arc<Entry>>> {
        self.inner.runs.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Register a run and hand back its registration (§4.2: `start(spec) ->
    /// RunHandle`). The command is the caller's; the control, and the task
    /// that will run under it, are this registry's.
    ///
    /// Refused once the teardown has begun ([`RunError::ShuttingDown`]): a run
    /// registered now would be invisible to §4.1 step 1, which has already
    /// looked, and nothing would stop it.
    pub fn start(&self, spec: RunSpec) -> Result<RunRegistration, RunError> {
        let mut runs = self.map();
        // Under the same lock `begin_shutdown` takes: either this insert is in
        // the map before the teardown looks, or the flag is up and it is
        // refused.
        if *self.inner.closing.borrow() {
            return Err(RunError::ShuttingDown);
        }
        // A second run under a live id would replace the first in the map, and
        // the first would then escape every stop and the teardown.
        if runs.contains_key(&spec.run_id) {
            return Err(RunError::AlreadyRunning);
        }
        // The registry makes the one control the loop runs under. A delegated
        // worker's control is a child of its parent's, so a stop above reaches
        // it and it appears in the parent's worker list under its label.
        let control = match spec.parent {
            Some((parent, label)) => parent.child(&label),
            None => RunControl::new(spec.run_id.to_string()),
        };
        let entry = Arc::new(Entry {
            control,
            run_id: spec.run_id.clone(),
            node: spec.node,
            agent: spec.agent,
            started: Instant::now(),
            abort: Mutex::new(None),
        });
        runs.insert(entry.run_id.clone(), entry.clone());
        self.changed(runs.len());
        drop(runs);
        // Only after the entry is in the map: a guard made for a refused start
        // would clear the grants of whatever run *is* under that id.
        let guard = self.inner.grants.as_ref().map(|grants| grants.run_guard(entry.run_id.to_string()));
        Ok(RunRegistration { handle: RunHandle { entry }, registry: self.clone(), _guard: guard })
    }

    /// §4.1: the teardown has begun. Set once; every later `start` is refused,
    /// and anything already in the map is seen by step 1.
    pub fn begin_shutdown(&self) {
        let _ordered = self.map();
        self.inner.closing.send_replace(true);
    }

    /// Whether the teardown has begun, as the one fact a caller has to ask
    /// before starting work.
    pub fn is_closing(&self) -> bool {
        *self.inner.closing.borrow()
    }

    /// The flag as a receiver, so a task can wait for the teardown instead of
    /// polling it.
    pub fn closing(&self) -> watch::Receiver<bool> {
        self.inner.closing.subscribe()
    }

    /// The run under `run_id`, while it is live.
    pub fn get(&self, run_id: &RunId) -> Option<RunHandle> {
        self.map().get(run_id).map(|entry| RunHandle { entry: entry.clone() })
    }

    /// Every live run of one node (§4.2: `by_node(uid)`).
    pub fn by_node(&self, node: &NodeUid) -> Vec<RunHandle> {
        self.map()
            .values()
            .filter(|entry| entry.node.as_ref() == Some(node))
            .map(|entry| RunHandle { entry: entry.clone() })
            .collect()
    }

    /// Every live run, oldest first by id.
    pub fn list(&self) -> Vec<RunHandle> {
        self.map().values().map(|entry| RunHandle { entry: entry.clone() }).collect()
    }

    /// Forget a run that ended. Called by the task `spawn` started, and by the
    /// drop of the [`RunRegistration`] that started it; a handle the caller
    /// still holds keeps working (it is a control).
    ///
    /// Removes `entry` itself, not whatever is under its id: once this run has
    /// left, a later run may reuse the id, and a late drop of this run's
    /// registration must not take that one out of the map. The same answer
    /// covers the run's `AllowRun` grants, which are cleared under this same
    /// lock — the lock `start` takes before it installs a successor's guard, so
    /// a clear that runs here cannot reach a run that has not started yet.
    ///
    /// Returns whether this run's own entry was the one removed.
    fn unregister(&self, entry: &Arc<Entry>) -> bool {
        let mut runs = self.map();
        let removed = match runs.get(&entry.run_id) {
            Some(live) if Arc::ptr_eq(live, entry) => runs.remove(&entry.run_id).is_some(),
            _ => false,
        };
        if !removed {
            return false;
        }
        self.changed(runs.len());
        // D35: the run is over, so an `AllowRun` answer to it is too. The
        // registration's guard does the same on its own drop; doing it here as
        // well means a run that ended while its caller still holds the task
        // leaves nothing behind either.
        if let Some(grants) = &self.inner.grants {
            grants.clear_run(entry.run_id.as_str());
        }
        drop(runs);
        // A delegated worker leaves its parent's worker list when it ends.
        entry.control.close();
        self.inner.finished.fetch_add(1, Ordering::Relaxed);
        true
    }

    pub fn len(&self) -> usize {
        self.map().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Runs that ended since this process began.
    pub fn finished(&self) -> usize {
        self.inner.finished.load(Ordering::Relaxed)
    }

    /// Every live run as a status row.
    pub fn snapshots(&self) -> Vec<RunSnapshot> {
        self.list().iter().map(RunHandle::snapshot).collect()
    }

    /// §6.4.1: `stop_all(force)`. Returns how many runs were asked.
    pub fn stop_all(&self, force: bool) -> usize {
        let runs = self.list();
        for run in &runs {
            run.request_stop(force);
        }
        runs.len()
    }

    /// The live count, watched. A teardown awaits the change to zero instead
    /// of polling (§4.1 step 1).
    pub fn subscribe(&self) -> watch::Receiver<usize> {
        self.inner.live.subscribe()
    }

    /// §4.1 step 1: force-stop every run and wait, bounded, for them to end.
    /// Returns `(runs asked, whether all of them ended)`.
    pub async fn force_stop_all(&self, bound: Duration) -> (usize, bool) {
        let asked = self.stop_all(true);
        if asked == 0 {
            return (0, true);
        }
        let mut live = self.subscribe();
        let waited = tokio::time::timeout(bound, async {
            loop {
                if *live.borrow_and_update() == 0 {
                    return;
                }
                if live.changed().await.is_err() {
                    return;
                }
            }
        })
        .await;
        (asked, waited.is_ok())
    }

    /// Cut every run that is still live, once the bound above said it would
    /// not end on its own (§4.4: the abort is real, not a flag).
    pub fn abort_all(&self) -> usize {
        self.list().iter().filter(|run| run.abort()).count()
    }

    fn changed(&self, live: usize) {
        self.inner.live.send_replace(live);
    }
}
