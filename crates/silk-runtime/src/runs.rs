// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Every run this process is running (SILK_RUST_PLAN §4.2 `RunRegistry`,
//! §6.4.1).
//!
//! A run is an [`AgentLoop`](silk_core::AgentLoop) task with a
//! [`RunControl`]. Silk keeps the control here, keyed by `RunId`, so that
//! anything holding the runtime can find a run by id or by the node that
//! started it and ask it to stop — the node's **Stop** button, `silk.run_action`,
//! `silk.stop_all`, and [`SilkRuntime::shutdown`](crate::SilkRuntime::shutdown)
//! all go through this one map. Nothing else keeps a list of live runs.
//!
//! ```text
//! runs.start(spec) ─► RunHandle { control, abort }
//!         │                 │
//!         │                 └─► loop.spawn(input): the caller sets lp.control = handle.control()
//!         └─► drop of RunHandle's registry entry on loop.finish(run_id)
//! ```
//!
//! Two rules, both learned from Python's `run_control.py`:
//!
//! * **A run is a control, not a future.** `start` registers the control
//!   before the task exists, so a stop issued while the task is still starting
//!   is not lost (`RunControl::request_stop` before the run can hear it is
//!   remembered, §6.4).
//! * **The supervisor owns the abort.** A run that ignores a force stop past
//!   its bound is cut with the abort handle the caller attached; a cancel that
//!   only marked a flag would be exactly the Python behaviour G8 complains
//!   about.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use silk_core::control::{RunControl, StopLevel};
use silk_wire::{NodeUid, RunId};
use tokio::sync::watch;
use tokio::task::AbortHandle;

/// What a caller says about a run before it starts (the command `start` takes).
#[derive(Clone, Debug)]
pub struct RunSpec {
    pub run_id: RunId,
    /// The Weave node that owns the run, when a node does (§15.2).
    pub node: Option<NodeUid>,
    /// The agent's own name, for a status row.
    pub agent: String,
}

impl RunSpec {
    pub fn new(run_id: impl Into<RunId>) -> Self {
        RunSpec { run_id: run_id.into(), node: None, agent: String::new() }
    }

    pub fn node(mut self, node: impl Into<NodeUid>) -> Self {
        self.node = Some(node.into());
        self
    }

    pub fn agent(mut self, agent: impl Into<String>) -> Self {
        self.agent = agent.into();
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

/// The caller's handle on one run. Cheap to clone; the registry keeps its own
/// record, so a handle that outlives the run only shows a finished control.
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

    /// The control the loop must be given (`lp.control = handle.control().clone()`).
    pub fn control(&self) -> &RunControl {
        &self.entry.control
    }

    /// The task that runs it, so a force stop that is ignored can be cut
    /// (§4.4).
    pub fn attach<T>(&self, task: &tokio::task::JoinHandle<T>) {
        if let Ok(mut abort) = self.entry.abort.lock() {
            *abort = Some(task.abort_handle());
        }
    }

    pub fn snapshot(&self) -> RunSnapshot {
        self.entry.snapshot()
    }

    /// Cut the task outright, if one was attached. Returns whether it did.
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

    fn map(&self) -> std::sync::MutexGuard<'_, BTreeMap<RunId, Arc<Entry>>> {
        self.inner.runs.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Register a run and hand back its handle (§4.2: `start(spec) ->
    /// RunHandle`). The run's own task is spawned by the caller, which then
    /// [`attach`](RunHandle::attach)es it.
    pub fn start(&self, spec: RunSpec) -> RunHandle {
        let entry = Arc::new(Entry {
            control: RunControl::new(spec.run_id.to_string()),
            run_id: spec.run_id.clone(),
            node: spec.node,
            agent: spec.agent,
            started: Instant::now(),
            abort: Mutex::new(None),
        });
        let mut runs = self.map();
        runs.insert(entry.run_id.clone(), entry.clone());
        self.changed(runs.len());
        RunHandle { entry }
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

    /// Forget a run that ended. The caller does this when the loop's task
    /// returns; the handle it still holds keeps working (it is a control).
    pub fn finish(&self, run_id: &RunId) -> bool {
        let removed = {
            let mut runs = self.map();
            let removed = runs.remove(run_id).is_some();
            if removed {
                self.changed(runs.len());
            }
            removed
        };
        if removed {
            self.inner.finished.fetch_add(1, Ordering::Relaxed);
        }
        removed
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
