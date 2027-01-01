// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What a person can do to an agent while it runs (SILK_RUST_PLAN §6.4,
//! Python `run_control.py`).
//!
//! Three kinds of message wait here, each with an id the UI can remove:
//!
//! * `Queue`: a prompt for the *next* run. The loop never reads these.
//! * `Steer`: joins the current run at its next step. Nothing is cut.
//! * `Interrupt`: cuts the current action now (the stream stops at the next
//!   token, tools not yet started are skipped) and the run carries on with
//!   the message.
//!
//! And two ways to stop: soft (finish the action in progress, take no next
//! one) and force (cut it, and end the run). Controls form a tree: a stop
//! on a parent reaches every worker below it.
//!
//! The lock is a `std::sync::Mutex`, never held across an await.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use tokio::sync::watch;

use crate::engine::CancelToken;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Queue,
    Steer,
    Interrupt,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Queue => "queue",
            Mode::Steer => "steer",
            Mode::Interrupt => "interrupt",
        }
    }
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum StopLevel {
    #[default]
    None,
    Soft,
    Force,
}

impl StopLevel {
    /// The word a status row and a decision log carry (§6.4.1).
    pub fn as_str(self) -> &'static str {
        match self {
            StopLevel::None => "none",
            StopLevel::Soft => "soft",
            StopLevel::Force => "force",
        }
    }
}

pub type ItemId = u64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingItem {
    pub id: ItemId,
    pub text: String,
    pub mode: Mode,
}

/// Ids are unique across the whole tree, so a UI holding a mixed list can
/// remove any message by id alone.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Default)]
struct State {
    items: Vec<PendingItem>,
    stop: StopLevel,
    /// The run took its last message: it takes no more.
    ended: bool,
    abort: Option<CancelToken>,
    children: Vec<RunControl>,
}

struct Inner {
    label: String,
    state: Mutex<State>,
    parent: Option<Weak<Inner>>,
    changes: watch::Sender<u64>,
}

/// A handle; clones share one control.
#[derive(Clone)]
pub struct RunControl(Arc<Inner>);

impl std::fmt::Debug for RunControl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunControl").field("label", &self.0.label).finish_non_exhaustive()
    }
}

impl Default for RunControl {
    fn default() -> Self {
        RunControl::new("")
    }
}

impl RunControl {
    pub fn new(label: impl Into<String>) -> Self {
        Self::with_parent(label.into(), None)
    }

    fn with_parent(label: String, parent: Option<Weak<Inner>>) -> Self {
        let (changes, _) = watch::channel(0);
        RunControl(Arc::new(Inner { label, state: Mutex::default(), parent, changes }))
    }

    pub fn label(&self) -> &str {
        &self.0.label
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.0.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The control this one belongs to, if it is a delegated worker's.
    pub fn parent(&self) -> Option<RunControl> {
        self.0.parent.as_ref().and_then(Weak::upgrade).map(RunControl)
    }

    /// Whether these two handles control the same run.
    pub fn same(&self, other: &RunControl) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    fn changed(&self) {
        self.0.changes.send_modify(|n| *n += 1);
        if let Some(p) = self.parent() {
            p.changed();
        }
    }

    /// A counter that ticks whenever this control or one below it changes.
    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.0.changes.subscribe()
    }

    /// What "cut the current action" means right now: the loop binds each
    /// model request's token for the length of the request. A stop or an
    /// interrupt asked before the run could hear it cuts at once.
    pub fn bind_abort(&self, abort: Option<CancelToken>) {
        let pending = {
            let mut s = self.state();
            s.abort = abort.clone();
            s.stop == StopLevel::Force || s.items.iter().any(|i| i.mode == Mode::Interrupt)
        };
        if let (true, Some(a)) = (pending, abort) {
            a.cancel();
        }
    }

    /// A control for one delegated worker, stopped with this one.
    pub fn child(&self, label: &str) -> RunControl {
        let kid = RunControl::with_parent(label.to_string(), Some(Arc::downgrade(&self.0)));
        let stop = {
            let mut s = self.state();
            s.children.push(kid.clone());
            s.stop
        };
        if stop > StopLevel::None {
            kid.request_stop(stop == StopLevel::Force);
        }
        self.changed();
        kid
    }

    /// Detach from the parent: the worker's run is over.
    pub fn close(&self) {
        if let Some(p) = self.parent() {
            p.state().children.retain(|c| !Arc::ptr_eq(&c.0, &self.0));
            p.changed();
        }
    }

    pub fn children(&self) -> Vec<RunControl> {
        self.state().children.clone()
    }

    /// Add a message; its id, or `None` for blank text and for a run that has
    /// taken its last message (nobody would read this one).
    pub fn post(&self, text: &str, mode: Mode) -> Option<ItemId> {
        let text = text.trim();
        if text.is_empty() {
            return None;
        }
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let abort = {
            let mut s = self.state();
            if s.ended {
                return None;
            }
            s.items.push(PendingItem { id, text: text.to_string(), mode });
            if mode == Mode::Interrupt {
                s.abort.clone()
            } else {
                None
            }
        };
        if let Some(a) = abort {
            a.cancel();
        }
        self.changed();
        Some(id)
    }

    /// Drop a pending message here or anywhere below.
    pub fn remove(&self, id: ItemId) -> bool {
        let found = {
            let mut s = self.state();
            let before = s.items.len();
            s.items.retain(|i| i.id != id);
            s.items.len() != before
        };
        if !found {
            return self.children().iter().any(|k| k.remove(id));
        }
        self.changed();
        true
    }

    /// Re-file a pending message.
    pub fn set_mode(&self, id: ItemId, mode: Mode) -> bool {
        let found = {
            let mut s = self.state();
            match s.items.iter_mut().find(|i| i.id == id) {
                Some(item) => {
                    item.mode = mode;
                    Some(if mode == Mode::Interrupt { s.abort.clone() } else { None })
                }
                None => None,
            }
        };
        match found {
            None => self.children().iter().any(|k| k.set_mode(id, mode)),
            Some(abort) => {
                if let Some(a) = abort {
                    a.cancel();
                }
                self.changed();
                true
            }
        }
    }

    /// This run's waiting messages, oldest first.
    pub fn pending(&self) -> Vec<PendingItem> {
        self.state().items.clone()
    }

    /// Soft: no next action. Force: cut the current one too. Reaches every
    /// worker below; a soft stop never downgrades a force.
    pub fn request_stop(&self, force: bool) {
        let level = if force { StopLevel::Force } else { StopLevel::Soft };
        let (raised, abort, kids) = {
            let mut s = self.state();
            let raised = level > s.stop;
            s.stop = s.stop.max(level);
            (raised, if force { s.abort.clone() } else { None }, s.children.clone())
        };
        if let Some(a) = abort {
            a.cancel();
        }
        for kid in kids {
            kid.request_stop(force);
        }
        if raised {
            self.changed();
        }
    }

    /// This control's stop, or a parent's if that is higher.
    pub fn stop_level(&self) -> StopLevel {
        let own = self.state().stop;
        self.parent().map_or(own, |p| own.max(p.stop_level()))
    }

    /// Resolves once a stop has been requested here or above.
    pub async fn stopped(&self) {
        let mut rx = self.subscribe();
        let parent_rx = self.parent().map(|p| p.subscribe());
        loop {
            if self.stop_level() > StopLevel::None {
                return;
            }
            match &parent_rx {
                Some(prx) => {
                    let mut prx = prx.clone();
                    tokio::select! {
                        r = rx.changed() => if r.is_err() { return },
                        r = prx.changed() => if r.is_err() { return },
                    }
                }
                None => {
                    if rx.changed().await.is_err() {
                        return;
                    }
                }
            }
        }
    }

    /// A new run starts: forget the last stop, keep the messages. Steers
    /// that missed the last run are the next run's prompt now.
    pub fn reset(&self) {
        {
            let mut s = self.state();
            s.stop = StopLevel::None;
            s.ended = false;
            for item in &mut s.items {
                item.mode = Mode::Queue;
            }
        }
        self.changed();
    }

    pub fn interrupt_pending(&self) -> bool {
        self.state().items.iter().any(|i| i.mode == Mode::Interrupt)
    }

    /// Is there a steer or an interrupt for the running loop to take?
    pub fn has_steering(&self) -> bool {
        self.state().items.iter().any(|i| i.mode != Mode::Queue)
    }

    /// Remove and return the steers and interrupts, oldest first.
    pub fn take_steering(&self) -> Vec<PendingItem> {
        let taken: Vec<PendingItem> = {
            let mut s = self.state();
            let (taken, kept) = std::mem::take(&mut s.items).into_iter().partition(|i| i.mode != Mode::Queue);
            s.items = kept;
            taken
        };
        if !taken.is_empty() {
            self.changed();
        }
        taken
    }

    /// Remove and return everything waiting (the node, between runs).
    pub fn take_queued(&self) -> Vec<PendingItem> {
        let taken = std::mem::take(&mut self.state().items);
        if !taken.is_empty() {
            self.changed();
        }
        taken
    }

    /// Everything waiting, as the run's next message. With nothing waiting the
    /// run is over, in the same step: a message sent later is refused by
    /// [`post`](Self::post) instead of being lost.
    pub fn next_or_end(&self) -> Vec<PendingItem> {
        let taken = {
            let mut s = self.state();
            s.ended = s.items.is_empty();
            std::mem::take(&mut s.items)
        };
        if !taken.is_empty() {
            self.changed();
        }
        taken
    }

    /// The run is over: take no more messages, and hand back those it did not
    /// get to.
    pub fn end(&self) -> Vec<PendingItem> {
        self.state().ended = true;
        self.take_queued()
    }

    /// The toolbox's predicate: start no further call in this batch (G8).
    pub fn should_halt_tools(&self) -> bool {
        self.stop_level() > StopLevel::None || self.interrupt_pending()
    }
}

/// Several waiting messages as one prompt, in the order they came.
pub fn merge_texts(items: &[PendingItem]) -> String {
    items.iter().map(|i| i.text.as_str()).filter(|t| !t.trim().is_empty()).collect::<Vec<_>>().join("\n\n")
}
