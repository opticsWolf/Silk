// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The resident Silk nodes this plugin keeps, by weave-node instance.
//!
//! weave-node 2.0 gives a resident node one `instance` number for all of its
//! computes, and the host's saved state wins over the instance's own: a compute
//! restores `state` only when it differs from the state the instance last had
//! (process.md 1.2). [`SilkNode::prepare`] is that rule.
//!
//! A detached run ends on another thread, and its final state (the agent's
//! conversation) is parked in [`LiveSlot::finished_state`] rather than written
//! into the kernel from there: the kernel may be busy with a compute, and the
//! next access applies it.
//!
//! **Node uids.** The host sends no document uid with a compute, only the
//! instance number, so a node's uid is its instance number as text — or the
//! `$uid` parameter when a host sends one. Every `silk.*` and weave-agent-ui
//! method that takes a `uid` takes this one.

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};

use serde_json::Value as J;
use silk_nodes::kinds::talk::SharedTalk;
use silk_nodes::SilkKernel;

use crate::live::{CoalescingDetachedLive, FrameTarget, LiveTarget};

/// A kernel and the state the host last gave or was told.
pub struct KernelSlot {
    pub kernel: Box<dyn SilkKernel>,
    /// The state text the instance last had (restored, or reported with
    /// `set_state`).
    pub host_state: Option<String>,
}

/// What a running detached compute holds.
#[derive(Default)]
pub struct LiveSlot {
    /// The run's token, for `cancel_detached`.
    pub token: Option<String>,
    /// The frame target of the run in flight.
    pub target: Option<Arc<FrameTarget>>,
    /// The coalescer sitting above `view`, so out-of-band updates flush text first.
    pub coalescer: Option<Arc<CoalescingDetachedLive>>,
    /// The agent-ui view of that target, for decision updates between events.
    pub view: Option<Arc<dyn LiveTarget>>,
    /// Stops a slow kind's compute that runs beside the line.
    pub stop: Option<Arc<AtomicBool>>,
    /// The state a finished run left, not yet applied to the kernel.
    pub finished_state: Option<J>,
}

/// One resident node.
pub struct SilkNode {
    pub kind: String,
    pub uid: String,
    /// The real document node uid when the host provided `$uid`; `None` when
    /// `uid` is only the plugin's numeric instance id fallback.
    doc_uid: Option<String>,
    pub instance: u64,
    kernel: Mutex<KernelSlot>,
    live: Mutex<LiveSlot>,
    talk: Option<SharedTalk>,
    /// The host's latest display title, cleaned. Display only: not saved,
    /// not a key, not dirty state.
    title: Mutex<Option<String>>,
}

/// A kernel's state as the text weave-node carries (`None` for `Null`).
pub fn state_text(kernel: &dyn SilkKernel) -> Option<String> {
    match kernel.get_state() {
        J::Null => None,
        state => Some(state.to_string()),
    }
}

impl SilkNode {
    /// A node of *kind* around *kernel*.
    pub fn new(kind: &str, uid: &str, instance: u64, kernel: Box<dyn SilkKernel>) -> Self {
        SilkNode {
            kind: kind.to_string(),
            uid: uid.to_string(),
            doc_uid: None,
            instance,
            talk: kernel.talk(),
            kernel: Mutex::new(KernelSlot { kernel, host_state: None }),
            live: Mutex::new(LiveSlot::default()),
            title: Mutex::new(None),
        }
    }

    /// Update the node's display title from a host compute's `$title`.
    pub fn set_title(&self, title: Option<String>) {
        *self.title.lock().unwrap_or_else(|e| e.into_inner()) =
            title.and_then(|title| silk_nodes::kernel::clean_title(&title));
    }

    /// The node's cleaned display title, when the host gave one.
    pub fn title(&self) -> Option<String> {
        self.title.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Record the host's document uid when it provided `$uid`.
    pub fn with_doc_uid(mut self, doc_uid: Option<String>) -> Self {
        self.doc_uid = doc_uid.filter(|s| !s.is_empty());
        self
    }

    /// The host's document uid, if `$uid` was supplied.
    pub fn doc_uid(&self) -> Option<&str> {
        self.doc_uid.as_deref()
    }

    /// The conversations of an agent node. Read without the kernel: a run in
    /// one call holds that until it ends, and the panel asks all the time.
    pub fn talk(&self) -> Option<&SharedTalk> {
        self.talk.as_ref()
    }

    /// The live slot.
    pub fn live(&self) -> MutexGuard<'_, LiveSlot> {
        self.live.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The kernel, with a finished run's state applied first.
    pub fn kernel(&self) -> MutexGuard<'_, KernelSlot> {
        let mut slot = self.kernel.lock().unwrap_or_else(|e| e.into_inner());
        let finished = self.live().finished_state.take();
        if let Some(state) = finished {
            slot.kernel.set_state(&state);
        }
        slot
    }

    /// The kernel for a request that carries the host's *state*: the host's
    /// state is restored when it differs from what the instance last had.
    pub fn prepare(&self, state: Option<&str>) -> MutexGuard<'_, KernelSlot> {
        self.restore(self.kernel.lock().unwrap_or_else(|e| e.into_inner()), state)
    }

    /// [`prepare`](Self::prepare), or `None` while a compute holds the kernel.
    pub fn try_prepare(&self, state: Option<&str>) -> Option<MutexGuard<'_, KernelSlot>> {
        match self.kernel.try_lock() {
            Ok(slot) => Some(self.restore(slot, state)),
            Err(TryLockError::Poisoned(e)) => Some(self.restore(e.into_inner(), state)),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    fn restore<'a>(
        &self,
        mut slot: MutexGuard<'a, KernelSlot>,
        state: Option<&str>,
    ) -> MutexGuard<'a, KernelSlot> {
        let finished = self.live().finished_state.take();
        let host_differs = state.is_some() && state != slot.host_state.as_deref();
        if host_differs {
            if let Some(text) = state {
                if let Ok(value) = serde_json::from_str::<J>(text) {
                    slot.kernel.set_state(&value);
                }
            }
            slot.host_state = state.map(str::to_string);
        }
        // A finished run builds its state from the kernel's latest shared
        // state, so it is applied after any host snapshot rather than dropped
        // when that snapshot differs.
        if let Some(finished) = finished {
            slot.kernel.set_state(&finished);
        }
        slot
    }

    /// The node's state now, as JSON.
    pub fn state(&self) -> J {
        self.kernel().kernel.get_state()
    }

    /// Park *state* from a finished run.
    pub fn park_finished_state(&self, state: J) {
        let mut live = self.live();
        live.finished_state = Some(state);
        live.token = None;
        live.target = None;
        live.coalescer = None;
        live.view = None;
        live.stop = None;
    }
}

/// The resident nodes, by instance.
#[derive(Default)]
pub struct Nodes {
    map: Mutex<HashMap<u64, Arc<SilkNode>>>,
}

impl Nodes {
    /// An empty table.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<u64, Arc<SilkNode>>> {
        self.map.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Node *instance*.
    pub fn get(&self, instance: u64) -> Option<Arc<SilkNode>> {
        self.lock().get(&instance).cloned()
    }

    /// Node *instance*, built with *make* on first use. A node whose kind
    /// changed under the same instance is rebuilt.
    pub fn get_or_insert(
        &self,
        instance: u64,
        kind: &str,
        make: impl FnOnce() -> Arc<SilkNode>,
    ) -> Arc<SilkNode> {
        let mut map = self.lock();
        if let Some(node) = map.get(&instance) {
            if node.kind == kind {
                return Arc::clone(node);
            }
        }
        let node = make();
        map.insert(instance, Arc::clone(&node));
        node
    }

    /// Drop node *instance*.
    pub fn remove(&self, instance: u64) -> Option<Arc<SilkNode>> {
        self.lock().remove(&instance)
    }

    /// Every node.
    pub fn all(&self) -> Vec<Arc<SilkNode>> {
        self.lock().values().cloned().collect()
    }

    /// Drop every node.
    pub fn clear(&self) -> Vec<Arc<SilkNode>> {
        self.lock().drain().map(|(_, node)| node).collect()
    }

    /// The node whose uid is *uid*.
    pub fn by_uid(&self, uid: &str) -> Option<Arc<SilkNode>> {
        let map = self.lock();
        map.values().find(|node| node.uid == uid).cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use silk_nodes::{NodeError, Outputs, PortValues, SilkCx};

    struct FakeKernel {
        state: J,
    }

    impl SilkKernel for FakeKernel {
        fn declaration() -> J {
            J::Null
        }

        fn compute(&mut self, _inputs: &PortValues, _cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
            Ok(Outputs::new())
        }

        fn get_state(&self) -> J {
            self.state.clone()
        }

        fn set_state(&mut self, state: &J) {
            self.state = state.clone();
        }
    }

    fn node() -> SilkNode {
        SilkNode::new("fake", "1", 1, Box::new(FakeKernel { state: serde_json::json!({"version": 0}) }))
    }

    #[test]
    fn an_older_host_state_does_not_undo_an_out_of_band_edit() {
        let node = node();
        let old = node.state().to_string();
        drop(node.prepare(Some(&old)));
        {
            let mut slot = node.kernel();
            slot.kernel.set_state(&serde_json::json!({"version": 1, "edited": true}));
            // AgentUi::send_state deliberately leaves host_state at the old text.
        }
        let state = node.prepare(Some(&old)).kernel.get_state();
        assert_eq!(state, serde_json::json!({"version": 1, "edited": true}));
    }

    #[test]
    fn a_node_title_is_display_only_and_bounded() {
        let node = node();
        node.set_title(Some("  Team\nResearch ".into()));
        assert_eq!(node.title().as_deref(), Some("Team Research"));
        assert_eq!(node.state(), serde_json::json!({"version": 0}), "a title never enters state");
        node.set_title(Some("y".repeat(silk_nodes::kernel::MAX_NODE_TITLE_CHARS + 20)));
        assert_eq!(node.title().unwrap().chars().count(), silk_nodes::kernel::MAX_NODE_TITLE_CHARS);
        node.set_title(Some(" \n ".into()));
        assert_eq!(node.title(), None, "a blank title is no title");
    }

    #[test]
    fn a_finished_state_survives_a_different_host_snapshot() {
        let node = node();
        let old = node.state().to_string();
        drop(node.prepare(Some(&old)));
        node.park_finished_state(serde_json::json!({"version": 2, "finished": true}));
        let state = node
            .prepare(Some(&serde_json::json!({"version": 1, "host": true}).to_string()))
            .kernel
            .get_state();
        assert_eq!(state, serde_json::json!({"version": 2, "finished": true}));
    }
}
