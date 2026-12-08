// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Which conversation holds which slot (SILK_RUST_PLAN §10.3, D47/D91), and
//! how much work is in flight on one pool.
//!
//! This is the half of a pool that has nothing to do with a process. It is
//! pure: a map, a counter and a clock, so the affinity rules can be tested
//! without a `llama-server`, a model file or a port — which is the only way
//! the grouping rate means anything.
//!
//! [`SlotRouter::request_fields`] is where the two become a request: it names
//! `id_slot` (D47) and always asks for `cache_prompt`, because a server that
//! cannot reuse a prefix ignores it and one that can saves the prefill.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use serde_json::Value as J;

use crate::affinity::{AffinityReport, SessionAffinity};

/// The slot bindings and the in-flight count of one pool.
#[derive(Debug)]
pub struct SlotRouter {
    /// The bindings. `SessionAffinity` owns a map and a clock, so the lock is
    /// here and nowhere else.
    affinity: Mutex<SessionAffinity>,
    /// Requests in flight: what G16's eject grace waits on.
    in_flight: AtomicUsize,
}

impl SlotRouter {
    pub fn new(slots: u32, hold: Duration) -> Self {
        SlotRouter { affinity: Mutex::new(SessionAffinity::new(slots, hold)), in_flight: AtomicUsize::new(0) }
    }

    /// The `id_slot` a conversation should ask for. A conversation that has
    /// one keeps it; a new one takes a free slot, or a stable one when all are
    /// held (a collision costs a prefix; a rejection would cost the request).
    pub fn slot_for(&self, conversation: &str) -> Option<u32> {
        self.lock().acquire(conversation)
    }

    /// Give a conversation's slot back: *Clear context* (G17), or a run that
    /// ended for good.
    pub fn release(&self, conversation: &str) -> bool {
        self.lock().forget(conversation)
    }

    /// How the bindings are doing, for a status line.
    pub fn report(&self) -> AffinityReport {
        self.lock().report()
    }

    /// The extra body fields a request to this pool carries.
    pub fn request_fields(&self, conversation: &str) -> BTreeMap<String, J> {
        let mut fields = BTreeMap::new();
        fields.insert("cache_prompt".into(), J::Bool(true));
        if let Some(slot) = self.slot_for(conversation) {
            fields.insert("id_slot".into(), J::from(slot));
        }
        fields
    }

    /// Count a request that has started.
    pub fn begin(&self) {
        self.in_flight.fetch_add(1, Ordering::SeqCst);
    }

    /// Count a request that ended, however it ended.
    pub fn end(&self) {
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
    }

    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::SeqCst)
    }

    /// A poisoned lock is still consistent — every mutation here is one
    /// `SessionAffinity` call — so the bindings are kept rather than taken
    /// down with the process.
    fn lock(&self) -> std::sync::MutexGuard<'_, SessionAffinity> {
        self.affinity.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affinity::DEFAULT_AFFINITY_HOLD;

    fn router(slots: u32) -> SlotRouter {
        SlotRouter::new(slots, DEFAULT_AFFINITY_HOLD)
    }

    #[test]
    fn a_pool_hands_a_conversation_its_slot_and_cache_prompt() {
        let slots = router(2);
        let fields = slots.request_fields("conv-a");
        assert_eq!(fields.get("cache_prompt"), Some(&J::Bool(true)));
        assert!(fields.get("id_slot").and_then(J::as_u64).is_some());
        // The same conversation keeps it, and can be released.
        assert_eq!(slots.request_fields("conv-a").get("id_slot"), fields.get("id_slot"));
        assert!(slots.release("conv-a"));
        assert_eq!(slots.report().bound, 0);
    }

    #[test]
    fn two_conversations_get_two_slots_and_one_keeps_its_own() {
        let slots = router(2);
        let a = slots.slot_for("conv-a").expect("a slot");
        let b = slots.slot_for("conv-b").expect("a slot");
        assert_ne!(a, b, "a second conversation does not share the first one's slot");
        let mut grouped = 0;
        let mut distinct = 0;
        for _ in 0..5 {
            if slots.slot_for("conv-a") == Some(a) {
                grouped += 1;
            }
            if slots.slot_for("conv-b") == Some(b) {
                distinct += 1;
            }
        }
        assert_eq!((grouped, distinct), (5, 5), "both keep their own slot across rounds");
        assert!(slots.report().grouping_rate.unwrap_or_default() > 0.0);
    }

    #[test]
    fn a_third_conversation_on_two_slots_still_gets_a_slot() {
        let slots = router(2);
        let _ = slots.slot_for("conv-a");
        let _ = slots.slot_for("conv-b");
        // Both are held: a collision costs a prefix, a rejection would cost
        // the request, so there is always an answer and it is in range.
        let third = slots.slot_for("conv-c").expect("a slot");
        assert!(third < 2, "{third}");
        assert_eq!(slots.slot_for("conv-c"), Some(third), "and it is stable");
    }

    #[test]
    fn a_released_slot_is_handed_to_the_next_conversation() {
        let slots = router(1);
        assert_eq!(slots.slot_for("conv-a"), Some(0));
        assert!(slots.release("conv-a"));
        assert_eq!(slots.slot_for("conv-b"), Some(0));
    }

    #[test]
    fn the_in_flight_count_rises_and_falls() {
        let slots = router(1);
        assert_eq!(slots.in_flight(), 0, "a fresh pool has nothing in flight");
        slots.begin();
        slots.begin();
        assert_eq!(slots.in_flight(), 2, "two streams are two");
        slots.end();
        assert_eq!(slots.in_flight(), 1, "and G16 waits on the ones still open");
        slots.end();
        assert_eq!(slots.in_flight(), 0);
    }
}
