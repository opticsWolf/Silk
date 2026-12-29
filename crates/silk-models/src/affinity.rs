// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Which conversation holds which slot (SILK_RUST_PLAN §10.3, D47/D91,
//! Python `session_affinity.py`).
//!
//! One `llama-server` with `--parallel N` holds N resident contexts. A
//! conversation that keeps its slot keeps its prefix: the prompt it sent
//! last round is still the one the KV cache can match against, so the next
//! round re-prefills almost nothing. A conversation that loses its slot
//! re-prefills everything past the shared system prompt -- measured at 74.8%
//! reuse alone against 0.4% when two conversations alternate
//! (`docs/prefix_reuse_measurement.md`), which is D47's whole argument.
//!
//! So: a conversation is bound to a slot, the binding is remembered, and
//! the requests carry `id_slot` with it. The map is small (one entry per
//! live conversation) and ordered by last use.
//!
//! **The hold is priced** (D91). A bound slot blocks another conversation,
//! so a conversation that has gone quiet must give its slot up: an entry
//! older than `hold` is dropped and the slot becomes available again.
//! Python's pool had no slot map -- it serialised the whole server by
//! session instead -- so `hold` is Silk's number, defaulted to five
//! minutes, and a reload or eject clears the map outright.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use serde::Serialize;

/// How long a quiet conversation keeps its slot. Five minutes: long enough
/// for a person to read an answer and type again, short enough that an
/// abandoned graph does not own the card.
pub const DEFAULT_AFFINITY_HOLD: Duration = Duration::from_secs(300);

/// The bindings, oldest first.
#[derive(Debug)]
pub struct SessionAffinity {
    slots: u32,
    hold: Duration,
    /// conversation -> (slot, last used)
    bindings: BTreeMap<String, (u32, Instant)>,
    /// Requests granted, and how many kept a slot they already had: the
    /// grouping rate is the one number that says whether this is working.
    grants: u64,
    grouped: u64,
    /// Bindings dropped for being idle.
    expired: u64,
}

impl SessionAffinity {
    pub fn new(slots: u32, hold: Duration) -> Self {
        SessionAffinity {
            slots: slots.max(1),
            hold,
            bindings: BTreeMap::new(),
            grants: 0,
            grouped: 0,
            expired: 0,
        }
    }

    pub fn slots(&self) -> u32 {
        self.slots
    }

    pub fn hold(&self) -> Duration {
        self.hold
    }

    /// Drop bindings that have been idle longer than the hold, then say
    /// which slot `conversation` should ask for.
    ///
    /// A conversation that had a slot keeps it. A new one takes a slot that
    /// no live conversation holds, preferring the one that has been idle
    /// longest; when all are held it is given one by a stable hash, because
    /// a collision costs a prefix and a rejection would cost the request.
    pub fn acquire_at(&mut self, conversation: &str, now: Instant) -> Option<u32> {
        self.expire_at(now);
        let conversation = normalize(conversation);
        self.grants += 1;
        if let Some((slot, last)) = self.bindings.get_mut(&conversation) {
            *last = now;
            self.grouped += 1;
            return Some(*slot);
        }
        let mut used: Vec<u32> = self.bindings.values().map(|(slot, _)| *slot).collect();
        used.sort_unstable();
        used.dedup();
        let free = (0..self.slots).find(|slot| !used.contains(slot));
        let slot = free.unwrap_or_else(|| stable_slot(&conversation, self.slots));
        self.bindings.insert(conversation, (slot, now));
        Some(slot)
    }

    /// [`acquire_at`](Self::acquire_at) at the current moment.
    pub fn acquire(&mut self, conversation: &str) -> Option<u32> {
        self.acquire_at(conversation, Instant::now())
    }

    /// Drop a conversation's binding: *Clear context*, an eject, or a run
    /// that ended for good (G17).
    pub fn forget(&mut self, conversation: &str) -> bool {
        self.bindings.remove(&normalize(conversation)).is_some()
    }

    pub fn clear(&mut self) {
        self.bindings.clear();
    }

    fn expire_at(&mut self, now: Instant) {
        let hold = self.hold;
        let before = self.bindings.len();
        self.bindings.retain(|_, (_, last)| now.saturating_duration_since(*last) < hold);
        self.expired += (before - self.bindings.len()) as u64;
    }

    pub fn expire(&mut self) {
        self.expire_at(Instant::now());
    }

    pub fn bound(&self) -> usize {
        self.bindings.len()
    }

    /// Which slot a conversation holds, without granting one.
    pub fn slot_of(&self, conversation: &str) -> Option<u32> {
        self.bindings.get(&normalize(conversation)).map(|(slot, _)| *slot)
    }

    pub fn report(&self) -> AffinityReport {
        AffinityReport {
            slots: self.slots,
            bound: self.bindings.len() as u32,
            grants: self.grants,
            grouped: self.grouped,
            expired: self.expired,
            hold_s: self.hold.as_secs_f64(),
            grouping_rate: (self.grants > 0).then_some(self.grouped as f64 / self.grants as f64),
        }
    }

    pub fn reset_stats(&mut self) {
        self.grants = 0;
        self.grouped = 0;
        self.expired = 0;
    }
}

fn normalize(conversation: &str) -> String {
    let text = conversation.trim();
    if text.is_empty() {
        "default".into()
    } else {
        text.to_string()
    }
}

/// A stable slot for a conversation when every slot is held: the same
/// conversation lands on the same slot across processes, so a restarted
/// Silk still reuses what it can.
fn stable_slot(conversation: &str, slots: u32) -> u32 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in conversation.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    (hash % slots.max(1) as u64) as u32
}

/// What the pool monitor shows (D47).
///
/// `Serialize` because it is published: `PoolStatus` is the `pool_info` wire,
/// and a person reading that map has to see the same numbers the monitor's
/// status lines are built from.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct AffinityReport {
    pub slots: u32,
    pub bound: u32,
    pub grants: u64,
    pub grouped: u64,
    pub expired: u64,
    pub hold_s: f64,
    /// `None` before there is anything to divide, never zero: the same rule
    /// the prefix meter follows.
    pub grouping_rate: Option<f64>,
}

impl AffinityReport {
    /// The report as a person reads it.
    pub fn describe(&self) -> String {
        if self.grants == 0 {
            return format!("Session affinity: {} slot(s), no requests yet.", self.slots);
        }
        match self.grouping_rate {
            Some(rate) => format!(
                "Session affinity: {}/{} slot(s), grouped {}%, {} idle expiry(ies), hold {} s",
                self.bound,
                self.slots,
                (rate * 100.0).round() as u64,
                self.expired,
                self.hold_s.round() as u64
            ),
            None => format!("Session affinity: {}/{} slot(s)", self.bound, self.slots),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conversation_keeps_its_slot() {
        let mut affinity = SessionAffinity::new(4, DEFAULT_AFFINITY_HOLD);
        let first = affinity.acquire("conv-a").unwrap();
        assert_eq!(affinity.acquire("conv-a").unwrap(), first);
        assert_eq!(affinity.report().grouped, 1);
        assert_eq!(affinity.report().grouping_rate, Some(0.5));
    }

    #[test]
    fn two_conversations_take_different_slots() {
        let mut affinity = SessionAffinity::new(4, DEFAULT_AFFINITY_HOLD);
        let a = affinity.acquire("a").unwrap();
        let b = affinity.acquire("b").unwrap();
        assert_ne!(a, b);
        assert_eq!(affinity.bound(), 2);
    }

    #[test]
    fn a_quiet_conversation_loses_its_slot() {
        let mut affinity = SessionAffinity::new(2, Duration::from_secs(60));
        let start = Instant::now();
        let _ = affinity.acquire_at("a", start);
        let _ = affinity.acquire_at("b", start);
        assert_eq!(affinity.report().bound, 2);
        // A minute and a second later both are idle again.
        let later = start + Duration::from_secs(61);
        affinity.expire_at(later);
        assert_eq!(affinity.report().bound, 0);
        assert_eq!(affinity.report().expired, 2);
        // And the next conversation gets slot 0 rather than the hash.
        assert_eq!(affinity.acquire_at("c", later), Some(0));
    }

    #[test]
    fn a_full_map_hands_out_a_stable_slot_rather_than_nothing() {
        let mut affinity = SessionAffinity::new(2, DEFAULT_AFFINITY_HOLD);
        assert_eq!(affinity.acquire("a"), Some(0));
        assert_eq!(affinity.acquire("b"), Some(1));
        let third = affinity.acquire("c").unwrap();
        assert!(third < 2);
        assert_eq!(third, stable_slot("c", 2));
        assert_eq!(affinity.acquire("c"), Some(third));
    }

    #[test]
    fn clearing_a_conversation_frees_its_slot() {
        let mut affinity = SessionAffinity::new(1, DEFAULT_AFFINITY_HOLD);
        affinity.acquire("a");
        assert_eq!(affinity.bound(), 1);
        assert!(affinity.forget("a"));
        assert_eq!(affinity.bound(), 0);
        assert!(!affinity.forget("a"));
        assert_eq!(affinity.slot_of("a"), None);
    }

    #[test]
    fn an_empty_session_id_is_the_default_conversation() {
        let mut affinity = SessionAffinity::new(2, DEFAULT_AFFINITY_HOLD);
        let slot = affinity.acquire("  ").unwrap();
        assert_eq!(affinity.slot_of("default"), Some(slot));
    }

    #[test]
    fn the_report_reads_plainly() {
        let mut affinity = SessionAffinity::new(2, Duration::from_secs(300));
        assert!(affinity.report().describe().contains("no requests yet"));
        affinity.acquire("a");
        affinity.acquire("a");
        let text = affinity.report().describe();
        assert!(text.contains("grouped 50%"), "{text}");
        assert!(text.contains("hold 300 s"), "{text}");
    }
}
