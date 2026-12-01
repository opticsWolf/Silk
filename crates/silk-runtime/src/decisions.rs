// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Every open decision in the process (SILK_RUST_PLAN §4.2 `DecisionRegistry`,
//! §6.10 D59, D36/D38).
//!
//! A run asks through a [`DecisionScope`](silk_core::DecisionScope), which asks
//! its [`Answerer`](silk_core::Answerer). When that answerer is this registry,
//! the question becomes a [`DecisionTicket`] the UI can list, answer, and
//! forget — the `DecisionInboxDock` of D59 is a view of [`list`](DecisionRegistry::list).
//!
//! ```text
//! run ─► DecisionScope::ask ─► DecisionRegistry::answer(open)
//!                                    │        ▲
//!              DecisionTicket ◄──────┘        │ answer(id, decision)
//!                  │                         │
//!                  └─► watch: the answer, or a deny when it is cancelled
//! ```
//!
//! The rule the shape exists for is D36/D38: **every way of not getting an
//! answer is a deny**. No answerer, a stopped run, a [`cancel_run`], a
//! [`deny_all`](DecisionRegistry::deny_all) at teardown, or the registry itself
//! going away all end in `Deny`, and every waiter reads the same value, because
//! the answer is committed once in a `watch` cell rather than raced through a
//! lock.
//!
//! The registry never holds a lock across an `.await` (§4.2): the map guard is
//! taken, the cell written, the guard dropped, and only then is anyone woken.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use silk_core::decision::{Answerer, Decision, DecisionRequest};
use tokio::sync::watch;

/// Who answers when the inbox does (§6.10: `decision.response`'s `actor`).
const INBOX_ACTOR: &str = "decision-inbox";

struct Slot {
    request: DecisionRequest,
    answer: watch::Sender<Option<Decision>>,
}

/// The registry: cheap to clone, one per process (§4.2).
#[derive(Clone, Default)]
pub struct DecisionRegistry {
    inner: Arc<Inner>,
}

#[derive(Default)]
struct Inner {
    open: Mutex<BTreeMap<String, Arc<Slot>>>,
    /// Ticks whenever the open set changes, so a dock repaints on the change
    /// rather than on a timer.
    changes: watch::Sender<u64>,
}

impl std::fmt::Debug for DecisionRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecisionRegistry").field("open", &self.len()).finish_non_exhaustive()
    }
}

/// One open question and its answer cell.
///
/// It holds the *request* and the receiver, never the sender: the sender lives
/// in the registry, so when the registry goes away the ticket reads that as an
/// unanswered question — a deny (D36), not a hang.
pub struct DecisionTicket {
    request: DecisionRequest,
    rx: watch::Receiver<Option<Decision>>,
}

impl std::fmt::Debug for DecisionTicket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecisionTicket").field("id", &self.id()).finish_non_exhaustive()
    }
}

impl DecisionTicket {
    pub fn id(&self) -> &str {
        &self.request.id
    }

    pub fn request(&self) -> &DecisionRequest {
        &self.request
    }

    /// The answer, when one has been committed. Never blocks.
    pub fn answered(&self) -> Option<Decision> {
        self.rx.borrow().clone()
    }

    /// Wait for the answer (D36: anything that is not a yes is a deny).
    pub async fn wait(mut self) -> Decision {
        loop {
            if let Some(decision) = self.rx.borrow_and_update().clone() {
                return decision;
            }
            if self.rx.changed().await.is_err() {
                // The registry is gone without answering: deny, as D36 says.
                return Decision::deny("the decision went away without an answer");
            }
        }
    }
}

impl DecisionRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    fn map(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, Arc<Slot>>> {
        self.inner.open.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Register a question and hand back the ticket (§4.2: `open(req) ->
    /// DecisionTicket`). The caller — normally [`Answerer::answer`] — waits on
    /// it; the UI lists it.
    pub fn open(&self, request: DecisionRequest) -> DecisionTicket {
        let (answer, rx) = watch::channel(None);
        let slot = Arc::new(Slot { request: request.clone(), answer });
        {
            let mut open = self.map();
            // Ids come from `DecisionScope::next_id`, so a repeated one means a
            // caller reused an id: the newer question wins and the older ticket
            // denies when its cell has no sender left.
            open.insert(slot.request.id.clone(), slot);
        }
        self.changed();
        DecisionTicket { request, rx }
    }

    /// Answer one, by id (D48: the strip, the inbox, or a test). Returns
    /// whether that id was open.
    pub fn answer(&self, id: &str, decision: Decision) -> bool {
        let slot = self.map().remove(id);
        let Some(slot) = slot else {
            return false;
        };
        // Committed before the sender drops, so a waiter that was already awake
        // reads the value rather than a closed channel.
        slot.answer.send_replace(Some(decision));
        self.changed();
        true
    }

    /// Every open question, oldest first, as the dock shows them.
    pub fn list(&self) -> Vec<DecisionRequest> {
        let mut rows: Vec<(String, DecisionRequest)> = self
            .map()
            .values()
            .filter(|slot| slot.answer.borrow().is_none())
            .map(|slot| (slot.request.id.clone(), slot.request.clone()))
            .collect();
        rows.sort_by(|left, right| left.0.cmp(&right.0));
        rows.into_iter().map(|(_, request)| request).collect()
    }

    /// D59: change notification for the inbox.
    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.inner.changes.subscribe()
    }

    pub fn len(&self) -> usize {
        self.map().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// D36/D38, §4.4: a run was cancelled, so every question it asked is a
    /// deny. Returns how many were answered.
    pub fn cancel_run(&self, run_id: &str) -> usize {
        self.cancel_where(|request| request.run_id == run_id, &format!("the run {run_id} was cancelled"))
    }

    /// §4.1 step 2: the process is going away, so nothing stays open.
    pub fn deny_all(&self, reason: &str) -> usize {
        self.cancel_where(|_| true, reason)
    }

    fn cancel_where(&self, which: impl Fn(&DecisionRequest) -> bool, reason: &str) -> usize {
        let ids: Vec<String> = {
            let open = self.map();
            open.values().filter(|slot| which(&slot.request)).map(|slot| slot.request.id.clone()).collect()
        };
        let mut denied = 0;
        for id in ids {
            if self.answer(&id, Decision::deny(reason)) {
                denied += 1;
            }
        }
        denied
    }

    fn changed(&self) {
        self.inner.changes.send_modify(|n| *n += 1);
    }
}

/// The registry *is* the inbox's answerer: a run that is wired to it asks a
/// question the UI can see, and gets the answer the UI gives (§6.10 D48).
#[async_trait]
impl Answerer for DecisionRegistry {
    async fn answer(&self, request: &DecisionRequest) -> Decision {
        self.open(request.clone()).wait().await
    }

    fn actor(&self) -> String {
        INBOX_ACTOR.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use silk_core::toolbox::Floor;

    fn ask(id: &str, run: &str, tool: &str) -> DecisionRequest {
        DecisionRequest {
            id: id.into(),
            run_id: run.into(),
            chain: vec!["worker-1".into()],
            tool: tool.into(),
            call_id: "call-1".into(),
            args_preview: "{}".into(),
            floor: Floor::Mutating,
            reason: String::new(),
        }
    }

    #[tokio::test]
    async fn an_answer_wakes_the_waiter_with_it() {
        let registry = DecisionRegistry::new();
        let ticket = registry.open(ask("d1", "run-1", "write_file"));
        assert_eq!(ticket.id(), "d1");
        assert_eq!(registry.list().len(), 1, "the inbox lists it while it is open");
        assert!(registry.answer("d1", Decision::AllowOnce));
        assert_eq!(ticket.wait().await, Decision::AllowOnce);
        assert!(registry.is_empty(), "an answered decision is not open");
        assert!(!registry.answer("d1", Decision::AllowOnce), "answering it twice does nothing");
    }

    #[tokio::test]
    async fn cancel_run_denies_only_that_runs_decisions() {
        let registry = DecisionRegistry::new();
        let mine = registry.open(ask("d1", "run-1", "write_file"));
        let theirs = registry.open(ask("d2", "run-2", "write_file"));
        assert_eq!(registry.cancel_run("run-1"), 1);
        match mine.wait().await {
            Decision::Deny { reason } => assert!(reason.unwrap_or_default().contains("run-1")),
            other => panic!("a cancelled run denies: {other:?}"),
        }
        assert_eq!(registry.list().len(), 1, "the other run's question is still open");
        assert!(registry.answer("d2", Decision::AllowRun));
        assert_eq!(theirs.wait().await, Decision::AllowRun);
    }

    #[tokio::test]
    async fn a_ticket_with_no_registry_left_denies_instead_of_hanging() {
        let ticket = {
            let registry = DecisionRegistry::new();
            registry.open(ask("d1", "run-1", "write_file"))
        };
        match ticket.wait().await {
            Decision::Deny { .. } => {}
            other => panic!("D36: no answerer means deny, not {other:?}"),
        }
    }

    #[tokio::test]
    async fn the_registry_is_the_inbox_answerer() {
        let registry = DecisionRegistry::new();
        let answering = registry.clone();
        tokio::spawn(async move {
            loop {
                let open = answering.list();
                if let Some(request) = open.first() {
                    answering.answer(&request.id, Decision::AllowAlways);
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        });
        let decision = Answerer::answer(&registry, &ask("d1", "run-1", "write_file")).await;
        assert_eq!(decision, Decision::AllowAlways);
        assert_eq!(Answerer::actor(&registry), "decision-inbox");
    }

    #[tokio::test]
    async fn the_open_set_is_watched_and_ordered() {
        let registry = DecisionRegistry::new();
        let mut changes = registry.subscribe();
        let before = *changes.borrow_and_update();
        registry.open(ask("d2", "run-1", "write_file"));
        changes.changed().await.expect("a change was sent");
        assert!(*changes.borrow() > before);
        registry.open(ask("d1", "run-1", "read_file"));
        let ids: Vec<String> = registry.list().into_iter().map(|request| request.id).collect();
        assert_eq!(ids, vec!["d1".to_string(), "d2".to_string()], "oldest first, by id");
    }
}
