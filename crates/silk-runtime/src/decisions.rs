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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use async_trait::async_trait;
use silk_core::decision::{Answerer, Decision, DecisionRequest};
use tokio::sync::watch;

/// Who answers when the inbox does (§6.10: `decision.response`'s `actor`).
const INBOX_ACTOR: &str = "decision-inbox";

/// What a question that nobody is waiting on any more says it was.
const WITHDRAWN: &str = "the question was withdrawn before it was answered";

struct Slot {
    request: DecisionRequest,
    /// When it was asked, in this registry's own order. Ids are strings, so
    /// ordering by them puts `d10` before `d9` (D59's inbox is oldest first).
    opened: u64,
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
    /// Questions asked since this process began: the sequence the inbox is
    /// ordered by.
    asked: AtomicU64,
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
///
/// Dropping it withdraws the question. That is not bookkeeping: §6.10's
/// `DecisionScope::ask` races the answer against the run's stop and drops this
/// future when the run stops, so a ticket that outlived its asker would leave a
/// row in the inbox that no answer can ever reach.
pub struct DecisionTicket {
    request: DecisionRequest,
    rx: watch::Receiver<Option<Decision>>,
    /// Weak, so a ticket that outlives the registry does not keep it alive and
    /// still reads a deny (§4.2).
    registry: Weak<Inner>,
    opened: u64,
}

impl std::fmt::Debug for DecisionTicket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecisionTicket").field("id", &self.id()).finish_non_exhaustive()
    }
}

impl Drop for DecisionTicket {
    fn drop(&mut self) {
        let Some(inner) = self.registry.upgrade() else {
            return;
        };
        DecisionRegistry { inner }.withdraw(&self.request.id, self.opened);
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
    /// it; the UI lists it; dropping it takes it back out.
    pub fn open(&self, request: DecisionRequest) -> DecisionTicket {
        let (answer, rx) = watch::channel(None);
        let opened = self.inner.asked.fetch_add(1, Ordering::Relaxed);
        let slot = Arc::new(Slot { request: request.clone(), opened, answer });
        {
            let mut open = self.map();
            // Ids come from `DecisionScope::next_id`, so a repeated one means a
            // caller reused an id: the newer question wins and the older ticket
            // denies when its cell has no sender left.
            open.insert(slot.request.id.clone(), slot);
        }
        self.changed();
        DecisionTicket { request, rx, registry: Arc::downgrade(&self.inner), opened }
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

    /// Every open question, oldest first, as the dock shows them: by the
    /// sequence they were asked in, not by their ids (`d10` follows `d9`).
    pub fn list(&self) -> Vec<DecisionRequest> {
        let mut rows: Vec<(u64, DecisionRequest)> = self
            .map()
            .values()
            .filter(|slot| slot.answer.borrow().is_none())
            .map(|slot| (slot.opened, slot.request.clone()))
            .collect();
        rows.sort_by_key(|(opened, _)| *opened);
        rows.into_iter().map(|(_, request)| request).collect()
    }

    /// Take back a question the asker walked away from: committed as a deny
    /// first — the same answer every other way of not being answered gives
    /// (D36) — and then out of the inbox, so nothing unanswerable is listed.
    /// Returns whether this ticket was still the one open under that id.
    fn withdraw(&self, id: &str, opened: u64) -> bool {
        let slot = {
            let mut open = self.map();
            match open.get(id) {
                Some(slot) if slot.opened == opened => open.remove(id),
                // Answered, withdrawn, or replaced by a newer question under
                // the same id: not this ticket's to take back.
                _ => None,
            }
        };
        let Some(slot) = slot else {
            return false;
        };
        slot.answer.send_replace(Some(Decision::deny(WITHDRAWN)));
        self.changed();
        true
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
            risk: silk_core::toolbox::Risk::from_floor(Floor::Mutating),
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
        // The tickets are held: they are the askers, and dropping one withdraws
        // its question.
        let _two = registry.open(ask("d2", "run-1", "write_file"));
        changes.changed().await.expect("a change was sent");
        assert!(*changes.borrow() > before);
        let _one = registry.open(ask("d1", "run-1", "read_file"));
        let ids: Vec<String> = registry.list().into_iter().map(|request| request.id).collect();
        assert_eq!(ids, vec!["d2".to_string(), "d1".to_string()], "in the order they were asked");
    }

    #[tokio::test]
    async fn the_inbox_is_ordered_by_when_the_questions_were_asked() {
        let registry = DecisionRegistry::new();
        // Ids are `d<N>` from one process-wide counter, so ten questions in
        // produce `d10` beside `d9`: sorting them as strings puts the tenth
        // first, and a dock would show the newest question above the oldest.
        let _nine = registry.open(ask("d9", "run-1", "write_file"));
        let _ten = registry.open(ask("d10", "run-1", "read_file"));
        let ids: Vec<String> = registry.list().into_iter().map(|request| request.id).collect();
        assert_eq!(ids, vec!["d9".to_string(), "d10".to_string()], "asked order, not string order");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_stopped_runs_decision_leaves_the_inbox() {
        use silk_core::{DecisionScope, RunControl};

        let registry = DecisionRegistry::new();
        let run = RunControl::new("run-1");
        // Exactly what a run does: one scope wiring this registry as answerer,
        // and the scope racing the answer against that run's stop (§6.10).
        let scope = DecisionScope::new(Arc::new(registry.clone()));
        let asking = {
            let control = run.clone();
            tokio::spawn(async move { scope.ask(&ask("d1", "run-1", "write_file"), &control).await })
        };
        // Wait for the question to be open, then stop the run under it.
        let opened = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while registry.is_empty() {
                tokio::time::sleep(std::time::Duration::from_millis(2)).await;
            }
        })
        .await;
        assert!(opened.is_ok(), "the question reaches the inbox");
        run.request_stop(true);

        let decision = asking.await.expect("the asker did not panic");
        assert!(matches!(decision, Decision::Deny { .. }), "D36: a stop denies: {decision:?}");
        // The asker dropped its ticket, so nothing unanswerable is left behind.
        assert!(registry.is_empty(), "the inbox has no question nobody can answer");
        assert!(registry.list().is_empty());
        assert!(
            !registry.answer("d1", Decision::AllowOnce),
            "answering a withdrawn question is a no-op, not an AllowOnce"
        );
    }
}
