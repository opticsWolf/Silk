// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Eight threads on one ledger (the M-S2 gate; Python's
//! `test_only_one_agent_wins_a_contested_claim`).
//!
//! Each worker opens its own adapter, as each agent of a fan-out does; the
//! registry hands them one handle and one decision lock, so a contested
//! claim has exactly one winner and concurrent adds never share a number.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use silk_ledger::history::KIND_TURN;
use silk_ledger::{Commit, HistoryLedger, LedgerKind, LedgerRegistry, TaskLedger, TaskSpec};
use silk_okf::DaemonOptions;
use tokio::sync::Barrier;

const THREADS: usize = 8;

/// Alphabetic index words: the session server's keyword index tokenizes
/// words, not digit suffixes, so the recall test keeps its terms distinct
/// with letters.
fn word(n: usize) -> &'static str {
    ["nebula", "quartz", "saffron", "cobalt", "velvet", "willow", "zephyr", "canyon"][n]
}

fn registry() -> Arc<LedgerRegistry> {
    Arc::new(LedgerRegistry::with_options(DaemonOptions {
        idle_exit: Duration::from_secs(1),
        ..Default::default()
    }))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn only_one_of_eight_agents_wins_a_contested_claim() {
    let dir = tempfile::tempdir().unwrap();
    let reg = registry();
    let path = LedgerKind::Tasks.path_in(dir.path());
    TaskLedger::open_at(&reg, &path)
        .await
        .unwrap()
        .start("contest", &[], &[TaskSpec::new("the prize")], "agent", None)
        .await
        .unwrap();

    let gate = Arc::new(Barrier::new(THREADS));
    let mut workers = Vec::new();
    for i in 0..THREADS {
        let (reg, path, gate) = (reg.clone(), path.clone(), gate.clone());
        workers.push(tokio::spawn(async move {
            let ledger = TaskLedger::open_at(&reg, &path).await.unwrap();
            gate.wait().await;
            let actor = format!("agent-{i}");
            (actor.clone(), ledger.claim_task("t1", &actor, None).await.unwrap())
        }));
    }
    let mut winners = Vec::new();
    let mut losers = Vec::new();
    for w in workers {
        match w.await.unwrap() {
            (actor, Commit::Applied(_)) => winners.push(actor),
            (_, Commit::Conflict(c)) => losers.push(c.reason),
            (_, Commit::NoPlan) => panic!("the plan vanished"),
        }
    }
    assert_eq!(winners.len(), 1, "exactly one claim wins: {winners:?}");
    assert_eq!(losers.len(), THREADS - 1);
    let expected = format!("task 't1' is claimed by {}", winners[0]);
    assert!(losers.iter().all(|r| *r == expected), "{losers:?}");

    let ledger = TaskLedger::open_at(&reg, &path).await.unwrap();
    let plan = ledger.load(None).await.unwrap().unwrap();
    assert_eq!(plan.task("t1").unwrap().claimed_by.as_deref(), Some(winners[0].as_str()));
    assert_eq!(plan.revision, 2, "the refused claims wrote nothing");
    assert_eq!(ledger.history(None).await.unwrap().len(), 2);
    drop(ledger);
    reg.close_all().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn eight_agents_adding_at_once_never_share_a_number() {
    const EACH: usize = 5;
    let dir = tempfile::tempdir().unwrap();
    let reg = registry();
    let path = LedgerKind::Tasks.path_in(dir.path());
    TaskLedger::open_at(&reg, &path)
        .await
        .unwrap()
        .start("grow", &[], &[TaskSpec::new("seed")], "agent", None)
        .await
        .unwrap();

    let gate = Arc::new(Barrier::new(THREADS));
    let mut workers = Vec::new();
    for i in 0..THREADS {
        let (reg, path, gate) = (reg.clone(), path.clone(), gate.clone());
        workers.push(tokio::spawn(async move {
            let ledger = TaskLedger::open_at(&reg, &path).await.unwrap();
            gate.wait().await;
            for n in 0..EACH {
                let c = ledger
                    .add_task(&format!("w{i}-{n}"), Some("t1"), "", &format!("agent-{i}"), None, "split")
                    .await;
                assert!(matches!(c, Ok(Commit::Applied(_))), "{c:?}");
            }
        }));
    }
    for w in workers {
        w.await.unwrap();
    }

    let ledger = TaskLedger::open_at(&reg, &path).await.unwrap();
    let plan = ledger.load(None).await.unwrap().unwrap();
    let total = 1 + THREADS * EACH;
    assert_eq!(plan.tasks.len(), total);
    let ids: BTreeSet<String> = plan.tasks.iter().map(|t| t.id.clone()).collect();
    let want: BTreeSet<String> = (1..=total).map(|n| format!("t{n}")).collect();
    assert_eq!(ids, want, "one number per task, none skipped");
    let orders: BTreeSet<i64> = plan.tasks.iter().map(|t| t.order).collect();
    assert_eq!(orders.len(), total, "one order per task");
    assert_eq!(plan.revision, total as i64);
    let revs: Vec<i64> =
        ledger.history(None).await.unwrap().iter().map(|h| h["revision"].as_i64().unwrap()).collect();
    assert_eq!(revs, (1..=total as i64).rev().collect::<Vec<_>>(), "the log has no gaps and no repeats");
    drop(ledger);
    reg.close_all().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn eight_runs_record_into_one_history_at_once() {
    const TURNS: i64 = 6;
    let dir = tempfile::tempdir().unwrap();
    let reg = registry();
    let path = LedgerKind::History.path_in(dir.path());
    let gate = Arc::new(Barrier::new(THREADS));
    let mut workers = Vec::new();
    for i in 0..THREADS {
        let (reg, path, gate) = (reg.clone(), path.clone(), gate.clone());
        workers.push(tokio::spawn(async move {
            let h = HistoryLedger::open_at(&reg, &path).await.unwrap();
            gate.wait().await;
            let run = format!("run{i}");
            h.start_run(&run, &format!("agent-{i}"), "shared-session", "", None).await.unwrap();
            for t in 0..TURNS {
                let text = format!("worker {} turn {} common", word(i), word(t as usize));
                let text = if i == 3 && t == 4 { format!("{text} xylophone") } else { text };
                h.record_turn(&run, t, "assistant", &text, &["read".into()], &["src/shared.rs".into()], None)
                    .await
                    .unwrap();
            }
        }));
    }
    for w in workers {
        w.await.unwrap();
    }
    let h = HistoryLedger::open_at(&reg, &path).await.unwrap();
    for i in 0..THREADS {
        let run = format!("run{i}");
        assert_eq!(h.turns(&run, true, None).await.unwrap().len(), TURNS as usize, "{run}");
        assert_eq!(h.used(&run).await.unwrap(), ["read"]);
        assert_eq!(h.touched(&run).await.unwrap(), ["src/shared.rs"]);
    }
    let hits = h.recall("xylophone", 3, &[KIND_TURN]).await.unwrap();
    assert_eq!(hits.first().map(|h| h.id.as_str()), Some("turn:run3:4"));
    drop(h);
    reg.close_all().await.unwrap();
}
