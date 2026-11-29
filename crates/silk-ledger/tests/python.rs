// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Ledgers Python Silk wrote, opened by Rust (the M-S2 gate).
//!
//! `python/record.py` ran Python's `TaskLedger`, `HistoryLedger` and cost
//! ledger into `python/fixture/` and saved what Python itself reads back to
//! `expected.json`. Rust must read the same plan (now and as of a recorded
//! instant), revision log, run, turns, compactions, traversals, recall and
//! spend, and then keep writing to Python's files without breaking them.

use std::path::Path;

use serde_json::{json, Value as J};
use silk_ledger::history::KIND_TURN;
use silk_ledger::{Commit, CostLedger, HistoryLedger, LedgerKind, LedgerRegistry, TaskLedger};

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap().flatten() {
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn fixture() -> (tempfile::TempDir, J) {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("python").join("fixture");
    let expected: J =
        serde_json::from_str(&std::fs::read_to_string(src.join("expected.json")).expect("run record.py"))
            .unwrap();
    let dir = tempfile::tempdir().unwrap();
    copy_dir(&src, dir.path());
    (dir, expected)
}

fn objects(v: Vec<serde_json::Map<String, J>>) -> J {
    J::Array(v.into_iter().map(J::Object).collect())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rust_reads_a_python_task_ledger_and_keeps_writing_it() {
    let (dir, want) = fixture();
    let reg = LedgerRegistry::new();
    let path = LedgerKind::Tasks.path_in(dir.path());
    let tasks = TaskLedger::open_at(&reg, &path).await.unwrap();

    let plan = tasks.load(None).await.unwrap().expect("Python's plan");
    assert_eq!(serde_json::to_value(&plan).unwrap(), want["plan"]);
    let then = tasks.load(Some(want["checkpoint"].as_str().unwrap())).await.unwrap().unwrap();
    assert_eq!(serde_json::to_value(&then).unwrap(), want["plan_at_checkpoint"]);
    assert_eq!(J::Array(tasks.history(None).await.unwrap()), want["history"]);

    // Python's decisions hold in Rust: alice's claim and completion stand.
    let c = tasks.claim_task("t1", "mallory", None).await.unwrap();
    assert_eq!(c.conflict().map(|c| c.reason.as_str()), Some("task 't1' is claimed by alice"));
    let c = tasks.add_task("emit", Some("t2"), "", "rust", None, "after parsing").await.unwrap();
    let Commit::Applied(after) = c else { panic!("{c:?}") };
    assert_eq!(after.task("t4").unwrap().parent.as_deref(), Some("t2"));
    assert_eq!(after.revision, plan.revision + 1);
    drop(tasks);
    reg.close_all().await.unwrap();

    // Cold again: Python's history plus Rust's one entry, in one log.
    let tasks = TaskLedger::open_at(&reg, &path).await.unwrap();
    let hist = tasks.history(None).await.unwrap();
    assert_eq!(hist.len(), want["history"].as_array().unwrap().len() + 1);
    assert_eq!(hist[0]["op"], json!("task_add"));
    assert_eq!(&hist[1..], want["history"].as_array().unwrap().as_slice());
    drop(tasks);
    reg.close_all().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rust_reads_a_python_history_ledger_and_recalls_from_it() {
    let (dir, want) = fixture();
    let reg = LedgerRegistry::new();
    let h = HistoryLedger::open_at(&reg, LedgerKind::History.path_in(dir.path())).await.unwrap();

    assert_eq!(h.run("r1").await.unwrap().map(J::Object), Some(want["run"].clone()));
    assert_eq!(objects(h.turns("r1", true, None).await.unwrap()), want["turns"]);
    assert_eq!(objects(h.turns("r1", false, None).await.unwrap()), want["turns_seen"]);
    assert_eq!(objects(h.compactions("r1").await.unwrap()), want["compactions"]);
    assert_eq!(json!(h.touched("r1").await.unwrap()), want["touched"]);
    assert_eq!(json!(h.used("r1").await.unwrap()), want["used"]);
    let ids: Vec<String> =
        h.recall("tokenizer unicode", 10, &[KIND_TURN]).await.unwrap().into_iter().map(|h| h.id).collect();
    assert_eq!(json!(ids), want["recall"]);

    // A Rust turn on Python's run: the run counts it and reuses the edges.
    h.record_turn("r1", 3, "assistant", "rust was here", &["read".into()], &["src/lex.rs".into()], None)
        .await
        .unwrap();
    assert_eq!(h.run("r1").await.unwrap().unwrap()["turns"], json!(4));
    assert_eq!(json!(h.used("r1").await.unwrap()), want["used"]);
    drop(h);
    reg.close_all().await.unwrap();
}

/// The other direction, by hand: write ledgers for Python to open.
/// `SILK_LEDGER_OUT=<dir> cargo test -p silk-ledger --test python -- --ignored`,
/// then load `<dir>` with Python's `TaskLedger` and `HistoryLedger`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "writes to SILK_LEDGER_OUT for a Python check"]
async fn rust_writes_ledgers_for_python() {
    let out = std::path::PathBuf::from(std::env::var("SILK_LEDGER_OUT").expect("set SILK_LEDGER_OUT"));
    let reg = LedgerRegistry::new();
    let tasks = TaskLedger::open_at(&reg, LedgerKind::Tasks.path_in(&out)).await.unwrap();
    tasks
        .start(
            "written by rust",
            &["python reads it".into()],
            &[silk_ledger::TaskSpec::new("one")],
            "rust",
            None,
        )
        .await
        .unwrap();
    tasks.claim_task("t1", "rust", None).await.unwrap();
    tasks.rescope_task("t1", Some("one, renamed"), "blocked", "rust", None, "because").await.unwrap();
    let h = HistoryLedger::open_at(&reg, LedgerKind::History.path_in(&out)).await.unwrap();
    h.start_run("rr", "rust", "s", "a rust run", None).await.unwrap();
    h.record_turn("rr", 0, "user", "hello from rust", &["read".into()], &["a/b.rs".into()], None)
        .await
        .unwrap();
    drop((tasks, h));
    reg.close_all().await.unwrap();
}

#[test]
fn rust_reads_python_spend() {
    let (dir, want) = fixture();
    let ledger = CostLedger::at(dir.path().join("spend.jsonl"));
    assert_eq!(objects(ledger.read_lines()), want["spend"]);
    assert_eq!(ledger.summarize(None), want["summary"]);
}
