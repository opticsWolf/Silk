// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The ledgers' behaviour, one store at a time.

use serde_json::{json, Map, Value as J};
use silk_ledger::history::KIND_TURN;
use silk_ledger::{
    Commit, CostLedger, HistoryLedger, LedgerError, LedgerKind, LedgerRegistry, RunInfo, RunSink, Spend,
    SpillWriter, TaskLedger, TaskSpec,
};

fn reason(c: &Commit) -> String {
    c.conflict().map(|c| c.reason.clone()).unwrap_or_else(|| format!("not a conflict: {c:?}"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_plan_starts_changes_and_remembers_every_revision() {
    let dir = tempfile::tempdir().unwrap();
    let reg = LedgerRegistry::new();
    let ledger = TaskLedger::open_at(&reg, LedgerKind::Tasks.path_in(dir.path())).await.unwrap();

    assert!(ledger.load(None).await.unwrap().is_none());
    let plan = ledger
        .start(
            "ship the lexer",
            &["tests pass".into()],
            &[
                TaskSpec::new("tokenize"),
                TaskSpec { title: "  ".into(), parent: Some("t1".into()), note: "n".into() },
            ],
            "agent",
            Some("2026-11-29T10:00:00Z"),
        )
        .await
        .unwrap();
    assert_eq!(plan.revision, 2);
    assert_eq!(plan.tasks.len(), 2);
    assert_eq!(plan.tasks[1].title, "t2", "an empty title falls back to the id");
    assert_eq!(plan.tasks[1].parent.as_deref(), Some("t1"));
    assert_eq!(plan.tasks[0].origin, "initial");

    let again = ledger.start("again", &[], &[], "agent", None).await;
    assert!(matches!(again, Err(LedgerError::Invalid(m)) if m.starts_with("A plan already exists")));

    let c = ledger.add_task("parse", Some("t9"), "", "agent", None, "why").await.unwrap();
    assert_eq!(reason(&c), "parent task 't9' does not exist");
    assert_eq!(c.conflict().unwrap().current_revision, 2);

    let c = ledger.add_task("parse", None, "", "agent", None, "needed").await.unwrap();
    let p = c.plan().unwrap();
    assert_eq!(p.revision, 3);
    assert_eq!(p.task("t3").unwrap().order, 2);

    for (status, want) in [
        ("done", "use task_complete to mark a task done (it requires a rationale)"),
        ("dropped", "use task_rescope to drop a task (it requires a rationale)"),
        ("weird", "invalid status 'weird'"),
    ] {
        let c = ledger.update_task("t1", Some(status), None, None, "agent", None).await.unwrap();
        assert_eq!(reason(&c), want);
    }
    let c = ledger.update_task("t1", None, None, None, "agent", None).await.unwrap();
    assert_eq!(reason(&c), "nothing to update");
    let c = ledger
        .update_task("t1", Some("in_progress"), Some("tokenize all"), None, "agent", None)
        .await
        .unwrap();
    assert_eq!(c.plan().unwrap().task("t1").unwrap().title, "tokenize all");

    let c = ledger.claim_task("t1", "alice", None).await.unwrap();
    assert_eq!(c.plan().unwrap().task("t1").unwrap().claimed_by.as_deref(), Some("alice"));
    assert!(
        ledger.claim_task("t1", "alice", None).await.unwrap().plan().is_some(),
        "a re-claim is idempotent"
    );
    assert_eq!(reason(&ledger.claim_task("t1", "bob", None).await.unwrap()), "task 't1' is claimed by alice");

    let c = ledger.complete_task("t1", "alice", None, "done it").await.unwrap();
    assert_eq!(c.plan().unwrap().task("t1").unwrap().status, "done");
    assert_eq!(
        reason(&ledger.complete_task("t1", "bob", None, "x").await.unwrap()),
        "task 't1' is already done (by alice)"
    );

    let c = ledger.rescope_task("t2", None, "dropped", "agent", None, "not needed").await.unwrap();
    let p = c.plan().unwrap();
    assert_eq!(p.deviations.last().unwrap().kind, "drop_task");
    assert_eq!(p.deviations.last().unwrap().rationale, "not needed");
    assert_eq!(
        reason(&ledger.rescope_task("t2", None, "dropped", "agent", None, "x").await.unwrap()),
        "task 't2' is already dropped"
    );
    assert_eq!(
        reason(&ledger.complete_task("t2", "a", None, "x").await.unwrap()),
        "task 't2' was dropped; cannot complete"
    );

    assert_eq!(
        reason(&ledger.revise_goal(None, None, None, "agent", None, "x").await.unwrap()),
        "goal_revise changed nothing"
    );
    let c = ledger
        .revise_goal(Some("ship the parser"), Some(&["fast".into()]), None, "agent", None, "scope")
        .await
        .unwrap();
    let p = c.plan().unwrap();
    assert_eq!(p.goal.text, "ship the parser");
    assert_eq!(p.goal.original_text, "ship the lexer");
    assert!(p.goal.revised);
    assert_eq!(p.goal.acceptance, vec!["tests pass".to_string(), "fast".into()]);
    assert_eq!(p.deviations.last().unwrap().kind, "revise_goal");

    let hist = ledger.history(None).await.unwrap();
    let ops: Vec<&str> = hist.iter().map(|h| h["op"].as_str().unwrap()).collect();
    assert_eq!(
        ops,
        [
            "goal_revise",
            "task_rescope",
            "task_complete",
            "task_claim",
            "task_claim",
            "task_update",
            "task_add",
            "plan_start"
        ]
    );
    let revs: Vec<i64> = hist.iter().map(|h| h["revision"].as_i64().unwrap()).collect();
    assert_eq!(revs, (1..=8).rev().collect::<Vec<_>>(), "a revision is its place in the log");
    assert_eq!(ledger.history(Some(2)).await.unwrap().len(), 2);

    drop(ledger);
    assert_eq!(reg.close_all().await.unwrap(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn load_as_of_reads_the_plan_as_it_stood() {
    let dir = tempfile::tempdir().unwrap();
    let reg = LedgerRegistry::new();
    let ledger = TaskLedger::open_at(&reg, LedgerKind::Tasks.path_in(dir.path())).await.unwrap();
    ledger.start("g", &[], &[TaskSpec::new("a")], "agent", None).await.unwrap();
    let then = silk_ledger::store::now(ledger.handle().db());
    ledger.update_task("t1", Some("blocked"), None, None, "agent", None).await.unwrap();
    ledger.add_task("b", None, "", "agent", None, "r").await.unwrap();

    let now = ledger.load(None).await.unwrap().unwrap();
    assert_eq!(now.tasks.len(), 2);
    assert_eq!(now.task("t1").unwrap().status, "blocked");
    let past = ledger.load(Some(&then)).await.unwrap().unwrap();
    assert_eq!(past.tasks.len(), 1);
    assert_eq!(past.task("t1").unwrap().status, "pending");
    assert_eq!(past.revision, 1);
    drop(ledger);
    reg.close_all().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_registry_shares_one_handle_and_refuses_the_wrong_kind() {
    let dir = tempfile::tempdir().unwrap();
    let reg = LedgerRegistry::new();
    let path = dir.path().join("history.macrame");
    let a = reg.acquire(&path, LedgerKind::History).await.unwrap();
    let spelled = dir.path().join(".").join("history.macrame");
    let b = reg.acquire(&spelled, LedgerKind::History).await.unwrap();
    assert!(std::sync::Arc::ptr_eq(&a, &b), "two spellings of one file are one handle");
    assert_eq!(a.refs(), 2);
    assert_eq!(reg.release(&path).await, 1);

    let wrong = reg.acquire(&path, LedgerKind::Tasks).await.unwrap_err();
    assert!(wrong.to_string().contains("is a history ledger, not a tasks ledger"), "{wrong}");

    assert!(matches!(reg.close(&path).await, Err(LedgerError::InUse { holders: 2, .. })));
    drop((a, b));
    assert!(reg.close(&path).await.unwrap());

    // Reopened cold, the stamp still says what the file is.
    let err = reg.acquire(&path, LedgerKind::Transcript).await.unwrap_err();
    assert!(err.to_string().contains("is a history ledger, not a transcript ledger"), "{err}");
    assert!(reg.is_empty().await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn history_keeps_runs_turns_and_compactions_and_recalls_them() {
    let dir = tempfile::tempdir().unwrap();
    let reg = LedgerRegistry::new();
    let h = HistoryLedger::open_at(&reg, LedgerKind::History.path_in(dir.path())).await.unwrap();
    h.start_run("r1", "coder", "s1", "fix the lexer", None).await.unwrap();
    h.record_turn("r1", 0, "user", "please fix the lexer bug", &[], &[], None).await.unwrap();
    h.record_turn(
        "r1",
        1,
        "assistant",
        "the tokenizer drops unicode",
        &["read".into()],
        &[r"src\lex.rs".into()],
        None,
    )
    .await
    .unwrap();
    h.record_turn(
        "r1",
        2,
        "assistant",
        "patched it",
        &["read".into(), "write".into()],
        &[r"src\lex.rs".into()],
        None,
    )
    .await
    .unwrap();
    h.compacted("r1", &[0, 1], 1, "squeeze", None).await.unwrap();
    h.finish_run("r1", "finished", "lexer fixed", None).await.unwrap();

    // A turn with no start_run still hangs on a run.
    h.record_turn("r2", 0, "user", "unrelated question", &[], &[], None).await.unwrap();

    let run = h.run("r1").await.unwrap().unwrap();
    assert_eq!(run["turns"], json!(3));
    assert_eq!(run["status"], json!("finished"));
    assert_eq!(h.turns("r1", true, None).await.unwrap().len(), 3);
    let seen = h.turns("r1", false, None).await.unwrap();
    assert_eq!(seen.iter().map(|t| t["index"].as_i64().unwrap()).collect::<Vec<_>>(), [2]);
    assert_eq!(h.compactions("r1").await.unwrap().len(), 1);
    let expect_file = if cfg!(windows) { "src/lex.rs" } else { r"src\lex.rs" };
    assert_eq!(h.touched("r1").await.unwrap(), [r"src\lex.rs"], "the path as given, keyed as {expect_file}");
    assert_eq!(h.used("r1").await.unwrap(), ["read", "write"]);
    assert_eq!(h.run("r2").await.unwrap().unwrap()["turns"], json!(1));

    let hits = h.recall("tokenizer unicode", 5, &[KIND_TURN]).await.unwrap();
    assert_eq!(hits.first().map(|h| h.id.as_str()), Some("turn:r1:1"));
    assert_eq!(hits[0].via, "keyword");
    assert_eq!(hits[0].role, "assistant");
    assert!(h.recall("   ", 5, &[KIND_TURN]).await.unwrap().is_empty());
    assert!(h.recall("NOT \"(", 5, &[]).await.is_ok(), "query syntax is a search, not an error");
    drop(h);
    reg.close_all().await.unwrap();
}

#[test]
fn the_cost_ledger_writes_only_a_bill_and_sums_it() {
    let dir = tempfile::tempdir().unwrap();
    let ledger = CostLedger::at(dir.path().join("spend.jsonl"));
    let run = RunInfo {
        run_id: "r1",
        agent: "coder",
        elapsed_s: 1.23456,
        outcome: "completed",
        ..Default::default()
    };
    let local = Spend { model: "llama".into(), backend: "local".into(), requests: 3, ..Default::default() };
    assert!(!ledger.record_run(std::slice::from_ref(&local), &run), "nothing priced, nothing written");
    assert!(!ledger.path().exists());

    let paid = Spend {
        model: "big".into(),
        backend: "api".into(),
        requests: 2,
        input_tokens: 100,
        output_tokens: 50,
        cost: Some(0.25),
    };
    assert!(ledger.record_run(&[paid.clone(), local.clone()], &run));
    assert!(ledger.record_run(&[paid], &run));
    let lines = ledger.read_lines();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["elapsed_s"], json!(1.235));
    assert!(lines[0]["ts"].as_str().unwrap().ends_with("+00:00"));

    let s = ledger.summarize(Some(7.0));
    assert_eq!(s["runs"], json!(2));
    assert_eq!(s["cost"], json!(0.5));
    assert_eq!(s["models"][0]["model"], json!("big"));
    assert_eq!(s["models"][1]["unpriced"], json!(true));

    std::fs::write(ledger.path(), "{\"cost\": 1}\n{torn\n").unwrap();
    assert_eq!(ledger.read_lines().len(), 1, "a torn line costs only itself");
}

#[test]
fn the_run_sink_keeps_shape_not_text_and_caps_itself() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = RunSink::new(dir.path()).max_lines(2);
    let ev = |t: &str| -> Map<String, J> {
        let J::Object(m) =
            json!({"type": t, "run_id": "abcdefghijk", "text": "secret", "tool_args": {"b": 1, "a": "x"}})
        else {
            unreachable!()
        };
        m
    };
    assert!(sink.write(&ev("text.delta")));
    assert!(sink.write(&ev("text.delta")));
    assert!(!sink.write(&ev("text.delta")), "the cap stops recording");
    let path = sink.path().unwrap().to_path_buf();
    assert!(path.file_name().unwrap().to_string_lossy().ends_with("-abcdefgh.jsonl"));
    drop(sink);
    let text = std::fs::read_to_string(path).unwrap();
    assert!(!text.contains("secret"));
    let first: J = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    assert_eq!(first["text_chars"], json!(6));
    assert_eq!(first["tool_args_keys"], json!(["a", "b"]));
    assert_eq!(text.lines().last().map(|l| l.contains("sink_truncated")), Some(true));
}

#[test]
fn spill_writes_large_results_and_sweeps_only_its_own_files() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = SpillWriter::new(dir.path());
    assert_eq!(w.spill("small", "delegate", "", 10, 3, 2), "small");
    let big = format!("{}{}", "h".repeat(50), "t".repeat(50));
    let p = w.spill(&big, "delegate", "worker 1", 10, 3, 2);
    assert!(
        p.starts_with("hhh\n\n[... 95 characters omitted. The complete result was written to `.silk/spill/"),
        "{p}"
    );
    assert!(p.ends_with("tt"));
    let file = w.written()[0].clone();
    assert!(file.file_name().unwrap().to_string_lossy().ends_with("-delegate-01-worker-1.md"));
    assert_eq!(std::fs::read_to_string(&file).unwrap(), big);

    let foreign = dir.path().join(".silk/spill/notes.md");
    std::fs::write(&foreign, "mine").unwrap();
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(30 * 86_400);
    let removed = silk_ledger::sweep(w.root(), ".silk/spill", 14, u64::MAX, Some(later));
    assert_eq!(removed, [file]);
    assert!(foreign.exists(), "a file the writer did not name is not swept");
}
