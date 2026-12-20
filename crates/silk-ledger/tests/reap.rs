// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Opening a session database reaps runs left by dead Silk processes only;
//! live windows, other stores in this process, and owners of other shapes
//! keep running and keep their claims.

use std::collections::BTreeSet;
use std::time::Duration;

use serde_json::json;
use silk_ledger::SessionStore;
use silk_okf::contract::{
    HistoryRunParams, HistoryRunStartParams, HistoryRunsParams, PlanGetParams, PlanStartParams,
    TaskClaimParams,
};
use silk_okf::DaemonOptions;

fn options() -> DaemonOptions {
    DaemonOptions { idle_exit: Duration::from_secs(1), ..Default::default() }
}

#[cfg(windows)]
fn dead_pid() -> u32 {
    let mut child = std::process::Command::new("cmd")
        .args(["/C", "exit", "0"])
        .spawn()
        .expect("a short-lived child process");
    let pid = child.id();
    assert!(child.wait().expect("child exit").success());
    pid
}

#[cfg(not(windows))]
fn dead_pid() -> u32 {
    let mut child =
        std::process::Command::new("sh").args(["-c", "exit 0"]).spawn().expect("a short-lived child process");
    let pid = child.id();
    assert!(child.wait().expect("child exit").success());
    pid
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn open_reaps_only_dead_silk_owners() {
    let dir = tempfile::tempdir().unwrap();
    let first = SessionStore::open_with_options(dir.path(), options()).await.unwrap();
    let ops = first.ops();

    let started = ops
        .plan_start(&PlanStartParams {
            goal: "reap".into(),
            actor: "lead".into(),
            tasks: Some(vec![json!("dead task"), json!("live task"), json!("foreign task")]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(started.status, "applied", "{started:?}");

    let dead_owner = format!("silk:{}:0", dead_pid());
    let live_owner = format!("silk:{}:999999", std::process::id());
    let foreign_owner = "not-a-silk-owner";
    for (run_id, owner) in
        [("run-dead", dead_owner.as_str()), ("run-live", live_owner.as_str()), ("run-foreign", foreign_owner)]
    {
        ops.history_run_start(&HistoryRunStartParams {
            run_id: run_id.into(),
            owner: Some(owner.into()),
            ..Default::default()
        })
        .await
        .unwrap();
    }
    for (task, actor, run) in [
        ("t1", "dead-worker", "run-dead"),
        ("t2", "live-worker", "run-live"),
        ("t3", "foreign-worker", "run-foreign"),
    ] {
        let claimed = ops
            .task_claim(&TaskClaimParams {
                task_id: task.into(),
                actor: actor.into(),
                run_id: Some(run.into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(claimed.status, "applied", "{task}: {claimed:?}");
    }

    // A second store in this same process gets a different owner counter,
    // and its open must not touch the live run or the foreign owner.
    let second = SessionStore::open_with_options(dir.path(), options()).await.unwrap();
    assert_ne!(first.owner(), second.owner(), "distinct stores have distinct owner tags");

    let ops = second.ops();
    for (run_id, status) in [("run-dead", "interrupted"), ("run-live", "running"), ("run-foreign", "running")]
    {
        let run =
            ops.history_run(&HistoryRunParams { run_id: run_id.into(), ..Default::default() }).await.unwrap();
        assert_eq!(run.status, status, "run {run_id}");
    }
    let running: BTreeSet<String> = ops
        .history_runs(&HistoryRunsParams {
            status: Some("running".into()),
            limit: Some(10),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_iter()
        .map(|run| run.run_id)
        .collect();
    assert_eq!(
        running,
        BTreeSet::from(["run-foreign".to_string(), "run-live".to_string()]),
        "only the dead owner's run is interrupted"
    );

    let plan = ops.plan_get(&PlanGetParams::default()).await.unwrap().plan.expect("plan");
    let claimed_by = |id: &str| plan.tasks.iter().find(|task| task.id == id).unwrap().claimed_by.clone();
    assert_eq!(claimed_by("t1"), None, "the dead owner's claim is released");
    assert_eq!(claimed_by("t2"), Some("live-worker".into()), "the live run keeps its claim");
    assert_eq!(claimed_by("t3"), Some("foreign-worker".into()), "an unparseable owner is left alone");

    let _ = second.release().await;
    let _ = first.release().await;
}
