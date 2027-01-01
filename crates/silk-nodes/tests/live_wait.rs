// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The live half of `SilkCx::wait`: the four kinds whose whole job is a runtime
//! call, driven through a **real** `SilkRuntime` and a real actor.
//!
//! The unit tests in each kind prove the half that can be decided without a
//! runtime — the scan, the shape of the wire, the sentence a detached context
//! gets. What they cannot prove is the bridge itself: that
//! [`SilkCx::wait`] hands a task to the runtime, that the actor behind it answers
//! with what it really has, and that a node shows the answer. So these tests
//! build the runtime the app would build (on a temporary root, environment-only,
//! no `~/.weave/silk` and no network) and read:
//!
//! * a **plan** written by `silk-ledger` itself, through `silk.task`,
//!   `silk.plan_viewer` and `silk.task_hub` — the three kinds that share
//!   `plan_store`, and therefore the three that would break together if the
//!   ledger read regressed;
//! * an **MCP server** that cannot be reached, through `silk.mcp_server` and the
//!   `McpSupervisor`: the point is not that the server answers but that the
//!   reconcile runs on the runtime, comes back, and is reported — one
//!   unreachable server is a status line, never a failed node.
//!
//! Nothing here is detached: every one of these calls would answer
//! `<what> needs Silk's runtime and this node was computed without one` if the
//! bridge were broken, so a passing test is proof the runtime was asked.

use std::sync::Arc;
use std::time::{Duration, Instant};

use silk_okf::DaemonOptions;

use serde_json::{json, Value};
use silk_ledger::{LedgerKind, TaskLedger, TaskSpec};
use silk_nodes::kernel::{PortValues, SilkCx, SilkKernel};
use silk_nodes::sinks::RecordingSink;
use silk_runtime::{RuntimeConfig, SilkRuntime};

/// A Silk runtime on a temporary root.
///
/// `environment_only` keeps it off `~/.weave/silk` and off the network's
/// defaults, and `_state` has to outlive the runtime: the shutdown report is
/// written under it.
fn runtime() -> (tempfile::TempDir, Arc<SilkRuntime>) {
    let state = tempfile::tempdir().expect("a temporary root");
    let config = RuntimeConfig::at(state.path().join("silk"))
        .environment_only()
        .with_ledger_daemon(DaemonOptions { idle_exit: Duration::from_secs(1), ..Default::default() });
    let runtime = SilkRuntime::builder().config(config).build().expect("a Silk runtime");
    (state, runtime)
}

/// The plan a graph would be reading: two tasks, one still open, one done.
///
/// Written by the ledger itself (`TaskLedger::start` + `complete_task`), so what
/// the nodes read back is what a run writes — not a file this test spelled.
fn write_plan(runtime: &Arc<SilkRuntime>, root: &std::path::Path) -> std::path::PathBuf {
    let path = LedgerKind::Tasks.path_in(root);
    runtime.handle().block_on(async {
        let ledger = TaskLedger::open_at(&runtime.ledgers, &path).await.expect("a task ledger");
        ledger
            .start(
                "Ship the graph",
                &["the board shows it".to_string()],
                &[TaskSpec::new("wire the ledger"), TaskSpec::new("read it back")],
                "agent",
                None,
            )
            .await
            .expect("a new plan");
        ledger.complete_task("t2", "agent", None, "the read works").await.expect("a completed task");
    });
    path
}

#[test]
fn a_task_node_reads_a_live_ledger_through_the_bridge() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a temporary project");
    let path = write_plan(&runtime, root.path());

    let mut sink = RecordingSink::new();
    let outputs = {
        let mut cx = SilkCx::new(&runtime, "uid-task", &mut sink);
        silk_nodes::kinds::task::TaskKernel
            .compute(
                &PortValues::new()
                    .with("root", root.path().display().to_string())
                    // The plan the ledger wrote, by the label the scan finds it
                    // under: an unnamed Task node starts a new plan instead.
                    .with("plan_choice", "default"),
                &mut cx,
            )
            .expect("a plan file the runtime can read is not a failure")
    };

    // The line a person reads: which plan, what it is for, how much is left.
    let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("");
    assert_eq!(status, "default · Ship the graph · 1/2 open", "{status}");
    // And the wire is the plan's own reference, pinned to that file.
    let plan = outputs.get("plan").expect("a plan reference");
    assert_eq!(plan["db_path"], json!(path.display().to_string()));
    assert_eq!(plan["label"], "default");
    assert_eq!(plan["root"], json!(root.path().display().to_string()));

    drop(state);
    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
}

#[test]
fn a_plan_viewer_renders_a_live_plan() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a temporary project");
    write_plan(&runtime, root.path());

    let mut sink = RecordingSink::new();
    let outputs = {
        let mut cx = SilkCx::new(&runtime, "uid-plan", &mut sink);
        silk_nodes::kinds::plan_viewer::PlanViewerKernel::default()
            .compute(&PortValues::new().with("root", root.path().display().to_string()), &mut cx)
            .expect("a plan the runtime can read is not a failure")
    };

    let markdown = outputs.get("plan_text").and_then(Value::as_str).expect("the rendered plan");
    assert!(markdown.contains("Ship the graph"), "{markdown}");
    assert!(markdown.contains("wire the ledger"), "{markdown}");
    assert!(markdown.contains("read it back"), "{markdown}");
    // The snapshot is the plan's own JSON, which a downstream node reads.
    let plan = outputs.get("plan_json").expect("a plan snapshot");
    assert_eq!(plan["goal"]["text"], "Ship the graph");
    assert_eq!(plan["tasks"].as_array().map(Vec::len), Some(2));

    drop(state);
    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
}

#[test]
fn a_task_hub_boards_a_live_plan() {
    let (state, runtime) = runtime();
    let root = tempfile::tempdir().expect("a temporary project");
    write_plan(&runtime, root.path());

    let mut sink = RecordingSink::new();
    let mut kernel = silk_nodes::kinds::task_hub::TaskHubKernel::default();
    let outputs = {
        let mut cx = SilkCx::new(&runtime, "uid-hub", &mut sink);
        kernel
            .compute(&PortValues::new().with("roots", json!([root.path().display().to_string()])), &mut cx)
            .expect("a board never fails its node")
    };

    let board = outputs.get("plans_json").expect("a board");
    let lanes = board["plans"].as_array().expect("the board's lanes");
    assert_eq!(lanes.len(), 1, "{lanes:?}");
    assert_eq!(lanes[0]["goal"], "Ship the graph");
    assert_eq!(lanes[0]["tasks"], json!(2));
    assert_eq!(lanes[0]["open_tasks"], json!(1));
    assert_eq!(board["plan_count"], json!(1));
    let board = sink.last_display("board").and_then(Value::as_str).unwrap_or("");
    assert!(board.contains("Ship the graph"), "{board}");

    drop(state);
    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
}

#[test]
fn an_unreachable_mcp_server_is_reported_through_the_supervisor() {
    let (state, runtime) = runtime();
    let mut sink = RecordingSink::new();
    // Port 1 is never listening: the connect fails at once, which is exactly the
    // "one unreachable server must not take the graph down" case.
    let inputs = PortValues::new()
        .with("transport", "http")
        .with("url", "http://127.0.0.1:1/mcp")
        .with("server_id", "silk-live-wait")
        .with("mcp_in", json!({"servers": [{"node_uid": "u", "server_id": "upstream"}]}));

    let outputs = {
        let mut cx = SilkCx::new(&runtime, "uid-mcp", &mut sink);
        silk_nodes::kinds::mcp_server::McpServerKernel
            .compute(&inputs, &mut cx)
            .expect("an unreachable server is a status line, never a failed node")
    };

    // The supervisor answered — that is the bridge working — and the node
    // waited for the outcome of the first attempt.
    let first = sink.last_display("status").and_then(Value::as_str).unwrap_or("");
    assert!(first.starts_with("silk-live-wait: "), "{first}");
    assert!(!first.contains("did not report"), "{first}");
    assert_ne!(first, "silk-live-wait: connecting");
    // The reference goes out all the same: the server may come up later, and a
    // run says so when it has not.
    assert_eq!(
        outputs.get("mcp"),
        Some(&json!({"servers": [{"node_uid": "u", "server_id": "upstream"},
                                 {"node_uid": "uid-mcp", "server_id": "silk-live-wait"}],
                     "disabled_servers": [], "disabled_tools": []}))
    );

    // The failure lands shortly after, and is reported rather than raised.
    let supervisor = runtime.mcp.clone();
    let settled = {
        let cx = SilkCx::new(&runtime, "uid-mcp", &mut sink);
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let asked = supervisor.clone();
            let statuses = cx
                .wait("reading the MCP supervisor", Duration::from_secs(5), async move {
                    asked.status(None).await
                })
                .expect("the supervisor answers");
            match statuses.first().map(|status| status.state.clone()) {
                Some(state) if !state.is_ready() && state.label() != "connecting" => break statuses,
                _ if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(25)),
                other => panic!("the unreachable server never settled: {other:?}"),
            }
        }
    };
    assert_eq!(settled.len(), 1);
    assert_eq!(settled[0].server_id, "silk-live-wait");
    assert!(settled[0].last_error.is_some(), "a failed connect says why: {settled:?}");

    drop(state);
    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
}
