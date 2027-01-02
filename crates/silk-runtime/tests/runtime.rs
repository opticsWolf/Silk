// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! M-S9's first gate: one `Arc<SilkRuntime>`, built from a temporary
//! directory, reported as a snapshot, and torn down in §4.1's order with its
//! bounds honoured.
//!
//! Every test here drives the public surface only — that is the interface
//! `silk-acp`, `silk-cli` and (later) `silk-nodes` hold, so a test that passes
//! here is a statement about them too.

use std::time::{Duration, Instant};

use silk_core::decision::{Decision, DecisionRequest};
use silk_core::toolbox::{ApprovalPolicy, Floor};
use silk_ledger::registry::{LedgerKind, LedgerRegistry};
use silk_okf::DaemonOptions;
use silk_runtime::runs::RunSpec;
use silk_runtime::{Limits, RuntimeConfig, ShutdownStep, SilkRuntime, StepOutcome};
use silk_sandbox::Sandbox;

/// A runtime over a fresh temporary root, on the test's own tokio runtime.
fn built(root: &std::path::Path, limits: Limits) -> std::sync::Arc<SilkRuntime> {
    let config = RuntimeConfig::at(root)
        .environment_only()
        .with_limits(limits)
        .with_ledger_daemon(DaemonOptions { idle_exit: Duration::from_secs(1), ..Default::default() });
    SilkRuntime::builder()
        .config(config)
        .handle(tokio::runtime::Handle::current())
        .build()
        .expect("the runtime builds")
}

fn request(id: &str, run: &str, tool: &str) -> DecisionRequest {
    DecisionRequest {
        id: id.into(),
        run_id: run.into(),
        chain: Vec::new(),
        tool: tool.into(),
        call_id: "c1".into(),
        args_preview: "{}".into(),
        floor: silk_core::toolbox::Floor::Mutating,
        risk: silk_core::toolbox::Risk::from_floor(silk_core::toolbox::Floor::Mutating),
        reason: String::new(),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_builder_makes_the_directories_it_needs() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("silk");
    let rt = built(&root, Limits::default());
    assert!(rt.config.runs_dir.is_dir(), "the event-log directory is created");
    assert_eq!(rt.config.root, root);
    assert_eq!(rt.config.pins_file, root.join("suite_pins.json"));
    assert!(rt.config.secrets_file.is_none(), "environment only, as the test asked");
    assert!(!rt.is_shutting_down());
    // §4.2's managers are all there and all empty.
    assert!(rt.runs.is_empty());
    assert!(rt.decisions.is_empty());
    assert_eq!(rt.ledgers.len().await, 0);
    assert!(rt.pins().all().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn status_serialises_every_manager() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"), Limits::default());
    // Something in every collection the snapshot reports.
    let run = rt
        .runs
        .start(RunSpec::new("run-a").node("node-1").agent("silk"))
        .expect("the runtime is not closing");
    run.request_stop(true);
    let _ticket = rt.decisions.open(request("d1", "run-a", "write_file"));
    let ledger = rt.ledgers.acquire(LedgerKind::Transcript.path_in(tmp.path()), LedgerKind::Transcript).await;
    assert!(ledger.is_ok(), "a temporary ledger opens");

    let status = rt.status().await;
    let json = serde_json::to_value(&status).expect("a snapshot is serialisable");
    assert_eq!(json["version"], silk_runtime::CRATE_VERSION);
    assert_eq!(json["threads"]["external_handle"], true);
    assert_eq!(json["shutting_down"], false);
    assert_eq!(json["runs"].as_array().unwrap().len(), 1);
    assert_eq!(json["runs"][0]["stop_level"], "force");
    assert_eq!(json["runs"][0]["node"], "node-1");
    assert_eq!(json["decisions"].as_array().unwrap().len(), 1);
    assert_eq!(json["decisions"][0]["tool"], "write_file");
    assert_eq!(json["ledgers"].as_array().unwrap().len(), 1);
    assert_eq!(json["tools"]["loaded"].as_array().unwrap().len(), 0);
    assert_eq!(json["pins"], 0);
    assert_eq!(json["grants"]["always"].as_array().unwrap().len(), 0);
    assert!(json["bounds"]["mcp_ms"].as_u64().unwrap() >= 1000, "§4.1's MCP bound is reported");
    // The one-line form a terminal prints, so it cannot drift from the fields.
    let text = status.describe();
    assert!(text.contains("runs: 1"), "{text}");
    assert!(text.contains("decisions open: 1"), "{text}");
    assert!(text.contains("ledgers: 1"), "{text}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_standing_grant_is_reported_and_revocable() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"), Limits::default());
    rt.grants.grant("run-a", "write_file", &Decision::AllowAlways);
    rt.grants.grant("run-a", "read_file", &Decision::AllowOnce);
    assert_eq!(rt.status().await.grants.always, vec!["write_file".to_string()]);
    assert!(rt.grants.covers("any-run", "write_file"), "a standing grant covers every run");
    assert!(rt.grants.revoke("write_file"));
    assert!(!rt.grants.covers("run-a", "write_file"));
    assert!(rt.status().await.grants.always.is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn the_toolbox_a_run_gets_is_the_catalog_plus_the_grants() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"), Limits::default());
    let sandbox = std::sync::Arc::new(Sandbox::open(tmp.path()).expect("a sandbox over the temp dir"));
    let tools = rt.toolbox(sandbox, ApprovalPolicy::standard()).expect("the runtime is not closing");
    let names = tools.names();
    assert!(names.iter().any(|name| name.as_str() == "read_file"), "{names:?}");
    assert!(names.iter().any(|name| name.as_str() == "ripgrep_search"), "{names:?}");
    assert_eq!(tools.approval, ApprovalPolicy::standard(), "the policy the run was started with");
    assert!(std::sync::Arc::ptr_eq(&tools.grants, &rt.grants), "one grant store, not a copy");
}

/// §9.2's first tier is twenty-three tools: the sixteen file tools,
/// `ripgrep_search` and R7's six in-process web tools. `ask_user` is the
/// twenty-fourth, always beside them so a new ToolBox can tick it by default.
/// A run that lost one of them would answer "unknown tool" for a capability
/// the plan promises, so the count is asserted, not just the presence.
#[tokio::test(flavor = "multi_thread")]
async fn the_default_catalog_is_the_sixteen_file_tools_ripgrep_the_six_web_tools_and_ask_user() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"), Limits::default());
    let sandbox = std::sync::Arc::new(Sandbox::open(tmp.path()).expect("a sandbox over the temp dir"));
    let tools = rt.toolbox(sandbox, ApprovalPolicy::standard()).expect("the runtime is not closing");
    let names = tools.names();
    assert_eq!(names.len(), 24, "16 + ripgrep_search + 6 web + ask_user: {names:?}");
    assert!(names.iter().any(|name| name.as_str() == "ask_user"), "ask_user is missing: {names:?}");
    for web in [
        "web_search",
        "research_by_category",
        "check_sources",
        "inspect_html_page",
        "extract_document",
        "web_download",
    ] {
        assert!(names.iter().any(|name| name.as_str() == web), "{web} is missing: {names:?}");
    }
    // Each web tool is an external call: telemetry and egress both follow from it.
    let download =
        silk_runtime::default_native()(std::sync::Arc::new(Sandbox::open(tmp.path()).expect("a sandbox")));
    let web_download = download
        .iter()
        .find(|tool| tool.name() == "web_download")
        .expect("web_download is in the default factory");
    assert_eq!(web_download.floor(), Floor::External);
    assert!(web_download.sequential(), "the writing tool runs alone");
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_runs_the_five_steps_in_order() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"), Limits::default());
    let report = rt.shutdown().await;
    let steps: Vec<ShutdownStep> = report.steps.iter().map(|row| row.step).collect();
    assert_eq!(steps, ShutdownStep::ORDER, "§4.1's order: runs, decisions, mcp, sidecars, ledgers");
    assert!(report.complete, "nothing to stop is still a clean teardown: {}", report.describe());
    assert!(report.unfinished().is_empty());
    assert!(!report.repeated);
    // And every step says what it did, not just that it ran.
    assert!(report.step(ShutdownStep::Runs).unwrap().detail.contains("0 run(s)"));
    assert!(report.step(ShutdownStep::Ledgers).unwrap().detail.contains("0 of 0"));
    assert!(rt.is_shutting_down(), "the flag is up for whoever asks next");
    let json = serde_json::to_value(&report).expect("the report is serialisable");
    assert_eq!(json["steps"][0]["step"], "runs");
    assert_eq!(json["steps"][4]["step"], "ledgers");
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_stops_runs_denies_decisions_and_closes_ledgers() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"), Limits::default());
    let run = rt.runs.start(RunSpec::new("run-a").agent("silk")).expect("the runtime is not closing");
    let ticket = rt.decisions.open(request("d1", "run-a", "write_file"));
    let ledger = rt.ledgers.acquire(LedgerKind::Transcript.path_in(tmp.path()), LedgerKind::Transcript).await;
    assert!(ledger.is_ok());
    drop(ledger); // the session that opened it is gone; the registry still holds it

    // A real run: it hears the stop and leaves the registry when it ends, which
    // is what makes the drain succeed rather than time out.
    let (task, mut events) = run.spawn(a_hanging_loop(), silk_core::RunInput::text("go"));
    first_delta(&mut events).await;

    let report = rt.shutdown().await;
    let (_, outcome) = task.wait().await.expect("the run ended on its own");
    assert!(matches!(outcome, silk_core::RunOutcome::Stopped { .. }), "{outcome:?}");
    assert_eq!(report.outcome(ShutdownStep::Runs), Some(StepOutcome::Done), "{}", report.describe());
    assert_eq!(rt.runs.finished(), 1, "§4.4: a teardown is a force stop, and the run left the registry once");
    match ticket.wait().await {
        Decision::Deny { reason } => {
            let reason = reason.unwrap_or_default();
            assert!(
                reason.contains("cancelled") || reason.contains("shutting down"),
                "D36: an open decision is denied, and says why: {reason}"
            );
        }
        other => panic!("an open decision must deny, not {other:?}"),
    }
    assert!(rt.decisions.is_empty());
    assert_eq!(rt.ledgers.len().await, 0, "the ledger is flushed and closed");
    assert_eq!(report.outcome(ShutdownStep::Ledgers), Some(StepOutcome::Done), "{}", report.describe());
}

/// A loop that asks the model and then hangs: in flight until something stops
/// it, which is the state a teardown has to reach. It carries a control of the
/// caller's own, which the registry must replace.
fn a_hanging_loop() -> silk_core::AgentLoop {
    use silk_core::fake::{FakeEngine, Reply};
    silk_core::AgentLoop::new(FakeEngine::new([Reply::Hang("thinking".into())]).boxed())
        .control(silk_core::RunControl::new("a control of the caller's own"))
}

/// The loop is in its model request: the run is live and hears a stop.
async fn first_delta(events: &mut tokio::sync::mpsc::UnboundedReceiver<silk_core::RunEvent>) {
    let seen = tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(event) = events.recv().await {
            if matches!(event.event, silk_wire::StreamEvent::Delta { .. }) {
                return true;
            }
        }
        false
    })
    .await
    .expect("the loop starts and asks the model");
    assert!(seen, "a delta means the request is in flight");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_registrys_control_is_the_loops_control() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"), Limits::default());
    let run_id = silk_wire::RunId::new("run-a");

    // The loop is started through the run: there is no control to hand it.
    let run = rt.runs.start(RunSpec::new(run_id.clone()).agent("silk")).expect("the runtime is not closing");
    let (task, mut events) = run.spawn(a_hanging_loop(), silk_core::RunInput::text("go"));
    first_delta(&mut events).await;
    assert_eq!(rt.runs.len(), 1, "the registry has the run");
    assert_eq!(
        task.control().label(),
        run_id.as_str(),
        "the loop runs under the registry's control, not the caller's"
    );

    // §4.4: the teardown's force stop must reach the loop, and the drain must
    // see the run leave the registry on its own.
    let report = tokio::time::timeout(Duration::from_secs(15), rt.shutdown())
        .await
        .expect("shutdown is bounded by its own steps");
    assert_eq!(report.outcome(ShutdownStep::Runs), Some(StepOutcome::Done), "{}", report.describe());
    let joined = task.wait().await;
    let (_, outcome) = joined.expect("the run ended on its own, not by the abort the timeout would use");
    assert!(
        matches!(outcome, silk_core::RunOutcome::Stopped { .. }),
        "the run was stopped, not cut: {outcome:?}"
    );
    assert_eq!(rt.runs.finished(), 1, "it left the registry once");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_caller_that_lets_go_leaves_no_run_behind() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"), Limits::default());

    // The shape of a prompt future that is dropped before it ever runs: the
    // registration goes without a task, and with it the entry.
    {
        let unused = rt.runs.start(RunSpec::new("run-a").agent("silk")).expect("not closing");
        assert_eq!(rt.runs.len(), 1);
        drop(unused);
    }
    assert_eq!(rt.runs.len(), 0, "a registration nobody kept is not a run");
    assert_eq!(rt.runs.finished(), 1);

    // The shape of a client that disconnects mid-prompt: the handle the loop
    // runs under is dropped, so the run is cut and the entry goes with it.
    let run = rt.runs.start(RunSpec::new("run-b").agent("silk")).expect("not closing");
    let (task, mut events) = run.spawn(a_hanging_loop(), silk_core::RunInput::text("go"));
    first_delta(&mut events).await;
    assert_eq!(rt.runs.len(), 1, "it is live while it runs");
    drop(task);
    assert_eq!(rt.runs.len(), 0, "a dropped prompt leaves no phantom run");
    assert_eq!(rt.runs.finished(), 2);

    // Which is what makes a teardown clean instead of a timeout.
    let report = rt.shutdown().await;
    assert_eq!(report.outcome(ShutdownStep::Runs), Some(StepOutcome::Done), "{}", report.describe());
    assert!(report.complete, "{}", report.describe());
}

#[tokio::test(flavor = "multi_thread")]
async fn an_id_names_one_live_run_and_a_late_drop_leaves_its_successor() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"), Limits::default());

    let first = rt.runs.start(RunSpec::new("run-a").agent("silk")).expect("not closing");
    // A second run under a live id would push the first out of the map, and
    // the first would escape every stop and the teardown.
    assert_eq!(
        rt.runs.start(RunSpec::new("run-a").agent("silk")).unwrap_err(),
        silk_runtime::RunError::AlreadyRunning
    );

    // The first run ends, but its caller still holds the task.
    let (task, mut events) = first.spawn(a_hanging_loop(), silk_core::RunInput::text("go"));
    first_delta(&mut events).await;
    task.control().request_stop(true);
    let deadline = Instant::now() + Duration::from_secs(5);
    while !rt.runs.is_empty() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(rt.runs.is_empty(), "the ended run left the registry");

    // The id is free again; a late drop of the old task must not take the
    // new run out of the map.
    let second = rt.runs.start(RunSpec::new("run-a").agent("silk")).expect("the id is free");
    drop(task);
    assert_eq!(rt.runs.len(), 1, "the successor under the same id is still registered");
    drop(second);
    assert!(rt.runs.is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn no_run_starts_once_the_teardown_has_begun() {
    let tmp = tempfile::tempdir().unwrap();
    let limits = Limits { runs: Duration::from_millis(300), ..Limits::default() };
    let rt = built(&tmp.path().join("silk"), limits);
    // A wedged run holds §4.1 step 1 for its bound: exactly the window a
    // prompt arriving at close time would land in.
    let _wedged = rt.runs.start(RunSpec::new("run-a").agent("silk")).expect("the runtime is not closing");
    let closing = tokio::spawn({
        let rt = rt.clone();
        async move { rt.shutdown().await }
    });
    while !rt.is_shutting_down() {
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    let late = rt.runs.start(RunSpec::new("run-b").agent("a prompt that arrived at close time"));
    let escaped = rt.runs.get(&silk_wire::RunId::new("run-b")).is_some();
    let toolbox = rt.toolbox(
        std::sync::Arc::new(Sandbox::open(tmp.path()).expect("a sandbox")),
        ApprovalPolicy::standard(),
    );
    let report = closing.await.expect("the teardown task did not panic");
    assert_eq!(
        late.expect_err("a start during the teardown is refused"),
        silk_runtime::RunError::ShuttingDown
    );
    assert!(!escaped, "a run cannot be registered once the teardown has begun: {}", report.describe());
    assert_eq!(
        toolbox.expect_err("nor can a toolbox be built for one"),
        silk_runtime::RunError::ShuttingDown
    );

    // And the flag stays up, so a prompt after the teardown finished cannot
    // bring the process back to life either.
    let after = rt.runs.start(RunSpec::new("run-c").agent("silk"));
    assert_eq!(
        after.expect_err("a start after the teardown is refused"),
        silk_runtime::RunError::ShuttingDown
    );
    assert!(rt.runs.get(&silk_wire::RunId::new("run-b")).is_none());
    assert!(rt.runs.get(&silk_wire::RunId::new("run-c")).is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_that_will_not_end_is_cut_at_the_bound() {
    let tmp = tempfile::tempdir().unwrap();
    let limits = Limits { runs: Duration::from_millis(120), ..Limits::default() };
    let rt = built(&tmp.path().join("silk"), limits);
    // A run that never finishes, and never spawned a task: exactly the shape of
    // a wedged tool call, with no abort handle for the timeout to use.
    let _wedged = rt.runs.start(RunSpec::new("run-a").agent("silk")).expect("the runtime is not closing");

    let started = Instant::now();
    let report = rt.shutdown().await;
    let waited = started.elapsed();
    let runs = report.step(ShutdownStep::Runs).expect("the runs step ran");
    assert_eq!(runs.outcome, StepOutcome::TimedOut, "{}", report.describe());
    assert!(runs.elapsed_ms >= 100, "it waited its bound: {runs:?}");
    assert!(waited < Duration::from_secs(2), "and no longer: {waited:?}");
    assert!(runs.detail.contains("still live"), "{}", runs.detail);
    // Teardown moved on, and said the whole thing was not clean.
    assert!(!report.complete);
    assert_eq!(report.unfinished(), vec!["runs"]);
    assert_eq!(report.outcome(ShutdownStep::Ledgers), Some(StepOutcome::Done), "{}", report.describe());
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_twice_is_the_same_shutdown() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"), Limits::default());
    let first = rt.shutdown().await;
    let second = rt.shutdown().await;
    assert!(second.repeated, "the second call says it is a repeat");
    assert_eq!(second.steps.len(), first.steps.len());
    assert_eq!(second.complete, first.complete);
    // Nothing was touched again: no step ran a second time.
    assert!(second.describe().contains("(already)"));

    let concurrent = tokio::join!(rt.shutdown(), rt.shutdown());
    assert!(concurrent.0.repeated || concurrent.1.repeated, "one of two concurrent calls is the repeat");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_owned_runtime_and_an_external_one_are_both_supported() {
    let tmp = tempfile::tempdir().unwrap();
    // Weave's case: somebody else owns the pool, `weave-silk` passes the handle.
    let external = built(&tmp.path().join("external"), Limits::default());
    assert!(external.status().await.threads.external_handle, "the handle was given, not built");
    assert!(external.handle().runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread);

    // `silk-cli`'s case without a handle: the runtime builds its own.
    let own_config = RuntimeConfig::at(tmp.path().join("own")).environment_only();
    let limited = RuntimeConfig::at(tmp.path().join("own-limited"))
        .environment_only()
        .with_limits(Limits { worker_threads: 2, ..Limits::default() });
    let own = SilkRuntime::builder().config(own_config.clone()).build().expect("an own runtime builds");
    assert!(!own.status().await.threads.external_handle, "it built its own");
    assert_eq!(own.status().await.threads.worker_threads, silk_runtime::config::default_workers());
    let report = own.shutdown().await;
    assert!(report.complete, "{}", report.describe());
    drop(own); // dropping an owned runtime inside async code must not panic

    let narrowed = SilkRuntime::builder().config(limited).build().expect("a narrowed runtime builds");
    assert_eq!(narrowed.status().await.threads.worker_threads, 2, "§4.3's worker count is configurable");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_registry_keeps_one_sink_per_run() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"), Limits::default());
    let mut first = rt.run_sink();
    let mut second = rt.run_sink();
    let event = |run: &str| {
        let mut map = serde_json::Map::new();
        map.insert("run_id".into(), serde_json::json!(run));
        map.insert("type".into(), serde_json::json!("run_start"));
        map
    };
    assert!(first.write(&event("run-a")));
    assert!(second.write(&event("run-b")));
    first.close();
    second.close();
    let a = first.path().expect("run a wrote its file").to_path_buf();
    let b = second.path().expect("run b wrote its file").to_path_buf();
    assert_ne!(a, b, "one file per run, as python's event_sink does");
    assert!(a.exists() && b.exists());
    assert_eq!(a.parent(), Some(rt.config.runs_dir.as_path()));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_shared_ledger_that_someone_still_holds_is_not_closed_silently() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"), Limits::default());
    let path = LedgerKind::Transcript.path_in(tmp.path());
    let held = rt.ledgers.acquire(&path, LedgerKind::Transcript).await.expect("it opens");
    let report = rt.shutdown().await;
    // The registry cannot close a file another holder shares; it says so
    // instead of pretending (§4.2: `close_all`'s refusal is kept).
    let ledgers = report.step(ShutdownStep::Ledgers).expect("the step ran");
    assert_eq!(ledgers.outcome, StepOutcome::Failed, "{}", report.describe());
    assert!(ledgers.detail.contains("still held"), "{}", ledgers.detail);
    drop(held);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_ledger_shared_by_two_holders_is_closed_when_both_let_go() {
    let tmp = tempfile::tempdir().unwrap();
    let registry = LedgerRegistry::with_options(DaemonOptions {
        idle_exit: Duration::from_secs(1),
        ..Default::default()
    });
    let path = LedgerKind::History.path_in(tmp.path());
    let one = registry.acquire(&path, LedgerKind::History).await.expect("it opens");
    let two = registry.acquire(&path, LedgerKind::History).await.expect("the same handle comes back");
    assert!(std::sync::Arc::ptr_eq(&one, &two), "one handle per file, refcounted (D62)");
    drop(one);
    drop(two);
    assert_eq!(registry.close_all().await.expect("nothing else holds it"), 1);
    assert!(registry.is_empty().await);
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_flushes_a_transcript_that_a_later_reader_finds() {
    use silk_ledger::registry::LedgerRegistry as Registry;
    use silk_ledger::transcript::{Links, TranscriptLedger};

    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"), Limits::default());
    let path = LedgerKind::Transcript.path_in(tmp.path());
    let transcript = TranscriptLedger::open_at(&rt.ledgers, &path).await.expect("the transcript opens");
    let conversation = transcript.create("a test conversation", "silk").await.expect("a conversation");
    let mut message = serde_json::Map::new();
    message.insert("role".into(), serde_json::json!("user"));
    message.insert("content".into(), serde_json::json!("a turn that must survive the shutdown"));
    transcript.append(&conversation, message, Links { run_id: Some("run-a"), files: &[] }).await.unwrap();
    drop(transcript);

    let report = rt.shutdown().await;
    assert_eq!(report.outcome(ShutdownStep::Ledgers), Some(StepOutcome::Done), "{}", report.describe());

    // A fresh registry opening the same file sees the turn: the flush wrote it,
    // the close did not lose it.
    let reopened =
        Registry::with_options(DaemonOptions { idle_exit: Duration::from_secs(1), ..Default::default() });
    let reader = TranscriptLedger::open_at(&reopened, &path).await.expect("it reopens");
    let turns = reader.build_context(&conversation, None).await.expect("the context reads back");
    assert_eq!(turns.len(), 1, "{turns:?}");
    assert_eq!(turns[0].get("content"), Some(&serde_json::json!("a turn that must survive the shutdown")));
    drop(reader);
    assert_eq!(reopened.close_all().await.expect("and closes again"), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_standing_grant_lives_in_grants_json_and_covers_only_its_project() {
    let tmp = tempfile::tempdir().unwrap();
    let project_a = tmp.path().join("project-a");
    let project_b = tmp.path().join("project-b");
    std::fs::create_dir_all(&project_a).unwrap();
    std::fs::create_dir_all(&project_b).unwrap();
    let root = tmp.path().join("silk");
    let rt = built(&root, Limits::default());

    // A person answers "always allow" through the toolbox a run was given.
    let sandbox = std::sync::Arc::new(Sandbox::open(&project_a).expect("a sandbox over project A"));
    let toolbox = rt.toolbox(sandbox, ApprovalPolicy::standard()).expect("the runtime is not closing");
    let key_a = silk_sandbox::project_key(Some(&project_a));
    let key_b = silk_sandbox::project_key(Some(&project_b));
    assert_eq!(toolbox.project, key_a, "D10: the toolbox is keyed by the resolved project root");
    let grant = toolbox
        .grants
        .grant_scoped(
            &toolbox.project,
            "run-a",
            "write_file",
            Floor::Mutating,
            &Decision::AllowAlways,
            "a person",
            "in a test",
        )
        .expect("AllowAlways is stored");
    assert!(grant.is_some(), "a standing grant is what is returned, not a run grant");
    assert_eq!(grant.as_ref().map(|grant| grant.project.clone()), Some(key_a.clone()));
    assert!(toolbox.grants.covers_scoped(&toolbox.project, "another-run", "write_file", Floor::Mutating));
    assert!(
        !toolbox.grants.covers_scoped(&key_b, "another-run", "write_file", Floor::Mutating),
        "a grant made in project A never covers project B"
    );

    // D35: it is in `grants.json`, and a fresh runtime reads it back.
    let file = root.join("grants.json");
    assert!(file.is_file(), "the grant is written to {}", file.display());
    let rebuilt = built(&root, Limits::default());
    let status = rebuilt.status().await;
    assert_eq!(status.grants.grants_file, file.display().to_string());
    assert_eq!(status.grants.always, vec!["write_file".to_string()]);
    assert_eq!(status.grants.records.len(), 1, "the dock gets the records, not only the names");
    assert_eq!(status.grants.records[0].project, key_a);
    assert_eq!(status.grants.records[0].tool_name, "write_file");
    assert!(rebuilt.grants.covers_scoped(&key_a, "run-z", "write_file", Floor::Mutating));
    assert!(!rebuilt.grants.covers_scoped(&key_b, "run-z", "write_file", Floor::Mutating));
    assert!(serde_json::to_value(&status).expect("the snapshot serialises")["grants"]["records"].is_array());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_grant_is_forgotten_when_its_registration_drops() {
    let tmp = tempfile::tempdir().unwrap();
    let rt = built(&tmp.path().join("silk"), Limits::default());
    let project = silk_sandbox::project_key(Some(tmp.path()));

    let run = rt.runs.start(RunSpec::new("run-a").agent("silk")).expect("the runtime is not closing");
    rt.grants
        .grant_scoped(&project, "run-a", "write_file", Floor::Mutating, &Decision::AllowRun, "", "")
        .expect("AllowRun is remembered for the run");
    assert!(rt.grants.covers_scoped(&project, "run-a", "write_file", Floor::Mutating));
    assert_eq!(rt.grants.active_run_count(), 1, "the registration holds the run's grant slot");
    assert_eq!(rt.status().await.grants.records.len(), 0, "AllowRun writes nothing standing");

    // Dropping the registration is what ends a run for a caller that gave up:
    // its authority goes with it (D35).
    drop(run);
    assert_eq!(rt.grants.active_run_count(), 0, "no AllowRun survives its run");
    assert!(!rt.grants.covers_scoped(&project, "run-a", "write_file", Floor::Mutating));

    // And a run that ends on its own leaves nothing behind either.
    let second = rt.runs.start(RunSpec::new("run-b").agent("silk")).expect("the id is free");
    rt.grants
        .grant_scoped(&project, "run-b", "edit_file", Floor::Mutating, &Decision::AllowRun, "", "")
        .expect("AllowRun for run-b");
    let (task, mut events) = second.spawn(a_hanging_loop(), silk_core::RunInput::text("go"));
    first_delta(&mut events).await;
    task.control().request_stop(true);
    let deadline = Instant::now() + Duration::from_secs(10);
    while !rt.runs.is_empty() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(rt.runs.is_empty(), "the run left the registry when it ended");
    assert_eq!(rt.grants.active_run_count(), 0, "the ended run's grants went with it");
    drop(task);
}
