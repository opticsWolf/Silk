// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Risk ceilings in real runs: which tools the model is offered, refusal above
//! the ceiling without asking, and a low-risk commit still asking.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::stream::BoxStream;
use serde_json::{json, Value};
use silk_core::engine::{CancelToken, GenParams, ModelError, RequestStats};
use silk_core::fake::{FakeEngine, Reply};
use silk_core::message::Message;
use silk_core::toolbox::{Floor, FnTool, Risk, Tool};
use silk_core::{AgentEngine, BatchCtx, Decision, RoleSpec, ToolBox, ToolRegistry, ToolSchema};
use silk_nodes::kernel::{ComputeOutcome, DetachedOutcome, PortValues, SilkCx, SilkKernel};
use silk_nodes::kinds::agent::{self, AgentKernel, EngineFactory};
use silk_nodes::kinds::orchestrator::{self, OrchestratorKernel, WorkerSpec};
use silk_nodes::sinks::{RecordingDetachedLive, RecordingSink};
use silk_runtime::{RuntimeConfig, SilkRuntime};
use silk_wire::ToolCall;

fn runtime() -> (tempfile::TempDir, Arc<SilkRuntime>) {
    let state = tempfile::tempdir().expect("a temporary root");
    let config = RuntimeConfig::at(state.path().join("silk")).environment_only();
    let runtime = SilkRuntime::builder().config(config).build().expect("a Silk runtime");
    (state, runtime)
}

fn model() -> Value {
    agent_model()
}

fn agent_model() -> Value {
    let handle = silk_nodes::kinds::model_wire::pool("gguf:test", None);
    silk_nodes::kinds::model_wire::to_value(&handle)
}

/// A fake engine that records every set of tool schemas the loop offers it.
struct RecordingEngine {
    inner: FakeEngine,
    offered: Arc<Mutex<Vec<Vec<String>>>>,
}

#[async_trait]
impl AgentEngine for RecordingEngine {
    fn stream_response<'a>(
        &'a mut self,
        gen: &'a GenParams,
        cancel: CancelToken,
    ) -> BoxStream<'a, Result<String, ModelError>> {
        self.inner.stream_response(gen, cancel)
    }

    fn append(&mut self, message: Message) {
        self.inner.append(message);
    }

    fn history(&self) -> &[Message] {
        self.inner.history()
    }

    fn replace_history_prefix(&mut self, upto: usize, summary: Message) -> usize {
        self.inner.replace_history_prefix(upto, summary)
    }

    async fn count_prompt_tokens(&self) -> Result<u64, ModelError> {
        self.inner.count_prompt_tokens().await
    }

    fn last_stats(&self) -> &RequestStats {
        self.inner.last_stats()
    }

    fn native_tools(&self) -> bool {
        self.inner.native_tools()
    }

    fn set_tool_schemas(&mut self, schemas: &[ToolSchema]) {
        self.offered
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .push(schemas.iter().map(|schema| schema.name.clone()).collect());
        self.inner.set_tool_schemas(schemas);
    }

    fn take_tool_calls(&mut self) -> Vec<ToolCall> {
        self.inner.take_tool_calls()
    }

    fn model_name(&self) -> String {
        self.inner.model_name()
    }
}

fn recording(replies: Vec<Reply>) -> (EngineFactory, Arc<Mutex<Vec<Vec<String>>>>) {
    let offered = Arc::new(Mutex::new(Vec::new()));
    let seen = offered.clone();
    let factory: EngineFactory = Arc::new(move |_model, _session, _system| {
        let mut inner = FakeEngine::new(replies.clone());
        inner.native = true;
        inner.prompt_tokens = Some(4);
        Ok(Box::new(RecordingEngine { inner, offered: seen.clone() }))
    });
    (factory, offered)
}

fn last_offered(offered: &Arc<Mutex<Vec<Vec<String>>>>) -> Vec<String> {
    offered.lock().unwrap_or_else(|error| error.into_inner()).last().cloned().unwrap_or_default()
}

fn write_grant(root: &str) -> Value {
    json!({"root": root, "roots": [root], "entries": [{"path": root, "mode": "read_write"}]})
}

fn toolset(root: &str, selection: &[&str]) -> Value {
    json!({"recipe": [], "roots": [root], "selection": selection})
}

fn call(name: &str, args: Value) -> ToolCall {
    ToolCall {
        call_id: format!("call-{name}"),
        tool_name: name.to_string(),
        tool_args: args.as_object().cloned().unwrap_or_default(),
    }
}

/// A high-risk read-only mount: allowed under a high ceiling, refused under
/// low and medium before any question, and counted if it ever runs.
fn danger(counter: Arc<AtomicUsize>) -> Arc<dyn Tool> {
    FnTool::new("danger", "a high risk tool", json!({"type": "object", "properties": {}}), move |_, _| {
        let counter = counter.clone();
        async move {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok("ran".to_string())
        }
    })
    .risk(Risk::High)
    .arc()
}

fn start_detached(
    kernel: &mut AgentKernel,
    runtime: &Arc<SilkRuntime>,
    inputs: PortValues,
) -> Arc<RecordingDetachedLive> {
    let live = RecordingDetachedLive::shared();
    let mut sink = RecordingSink::new();
    let mut cx = SilkCx::new(runtime, "uid-risk", &mut sink).with_detached_live(live.clone());
    let outcome = kernel.compute_or_detach(&inputs, &mut cx).expect("the run starts");
    assert!(matches!(outcome, ComputeOutcome::Detached { .. }), "a detached run: {outcome:?}");
    live
}

fn wait_for_decision(
    runtime: &Arc<SilkRuntime>,
    live: &Arc<RecordingDetachedLive>,
) -> silk_core::DecisionRequest {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(request) = runtime.decisions.list().into_iter().next() {
            return request;
        }
        if let Some(outcome) = live.outcome() {
            panic!("the run ended before asking: {outcome:?}");
        }
        assert!(Instant::now() < deadline, "no decision arrived");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn run_inputs(root: &str, selection: &[&str], role: Value) -> PortValues {
    PortValues::new()
        .with("model_obj", model())
        .with("user_prompt", "go")
        .with("role", role)
        .with("toolset", toolset(root, selection))
        .with("permissions", write_grant(root))
        .with("transcript_ledger", false)
}

fn role(max_risk: &str, allow_all: bool, names: &[&str]) -> Value {
    json!({
        "name": "risk-tester",
        "instructions": "test",
        "selector": {
            "allow_all": allow_all,
            "allow_names": names,
            "max_risk": max_risk,
        },
    })
}

fn assert_refused(live: &RecordingDetachedLive, tool: &str, risk: &str, ceiling: &str) {
    let events = live.streams("events");
    let refused = events
        .iter()
        .find(|event| event["type"] == "tool.result" && event["body"]["tool_name"] == tool)
        .unwrap_or_else(|| panic!("no result for {tool}: {events:?}"));
    assert_eq!(refused["body"]["error"], true, "{refused}");
    let result = refused["body"]["result"].as_str().unwrap_or_default();
    assert!(result.contains("\"error_type\":\"role_denied\""), "{result}");
    assert!(result.contains(&format!("risk {risk}")), "{result}");
    assert!(result.contains(&format!("ceiling of {ceiling}")), "{result}");
}

#[test]
fn ceilings_low_medium_and_high_filter_and_refuse_on_real_runs() {
    struct Case {
        ceiling: &'static str,
        call: &'static str,
        refused: bool,
        should_run_danger: usize,
    }
    let cases = [
        Case { ceiling: "low", call: "write_file", refused: true, should_run_danger: 0 },
        Case { ceiling: "medium", call: "danger", refused: true, should_run_danger: 0 },
        Case { ceiling: "high", call: "danger", refused: false, should_run_danger: 1 },
    ];
    for case in cases {
        let (state, runtime) = runtime();
        let project = tempfile::tempdir().expect("a project");
        let root = project.path().display().to_string();
        let counter = Arc::new(AtomicUsize::new(0));
        let script = vec![
            Reply::Native(
                "working".into(),
                vec![call(
                    case.call,
                    if case.call == "write_file" {
                        json!({"path": "notes.txt", "content": "hello"})
                    } else {
                        json!({})
                    },
                )],
            ),
            Reply::text("done"),
        ];
        let (factory, offered) = recording(script);
        let mut kernel = AgentKernel::new().with_engine_factory(factory);
        kernel.set_mounts(vec![danger(counter.clone())]);
        let names = ["read_file", "write_file", "code_commit", "danger"];
        let inputs = run_inputs(&root, &names, role(case.ceiling, false, &names));
        let live = start_detached(&mut kernel, &runtime, inputs);
        let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the run finished");
        assert!(matches!(outcome, DetachedOutcome::Complete { .. }), "{outcome:?}");

        let offered = last_offered(&offered);
        assert!(offered.contains(&"read_file".to_string()), "{offered:?}");
        assert!(offered.contains(&"code_commit".to_string()), "a low commit is always offered: {offered:?}");
        match case.ceiling {
            "low" => {
                assert!(!offered.contains(&"write_file".to_string()), "{offered:?}");
                assert!(!offered.contains(&"danger".to_string()), "{offered:?}");
            }
            "medium" => {
                assert!(offered.contains(&"write_file".to_string()), "{offered:?}");
                assert!(!offered.contains(&"danger".to_string()), "{offered:?}");
            }
            _ => {
                assert!(offered.contains(&"write_file".to_string()), "{offered:?}");
                assert!(offered.contains(&"danger".to_string()), "{offered:?}");
            }
        }
        assert!(runtime.decisions.is_empty(), "no question is asked about a ceiling call");
        assert!(
            !live.streams("events").iter().any(|event| event["type"] == "decision.request"),
            "no decision request event above the ceiling"
        );
        assert_eq!(
            counter.load(Ordering::SeqCst),
            case.should_run_danger,
            "a high tool runs only under a high ceiling"
        );
        if case.refused {
            assert_refused(
                &live,
                case.call,
                if case.call == "write_file" { "medium" } else { "high" },
                case.ceiling,
            );
            assert!(!project.path().join("notes.txt").exists(), "the refused write did not run");
        } else {
            let result = live
                .streams("events")
                .into_iter()
                .find(|event| event["type"] == "tool.result" && event["body"]["tool_name"] == "danger")
                .unwrap_or_else(|| panic!("no danger result: {:?}", live.streams("events")));
            assert_eq!(result["body"]["error"], false, "{result}");
        }
        let report = runtime.shutdown_blocking().expect("teardown outside the runtime");
        assert!(report.unfinished().is_empty(), "{}", report.describe());
        drop(state);
    }
}

#[test]
fn a_ticked_tool_above_the_ceiling_is_not_offered_and_is_refused() {
    let (state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a project");
    let root = project.path().display().to_string();
    let counter = Arc::new(AtomicUsize::new(0));
    let (factory, offered) = recording(vec![
        Reply::Native(
            "working".into(),
            vec![call("write_file", json!({"path": "notes.txt", "content": "hello"}))],
        ),
        Reply::text("done"),
    ]);
    let mut kernel = AgentKernel::new().with_engine_factory(factory);
    kernel.set_mounts(vec![danger(counter)]);
    // write_file is explicitly ticked on the Role and selected on the ToolSet.
    let names = ["read_file", "write_file", "danger"];
    let inputs = run_inputs(&root, &names, role("low", false, &names));
    let live = start_detached(&mut kernel, &runtime, inputs);
    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the run finished");
    assert!(matches!(outcome, DetachedOutcome::Complete { .. }), "{outcome:?}");

    let offered = last_offered(&offered);
    assert_eq!(offered, ["read_file"], "only the low tool is offered: {offered:?}");
    assert!(runtime.decisions.is_empty(), "the ceiling refuses without asking");
    assert!(!project.path().join("notes.txt").exists(), "write_file did not run");
    assert_refused(&live, "write_file", "medium", "low");
    let _ = runtime.shutdown_blocking();
    drop(state);
}

#[test]
fn allow_all_does_not_lift_the_ceiling() {
    let (state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a project");
    let root = project.path().display().to_string();
    let counter = Arc::new(AtomicUsize::new(0));
    let (factory, offered) = recording(vec![
        Reply::Native(
            "working".into(),
            vec![call("write_file", json!({"path": "notes.txt", "content": "hello"}))],
        ),
        Reply::text("done"),
    ]);
    let mut kernel = AgentKernel::new().with_engine_factory(factory);
    kernel.set_mounts(vec![danger(counter)]);
    let selection = ["read_file", "write_file", "code_commit"];
    // allow_all replaces the tick list with every tool the toolset offers.
    let inputs = run_inputs(&root, &selection, role("low", true, &[]));
    let live = start_detached(&mut kernel, &runtime, inputs);
    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the run finished");
    assert!(matches!(outcome, DetachedOutcome::Complete { .. }), "{outcome:?}");

    let offered = last_offered(&offered);
    assert!(offered.contains(&"read_file".to_string()), "{offered:?}");
    assert!(offered.contains(&"code_commit".to_string()), "{offered:?}");
    assert!(!offered.contains(&"write_file".to_string()), "allow all did not lift the ceiling: {offered:?}");
    assert!(runtime.decisions.is_empty());
    assert!(!project.path().join("notes.txt").exists());
    assert_refused(&live, "write_file", "medium", "low");
    let _ = runtime.shutdown_blocking();
    drop(state);
}

#[test]
fn a_commit_is_allowed_with_a_low_ceiling_and_follows_the_low_risk_setting() {
    let (state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a project");
    let root = project.path().display().to_string();
    let (factory, offered) = recording(vec![
        Reply::Native("committing".into(), vec![call("code_commit", json!({"message": "from test"}))]),
        Reply::text("done"),
    ]);
    let mut kernel = AgentKernel::new().with_engine_factory(factory);
    let names = ["read_file", "code_commit"];
    let inputs = run_inputs(&root, &names, role("low", false, &names));
    let live = start_detached(&mut kernel, &runtime, inputs);

    let asked = wait_for_decision(&runtime, &live);
    // Nobody confirmed the setting in this project yet, so that is asked.
    assert_eq!(asked.tool, silk_core::AutoPass::Low.grant_name());
    assert!(asked.args_preview.contains("This call: code_commit."), "{}", asked.args_preview);
    assert_eq!(asked.floor, Floor::Mutating, "a commit keeps its mutating floor");
    assert_eq!(asked.risk, Risk::Low, "a commit is low risk");
    assert!(last_offered(&offered).contains(&"code_commit".to_string()));
    // The display follows through the event stream, a moment after the list.
    let deadline = Instant::now() + Duration::from_secs(30);
    let decision_display = loop {
        if let Some(shown) = live.last_display("decision").filter(|shown| !shown.is_null()) {
            break shown;
        }
        assert!(Instant::now() < deadline, "the decision control was not shown");
        std::thread::sleep(Duration::from_millis(5));
    };
    assert_eq!(decision_display["risk"], "low", "{decision_display}");
    assert!(runtime.decisions.answer(&asked.id, Decision::AllowOnce));

    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the run finished");
    assert!(matches!(outcome, DetachedOutcome::Complete { .. }), "{outcome:?}");
    assert_eq!(runtime.decisions.list().len(), 0);
    let events = live.streams("events");
    assert!(
        events.iter().filter(|event| event["type"] == "decision.request").count() == 1,
        "the low-risk commit asked exactly once: {events:?}"
    );
    let result = events
        .iter()
        .find(|event| event["type"] == "tool.result" && event["body"]["tool_name"] == "code_commit")
        .unwrap_or_else(|| panic!("no commit result: {events:?}"));
    assert_eq!(result["body"]["error"], true, "not planned, so the tool refuses before Craie: {result}");
    let body = result["body"]["result"].as_str().unwrap_or_default();
    assert!(body.contains("No matching plan"), "{body}");
    assert!(!body.contains("role_denied"), "the role ceiling allowed the low commit: {body}");
    let _ = runtime.shutdown_blocking();
    drop(state);
}

#[test]
fn no_ceiling_behaves_as_before() {
    let (state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a project");
    let root = project.path().display().to_string();
    let (factory, offered) = recording(vec![
        Reply::Native(
            "working".into(),
            vec![call("write_file", json!({"path": "notes.txt", "content": "hello"}))],
        ),
        Reply::text("done"),
    ]);
    let mut kernel = AgentKernel::new().with_engine_factory(factory);
    let names = ["read_file", "write_file"];
    // Empty max_risk is no ceiling, as no_ceiling was.
    let inputs = run_inputs(&root, &names, role("", false, &names));
    let live = start_detached(&mut kernel, &runtime, inputs);

    let asked = wait_for_decision(&runtime, &live);
    assert_eq!(asked.tool, "write_file");
    assert_eq!(asked.risk, Risk::Medium, "the question carries the tool's risk");
    assert_eq!(asked.floor, Floor::Mutating);
    assert!(last_offered(&offered).contains(&"write_file".to_string()));
    assert!(runtime.decisions.answer(&asked.id, Decision::AllowOnce));

    let outcome = live.wait_outcome(Duration::from_secs(30)).expect("the run finished");
    assert!(matches!(outcome, DetachedOutcome::Complete { .. }), "{outcome:?}");
    assert_eq!(std::fs::read_to_string(project.path().join("notes.txt")).unwrap(), "hello");
    let events = live.streams("events");
    let ask_event = events.iter().find(|event| event["type"] == "decision.request").expect("ask event");
    assert_eq!(ask_event["body"]["risk"], "medium", "{ask_event}");
    let _ = runtime.shutdown_blocking();
    drop(state);
}

#[test]
fn an_orchestrator_worker_follows_its_own_role_ceiling() {
    let (state, runtime) = runtime();
    let project = tempfile::tempdir().expect("a project");
    let root = project.path().display().to_string();
    let selection = ["read_file", "write_file", "code_commit"];
    let worker = |name: &str, max_risk: &str| WorkerSpec {
        name: name.to_string(),
        title: None,
        description: "tests ceilings".into(),
        role: json!({"name": name, "selector": {"allow_all": true, "max_risk": max_risk}}),
        model: model(),
        toolset: Some(toolset(&root, &selection)),
        acp: None,
    };

    let low = worker("low-worker", "low");
    let gate = low.role_spec().gate();
    assert_eq!(gate.max_risk, Some(Risk::Low), "the worker's own Role sets its ceiling");
    let mut toolbox: ToolBox = agent::toolbox_for(
        Some(&runtime),
        &selection.map(String::from),
        std::slice::from_ref(&root),
        &Value::Null,
    );
    for tool in agent::code_tools(&runtime, &selection.map(String::from), std::slice::from_ref(&root), None) {
        toolbox.add(tool);
    }
    let schemas = toolbox.schemas(&gate);
    let offered: Vec<&str> = schemas.iter().map(|schema| schema.name.as_str()).collect();
    assert!(offered.contains(&"read_file"), "{offered:?}");
    assert!(offered.contains(&"code_commit"), "a low commit is offered: {offered:?}");
    assert!(!offered.contains(&"write_file"), "the worker's low ceiling hides a write: {offered:?}");

    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let (mut ctx, mut events) = BatchCtx::detached();
    ctx.role = gate;
    let results = rt.block_on(
        toolbox
            .execute_batch(vec![call("write_file", json!({"path": "notes.txt", "content": "hello"}))], &ctx),
    );
    assert!(results[0].result.contains("\"error_type\":\"role_denied\""), "{:?}", results[0]);
    assert!(events.try_recv().is_err(), "the worker's ceiling asks nobody");
    assert!(!project.path().join("notes.txt").exists());

    // A worker with its own higher ceiling is not held down by a low-risk caller.
    let high = worker("high-worker", "high");
    let high_gate = high.role_spec().gate();
    assert_eq!(high_gate.max_risk, Some(Risk::High));
    let schemas = toolbox.schemas(&high_gate);
    let offered: Vec<&str> = schemas.iter().map(|schema| schema.name.as_str()).collect();
    assert!(offered.contains(&"write_file"), "the worker's own high ceiling offers a write: {offered:?}");

    // The orchestrator's own low ceiling still offers delegate, whose own level is low.
    let counter = Arc::new(AtomicUsize::new(0));
    let (factory, offered) = recording(vec![Reply::text("planned")]);
    let mut kernel = OrchestratorKernel::new().with_engine_factory(factory);
    let roster = json!([{
        "name": "low-worker",
        "description": "tests ceilings",
        "role": json!({"name": "low-worker", "selector": {"allow_all": true, "max_risk": "low"}}),
        "model": model(),
        "toolset": toolset(&root, &selection),
    }]);
    let inputs = PortValues::new()
        .with("model_obj", model())
        .with("user_prompt", "delegate nothing")
        .with("role", role("low", true, &[]))
        .with("toolset", toolset(&root, &["read_file"]))
        .with("permissions", write_grant(&root))
        .with("workers", roster)
        .with("transcript_ledger", false);
    let mut sink = RecordingSink::new();
    {
        let mut cx = SilkCx::new(&runtime, "uid-orch", &mut sink);
        kernel.compute(&inputs, &mut cx).expect("the orchestrator runs");
    }
    let offered = last_offered(&offered);
    assert!(offered.contains(&"delegate".to_string()), "a low ceiling permits low delegation: {offered:?}");
    assert!(offered.contains(&"delegate_parallel".to_string()), "{offered:?}");
    assert_eq!(counter.load(Ordering::SeqCst), 0);
    let _ = runtime.shutdown_blocking();
    drop(state);
}

#[test]
fn a_worker_with_no_ceiling_keeps_every_tool() {
    let worker = WorkerSpec {
        name: "open-worker".into(),
        title: None,
        description: "no ceiling".into(),
        role: json!({"name": "open-worker", "selector": {"allow_all": true}}),
        model: model(),
        toolset: None,
        acp: None,
    };
    let gate = worker.role_spec().gate();
    assert_eq!(gate.max_risk, None);
    assert_eq!(
        worker.role_spec(),
        RoleSpec {
            name: "open-worker".into(),
            instructions: String::new(),
            allow: None,
            deny: Vec::new(),
            max_risk: None,
            auto_pass: None,
            max_rounds: None
        }
    );
    assert!(orchestrator::workers_of(&PortValues::new().with(
        "workers",
        json!([{
            "name": "open-worker", "model": model(), "role": {"selector": {"allow_all": true}}
        }])
    ))
    .is_ok());
}
