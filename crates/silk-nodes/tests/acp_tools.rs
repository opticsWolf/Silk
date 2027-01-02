// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Tests for the local MCP tool server the coding agent is given: real bridge
//! processes, the scripted fake ACP agent and real `ToolBox` gates.

#[path = "ms10_acp_agent/scripted.rs"]
mod scripted;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use silk_core::fake::{FakeEngine, Reply};
use silk_core::limits::Caps;
use silk_core::toolbox::ToolCtx;
use silk_core::{AutoPass, Decision, DecisionScope, Message, QuestionAnswer, RunControl, UsageLimits};
use silk_mcp::bridge::BRIDGE_FLAG;
use silk_nodes::kinds::acp_agent::{
    AcpAgentKernel, AGENT_CONTROL, APPROVAL_CONTROL, ARGS_CONTROL, COMMAND_CONTROL, CWD_PORT, ENV_CONTROL,
    PROMPT_PORT, RUN_PORT, STATUS_CONTROL, TIMEOUT_CONTROL,
};
use silk_nodes::kinds::acp_worker::AcpWorkerKernel;
use silk_nodes::kinds::agent::{self, DECISION_CONTROL, RESPONSE_PORT, WAITING_TEXT};
use silk_nodes::kinds::talk::TalkEdit;
use silk_nodes::kinds::{model_wire, orchestrator};
use silk_nodes::{
    ActionOutcome, ComputeOutcome, DetachedOutcome, Frame, Outputs, PortValues, RecordingDetachedLive,
    RecordingSink, SilkCx, SilkKernel,
};
use silk_runtime::{RuntimeConfig, SilkRuntime};
use silk_wire::{RunId, ToolCall};

const WAIT: Duration = Duration::from_secs(20);

fn main() {
    if let Some(pos) = std::env::args().position(|arg| arg == BRIDGE_FLAG) {
        let addr = std::env::args().nth(pos + 1).expect("the bridge address");
        std::process::exit(silk_mcp::bridge::run_stdio_bridge(&addr));
    }
    if std::env::args().any(|arg| arg == scripted::FLAG) {
        scripted::peer();
        return;
    }
    let state = tempfile::tempdir().expect("a temporary root");
    let config = RuntimeConfig::at(state.path().join("silk")).environment_only();
    let runtime = SilkRuntime::builder().config(config).build().expect("a Silk runtime");
    runtime.decisions.mark_typed_answers();
    let work = state.path().join("work");
    let root = work.join("root");
    let outside = work.join("outside.txt");
    std::fs::create_dir_all(&root).unwrap();
    let log = state.path().join("scripted.log");
    let bench = Bench { runtime: runtime.clone(), work: work.clone(), log: log.clone() };

    let mut kernel = AcpAgentKernel::default();
    let state_after = a_tool_call_works(&bench, &mut kernel, &root);
    let session = state_after["session"].as_str().unwrap().to_string();
    a_list_once_agent_starts_soon_and_is_not_reported_unconnected(&bench, &root);
    a_standalone_coding_agent_asks_user_over_tools(&bench, &root);
    a_model_lead_gets_a_coding_agent_workers_question(&bench, &root);
    a_coding_agent_lead_gets_a_model_workers_question(&bench, &root);
    a_call_that_must_ask_does_and_both_answers_reach(&bench, &mut kernel, &root, &outside);
    a_refused_risk_does_not_ask(&bench, &root, &log);
    a_wrong_or_missing_secret_lists_nothing(&bench, &mut kernel, &root, &log);
    an_old_secret_stops_working(&bench, &mut kernel, &root, &log);
    two_sessions_stay_apart(&bench, &root, &log);
    stop_during_a_waiting_call_leaves_nothing(&bench, &mut kernel, &root, &log);
    an_acp_worker_is_native_and_plain_compute_gives_workers(&bench);
    worker_mode_describes_the_node_and_passes_the_chain(&bench);
    a_coding_agent_node_always_runs_itself(&bench);
    an_orchestrator_delegates_to_a_coding_agent_worker(&bench);
    a_coding_agent_worker_question_has_the_workers_chain(&bench);
    stopping_the_lead_stops_a_delegated_coding_agent(&bench);
    a_coding_agent_lead_delegates_over_mcp(&bench, &root);
    a_coding_agent_lead_lists_its_team_without_running_workers(&bench, &root);
    a_lead_and_its_coding_agent_worker_share_a_worktree(&bench);
    a_worker_stays_single_and_others_run_in_parallel(&bench);
    two_teams_run_the_same_named_coding_agent_worker_side_by_side(&bench);
    a_missing_program_is_reported_plainly(&bench);
    a_worker_that_does_not_report_usage_says_so(&bench);
    a_stopped_run_keeps_session(&bench, &root);
    a_changed_tool_inputs_rebuild_server(&bench, &root);
    a_reused_lead_uses_current_live_and_fresh_budget(&bench, &root);
    a_tool_events_stream_and_drain(&bench, &root);
    a_cancelled_delegation_stops_children(&bench, &root);
    a_dropped_delegations_stop_children(&bench);
    let _ = session;
    drop(kernel);
    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
}

struct Bench {
    runtime: Arc<SilkRuntime>,
    work: PathBuf,
    log: PathBuf,
}

fn write_grant(root: &Path) -> Value {
    let root = root.display().to_string();
    json!({"root": root, "roots": [root], "entries": [{"path": root, "mode": "read_write"}]})
}

fn toolset(root: &Path, selection: &[&str]) -> Value {
    json!({"recipe": [], "roots": [root.display().to_string()], "selection": selection})
}

impl Bench {
    fn inputs(&self, prompt: &str, toolset: Value, role: Value, permissions: Value) -> PortValues {
        let mut inputs = PortValues::new()
            .with(PROMPT_PORT, prompt)
            .with(AGENT_CONTROL, "custom")
            .with(APPROVAL_CONTROL, "ask")
            .with(CWD_PORT, self.work.to_string_lossy().to_string())
            .with(COMMAND_CONTROL, std::env::current_exe().unwrap().to_string_lossy().to_string())
            .with(ARGS_CONTROL, format!("{} \"{}\"", scripted::FLAG, self.log.display()))
            .with(TIMEOUT_CONTROL, 60)
            .with("toolset", toolset);
        if !role.is_null() {
            inputs = inputs.with("role", role);
        }
        if !permissions.is_null() {
            inputs = inputs.with("permissions", permissions);
        }
        inputs
    }

    fn node(&self, log: &Path, prompt: &str) -> PortValues {
        PortValues::new()
            .with(PROMPT_PORT, prompt)
            .with(AGENT_CONTROL, "custom")
            .with(APPROVAL_CONTROL, "ask")
            .with(CWD_PORT, self.work.to_string_lossy().to_string())
            .with(COMMAND_CONTROL, std::env::current_exe().unwrap().to_string_lossy().to_string())
            .with(ARGS_CONTROL, format!("{} \"{}\"", scripted::FLAG, log.display()))
            .with(TIMEOUT_CONTROL, 60)
    }

    fn press_run(&self, kernel: &mut AcpAgentKernel, action: &str) {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::new(&self.runtime, "uid-acp-tools", &mut sink);
        let outcome = kernel.on_action(action, &mut cx).expect("an action");
        assert_eq!(outcome, ActionOutcome::Reevaluate, "{action} asks for a run");
    }

    fn start(&self, kernel: &mut AcpAgentKernel, inputs: &PortValues) -> Arc<RecordingDetachedLive> {
        self.start_titled(kernel, inputs, None)
    }

    fn start_titled(
        &self,
        kernel: &mut AcpAgentKernel,
        inputs: &PortValues,
        title: Option<&str>,
    ) -> Arc<RecordingDetachedLive> {
        let live = RecordingDetachedLive::shared();
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::new(&self.runtime, "uid-acp-tools", &mut sink)
            .with_detached_live(live.clone())
            .with_title(title.map(str::to_string));
        match kernel.compute_or_detach(inputs, &mut cx).expect("the run starts") {
            ComputeOutcome::Detached { .. } => live,
            other => panic!("a detached run expected, got {other:?}"),
        }
    }

    fn pulse(&self, kernel: &mut AcpAgentKernel, payload: Value) {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::new(&self.runtime, "uid-acp-tools", &mut sink);
        kernel.on_pulse(RUN_PORT, &payload, &mut cx).expect("a pulse");
    }

    fn question(&self, live: &RecordingDetachedLive) -> silk_core::DecisionRequest {
        until("a decision", || {
            assert!(live.outcome().is_none(), "the run ended first: {:?}", live.outcome());
            self.runtime.decisions.list().into_iter().next()
        })
    }
}

fn until<T>(what: &str, mut look: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + WAIT;
    loop {
        if let Some(found) = look() {
            return found;
        }
        assert!(Instant::now() < deadline, "{what} did not come");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn ended(live: &RecordingDetachedLive) -> (Outputs, String, Value) {
    let outcome = match live.wait_outcome(WAIT) {
        Some(outcome) => outcome,
        None => panic!(
            "the run did not end; events: {:?}; displays: {:?}",
            live.streams("events"),
            live.displays("status")
        ),
    };
    match outcome {
        DetachedOutcome::Complete { outputs, displays, state, .. } => {
            let line = displays
                .first()
                .map(|(_, value)| value.as_str().unwrap_or_default().to_string())
                .unwrap_or_default();
            (outputs, line, state.unwrap_or(Value::Null))
        }
        DetachedOutcome::Failed { message } => panic!("the run failed: {message}"),
    }
}

fn last_mcp(log: &Path, kind: &str) -> Value {
    scripted::requests(log)
        .into_iter()
        .rev()
        .find(|request| request["request"] == kind)
        .unwrap_or_else(|| panic!("no {kind} recorded"))
}

fn a_tool_call_works(bench: &Bench, kernel: &mut AcpAgentKernel, root: &Path) -> Value {
    let inputs =
        bench.inputs("mcp-list", toolset(root, &["write_file", "read_file"]), Value::Null, write_grant(root));
    let live = bench.start(kernel, &inputs);
    let (outputs, line, state) = ended(&live);
    let listed = last_mcp(&bench.log, "mcp.list");
    let names: Vec<String> =
        listed["tools"].as_array().unwrap().iter().filter_map(Value::as_str).map(str::to_string).collect();
    assert!(names.contains(&"write_file".to_string()), "{names:?}");
    assert!(names.contains(&"read_file".to_string()), "{names:?}");
    assert!(line.contains("2 Silk tools mounted"), "{line}");
    assert!(outputs.get("response").and_then(Value::as_str).unwrap_or_default().contains("tools:"));
    drop(live);

    let live = bench.start(
        kernel,
        &bench.inputs(
            r#"mcp-call write_file {"path":"note.txt","content":"hello\n"}"#,
            toolset(root, &["write_file", "read_file"]),
            Value::Null,
            write_grant(root),
        ),
    );
    let asked = bench.question(&live);
    assert_eq!(asked.tool, "write_file");
    assert!(bench.runtime.decisions.answer(&asked.id, Decision::AllowOnce));
    let (outputs, _, _) = ended(&live);
    assert_eq!(std::fs::read_to_string(root.join("note.txt")).unwrap(), "hello\n");
    assert!(outputs.get("response").and_then(Value::as_str).unwrap_or_default().contains("mcp:"));
    let call = last_mcp(&bench.log, "mcp.call");
    assert_eq!(call["error"], false, "{call}");
    state
}

fn a_call_that_must_ask_does_and_both_answers_reach(
    bench: &Bench,
    kernel: &mut AcpAgentKernel,
    root: &Path,
    outside: &Path,
) {
    let _ = std::fs::remove_file(root.join("note.txt"));
    let inputs = bench.inputs(
        r#"mcp-call write_file {"path":"note.txt","content":"yes"}"#,
        toolset(root, &["write_file", "read_file"]),
        Value::Null,
        write_grant(root),
    );
    let live = bench.start(kernel, &inputs);
    let asked = bench.question(&live);
    assert_eq!(asked.tool, "write_file");
    let run = bench.runtime.runs.get(&silk_wire::RunId::from(asked.run_id.clone())).expect("the run");
    assert_eq!(run.snapshot().agent, "Custom", "under the coding agent's name");
    assert!(bench.runtime.decisions.answer(&asked.id, Decision::AllowOnce));
    ended(&live);
    assert_eq!(std::fs::read_to_string(root.join("note.txt")).unwrap(), "yes");
    assert_eq!(last_mcp(&bench.log, "mcp.call")["error"], false);

    let _ = std::fs::remove_file(root.join("note.txt"));
    let live = bench.start(kernel, &inputs);
    let asked = bench.question(&live);
    assert!(bench.runtime.decisions.answer(&asked.id, Decision::deny("no")));
    let (outputs, _, _) = ended(&live);
    assert!(!root.join("note.txt").exists());
    let call = last_mcp(&bench.log, "mcp.call");
    assert_eq!(call["error"], true, "{call}");
    assert!(call["text"].as_str().unwrap_or_default().contains("not approved"), "{call}");
    assert!(outputs.get("response").and_then(Value::as_str).unwrap_or_default().contains("mcp:"));

    let live = bench.start(
        kernel,
        &bench.inputs(
            r#"mcp-call write_file {"path":"../outside.txt","content":"no"}"#,
            toolset(root, &["write_file", "read_file"]),
            Value::Null,
            write_grant(root),
        ),
    );
    let asked = bench.question(&live);
    assert!(bench.runtime.decisions.answer(&asked.id, Decision::AllowOnce));
    ended(&live);
    assert!(!outside.exists(), "a file outside the root is never written");
    let call = last_mcp(&bench.log, "mcp.call");
    let text = call["text"].as_str().unwrap_or_default();
    assert!(text.contains("not covered") || call["error"] == true, "{call}");
    assert!(bench.runtime.decisions.list().is_empty());
}

fn a_refused_risk_does_not_ask(bench: &Bench, root: &Path, log: &Path) {
    let role = json!({"name": "low", "instructions": "", "selector": {"allow_all": true, "max_risk": "low"}});
    let kernel = {
        let mut kernel = AcpAgentKernel::default();
        let live = bench.start(
            &mut kernel,
            &bench.inputs(
                r#"mcp-call write_file {"path":"risk.txt","content":"no"}"#,
                toolset(root, &["write_file"]),
                role,
                write_grant(root),
            ),
        );
        let (_, _, _) = ended(&live);
        assert!(bench.runtime.decisions.list().is_empty(), "a ceiling refusal never asks");
        let call = last_mcp(log, "mcp.call");
        assert_eq!(call["error"], true, "{call}");
        let text = call["text"].as_str().unwrap_or_default();
        assert!(text.contains("role_denied"), "{text}");
        assert!(text.contains("ceiling of low"), "{text}");
        assert!(!root.join("risk.txt").exists());
        kernel
    };
    drop(kernel);
}

fn a_wrong_or_missing_secret_lists_nothing(
    bench: &Bench,
    kernel: &mut AcpAgentKernel,
    root: &Path,
    log: &Path,
) {
    for command in ["mcp-wrong-secret", "mcp-no-secret"] {
        let live = bench.start(
            kernel,
            &bench.inputs(command, toolset(root, &["write_file"]), Value::Null, write_grant(root)),
        );
        let (outputs, _, _) = ended(&live);
        assert_eq!(outputs.get("response").and_then(Value::as_str), Some("refused"), "{command}");
        let recorded = scripted::requests(log)
            .into_iter()
            .rev()
            .find(|request| request["request"] == "mcp.secret" && request["kind"] == command)
            .expect("the secret attempt is recorded");
        assert_eq!(recorded["accepted"], false, "{command}: {recorded}");
    }
}

fn an_old_secret_stops_working(bench: &Bench, kernel: &mut AcpAgentKernel, root: &Path, log: &Path) {
    let inputs = bench.inputs("mcp-list", toolset(root, &["write_file"]), Value::Null, write_grant(root));
    let live = bench.start(kernel, &inputs);
    let (_, _, state) = ended(&live);
    let last_id = state["history"].as_array().unwrap().last().unwrap()["id"].as_str().unwrap().to_string();
    let mut sink = RecordingSink::new();
    let mut cx = SilkCx::new(&bench.runtime, "uid-acp-tools", &mut sink);
    kernel.edit_talk(&TalkEdit::Fork { entry: last_id }, &mut cx).unwrap();

    let live = bench.start(
        kernel,
        &bench.inputs("mcp-old-secret", toolset(root, &["write_file"]), Value::Null, write_grant(root)),
    );
    let (outputs, _, _) = ended(&live);
    assert_eq!(outputs.get("response").and_then(Value::as_str), Some("refused"));
    let recorded = scripted::requests(log)
        .into_iter()
        .rev()
        .find(|request| request["request"] == "mcp.secret" && request["kind"] == "mcp-old-secret")
        .expect("the old-secret attempt is recorded");
    assert_eq!(recorded["accepted"], false, "{recorded}");
}

fn two_sessions_stay_apart(bench: &Bench, root: &Path, log: &Path) {
    let other = bench.work.join("other-root");
    std::fs::create_dir_all(&other).unwrap();
    let mut first = AcpAgentKernel::default();
    let mut second = AcpAgentKernel::default();
    let first_live = bench.start(
        &mut first,
        &bench.inputs(
            r#"mcp-call write_file {"path":"only.txt","content":"first"}"#,
            toolset(root, &["write_file"]),
            Value::Null,
            write_grant(root),
        ),
    );
    let second_live = bench.start(
        &mut second,
        &bench.inputs(
            r#"mcp-call write_file {"path":"only.txt","content":"second"}"#,
            toolset(&other, &["write_file"]),
            Value::Null,
            write_grant(&other),
        ),
    );
    let asked = until("two decisions", || {
        let open = bench.runtime.decisions.list();
        (open.len() == 2).then_some(open)
    });
    assert_ne!(asked[0].run_id, asked[1].run_id, "two runs, two approvals");
    for question in asked {
        bench.runtime.decisions.answer(&question.id, Decision::AllowOnce);
    }
    ended(&first_live);
    ended(&second_live);
    assert_eq!(std::fs::read_to_string(root.join("only.txt")).unwrap(), "first");
    assert_eq!(std::fs::read_to_string(other.join("only.txt")).unwrap(), "second");
    let _ = log;
}

fn stop_during_a_waiting_call_leaves_nothing(
    bench: &Bench,
    kernel: &mut AcpAgentKernel,
    root: &Path,
    log: &Path,
) {
    let _ = std::fs::remove_file(root.join("stop.txt"));
    let live = bench.start(
        kernel,
        &bench.inputs(
            r#"mcp-call write_file {"path":"stop.txt","content":"no"}"#,
            toolset(root, &["write_file"]),
            Value::Null,
            write_grant(root),
        ),
    );
    bench.question(&live);
    bench.pulse(kernel, json!({"action": "stop"}));
    let (outputs, line, _) = ended(&live);
    assert!(bench.runtime.decisions.is_empty(), "no waiting question is left behind");
    assert!(!root.join("stop.txt").exists());
    assert!(line.contains("was stopped"), "{line}");
    assert!(outputs.get("events").is_some());
    let _ = log;
}

fn evaluate_node<K: SilkKernel>(bench: &Bench, kernel: &mut K, inputs: &PortValues) -> (Outputs, String) {
    let mut sink = RecordingSink::new();
    let outputs = {
        let mut cx = SilkCx::new(&bench.runtime, "uid-acp-tools", &mut sink);
        kernel.compute(inputs, &mut cx).expect("the node evaluates")
    };
    let line = sink.last_display(STATUS_CONTROL).and_then(Value::as_str).unwrap_or_default().to_string();
    (outputs, line)
}

fn describe_worker(bench: &Bench, log: &Path, extras: impl FnOnce(PortValues) -> PortValues) -> Value {
    let mut kernel = AcpWorkerKernel;
    let inputs = extras(bench.node(log, "unused"));
    let (outputs, _) = evaluate_node(bench, &mut kernel, &inputs);
    let workers = outputs.get("workers").cloned().expect("the workers output");
    workers.as_array().and_then(|rows| rows.last()).cloned().expect("a worker descriptor")
}

fn wait_processes_closed(log: &Path, expected: usize) {
    until("the scripted workers closed", || {
        let requests = scripted::requests(log);
        let started = requests.iter().filter(|row| row["request"] == "initialize").count();
        let closed = requests.iter().filter(|row| row["request"] == "bye").count();
        (started == expected && closed == started).then_some(())
    });
}

fn model() -> Value {
    model_wire::to_value(&model_wire::pool("gguf:test", None))
}

fn model_call(id: &str, name: &str, args: Value) -> ToolCall {
    ToolCall {
        call_id: id.to_string(),
        tool_name: name.to_string(),
        tool_args: args.as_object().cloned().unwrap_or_default(),
    }
}

fn scripted_factory_with_seen(
    scripts: Vec<Vec<Reply>>,
) -> (agent::EngineFactory, Arc<Mutex<Vec<Vec<Message>>>>) {
    let runs = Arc::new(Mutex::new(VecDeque::from(scripts)));
    let seen: Arc<Mutex<Vec<Vec<Message>>>> = Arc::default();
    let seen_for = Arc::clone(&seen);
    let factory: agent::EngineFactory = Arc::new(move |_model, _session, _system| {
        let script = runs
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .pop_front()
            .unwrap_or_else(|| vec![Reply::Text("(no scripted answer)".to_string())]);
        let mut engine = FakeEngine::new(script);
        engine.native = true;
        engine.prompt_tokens = Some(4);
        engine.seen = Arc::clone(&seen_for);
        Ok(engine.boxed())
    });
    (factory, seen)
}

fn scripted_factory(scripts: Vec<Vec<Reply>>) -> agent::EngineFactory {
    scripted_factory_with_seen(scripts).0
}

fn describe_worker_titled(
    bench: &Bench,
    log: &Path,
    title: &str,
    extras: impl FnOnce(PortValues) -> PortValues,
) -> Value {
    let mut kernel = AcpWorkerKernel;
    let inputs = extras(bench.node(log, "unused"));
    let mut sink = RecordingSink::new();
    let outputs = {
        let mut cx =
            SilkCx::new(&bench.runtime, "uid-acp-tools", &mut sink).with_title(Some(title.to_string()));
        kernel.compute(&inputs, &mut cx).expect("the worker node evaluates")
    };
    let workers = outputs.get("workers").cloned().expect("the workers output");
    workers.as_array().and_then(|rows| rows.last()).cloned().expect("a worker descriptor")
}

fn progress_messages(live: &RecordingDetachedLive) -> Vec<String> {
    live.frames()
        .into_iter()
        .filter_map(|frame| match frame {
            Frame::Progress { message: Some(message), .. } => Some(message),
            _ => None,
        })
        .collect()
}

fn wait_question_answering_delegation(bench: &Bench, prompt: &str) -> silk_core::QuestionRequest {
    until("the agent's question", || {
        for request in bench.runtime.decisions.list() {
            if request.tool == AutoPass::Low.grant_name() {
                assert!(
                    bench.runtime.decisions.answer(&request.id, Decision::AllowOnce),
                    "let low risk pass"
                );
            }
        }
        bench.runtime.decisions.questions().into_iter().find(|question| question.prompt == prompt)
    })
}

fn a_list_once_agent_starts_soon_and_is_not_reported_unconnected(bench: &Bench, root: &Path) {
    let tmp = tempfile::tempdir().unwrap();
    let log = tmp.path().join("list-once.log");
    let mut kernel = AcpAgentKernel::default();
    let inputs = bench.inputs("mcp-list", toolset(root, &["read_file"]), Value::Null, Value::Null).with(
        ARGS_CONTROL,
        format!("{} \"{}\" {}", scripted::FLAG, log.display(), scripted::LIST_TOOLS_ONCE),
    );
    let started = Instant::now();
    let live = bench.start(&mut kernel, &inputs);
    let (outputs, line, _) = ended(&live);
    let elapsed = started.elapsed();
    assert!(elapsed < Duration::from_secs(5), "a list-once agent started after {elapsed:?}: {line}");
    assert!(!line.contains("did not connect"), "a list-once agent did connect: {line}");
    let response = outputs.get("response").and_then(Value::as_str).unwrap_or_default();
    assert!(response.contains("tools:"), "{response}");
    drop(kernel);
    wait_processes_closed(&log, 1);
}

fn a_standalone_coding_agent_asks_user_over_tools(bench: &Bench, root: &Path) {
    let tmp = tempfile::tempdir().unwrap();
    let log = tmp.path().join("ask-user.log");
    let mut kernel = AcpAgentKernel::default();
    let inputs = bench
        .inputs(
            r#"mcp-call ask_user {"prompt":"Which branch?","choices":["main","dev"]}"#,
            toolset(root, &["ask_user"]),
            Value::Null,
            Value::Null,
        )
        .with(ARGS_CONTROL, format!("{} \"{}\"", scripted::FLAG, log.display()))
        .with(TIMEOUT_CONTROL, 3);
    let live = bench.start_titled(&mut kernel, &inputs, Some("Standalone"));
    let question = until("the agent's question", || {
        assert!(live.outcome().is_none(), "the run ended first: {:?}", live.outcome());
        assert!(bench.runtime.decisions.list().is_empty(), "ask_user never asks for approval");
        bench.runtime.decisions.questions().into_iter().find(|q| q.prompt == "Which branch?")
    });
    assert_eq!(question.chain, vec!["Standalone".to_string()]);
    assert_eq!(question.choices, Some(vec!["main".to_string(), "dev".to_string()]));
    assert!(live.displays(DECISION_CONTROL).iter().all(Value::is_null), "a question never fills the control");
    assert_eq!(progress_messages(&live).last().map(String::as_str), Some(WAITING_TEXT));
    let worker_id = question.run_id.clone();
    let worker_run = bench.runtime.runs.get(&RunId::from(worker_id)).expect("the agent run");
    assert_eq!(worker_run.snapshot().node.as_deref(), Some("uid-acp-tools"));

    // The work clock is paused while the question waits: a three-second turn
    // still finishes after waiting longer than that for the answer.
    std::thread::sleep(Duration::from_millis(3300));
    assert!(live.outcome().is_none(), "the open question paused the work clock: {:?}", live.outcome());
    assert!(bench.runtime.decisions.questions().iter().any(|q| q.id == question.id));
    bench
        .runtime
        .decisions
        .answer_question(&question.id, &QuestionAnswer::Text { text: "release".into() })
        .unwrap();
    let (outputs, _, _) = ended(&live);
    let response = outputs.get("response").and_then(Value::as_str).unwrap_or_default();
    assert!(response.contains("mcp: release"), "{response}");
    let recorded = last_mcp(&log, "mcp.call");
    assert_eq!(recorded["error"], false, "{recorded}");
    assert_eq!(recorded["text"], "release");
    assert!(bench.runtime.decisions.questions().is_empty());
    drop(kernel);
    wait_processes_closed(&log, 1);
}

fn a_model_lead_gets_a_coding_agent_workers_question(bench: &Bench, root: &Path) {
    let tmp = tempfile::tempdir().unwrap();
    let worker_log = tmp.path().join("model-lead-worker.log");
    let descriptor = describe_worker_titled(bench, &worker_log, "Coder", |inputs| {
        inputs
            .with("worker_name", "coder")
            .with("description", "asks the person")
            .with("toolset", toolset(root, &["ask_user"]))
    });
    assert_eq!(descriptor["title"], "Coder");
    let task = r#"mcp-call ask_user {"prompt":"Which colour?","choices":["red","blue"]}"#;
    let mut kernel =
        orchestrator::OrchestratorKernel::new().with_engine_factory(scripted_factory(vec![vec![
            Reply::Native(
                "delegating".into(),
                vec![model_call("p1", "delegate", json!({"worker": "coder", "task": task}))],
            ),
            Reply::Text("lead done".into()),
        ]]));
    let live = RecordingDetachedLive::shared();
    let inputs = PortValues::new()
        .with("model_obj", model())
        .with("user_prompt", "delegate")
        .with("transcript_ledger", false)
        .with("workers", json!([descriptor]))
        .with("max_depth", 2);
    let root_id = {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::new(&bench.runtime, "uid-model-lead", &mut sink)
            .with_detached_live(live.clone())
            .with_title(Some("Lead".into()));
        match kernel.compute_or_detach(&inputs, &mut cx).expect("the orchestrator starts") {
            ComputeOutcome::Detached { token } => token,
            ComputeOutcome::Done(_) => panic!("the orchestrator should detach"),
        }
    };
    let question = wait_question_answering_delegation(bench, "Which colour?");
    assert_eq!(question.chain, vec!["Lead".to_string(), "Coder".to_string()]);
    let worker_id = format!("delegate-{root_id}-coder");
    assert_eq!(question.run_id, worker_id);
    let root_run = bench.runtime.runs.get(&RunId::from(root_id.clone())).expect("the model lead's run");
    let children: Vec<String> =
        root_run.control().children().iter().map(|child| child.label().to_string()).collect();
    assert_eq!(children, vec!["Coder".to_string()], "the lead's control shows its coding-agent worker");
    assert!(bench.runtime.runs.get(&RunId::from(worker_id.clone())).is_some());
    assert_eq!(
        bench.runtime.runs.get(&RunId::from(worker_id)).expect("worker run").snapshot().agent,
        "coder"
    );
    bench
        .runtime
        .decisions
        .answer_question(&question.id, &QuestionAnswer::Text { text: "blue".into() })
        .unwrap();
    let outcome = live.wait_outcome(WAIT).expect("the lead finishes");
    let outputs = match outcome {
        DetachedOutcome::Complete { outputs, .. } => outputs,
        DetachedOutcome::Failed { message } => panic!("the lead failed: {message}"),
    };
    assert_eq!(outputs.get(RESPONSE_PORT).and_then(Value::as_str), Some("lead done"));
    assert!(bench.runtime.decisions.questions().is_empty());
    assert!(bench.runtime.runs.is_empty());
    let recorded = last_mcp(&worker_log, "mcp.call");
    assert_eq!(recorded["error"], false, "{recorded}");
    assert_eq!(recorded["text"], "blue");
    wait_processes_closed(&worker_log, 1);
}

fn a_coding_agent_lead_gets_a_model_workers_question(bench: &Bench, root: &Path) {
    let tmp = tempfile::tempdir().unwrap();
    let lead_log = tmp.path().join("lead-asks-worker.log");
    let worker = json!({
        "name": "asker",
        "title": "Asker",
        "description": "asks the person",
        "role": {"name": "asker", "instructions": "obey the task"},
        "model": model(),
        "toolset": toolset(root, &["ask_user"]),
        "usage_limits": null,
    });
    let (worker_factory, seen) = scripted_factory_with_seen(vec![vec![
        Reply::Native("asking".into(), vec![model_call("w1", "ask_user", json!({"prompt": "Which env?"}))]),
        Reply::Text("worker done".into()),
    ]]);
    let mut lead = AcpAgentKernel::default().with_worker_engine_factory(worker_factory);
    let inputs = bench
        .node(&lead_log, r#"mcp-call delegate {"worker":"asker","task":"ask the person"}"#)
        .with("toolset", toolset(root, &["read_file"]))
        .with("team", json!([worker]))
        .with("max_depth", 2);
    let live = bench.start_titled(&mut lead, &inputs, Some("Lead"));
    let question = wait_question_answering_delegation(bench, "Which env?");
    assert_eq!(question.chain, vec!["Lead".to_string(), "Asker".to_string()]);
    let worker_id = question.run_id.clone();
    let lead_id = worker_id
        .strip_prefix("delegate-")
        .and_then(|rest| rest.strip_suffix("-asker"))
        .expect("the unique per-team run id")
        .to_string();
    let lead_run = bench.runtime.runs.get(&RunId::from(lead_id)).expect("the coding agent lead's run");
    let children: Vec<String> =
        lead_run.control().children().iter().map(|child| child.label().to_string()).collect();
    assert_eq!(children, vec!["Asker".to_string()], "the lead node shows its model worker");
    assert_eq!(progress_messages(&live).last().map(String::as_str), Some(WAITING_TEXT));
    bench
        .runtime
        .decisions
        .answer_question(&question.id, &QuestionAnswer::Text { text: "staging".into() })
        .unwrap();
    let (outputs, _, _) = ended(&live);
    let response = outputs.get("response").and_then(Value::as_str).unwrap_or_default();
    assert!(response.contains("worker done"), "{response}");
    let history = serde_json::to_string(&*seen.lock().unwrap_or_else(|error| error.into_inner())).unwrap();
    assert!(history.contains("staging"), "the answer reached the worker: {history}");
    assert!(bench.runtime.decisions.questions().is_empty());
    assert!(bench.runtime.runs.is_empty());
    drop(lead);
    wait_processes_closed(&lead_log, 1);
}

fn an_acp_worker_is_native_and_plain_compute_gives_workers(bench: &Bench) {
    let declaration = AcpWorkerKernel::declaration();
    assert_eq!(declaration["execution"], "native", "Weave evaluates it without a Run press");
    assert!(
        !matches!(declaration["execution"].as_str(), Some("manual" | "threaded_manual" | "process_manual")),
        "a manual node is never computed by Weave on its own"
    );
    let log = bench.work.join("native-worker-never-started.log");
    let mut kernel = AcpWorkerKernel;
    let inputs = bench
        .node(&log, "unused")
        .with(CWD_PORT, bench.work.display().to_string())
        .with("worker_name", "coder");
    let (outputs, line) = evaluate_node(bench, &mut kernel, &inputs);
    let workers = outputs.get("workers").cloned().expect("a plain compute gives workers");
    let rows = workers.as_array().expect("a worker chain");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["kind"], "acp");
    assert_eq!(rows[0]["name"], "coder");
    assert!(line.contains("Worker 'coder' ready"), "{line}");
    assert!(!log.exists(), "describing the worker never starts its program");
    assert!(bench.runtime.runs.is_empty(), "describing the worker starts no run");
}

fn worker_mode_describes_the_node_and_passes_the_chain(bench: &Bench) {
    let tmp = tempfile::tempdir().unwrap();
    let folder = tmp.path().join("worker-cwd");
    std::fs::create_dir_all(&folder).unwrap();
    let log = tmp.path().join("never-started.log");
    let secret = "team-secret-value-9f3a";
    std::env::set_var("SILK_TEAM_TEST_SECRET", secret);
    let mut kernel = AcpWorkerKernel;
    let chain = json!([{"name": "first", "model": {}}]);
    let inputs = bench
        .node(&log, "ignored")
        .with(CWD_PORT, folder.display().to_string())
        .with(ENV_CONTROL, "SILK_TEAM_TEST_SECRET")
        .with("worker_name", "coder")
        .with("description", " writes code ")
        .with("workers_in", chain.clone());
    let (outputs, line) = evaluate_node(bench, &mut kernel, &inputs);
    let workers = outputs.get("workers").cloned().expect("workers output");
    let rows = workers.as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0], chain[0], "the chain so far stays first");
    let descriptor = &rows[1];
    assert_eq!(descriptor["kind"], "acp");
    assert_eq!(descriptor["name"], "coder");
    assert_eq!(descriptor["description"], "writes code");
    assert_eq!(descriptor["agent"], "custom");
    assert_eq!(descriptor["approval"], "ask");
    assert_eq!(descriptor["cwd"], folder.display().to_string());
    assert_eq!(descriptor["env_passthrough"], json!(["SILK_TEAM_TEST_SECRET"]));
    let text = descriptor.to_string();
    assert!(!text.contains(secret), "the descriptor never carries a secret value: {text}");
    assert!(!text.contains(BRIDGE_FLAG), "nothing of the tool server bridge: {text}");
    assert!(!text.contains("SILK-MCP"), "nothing of the tool server protocol: {text}");
    assert!(line.contains("Worker 'coder' ready"), "{line}");
    assert!(line.contains(&folder.display().to_string()), "the folder is shown: {line}");
    assert!(bench.runtime.runs.is_empty(), "evaluation starts no run");
    assert!(!log.exists(), "evaluation starts no program");

    // A duplicate name is a status line, and the chain is unchanged.
    let duplicate = json!([{"name": "coder", "model": {}}]);
    let inputs =
        bench.node(&log, "ignored").with("worker_name", "coder").with("workers_in", duplicate.clone());
    let (outputs, line) = evaluate_node(bench, &mut kernel, &inputs);
    assert_eq!(outputs.get("workers").unwrap(), &duplicate);
    assert!(line.contains("already in chain"), "{line}");

    // A missing name is a status line, and the chain is unchanged.
    let keep = json!([{"name": "keep", "model": {}}]);
    let inputs = bench.node(&log, "ignored").with("workers_in", keep.clone());
    let (outputs, line) = evaluate_node(bench, &mut kernel, &inputs);
    assert_eq!(outputs.get("workers").unwrap(), &keep);
    assert!(line.contains("no worker name"), "{line}");

    // A workspace on the node and a different one on its toolset is refused.
    let first = tmp.path().join("ws-one");
    let second = tmp.path().join("ws-two");
    std::fs::create_dir_all(&first).unwrap();
    std::fs::create_dir_all(&second).unwrap();
    let ws_one = json!({
        "project": first.display().to_string(),
        "folder": first.display().to_string(),
        "branch": "main",
        "shared": false,
    });
    let ws_two = json!({
        "project": second.display().to_string(),
        "folder": second.display().to_string(),
        "branch": "main",
        "shared": false,
    });
    let tool = json!({"recipe": [], "roots": [second.display().to_string()], "workspace": ws_two});
    let inputs = bench
        .node(&log, "ignored")
        .with("worker_name", "coder")
        .with("workspace", ws_one)
        .with("toolset", tool);
    let (outputs, line) = evaluate_node(bench, &mut kernel, &inputs);
    assert_eq!(outputs.get("workers").unwrap(), &json!([]));
    assert!(line.contains("different workspace"), "{line}");
    assert!(!log.exists(), "no refusal started a program");
    assert!(bench.runtime.runs.is_empty());
}

fn a_coding_agent_node_always_runs_itself(bench: &Bench) {
    let tmp = tempfile::tempdir().unwrap();
    let folder = tmp.path().join("agent-cwd");
    std::fs::create_dir_all(&folder).unwrap();
    let log = tmp.path().join("agent-run.log");
    let mut kernel = AcpAgentKernel::default();
    let inputs = bench.node(&log, "hello").with(CWD_PORT, folder.display().to_string()).with("max_depth", 2);
    let (outputs, line) = evaluate_node(bench, &mut kernel, &inputs);
    assert_eq!(outputs.get("response"), Some(&json!("Ok")), "a plain evaluation runs the agent");
    assert!(outputs.get("workers").is_none(), "silk.acp_agent has no worker chain output");
    assert!(line.contains("Worked in"), "the folder is in the status: {line}");
    assert!(line.contains(&folder.display().to_string()), "{line}");
    let prompts: Vec<Value> =
        scripted::requests(&log).into_iter().filter(|row| row["request"] == "session/prompt").collect();
    assert_eq!(prompts.len(), 1);
    assert_eq!(prompts[0]["text"], "hello");

    bench.press_run(&mut kernel, "btn_run");
    bench.pulse(&mut kernel, json!({"text": "second"}));
    let live = bench.start(&mut kernel, &inputs);
    let (outputs, _, _) = ended(&live);
    assert_eq!(outputs.get("response"), Some(&json!("Ok")));
    assert!(outputs.get("workers").is_none());
    let prompts: Vec<Value> =
        scripted::requests(&log).into_iter().filter(|row| row["request"] == "session/prompt").collect();
    assert_eq!(prompts.len(), 2);
    assert_eq!(prompts[1]["text"], "second");
    drop(kernel);
    wait_processes_closed(&log, 1);
}

fn an_orchestrator_delegates_to_a_coding_agent_worker(bench: &Bench) {
    let tmp = tempfile::tempdir().unwrap();
    let worker_dir = tmp.path().join("worker-dir");
    std::fs::create_dir_all(&worker_dir).unwrap();
    let worker_log = tmp.path().join("worker.log");
    let role = json!({
        "name": "team-worker",
        "instructions": "Follow the team rules.",
        "selector": {"allow_all": true},
    });
    let mut worker_kernel = AcpWorkerKernel;
    let worker_inputs = bench
        .node(&worker_log, "unused")
        .with(CWD_PORT, worker_dir.display().to_string())
        .with("worker_name", "coder")
        .with("description", "writes code")
        .with("role", role);
    let (outputs, line) = evaluate_node(bench, &mut worker_kernel, &worker_inputs);
    assert!(line.contains("Worker 'coder' ready"), "{line}");
    let roster_value = outputs.get("workers").cloned().unwrap();
    let roster = orchestrator::workers_of_value(&roster_value).expect("an ACP roster");
    assert_eq!(roster.len(), 1);
    assert!(roster[0].acp.is_some());
    assert!(roster[0].handle().is_none());
    assert_eq!(roster[0].role_spec().instructions, "Follow the team rules.");
    assert!(roster[0].describe().contains("ACP: Custom"), "{}", roster[0].describe());

    let limits = Arc::new(UsageLimits::new(Caps { output_tokens: Some(10_000), ..Default::default() }));
    let live = RecordingDetachedLive::shared();
    let tools = orchestrator::delegation_tools(
        Some(bench.runtime.clone()),
        roster,
        2,
        limits.clone(),
        Some(live.clone()),
    );
    let ctx = ToolCtx {
        call_id: "c1".into(),
        run_id: "orchestrator-run".into(),
        control: RunControl::new("orchestrator"),
        signals: Default::default(),
        decisions: Default::default(),
    };
    let args = json!({"worker": "coder", "task": "do it"}).as_object().unwrap().clone();
    let answer = bench
        .runtime
        .handle()
        .block_on(async { tools[1].call(args.clone(), &ctx).await })
        .expect("the coding agent worker answers");
    assert_eq!(answer, "Ok");
    assert_eq!(limits.usage().output_tokens, 1234, "reported token use counts against the team");
    assert!(bench.runtime.runs.is_empty(), "the delegated run left the registry");
    assert!(bench.runtime.decisions.is_empty());
    let requests = scripted::requests(&worker_log);
    let prompt = requests.iter().find(|row| row["request"] == "session/prompt").unwrap();
    assert_eq!(prompt["text"], "Follow the team rules.\n\ndo it", "role instructions lead the first prompt");
    let opening = requests.iter().find(|row| row["request"] == "session/new").unwrap();
    assert_eq!(opening["cwd"], worker_dir.display().to_string());
    let events = live.streams("events");
    assert!(
        events.iter().any(|event| {
            event["type"] == "worker.event"
                && event["worker"] == "coder"
                && event["event_type"] == "status"
                && event["digest"].as_str().unwrap_or_default().contains(&worker_dir.display().to_string())
        }),
        "{events:?}"
    );
    wait_processes_closed(&worker_log, 1);

    // Reported token use over the ceiling stops the worker.
    let low = Arc::new(UsageLimits::new(Caps { output_tokens: Some(1000), ..Default::default() }));
    let low_tools = orchestrator::delegation_tools(
        Some(bench.runtime.clone()),
        orchestrator::workers_of_value(&roster_value).unwrap(),
        2,
        low,
        None,
    );
    bench.runtime.handle().block_on(async {
        let error = low_tools[1].call(args, &ctx).await.expect_err("over the team budget");
        assert!(error.contains("token budget"), "{error}");
    });
    wait_processes_closed(&worker_log, 2);
    assert!(bench.runtime.runs.is_empty());
    assert!(bench.runtime.decisions.is_empty());
}

fn a_missing_program_is_reported_plainly(bench: &Bench) {
    let tmp = tempfile::tempdir().unwrap();
    let log = tmp.path().join("missing-program.log");
    let descriptor = describe_worker(bench, &log, |inputs| {
        inputs.with("worker_name", "ghost").with(COMMAND_CONTROL, "silk-no-such-program-xyz")
    });
    let roster = orchestrator::workers_of_value(&json!([descriptor])).expect("a roster");
    let tools = orchestrator::delegation_tools(
        Some(bench.runtime.clone()),
        roster,
        2,
        Arc::new(UsageLimits::unlimited()),
        None,
    );
    let ctx = ToolCtx {
        call_id: "c1".into(),
        run_id: "lead-run".into(),
        control: RunControl::new("lead"),
        signals: Default::default(),
        decisions: Default::default(),
    };
    let args = json!({"worker": "ghost", "task": "boo"}).as_object().unwrap().clone();
    bench.runtime.handle().block_on(async {
        let error = tools[1].call(args, &ctx).await.expect_err("no program to start");
        assert!(error.contains("ghost"), "{error}");
        assert!(error.contains("Check the program in Command."), "{error}");
    });
    assert!(!log.exists());
    assert!(bench.runtime.runs.is_empty(), "no run is left behind");
    assert!(bench.runtime.decisions.is_empty());
}

fn a_worker_that_does_not_report_usage_says_so(bench: &Bench) {
    let tmp = tempfile::tempdir().unwrap();
    let log = tmp.path().join("quiet-worker.log");
    let descriptor = describe_worker(bench, &log, |inputs| inputs.with("worker_name", "quiet"));
    let roster = orchestrator::workers_of_value(&json!([descriptor])).expect("a roster");
    let limits = Arc::new(UsageLimits::new(Caps { output_tokens: Some(10_000), ..Default::default() }));
    let live = RecordingDetachedLive::shared();
    let tools = orchestrator::delegation_tools(
        Some(bench.runtime.clone()),
        roster,
        2,
        limits.clone(),
        Some(live.clone()),
    );
    let ctx = ToolCtx {
        call_id: "c1".into(),
        run_id: "lead-run".into(),
        control: RunControl::new("lead"),
        signals: Default::default(),
        decisions: Default::default(),
    };
    let args = json!({"worker": "quiet", "task": "no-usage"}).as_object().unwrap().clone();
    let answer = bench
        .runtime
        .handle()
        .block_on(async { tools[1].call(args, &ctx).await })
        .expect("the quiet worker answers");
    assert_eq!(answer, "Ok");
    assert_eq!(limits.usage().output_tokens, 0, "no reported use, and no invented numbers");
    let events = live.streams("events");
    assert!(
        events.iter().any(|event| {
            event["type"] == "worker.event"
                && event["worker"] == "quiet"
                && event["digest"].as_str().unwrap_or_default().contains("did not report token use")
        }),
        "{events:?}"
    );
    wait_processes_closed(&log, 1);
    assert!(bench.runtime.runs.is_empty());
    assert!(bench.runtime.decisions.is_empty());
}

fn a_coding_agent_worker_question_has_the_workers_chain(bench: &Bench) {
    let tmp = tempfile::tempdir().unwrap();
    let worker_log = tmp.path().join("ask-worker.log");
    let descriptor =
        describe_worker_titled(bench, &worker_log, "Asker", |inputs| inputs.with("worker_name", "asker"));
    let roster = orchestrator::workers_of_value(&json!([descriptor])).expect("a roster");
    let tools = orchestrator::delegation_tools(
        Some(bench.runtime.clone()),
        roster,
        2,
        Arc::new(UsageLimits::unlimited()),
        Some(RecordingDetachedLive::shared()),
    );
    let ctx = ToolCtx {
        call_id: "c1".into(),
        run_id: "lead-run".into(),
        control: RunControl::new("lead"),
        signals: Default::default(),
        decisions: DecisionScope::new(Arc::new(bench.runtime.decisions.clone())).named("Lead"),
    };
    let args = json!({"worker": "asker", "task": "ask-permission"}).as_object().unwrap().clone();
    bench.runtime.handle().block_on(async {
        let tool = tools[1].clone();
        let handle = tokio::spawn(async move { tool.call(args, &ctx).await });
        let asked = tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                if let Some(found) = bench.runtime.decisions.list().into_iter().next() {
                    break found;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the worker's question came");
        assert_eq!(asked.tool, "write_file");
        assert_eq!(asked.chain, vec!["Lead".to_string(), "Asker".to_string()]);
        let run = bench.runtime.runs.get(&RunId::from(asked.run_id.clone())).expect("the worker run");
        assert_eq!(run.snapshot().agent, "asker", "not owned by the coding agent's preset name");
        assert!(bench.runtime.decisions.answer(&asked.id, Decision::AllowOnce));
        let answer = match handle.await.expect("the delegate task") {
            Ok(answer) => answer,
            Err(error) => panic!("the answer: {error}; log: {:?}", scripted::requests(&worker_log)),
        };
        assert_eq!(answer, "permitted");
    });
    assert!(bench.runtime.runs.is_empty());
    assert!(bench.runtime.decisions.is_empty());
    wait_processes_closed(&worker_log, 1);
}

fn stopping_the_lead_stops_a_delegated_coding_agent(bench: &Bench) {
    let tmp = tempfile::tempdir().unwrap();
    let worker_log = tmp.path().join("stop-worker.log");
    let descriptor = describe_worker(bench, &worker_log, |inputs| inputs.with("worker_name", "stopper"));
    let roster = orchestrator::workers_of_value(&json!([descriptor])).expect("a roster");
    let tools = orchestrator::delegation_tools(
        Some(bench.runtime.clone()),
        roster,
        2,
        Arc::new(UsageLimits::unlimited()),
        None,
    );
    let parent = RunControl::new("lead");
    let ctx = ToolCtx {
        call_id: "c1".into(),
        run_id: "lead-run".into(),
        control: parent.clone(),
        signals: Default::default(),
        decisions: Default::default(),
    };
    let args = json!({"worker": "stopper", "task": "ask-permission"}).as_object().unwrap().clone();
    bench.runtime.handle().block_on(async {
        let tool = tools[1].clone();
        let handle = tokio::spawn(async move { tool.call(args, &ctx).await });
        tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                if bench.runtime.decisions.list().into_iter().next().is_some() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the worker's question came");
        parent.request_stop(true);
        let _ = handle.await.expect("the delegate task ends");
    });
    assert!(bench.runtime.decisions.is_empty(), "the waiting question is withdrawn");
    assert!(bench.runtime.runs.is_empty(), "no run is left behind");
    wait_processes_closed(&worker_log, 1);
}

fn a_coding_agent_lead_delegates_over_mcp(bench: &Bench, root: &Path) {
    let tmp = tempfile::tempdir().unwrap();
    let worker_dir = tmp.path().join("team-worker-dir");
    std::fs::create_dir_all(&worker_dir).unwrap();
    let worker_log = tmp.path().join("team-worker.log");
    let lead_log = tmp.path().join("team-lead.log");
    let worker = describe_worker(bench, &worker_log, |inputs| {
        inputs
            .with(CWD_PORT, worker_dir.display().to_string())
            .with("worker_name", "worker-acp")
            .with("description", "does the subtask")
    });
    let team = json!([worker]);
    let mut lead = AcpAgentKernel::default();
    let base = bench
        .node(&lead_log, "mcp-list")
        .with("toolset", toolset(root, &["write_file", "read_file"]))
        .with("permissions", write_grant(root))
        .with("team", team.clone())
        .with("max_depth", 2);
    let live = bench.start(&mut lead, &base);
    let (outputs, line, _) = ended(&live);
    let response = outputs.get("response").and_then(Value::as_str).unwrap_or_default();
    assert!(response.contains("list_workers"), "{response}");
    assert!(response.contains("delegate"), "{response}");
    assert!(response.contains("delegate_parallel"), "{response}");
    assert!(response.contains("write_file"), "{response}");
    assert!(line.contains("5 Silk tools mounted"), "{line}");
    let listed = last_mcp(&lead_log, "mcp.list");
    let names: Vec<String> =
        listed["tools"].as_array().unwrap().iter().filter_map(Value::as_str).map(str::to_string).collect();
    for wanted in ["list_workers", "delegate", "delegate_parallel", "write_file", "read_file"] {
        assert!(names.iter().any(|name| name == wanted), "{wanted} missing from {names:?}");
    }

    let delegate_inputs =
        base.clone().with(PROMPT_PORT, r#"mcp-call delegate {"worker":"worker-acp","task":"do it"}"#);
    let live = bench.start(&mut lead, &delegate_inputs);
    let asked = bench.question(&live);
    assert_eq!(asked.tool, AutoPass::Low.grant_name(), "handing a task over is low risk");
    assert!(bench.runtime.decisions.answer(&asked.id, Decision::AllowOnce));
    let (outputs, _, _) = ended(&live);
    let response = outputs.get("response").and_then(Value::as_str).unwrap_or_default();
    assert!(response.contains("mcp:"), "{response}");
    assert!(response.contains("Ok"), "{response}");
    let call = last_mcp(&lead_log, "mcp.call");
    assert_eq!(call["tool"], "delegate");
    assert_eq!(call["error"], false, "{call}");
    let requests = scripted::requests(&worker_log);
    let prompt = requests.iter().find(|row| row["request"] == "session/prompt").unwrap();
    assert_eq!(prompt["text"], "do it");
    let opening = requests.iter().find(|row| row["request"] == "session/new").unwrap();
    assert_eq!(opening["cwd"], worker_dir.display().to_string());
    wait_processes_closed(&worker_log, 1);
    assert!(bench.runtime.runs.is_empty());
    assert!(bench.runtime.decisions.is_empty());
    drop(lead);
    wait_processes_closed(&lead_log, 1);
}

fn a_coding_agent_lead_lists_its_team_without_running_workers(bench: &Bench, root: &Path) {
    let tmp = tempfile::tempdir().unwrap();
    let lead_log = tmp.path().join("team-lead-list.log");
    let helper_log = tmp.path().join("team-helper-list.log");
    let helper = describe_worker(bench, &helper_log, |inputs| {
        inputs.with("worker_name", "helper").with("description", "the helper")
    });
    let mut lead = AcpAgentKernel::default();
    let inputs = bench
        .node(&lead_log, "mcp-call list_workers {}")
        .with("toolset", toolset(root, &["write_file"]))
        .with("permissions", write_grant(root))
        .with("team", json!([helper]));
    let live = bench.start(&mut lead, &inputs);
    let (outputs, _, _) = ended(&live);
    let response = outputs.get("response").and_then(Value::as_str).unwrap_or_default();
    assert!(response.contains("helper"), "{response}");
    drop(lead);
    wait_processes_closed(&lead_log, 1);
    assert!(!helper_log.exists(), "listing the team never started the helper");
    assert!(bench.runtime.runs.is_empty());
}

fn a_worker_stays_single_and_others_run_in_parallel(bench: &Bench) {
    let tmp = tempfile::tempdir().unwrap();
    let solo_log = tmp.path().join("solo.log");
    let one_log = tmp.path().join("one.log");
    let two_log = tmp.path().join("two.log");
    let solo = describe_worker(bench, &solo_log, |inputs| inputs.with("worker_name", "solo"));
    let one = describe_worker(bench, &one_log, |inputs| inputs.with("worker_name", "one"));
    let two = describe_worker(bench, &two_log, |inputs| inputs.with("worker_name", "two"));
    let roster = orchestrator::workers_of_value(&json!([solo, one, two])).unwrap();
    let tools = orchestrator::delegation_tools(
        Some(bench.runtime.clone()),
        roster,
        2,
        Arc::new(UsageLimits::unlimited()),
        None,
    );
    let make_ctx = || ToolCtx {
        call_id: "c1".into(),
        run_id: "lead-run".into(),
        control: RunControl::new("lead"),
        signals: Default::default(),
        decisions: Default::default(),
    };
    let args = |worker: &str| json!({"worker": worker, "task": "wait"}).as_object().unwrap().clone();
    // The same worker twice at once: one starts, the other is refused.
    let first_tool = tools[1].clone();
    let second_tool = tools[1].clone();
    let first_args = args("solo");
    let second_args = args("solo");
    let (first, second) = bench.runtime.handle().block_on(async {
        tokio::join!(async move { first_tool.call(first_args, &make_ctx()).await }, async move {
            second_tool.call(second_args, &make_ctx()).await
        })
    });
    let oks = [first.as_ref(), second.as_ref()].iter().filter(|result| result.is_ok()).count();
    assert_eq!(oks, 1, "only one run of the same worker: {first:?} / {second:?}");
    let refused = first.err().or(second.err()).expect("one refusal");
    assert!(refused.contains("already running on this team"), "{refused}");
    wait_processes_closed(&solo_log, 1);

    // Two different workers run at once, each with its own process and session.
    let first_tool = tools[1].clone();
    let second_tool = tools[1].clone();
    let first_args = args("one");
    let second_args = args("two");
    let (first, second) = bench.runtime.handle().block_on(async {
        tokio::join!(async move { first_tool.call(first_args, &make_ctx()).await }, async move {
            second_tool.call(second_args, &make_ctx()).await
        })
    });
    assert_eq!(first.expect("one answers"), "Waiting");
    assert_eq!(second.expect("two answers"), "Waiting");
    wait_processes_closed(&one_log, 1);
    wait_processes_closed(&two_log, 1);
    assert!(bench.runtime.runs.is_empty());
    assert!(bench.runtime.decisions.is_empty());
}

fn two_teams_run_the_same_named_coding_agent_worker_side_by_side(bench: &Bench) {
    let tmp = tempfile::tempdir().unwrap();
    let one_log = tmp.path().join("team-one-coder.log");
    let two_log = tmp.path().join("team-two-coder.log");
    let one = describe_worker_titled(bench, &one_log, "Coder", |inputs| {
        inputs.with("worker_name", "coder").with("description", "team one's coder")
    });
    let two = describe_worker_titled(bench, &two_log, "Coder", |inputs| {
        inputs.with("worker_name", "coder").with("description", "team two's coder")
    });
    let tools_one = orchestrator::delegation_tools(
        Some(bench.runtime.clone()),
        orchestrator::workers_of_value(&json!([one])).unwrap(),
        2,
        Arc::new(UsageLimits::unlimited()),
        None,
    );
    let tools_two = orchestrator::delegation_tools(
        Some(bench.runtime.clone()),
        orchestrator::workers_of_value(&json!([two])).unwrap(),
        2,
        Arc::new(UsageLimits::unlimited()),
        None,
    );
    let control_one = RunControl::new("lead-one");
    let control_two = RunControl::new("lead-two");
    let one_id = "delegate-lead-one-coder".to_string();
    let two_id = "delegate-lead-two-coder".to_string();
    let args = json!({"worker": "coder", "task": "ask-permission"}).as_object().unwrap().clone();
    bench.runtime.handle().block_on(async {
        let ctx_one = ToolCtx {
            call_id: "c1".into(),
            run_id: "lead-one".into(),
            control: control_one.clone(),
            signals: Default::default(),
            decisions: DecisionScope::new(Arc::new(bench.runtime.decisions.clone())).child("Team One"),
        };
        let ctx_two = ToolCtx {
            call_id: "c2".into(),
            run_id: "lead-two".into(),
            control: control_two.clone(),
            signals: Default::default(),
            decisions: DecisionScope::new(Arc::new(bench.runtime.decisions.clone())).child("Team Two"),
        };
        let tool_one = tools_one[1].clone();
        let tool_two = tools_two[1].clone();
        let args_one = args.clone();
        let args_two = args.clone();
        let one_task = tokio::spawn(async move { tool_one.call(args_one, &ctx_one).await });
        let two_task = tokio::spawn(async move { tool_two.call(args_two, &ctx_two).await });
        let open = tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                let open = bench.runtime.decisions.list();
                if open.len() >= 2 {
                    break open;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("both teams' workers asked");
        let rows: Vec<(String, Vec<String>)> =
            open.iter().map(|row| (row.run_id.clone(), row.chain.clone())).collect();
        assert!(
            rows.contains(&(one_id.clone(), vec!["Team One".to_string(), "Coder".to_string()])),
            "{rows:?}"
        );
        assert!(
            rows.contains(&(two_id.clone(), vec!["Team Two".to_string(), "Coder".to_string()])),
            "{rows:?}"
        );
        assert_eq!(
            control_one.children().iter().map(|child| child.label().to_string()).collect::<Vec<_>>(),
            vec!["Coder".to_string()]
        );
        assert_eq!(
            control_two.children().iter().map(|child| child.label().to_string()).collect::<Vec<_>>(),
            vec!["Coder".to_string()]
        );

        // Stop only team one: its worker and its question go, team two stays.
        control_one.request_stop(true);
        let remaining = tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                let open = bench.runtime.decisions.list();
                if open.len() == 1 && open[0].run_id == two_id {
                    break open;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!("team one's question was withdrawn: {:?}", bench.runtime.decisions.list())
        });
        let _ =
            tokio::time::timeout(Duration::from_secs(20), one_task).await.expect("team one's worker ends");
        assert!(bench.runtime.runs.get(&RunId::from(one_id)).is_none(), "team one's run is gone");
        assert!(
            bench.runtime.runs.get(&RunId::from(two_id.clone())).is_some(),
            "team two's worker stays live"
        );
        assert!(bench.runtime.decisions.answer(&remaining[0].id, Decision::AllowOnce));
        let answer = tokio::time::timeout(Duration::from_secs(20), two_task)
            .await
            .expect("team two's worker ends")
            .expect("join")
            .expect("team two's worker answers");
        assert_eq!(answer, "permitted");
    });
    wait_processes_closed(&one_log, 1);
    wait_processes_closed(&two_log, 1);
    assert!(bench.runtime.runs.is_empty());
    assert!(bench.runtime.decisions.is_empty());
}

fn a_lead_and_its_coding_agent_worker_share_a_worktree(bench: &Bench) {
    let tmp = tempfile::tempdir().unwrap();
    let project = tmp.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let git = silk_nodes::workspace::git::git_ok;
    git(&project, &["init", "-q"]).unwrap();
    git(&project, &["config", "user.name", "Silk Test"]).unwrap();
    git(&project, &["config", "user.email", "silk@example.invalid"]).unwrap();
    std::fs::write(project.join("README.md"), "hello\n").unwrap();
    git(&project, &["add", "README.md"]).unwrap();
    git(&project, &["commit", "-q", "-m", "initial"]).unwrap();
    git(&project, &["branch", "-M", "main"]).unwrap();
    let base_commit = git(&project, &["rev-parse", "HEAD"]).unwrap().trim().to_string();
    let wt = tmp.path().join("wt-shared");
    let wt_text = wt.display().to_string();
    git(&project, &["worktree", "add", "-b", "feat-team", &wt_text, "main"]).unwrap();
    silk_nodes::workspace::meta::put(
        tmp.path(),
        &wt,
        silk_nodes::workspace::meta::WorktreeRecord {
            project: project.display().to_string(),
            folder: wt_text.clone(),
            base: "main".into(),
            base_commit,
            shared: true,
            branch: "feat-team".into(),
        },
    )
    .unwrap();
    let workspace_value = json!({
        "project": project.display().to_string(),
        "folder": wt_text,
        "branch": "feat-team",
        "shared": true,
    });
    let worker_log = tmp.path().join("shared-worker.log");
    let lead_log = tmp.path().join("shared-lead.log");
    let worker = describe_worker(bench, &worker_log, |inputs| {
        inputs
            .with(CWD_PORT, project.display().to_string())
            .with("worker_name", "worker-acp")
            .with("description", "works in the lead's worktree")
    });
    let mut lead = AcpAgentKernel::default();
    let inputs = bench
        .node(&lead_log, r#"mcp-call delegate {"worker":"worker-acp","task":"in worktree"}"#)
        .with("toolset", toolset(&wt, &["write_file", "read_file"]))
        .with("permissions", write_grant(&wt))
        .with("workspace", workspace_value)
        .with("team", json!([worker]))
        .with("max_depth", 2);
    let live = bench.start(&mut lead, &inputs);
    let asked = bench.question(&live);
    assert_eq!(asked.tool, AutoPass::Low.grant_name(), "handing a task over is low risk");
    assert!(bench.runtime.decisions.answer(&asked.id, Decision::AllowOnce));
    let (outputs, line, _) = ended(&live);
    let response = outputs.get("response").and_then(Value::as_str).unwrap_or_default();
    assert!(response.contains("Ok"), "{response}");
    assert!(line.contains(&wt_text), "the lead's status names its folder: {line}");
    let requests = scripted::requests(&worker_log);
    let opening = requests.iter().find(|row| row["request"] == "session/new").unwrap();
    assert_eq!(opening["cwd"], wt_text, "the worker inherits the lead's workspace over its cwd");
    let prompt = requests.iter().find(|row| row["request"] == "session/prompt").unwrap();
    assert_eq!(prompt["text"], "in worktree");
    let events = live.streams("events");
    assert!(
        events.iter().any(|event| {
            event["type"] == "worker.event"
                && event["worker"] == "worker-acp"
                && event["digest"].as_str().unwrap_or_default().contains(&wt_text)
        }),
        "{events:?}"
    );
    wait_processes_closed(&worker_log, 1);
    assert!(bench.runtime.runs.is_empty());
    assert!(bench.runtime.decisions.is_empty());
    drop(lead);
    wait_processes_closed(&lead_log, 1);
}

fn a_stopped_run_keeps_session(bench: &Bench, root: &Path) {
    let tmp = tempfile::tempdir().unwrap();
    let log = tmp.path().join("stop-keeps-session.log");
    let mut kernel = AcpAgentKernel::default();
    let first = bench
        .node(&log, r#"mcp-call write_file {"path":"stopped-keep.txt","content":"no"}"#)
        .with("toolset", toolset(root, &["write_file"]))
        .with("permissions", write_grant(root));
    let live = bench.start(&mut kernel, &first);
    let asked = bench.question(&live);
    assert_eq!(asked.tool, "write_file");
    bench.pulse(&mut kernel, json!({"action": "stop"}));
    let (_, line, _) = ended(&live);
    assert!(line.contains("was stopped"), "{line}");
    assert!(bench.runtime.decisions.is_empty(), "the question was withdrawn");
    assert!(!root.join("stopped-keep.txt").exists());

    let second = bench
        .node(&log, "mcp-list")
        .with("toolset", toolset(root, &["write_file"]))
        .with("permissions", write_grant(root));
    let live = bench.start(&mut kernel, &second);
    let (outputs, _, _) = ended(&live);
    let response = outputs.get("response").and_then(Value::as_str).unwrap_or_default();
    assert!(response.contains("tools:"), "{response}");
    let requests = scripted::requests(&log);
    assert_eq!(requests.iter().filter(|row| row["request"] == "session/new").count(), 1);
    assert_eq!(requests.iter().filter(|row| row["request"] == "session/load").count(), 0);
    let prompts: Vec<&Value> = requests.iter().filter(|row| row["request"] == "session/prompt").collect();
    assert_eq!(prompts.len(), 2);
    assert_eq!(prompts[0]["session"], prompts[1]["session"], "the stopped session stays open");
    assert_eq!(prompts[0]["pid"], prompts[1]["pid"], "the same process serves the next run");
    drop(kernel);
    wait_processes_closed(&log, 1);
}

fn a_changed_tool_inputs_rebuild_server(bench: &Bench, root: &Path) {
    let tmp = tempfile::tempdir().unwrap();
    let log = tmp.path().join("changed-tools.log");
    let mut kernel = AcpAgentKernel::default();
    let base = bench
        .node(&log, "mcp-list")
        .with("toolset", toolset(root, &["write_file"]))
        .with("permissions", write_grant(root));
    let live = bench.start(&mut kernel, &base);
    let (outputs, _, _) = ended(&live);
    let response = outputs.get("response").and_then(Value::as_str).unwrap_or_default();
    assert!(response.contains("write_file"), "the tool is offered first: {response}");
    let requests = scripted::requests(&log);
    assert_eq!(requests.iter().filter(|row| row["request"] == "session/new").count(), 1);

    let low = json!({"name": "low", "instructions": "", "selector": {"allow_all": true, "max_risk": "low"}});
    let lowered = base.clone().with("role", low.clone());
    let live = bench.start(&mut kernel, &lowered);
    let (outputs, _, _) = ended(&live);
    let response = outputs.get("response").and_then(Value::as_str).unwrap_or_default();
    assert!(!response.contains("write_file"), "the lowered ceiling hides the tool: {response}");
    let requests = scripted::requests(&log);
    assert_eq!(requests.iter().filter(|row| row["request"] == "session/load").count(), 1);
    assert_eq!(
        requests.iter().filter(|row| row["request"] == "session/new").count(),
        1,
        "the kept process reopened the same session for the new server"
    );

    let call = lowered.with(PROMPT_PORT, r#"mcp-call write_file {"path":"changed.txt","content":"no"}"#);
    let live = bench.start(&mut kernel, &call);
    let (_, _, _) = ended(&live);
    assert!(bench.runtime.decisions.is_empty(), "a ceiling refusal never asks");
    assert!(!root.join("changed.txt").exists());
    let requests = scripted::requests(&log);
    let call = requests.iter().rev().find(|row| row["request"] == "mcp.call").expect("the refused call");
    assert_eq!(call["error"], true, "{call}");
    let text = call["text"].as_str().unwrap_or_default();
    assert!(text.contains("role_denied") && text.contains("ceiling of low"), "{text}");
    drop(kernel);
    wait_processes_closed(&log, 1);

    // Toolset removed and added again on the same conversation.
    let log = tmp.path().join("toolset-toggle.log");
    let mut toggle = AcpAgentKernel::default();
    let plain = bench.node(&log, "plain");
    let live = bench.start(&mut toggle, &plain);
    let (outputs, _, _) = ended(&live);
    assert_eq!(outputs.get("response").and_then(Value::as_str), Some("Ok"));

    let with_tools = bench
        .node(&log, "mcp-list")
        .with("toolset", toolset(root, &["read_file"]))
        .with("permissions", write_grant(root));
    let live = bench.start(&mut toggle, &with_tools);
    let (outputs, _, _) = ended(&live);
    let response = outputs.get("response").and_then(Value::as_str).unwrap_or_default();
    assert!(response.contains("read_file"), "an added toolset is offered: {response}");
    let requests = scripted::requests(&log);
    assert_eq!(requests.iter().filter(|row| row["request"] == "session/load").count(), 1);
    assert_eq!(requests.iter().filter(|row| row["request"] == "session/new").count(), 1);

    let removed = bench.node(&log, "after remove");
    let live = bench.start(&mut toggle, &removed);
    let (outputs, line, _) = ended(&live);
    assert_eq!(outputs.get("response").and_then(Value::as_str), Some("Ok"));
    assert!(!line.contains("Silk tools mounted"), "removing the toolset closes the server: {line}");
    let requests = scripted::requests(&log);
    assert_eq!(
        requests.iter().filter(|row| row["request"] == "session/new").count(),
        2,
        "removing the toolset falls back to a new session with history text"
    );
    assert_eq!(requests.iter().filter(|row| row["request"] == "session/load").count(), 1);

    let added_again = bench
        .node(&log, "mcp-list")
        .with("toolset", toolset(root, &["read_file"]))
        .with("permissions", write_grant(root));
    let live = bench.start(&mut toggle, &added_again);
    let (outputs, _, _) = ended(&live);
    let response = outputs.get("response").and_then(Value::as_str).unwrap_or_default();
    assert!(response.contains("read_file"), "the toolset added again is offered: {response}");
    let requests = scripted::requests(&log);
    assert_eq!(requests.iter().filter(|row| row["request"] == "session/load").count(), 2);
    assert_eq!(requests.iter().filter(|row| row["request"] == "session/new").count(), 2);
    drop(toggle);
    wait_processes_closed(&log, 1);
}

fn a_reused_lead_uses_current_live_and_fresh_budget(bench: &Bench, root: &Path) {
    let tmp = tempfile::tempdir().unwrap();
    let worker_log = tmp.path().join("reuse-worker.log");
    let lead_log = tmp.path().join("reuse-lead.log");
    let worker = describe_worker(bench, &worker_log, |inputs| {
        inputs.with("worker_name", "worker-acp").with("description", "does the subtask")
    });
    let mut lead = AcpAgentKernel::default();
    let inputs = bench
        .node(&lead_log, r#"mcp-call delegate {"worker":"worker-acp","task":"do it"}"#)
        .with("toolset", toolset(root, &["write_file", "read_file"]))
        .with("permissions", write_grant(root))
        .with("team", json!([worker]))
        .with("max_depth", 2)
        .with("budget", "output=1500");

    let live = bench.start(&mut lead, &inputs);
    let asked = bench.question(&live);
    assert_eq!(asked.tool, AutoPass::Low.grant_name(), "handing a task over is low risk");
    assert!(bench.runtime.decisions.answer(&asked.id, Decision::AllowOnce));
    let (outputs, _, _) = ended(&live);
    let response = outputs.get("response").and_then(Value::as_str).unwrap_or_default();
    assert!(response.contains("Ok"), "{response}");
    let first_events = live.streams("events");
    assert!(
        first_events.iter().any(|event| event["type"] == "worker.event" && event["worker"] == "worker-acp"),
        "the first run sees its worker's events: {first_events:?}"
    );

    let live = bench.start(&mut lead, &inputs);
    let asked = bench.question(&live);
    assert_eq!(asked.tool, AutoPass::Low.grant_name(), "handing a task over is low risk");
    assert!(bench.runtime.decisions.answer(&asked.id, Decision::AllowOnce));
    let (outputs, _, _) = ended(&live);
    let response = outputs.get("response").and_then(Value::as_str).unwrap_or_default();
    assert!(response.contains("Ok"), "a fresh budget serves the second run: {response}");
    let second_events = live.streams("events");
    assert!(
        second_events.iter().any(|event| event["type"] == "worker.event" && event["worker"] == "worker-acp"),
        "the second run's live stream gets the worker's events: {second_events:?}"
    );
    let requests = scripted::requests(&lead_log);
    assert_eq!(requests.iter().filter(|row| row["request"] == "session/new").count(), 1);
    assert_eq!(requests.iter().filter(|row| row["request"] == "session/load").count(), 0);
    wait_processes_closed(&worker_log, 2);
    assert!(bench.runtime.runs.is_empty());
    assert!(bench.runtime.decisions.is_empty());
    drop(lead);
    wait_processes_closed(&lead_log, 1);
}

fn a_tool_events_stream_and_drain(bench: &Bench, root: &Path) {
    let tmp = tempfile::tempdir().unwrap();
    let log = tmp.path().join("tool-events.log");
    let mut kernel = AcpAgentKernel::default();
    let inputs = bench
        .node(&log, r#"mcp-call write_file {"path":"events.txt","content":"no"}"#)
        .with("toolset", toolset(root, &["write_file"]))
        .with("permissions", write_grant(root));
    let live = bench.start(&mut kernel, &inputs);
    let asked = bench.question(&live);
    assert_eq!(asked.tool, "write_file");
    until("the tool event streams while the call waits", || {
        live.streams("events").iter().any(|event| event["type"] == "decision.request").then_some(())
    });
    bench.pulse(&mut kernel, json!({"action": "stop"}));
    let (_, line, _) = ended(&live);
    assert!(line.contains("was stopped"), "{line}");
    let events = live.streams("events");
    assert!(
        events.iter().any(|event| event["type"] == "decision.request"),
        "the event is drained on the stop exit too: {events:?}"
    );
    drop(kernel);
    wait_processes_closed(&log, 1);
}

fn a_cancelled_delegation_stops_children(bench: &Bench, root: &Path) {
    let tmp = tempfile::tempdir().unwrap();
    let worker_log = tmp.path().join("cancel-worker.log");
    let lead_log = tmp.path().join("cancel-lead.log");
    let worker = describe_worker(bench, &worker_log, |inputs| {
        inputs
            .with("worker_name", "worker-acp")
            .with("description", "asks and waits")
            .with("toolset", toolset(root, &["write_file"]))
            .with("permissions", write_grant(root))
    });
    let mut lead = AcpAgentKernel::default();
    let inputs = bench
        .node(&lead_log, r#"mcp-cancel-call delegate {"worker":"worker-acp","task":"ask-permission"}"#)
        .with("toolset", toolset(root, &["write_file"]))
        .with("permissions", write_grant(root))
        .with("team", json!([worker]))
        .with("max_depth", 2);
    let live = bench.start(&mut lead, &inputs);
    let asked = bench.question(&live);
    assert_eq!(asked.tool, AutoPass::Low.grant_name(), "handing a task over is low risk");
    assert!(bench.runtime.decisions.answer(&asked.id, Decision::AllowOnce));
    until("the worker started and asked", || {
        scripted::requests(&worker_log)
            .iter()
            .any(|row| row["request"] == "session/prompt" && row["text"] == "ask-permission")
            .then_some(())
    });
    let (outputs, _, _) = ended(&live);
    let response = outputs.get("response").and_then(Value::as_str).unwrap_or_default();
    assert!(response.contains("cancelled"), "{response}");
    let cancel = scripted::requests(&lead_log)
        .into_iter()
        .find(|row| row["request"] == "mcp.cancel")
        .expect("the cancel notification was sent");
    assert_eq!(cancel["cancelled"], true, "{cancel}");
    wait_processes_closed(&worker_log, 1);
    until("the cancelled delegation left nothing", || {
        (bench.runtime.runs.is_empty() && bench.runtime.decisions.is_empty()).then_some(())
    });
    drop(lead);
    wait_processes_closed(&lead_log, 1);
}

fn a_dropped_delegations_stop_children(bench: &Bench) {
    let tmp = tempfile::tempdir().unwrap();
    let make_ctx = || ToolCtx {
        call_id: "c1".into(),
        run_id: "lead-run".into(),
        control: RunControl::new("lead"),
        signals: Default::default(),
        decisions: Default::default(),
    };

    // Dropping a single delegate call cuts its child.
    let single_log = tmp.path().join("drop-single.log");
    let single = describe_worker(bench, &single_log, |inputs| inputs.with("worker_name", "solo"));
    let roster = orchestrator::workers_of_value(&json!([single])).unwrap();
    let tools = orchestrator::delegation_tools(
        Some(bench.runtime.clone()),
        roster,
        2,
        Arc::new(UsageLimits::unlimited()),
        None,
    );
    let args = json!({"worker": "solo", "task": "ask-permission"}).as_object().unwrap().clone();
    let ctx = make_ctx();
    bench.runtime.handle().block_on(async {
        let tool = tools[1].clone();
        let handle = tokio::spawn(async move { tool.call(args, &ctx).await });
        tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                if !bench.runtime.decisions.list().is_empty() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the worker asked");
        handle.abort();
        let _ = handle.await;
    });
    wait_processes_closed(&single_log, 1);
    until("the dropped delegate left nothing", || {
        (bench.runtime.runs.is_empty() && bench.runtime.decisions.is_empty()).then_some(())
    });

    // Dropping a parallel delegation aborts every child it spawned.
    let one_log = tmp.path().join("drop-one.log");
    let two_log = tmp.path().join("drop-two.log");
    let one = describe_worker(bench, &one_log, |inputs| inputs.with("worker_name", "one"));
    let two = describe_worker(bench, &two_log, |inputs| inputs.with("worker_name", "two"));
    let roster = orchestrator::workers_of_value(&json!([one, two])).unwrap();
    let tools = orchestrator::delegation_tools(
        Some(bench.runtime.clone()),
        roster,
        2,
        Arc::new(UsageLimits::unlimited()),
        None,
    );
    let args = json!({"tasks": [
        {"worker": "one", "task": "ask-permission"},
        {"worker": "two", "task": "ask-permission"},
    ]})
    .as_object()
    .unwrap()
    .clone();
    let ctx = make_ctx();
    bench.runtime.handle().block_on(async {
        let tool = tools[2].clone();
        let handle = tokio::spawn(async move { tool.call(args, &ctx).await });
        tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                if bench.runtime.decisions.list().len() >= 2 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("both workers asked");
        handle.abort();
        let _ = handle.await;
    });
    wait_processes_closed(&one_log, 1);
    wait_processes_closed(&two_log, 1);
    until("the dropped parallel delegation left nothing", || {
        (bench.runtime.runs.is_empty() && bench.runtime.decisions.is_empty()).then_some(())
    });
}
