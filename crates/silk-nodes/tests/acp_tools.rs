// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Tests for the local MCP tool server the coding agent is given: real bridge
//! processes, the scripted fake ACP agent and real `ToolBox` gates.

#[path = "ms10_acp_agent/scripted.rs"]
mod scripted;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use silk_core::Decision;
use silk_mcp::bridge::BRIDGE_FLAG;
use silk_nodes::kinds::acp_agent::{
    AcpAgentKernel, AGENT_CONTROL, APPROVAL_CONTROL, ARGS_CONTROL, COMMAND_CONTROL, CWD_PORT, PROMPT_PORT,
    RUN_PORT, TIMEOUT_CONTROL,
};
use silk_nodes::kinds::talk::TalkEdit;
use silk_nodes::{
    ComputeOutcome, DetachedOutcome, Outputs, PortValues, RecordingDetachedLive, RecordingSink, SilkCx,
    SilkKernel,
};
use silk_runtime::{RuntimeConfig, SilkRuntime};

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
    let work = state.path().join("work");
    let root = work.join("root");
    let outside = work.join("outside.txt");
    std::fs::create_dir_all(&root).unwrap();
    let log = state.path().join("scripted.log");
    let bench = Bench { runtime: runtime.clone(), work: work.clone(), log: log.clone() };

    let mut kernel = AcpAgentKernel::default();
    let state_after = a_tool_call_works(&bench, &mut kernel, &root);
    let session = state_after["session"].as_str().unwrap().to_string();
    a_call_that_must_ask_does_and_both_answers_reach(&bench, &mut kernel, &root, &outside);
    a_refused_risk_does_not_ask(&bench, &root, &log);
    a_wrong_or_missing_secret_lists_nothing(&bench, &mut kernel, &root, &log);
    an_old_secret_stops_working(&bench, &mut kernel, &root, &log);
    two_sessions_stay_apart(&bench, &root, &log);
    stop_during_a_waiting_call_leaves_nothing(&bench, &mut kernel, &root, &log);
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

    fn start(&self, kernel: &mut AcpAgentKernel, inputs: &PortValues) -> Arc<RecordingDetachedLive> {
        let live = RecordingDetachedLive::shared();
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::new(&self.runtime, "uid-acp-tools", &mut sink).with_detached_live(live.clone());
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
