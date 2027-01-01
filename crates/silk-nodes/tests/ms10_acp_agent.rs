// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! M-S10's gate for the node: `silk.acp_agent` runs turns on a **live** external
//! ACP agent, and a person steers it through the same runtime the panels use.
//!
//! The external agent is this same binary, started with `--acp-peer`, running
//! Silk's ACP server (`silk_acp::serve`) over stdio with a scripted model
//! behind it. The node launches it as a custom agent, so the whole path is
//! exercised: the launch, `session/new`, text and tool calls while the turn
//! runs, a question on `runtime.decisions` with its yes and its no, a message
//! that interrupts, Stop, the time limit, and the session a saved node opens
//! again in a new process.
//!
//! ## Why the harness is off
//!
//! The peer must write JSON-RPC on its own stdout, which libtest's banner also
//! uses, and no cargo-provided path names an integration-test binary. So this
//! target dispatches on its own arguments: `--acp-peer` is the agent, anything
//! else is the test.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use agent_client_protocol::Stdio;
use async_trait::async_trait;
use futures::stream::BoxStream;
use serde_json::{json, Value};
use silk_acp::{AcpConfig, EngineFactory};
use silk_core::engine::{CancelToken, GenParams, ModelError, RequestStats};
use silk_core::fake::{FakeEngine, Reply};
use silk_core::{AgentEngine, Decision, DecisionRequest, Message, Role};
use silk_nodes::kinds::acp_agent::{
    AcpAgentKernel, AGENT_CONTROL, ARGS_CONTROL, COMMAND_CONTROL, CWD_PORT, DONE_PORT, EVENTS_PORT,
    PROMPT_PORT, RESPONSE_PORT, RUN_PORT, SESSION_PORT, TIMEOUT_CONTROL,
};
use silk_nodes::{
    ActionOutcome, ComputeOutcome, DetachedOutcome, Frame, Outputs, PortValues, RecordingDetachedLive,
    RecordingSink, SilkCx, SilkKernel,
};
use silk_runtime::{RuntimeConfig, SilkRuntime};
use silk_wire::{RunId, ToolCall};

/// The argument that turns this binary into the external agent.
const PEER_FLAG: &str = "--acp-peer";

/// How long the test waits for the peer to open its session and ask.
const WAIT: Duration = Duration::from_secs(20);

fn main() {
    if std::env::args().any(|arg| arg == PEER_FLAG) {
        peer();
        return;
    }
    scenario();
    println!("silk.acp_agent: the execution scenario passed");
}

// ---------------------------------------------------------------- the agent

/// The external agent: Silk's own ACP server, on this process's stdio.
fn peer() {
    let state = PathBuf::from(std::env::args().nth(2).expect("the folder the peer keeps its sessions in"));
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("a tokio runtime for the peer");
    runtime.block_on(async move {
        let config = RuntimeConfig::at(state.join("silk")).environment_only();
        let silk = SilkRuntime::builder().config(config).build().expect("a Silk runtime");
        let engines: Arc<dyn EngineFactory> =
            Arc::new(|history: Vec<Message>| Ok(Box::new(Asked::new(history)) as Box<dyn AgentEngine>));
        let _ = silk_acp::serve(AcpConfig::new(silk, engines), Stdio::new()).await;
    });
    // The client closed our stdin: the turn is over and there is nothing left
    // to do in this process.
    std::process::exit(0);
}

/// What the scripted model answers: a write on "note", a hang on "think".
fn replies(asked: &str) -> Vec<Reply> {
    if asked.contains("think") {
        return vec![Reply::Hang("Thinking about it".to_string())];
    }
    vec![
        Reply::Native(
            "Writing it.".to_string(),
            vec![ToolCall {
                call_id: "c1".into(),
                tool_name: "write_file".into(),
                tool_args: json!({"path": "note.txt", "content": "hello\n"})
                    .as_object()
                    .cloned()
                    .unwrap_or_default(),
            }],
        ),
        Reply::Text("Done.".to_string()),
    ]
}

/// An engine that reads the prompt it was given at request time: an ACP agent
/// receives its history through `append`, so the prompt is not known when the
/// engine is built.
struct Asked {
    inner: FakeEngine,
}

impl Asked {
    fn new(history: Vec<Message>) -> Self {
        Asked { inner: FakeEngine::new(std::iter::empty()).with_history(history) }
    }
}

#[async_trait]
impl AgentEngine for Asked {
    fn stream_response<'a>(
        &'a mut self,
        gen: &'a GenParams,
        cancel: CancelToken,
    ) -> BoxStream<'a, Result<String, ModelError>> {
        let asked = self
            .inner
            .history()
            .iter()
            .rev()
            .find(|message| message.role == Role::User)
            .map(|message| message.content.to_ascii_lowercase())
            .unwrap_or_default();
        // Refilled only when the last turn used its replies up: a round
        // boundary of the same turn must read the next one, not start over.
        let script = self.inner.script();
        let mut queued = script.lock().unwrap_or_else(|error| error.into_inner());
        if queued.is_empty() {
            *queued = replies(&asked).into_iter().collect();
        }
        drop(queued);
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
        true
    }

    fn take_tool_calls(&mut self) -> Vec<ToolCall> {
        self.inner.take_tool_calls()
    }
}

// --------------------------------------------------------------- the scenario

/// A runtime, a project folder, and the peer that works in it.
struct Bench {
    runtime: Arc<SilkRuntime>,
    work: PathBuf,
    /// Where the peer keeps its sessions, so a second process finds them.
    kept: PathBuf,
}

/// The node a run belongs to.
const NODE: &str = "uid-acp";

impl Bench {
    fn inputs(&self, prompt: &str) -> PortValues {
        let peer = std::env::current_exe().expect("this test binary's path");
        PortValues::new()
            .with(PROMPT_PORT, prompt)
            .with(AGENT_CONTROL, "custom")
            .with(CWD_PORT, self.work.to_string_lossy().to_string())
            .with(COMMAND_CONTROL, peer.to_string_lossy().to_string())
            .with(ARGS_CONTROL, format!("{PEER_FLAG} \"{}\"", self.kept.display()))
            .with(TIMEOUT_CONTROL, 60)
    }

    /// Start a run as the plugin does.
    fn start(&self, kernel: &mut AcpAgentKernel, inputs: &PortValues) -> Arc<RecordingDetachedLive> {
        let live = RecordingDetachedLive::shared();
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::new(&self.runtime, NODE, &mut sink).with_detached_live(live.clone());
        match kernel.compute_or_detach(inputs, &mut cx).expect("the run starts") {
            ComputeOutcome::Detached { .. } => live,
            other => panic!("a host that can wait gets a detached run, not {other:?}"),
        }
    }

    fn pulse(&self, kernel: &mut AcpAgentKernel, payload: Value) -> ActionOutcome {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::new(&self.runtime, NODE, &mut sink);
        kernel.on_pulse(RUN_PORT, &payload, &mut cx).expect("a pulse")
    }

    /// The next question, as the inbox lists it.
    fn question(&self, live: &RecordingDetachedLive) -> DecisionRequest {
        until("a question", || {
            assert!(live.outcome().is_none(), "the run ended first: {:?}", live.outcome());
            self.runtime.decisions.list().into_iter().next()
        })
    }
}

/// Wait, bounded, for *look* to find something.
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

/// How a run ended: its outputs, its status line and the state it left.
fn ended(live: &RecordingDetachedLive) -> (Outputs, String, Value) {
    match live.wait_outcome(WAIT).expect("the run ends") {
        DetachedOutcome::Complete { outputs, pulses, displays, state } => {
            assert_eq!(pulses, [(DONE_PORT.to_string(), json!(true))]);
            let line = displays[0].1.as_str().unwrap_or_default().to_string();
            (outputs, line, state.expect("the conversation"))
        }
        DetachedOutcome::Failed { message } => panic!("the run failed: {message}"),
    }
}

fn kinds(events: &[Value]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|event| event["type"].as_str())
        .filter(|kind| matches!(*kind, "run.prompt" | "run.steered" | "tool.call" | "tool.result"))
        .collect()
}

fn scenario() {
    let state = tempfile::tempdir().expect("a temporary root");
    let config = RuntimeConfig::at(state.path().join("silk")).environment_only();
    let bench = Bench {
        runtime: SilkRuntime::builder().config(config).build().expect("a Silk runtime"),
        work: state.path().join("work"),
        kept: state.path().join("the peer's own"),
    };
    std::fs::create_dir_all(&bench.work).unwrap();
    let mut kernel = AcpAgentKernel::default();

    let session = a_live_run_asks_and_is_answered(&bench, &mut kernel);
    a_denied_call_changes_nothing(&bench, &mut kernel, &session);
    one_call_answers_the_same(&bench, &mut kernel, &session);
    a_message_interrupts_and_is_answered_in_the_same_run(&bench, &mut kernel, &session);
    the_time_limit_ends_the_turn(&bench, &mut kernel, &session);
    // Last in this process: the scripted model keeps the rest of a stopped turn.
    stop_withdraws_the_question(&bench, &mut kernel, &session);
    let kernel = a_saved_node_opens_its_session_again(&bench, kernel, &session);

    drop(kernel);
    let report = bench.runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    // The temporary root outlives the runtime so its shutdown report is writable.
    drop(state);
}

/// Words, tool calls and questions arrive while the agent works; a yes lets the
/// call through.
fn a_live_run_asks_and_is_answered(bench: &Bench, kernel: &mut AcpAgentKernel) -> String {
    let live = bench.start(kernel, &bench.inputs("write a note"));
    let asked = bench.question(&live);
    assert_eq!(asked.tool, "write_file");
    assert_eq!(asked.floor, silk_core::toolbox::Floor::Mutating);
    let run = bench.runtime.runs.get(&RunId::from(asked.run_id.clone())).expect("the question names its run");
    assert_eq!(run.snapshot().node.as_deref(), Some(NODE), "and the run names the node");
    // The panel hears of the question while it is open, after the call it is about.
    until("the question's display", || live.last_display("decision").filter(|shown| !shown.is_null()));
    assert_eq!(kinds(&live.streams(EVENTS_PORT)), ["run.prompt", "tool.call"]);
    assert_eq!(live.streams(RESPONSE_PORT).concat_text().trim(), "Writing it.");
    assert!(live.outcome().is_none());
    assert!(bench.runtime.decisions.answer(&asked.id, Decision::AllowOnce));

    let (outputs, line, state) = ended(&live);
    assert_eq!(outputs.get(RESPONSE_PORT), Some(&json!("Writing it. Done. ")));
    assert_eq!(live.displays("chat"), live.streams(RESPONSE_PORT), "the transcript's text is the answer's");
    assert_eq!(live.last_display("decision"), Some(Value::Null), "the question is gone");
    assert_eq!(kinds(&live.streams(EVENTS_PORT)), ["run.prompt", "tool.call", "tool.result"]);
    assert_eq!(std::fs::read_to_string(bench.work.join("note.txt")).unwrap(), "hello\n");
    assert!(line.starts_with("Custom finished: 3 words, 1 tool call."), "{line}");
    assert!(line.contains("follows its own rules"), "the peer has no modes, and the line says so: {line}");
    let roles: Vec<&str> =
        state["history"].as_array().unwrap().iter().filter_map(|turn| turn["role"].as_str()).collect();
    assert_eq!(roles, ["user", "assistant", "tool", "assistant"]);
    let session = outputs.get(SESSION_PORT).and_then(Value::as_str).expect("a session id").to_string();
    assert_eq!(state["acp"]["session"], session.as_str());
    assert!(bench.runtime.runs.is_empty(), "the run left the registry");
    session
}

fn a_denied_call_changes_nothing(bench: &Bench, kernel: &mut AcpAgentKernel, session: &str) {
    std::fs::remove_file(bench.work.join("note.txt")).unwrap();
    let live = bench.start(kernel, &bench.inputs("write a note"));
    bench.runtime.decisions.answer(&bench.question(&live).id, Decision::deny("no"));
    let (outputs, _, _) = ended(&live);
    assert!(!bench.work.join("note.txt").exists(), "a no is a no in the other program too");
    let result = live.streams(EVENTS_PORT).into_iter().find(|event| event["type"] == "tool.result");
    assert_eq!(result.expect("the call's end")["body"]["error"], true);
    assert_eq!(outputs.get(SESSION_PORT), Some(&json!(session)), "the next prompt is in the same session");
}

/// A host without detached runs gets the same, told when it is over.
fn one_call_answers_the_same(bench: &Bench, kernel: &mut AcpAgentKernel, session: &str) {
    let decisions = bench.runtime.decisions.clone();
    let person = std::thread::spawn(move || {
        let asked = until("a question", || decisions.list().into_iter().next());
        decisions.answer(&asked.id, Decision::AllowOnce);
    });
    let mut sink = RecordingSink::new();
    let mut cx = SilkCx::new(&bench.runtime, NODE, &mut sink);
    let outputs = kernel.compute(&bench.inputs("write a note"), &mut cx).expect("the run");
    person.join().expect("the answering thread");
    assert_eq!(outputs.get(RESPONSE_PORT), Some(&json!("Writing it. Done. ")));
    assert_eq!(outputs.get(SESSION_PORT), Some(&json!(session)));
    assert_eq!(outputs.get(EVENTS_PORT).unwrap()["stop_reason"], "end_turn");
    let pulsed = |frame: &Frame| matches!(frame, Frame::Pulse { port, .. } if port == DONE_PORT);
    assert_eq!(sink.frames().iter().filter(|frame| pulsed(frame)).count(), 1);
}

fn a_message_interrupts_and_is_answered_in_the_same_run(
    bench: &Bench,
    kernel: &mut AcpAgentKernel,
    session: &str,
) {
    let live = bench.start(kernel, &bench.inputs("think about it"));
    until("the first words", || (!live.streams(RESPONSE_PORT).is_empty()).then_some(()));
    let sent = bench.pulse(kernel, json!({"text": "write a note", "mode": "interrupt"}));
    assert_eq!(sent, ActionOutcome::Continue, "the live run takes it");
    bench.runtime.decisions.answer(&bench.question(&live).id, Decision::AllowOnce);
    let (outputs, _, state) = ended(&live);
    assert_eq!(outputs.get(RESPONSE_PORT), Some(&json!("Writing it. Done. ")));
    assert_eq!(outputs.get(SESSION_PORT), Some(&json!(session)));
    assert_eq!(kinds(&live.streams(EVENTS_PORT)), ["run.prompt", "run.steered", "tool.call", "tool.result"]);
    assert_eq!(state["pending_prompt"], Value::Null, "nothing waits any more");
}

fn stop_withdraws_the_question(bench: &Bench, kernel: &mut AcpAgentKernel, session: &str) {
    let live = bench.start(kernel, &bench.inputs("write a note"));
    bench.question(&live);
    bench.pulse(kernel, json!({"action": "stop"}));
    let (outputs, line, _) = ended(&live);
    assert!(bench.runtime.decisions.is_empty(), "nobody can answer a question of a run that is over");
    assert_eq!(outputs.get(EVENTS_PORT).unwrap()["cancelled"], true);
    assert!(line.contains("was stopped"), "{line}");
    assert_eq!(outputs.get(SESSION_PORT), Some(&json!(session)), "a stop keeps the session");
}

fn the_time_limit_ends_the_turn(bench: &Bench, kernel: &mut AcpAgentKernel, session: &str) {
    let live = bench.start(kernel, &bench.inputs("think about it").with(TIMEOUT_CONTROL, 1));
    let (outputs, line, _) = ended(&live);
    assert_eq!(outputs.get(EVENTS_PORT).unwrap()["stop_reason"], "timeout");
    assert!(line.contains("time limit"), "{line}");

    // Waiting for a person is not work: the same limit does not end this one.
    let live = bench.start(kernel, &bench.inputs("write a note").with(TIMEOUT_CONTROL, 1));
    let asked = bench.question(&live);
    std::thread::sleep(Duration::from_millis(1500));
    assert!(live.outcome().is_none(), "the clock stands still while a question is open");
    bench.runtime.decisions.answer(&asked.id, Decision::AllowOnce);
    let (outputs, _, _) = ended(&live);
    assert_eq!(outputs.get(EVENTS_PORT).unwrap()["stop_reason"], "end_turn");
    assert_eq!(outputs.get(SESSION_PORT), Some(&json!(session)));
}

/// The graph was saved, closed and opened: another process, the same session.
fn a_saved_node_opens_its_session_again(
    bench: &Bench,
    kernel: AcpAgentKernel,
    session: &str,
) -> AcpAgentKernel {
    let state = kernel.get_state();
    drop(kernel);
    let mut kernel = AcpAgentKernel::default();
    kernel.set_state(&state);
    let live = bench.start(&mut kernel, &bench.inputs("write a note"));
    bench.runtime.decisions.answer(&bench.question(&live).id, Decision::AllowOnce);
    let (outputs, line, after) = ended(&live);
    assert_eq!(outputs.get(SESSION_PORT), Some(&json!(session)), "{line}");
    assert!(!line.contains("new session"), "{line}");
    let turns = |state: &Value| state["history"].as_array().map_or(0, Vec::len);
    assert!(turns(&after) > turns(&state), "the conversation goes on");

    // A session nobody knows any more is a new one, and the person is told.
    let mut lost = state;
    lost["acp"]["session"] = json!("no-such-session");
    let mut kernel = AcpAgentKernel::default();
    kernel.set_state(&lost);
    let live = bench.start(&mut kernel, &bench.inputs("write a note"));
    bench.runtime.decisions.answer(&bench.question(&live).id, Decision::AllowOnce);
    let (outputs, line, _) = ended(&live);
    assert_ne!(outputs.get(SESSION_PORT), Some(&json!(session)));
    assert!(line.contains("does not know the messages before"), "{line}");
    kernel
}

/// The streamed pieces of a text as one.
trait ConcatText {
    fn concat_text(&self) -> String;
}

impl ConcatText for Vec<Value> {
    fn concat_text(&self) -> String {
        self.iter().filter_map(Value::as_str).collect()
    }
}
