// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! M-S10's gate for the node: `silk.acp_agent` runs a turn on a **live**
//! external ACP agent, and the permission that agent asks is answered by Silk's
//! own decision inbox.
//!
//! The external agent is this same binary, started with `--acp-peer`, running
//! Silk's ACP server (`silk_acp::serve`) over stdio with a scripted model
//! behind it. The node launches it from its `command`/`args` controls, so the
//! whole path is exercised: the launch, `initialize`, `session/new`, the
//! streamed turn, `session/request_permission` arriving on `runtime.decisions`
//! (a thread here answers it the way the inbox dock would), the `events`
//! frames, the answer on `response`, the cached second evaluation, and a turn
//! that runs past its `timeout_s`.
//!
//! ## Why the harness is off
//!
//! The peer must write JSON-RPC on its own stdout, which libtest's banner also
//! uses, and no cargo-provided path names an integration-test binary. So this
//! target dispatches on its own arguments: `--acp-peer` is the agent, anything
//! else is the test.

use std::sync::{Arc, Mutex};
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
    AcpAgentKernel, ARGS_CONTROL, COMMAND_CONTROL, CWD_PORT, EVENTS_PORT, PROMPT_PORT, RESPONSE_PORT,
    SESSION_PORT, TIMEOUT_CONTROL,
};
use silk_nodes::{Frame, PortValues, RecordingSink, SilkCx, SilkKernel};
use silk_runtime::{RuntimeConfig, SilkRuntime};
use silk_wire::ToolCall;

/// The argument that turns this binary into the external agent.
const PEER_FLAG: &str = "--acp-peer";

/// How long the test waits for the peer to open its session and ask.
const WAIT: Duration = Duration::from_secs(60);

fn main() {
    if std::env::args().any(|arg| arg == PEER_FLAG) {
        peer();
        return;
    }
    one_turn_through_the_inbox();
    println!("silk.acp_agent: the execution scenario passed");
}

// ---------------------------------------------------------------- the agent

/// The external agent: Silk's own ACP server, on this process's stdio.
fn peer() {
    let state = std::env::temp_dir().join(format!("silk-nodes-acp-peer-{}", std::process::id()));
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

/// The whole path: one turn with a permission answered from the inbox, the same
/// prompt again without a second turn, and a turn that outruns `timeout_s`.
fn one_turn_through_the_inbox() {
    let state = tempfile::tempdir().expect("a temporary root");
    let config = RuntimeConfig::at(state.path().join("silk")).environment_only();
    let runtime = SilkRuntime::builder().config(config).build().expect("a Silk runtime");
    let work = state.path().join("work");
    std::fs::create_dir_all(&work).unwrap();
    let peer = std::env::current_exe().expect("this test binary's path");
    let inputs = |prompt: &str, timeout_s: i64| {
        PortValues::new()
            .with(PROMPT_PORT, prompt)
            .with(CWD_PORT, work.to_string_lossy().to_string())
            .with(COMMAND_CONTROL, peer.to_string_lossy().to_string())
            .with(ARGS_CONTROL, PEER_FLAG)
            .with(TIMEOUT_CONTROL, timeout_s)
    };

    // The inbox: what the external agent asks arrives here, and a person
    // answers it. This thread is that person.
    let inbox = Arc::new(Mutex::new(Vec::<DecisionRequest>::new()));
    let answered_by = inbox.clone();
    let decisions = runtime.decisions.clone();
    let stop = Arc::new(Mutex::new(false));
    let stopping = stop.clone();
    let person = std::thread::spawn(move || {
        let deadline = Instant::now() + WAIT;
        loop {
            for request in decisions.list() {
                answered_by.lock().unwrap_or_else(|error| error.into_inner()).push(request.clone());
                decisions.answer(&request.id, Decision::AllowOnce);
            }
            if *stopping.lock().unwrap_or_else(|error| error.into_inner()) || Instant::now() > deadline {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    });

    let mut kernel = AcpAgentKernel::default();
    let mut sink = RecordingSink::new();
    let outputs = {
        let mut cx = SilkCx::new(&runtime, "uid-acp", &mut sink);
        kernel
            .compute(&inputs("write a note", 60), &mut cx)
            .unwrap_or_else(|error| panic!("the turn: {error}"))
    };
    assert_eq!(outputs.get(RESPONSE_PORT), Some(&json!("Writing it. Done. ")));
    let session = outputs.get(SESSION_PORT).and_then(Value::as_str).expect("a session id");
    assert!(!session.is_empty(), "the node reports the session it keeps");
    let summary = outputs.get(EVENTS_PORT).expect("the turn's summary");
    assert_eq!(summary["stop_reason"], "end_turn", "{summary}");
    assert!(summary["updates"].as_u64().unwrap_or(0) > 2, "{summary}");

    // Every update the external agent sent is on `events`, in order, and the
    // turn's summary is the last frame.
    let frames: Vec<&Frame> = sink
        .frames()
        .iter()
        .filter(|frame| matches!(frame, Frame::Stream { port, .. } if port == EVENTS_PORT))
        .collect();
    let updates: Vec<&Value> = frames
        .iter()
        .filter_map(|frame| match frame {
            Frame::Stream { value, .. } => Some(value),
            _ => None,
        })
        .collect();
    assert!(updates.len() > 2, "one frame per update: {}", updates.len());
    assert!(
        updates.iter().any(|value| value["sessionUpdate"] == "tool_call"),
        "the agent's tool call streamed: {updates:?}"
    );
    let done =
        updates.iter().find(|value| value["sessionUpdate"] == "tool_call_update").expect("the call's end");
    assert_eq!(done["status"], "completed", "{done}");
    assert_eq!(updates.last().copied(), Some(&summary.clone()), "the summary is last");

    // The permission went through `runtime.decisions`, not around it.
    let asked = inbox.lock().unwrap_or_else(|error| error.into_inner()).clone();
    assert_eq!(asked.len(), 1, "one call, one question: {asked:?}");
    assert_eq!(asked[0].tool, "write_file", "{}", asked[0].tool);
    assert_eq!(asked[0].floor, silk_core::toolbox::Floor::Mutating);
    assert_eq!(asked[0].run_id, session, "the question names the turn it belongs to");
    assert_eq!(std::fs::read_to_string(work.join("note.txt")).unwrap(), "hello\n");

    // The same prompt again is the turn it already ran: no second child, no
    // second turn, and no second question.
    let mut sink = RecordingSink::new();
    let again = {
        let mut cx = SilkCx::new(&runtime, "uid-acp", &mut sink);
        kernel
            .compute(&inputs("write a note", 60), &mut cx)
            .unwrap_or_else(|error| panic!("the cached turn: {error}"))
    };
    assert_eq!(again.get(RESPONSE_PORT), Some(&json!("Writing it. Done. ")));
    assert_eq!(again.get(SESSION_PORT), Some(&json!(session)));
    assert_eq!(again.get(EVENTS_PORT).unwrap()["cached"], true);
    assert!(
        !sink.frames().is_empty() && sink.frames().iter().all(|frame| !matches!(frame, Frame::Stream { .. })),
        "a cached answer streams no updates: {:?}",
        sink.frames()
    );
    let asked = inbox.lock().unwrap_or_else(|error| error.into_inner()).len();
    assert_eq!(asked, 1, "a cached prompt asks nothing");

    // A turn that runs past `timeout_s` is cancelled, and the node says so.
    let mut sink = RecordingSink::new();
    let timed_out = {
        let mut cx = SilkCx::new(&runtime, "uid-acp", &mut sink);
        kernel.compute(&inputs("think about it", 2), &mut cx)
    };
    let error = timed_out.expect_err("a hanging turn ends in an error");
    assert!(error.message.contains("did not finish the prompt"), "{error}");
    assert!(error.message.contains("cancelled"), "{error}");

    *stop.lock().unwrap_or_else(|error| error.into_inner()) = true;
    person.join().expect("the answering thread");
    drop(kernel);
    let report = runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
    assert!(report.unfinished().is_empty(), "{}", report.describe());
    // The temporary root outlives the runtime so its shutdown report is writable.
    drop(state);
}
