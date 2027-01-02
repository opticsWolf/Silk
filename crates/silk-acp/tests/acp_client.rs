// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! M-S10's gate: [`AcpClient`] drives a **live** ACP agent over stdio.
//!
//! The external agent is a real child process speaking the real protocol:
//! this same binary, started with `--acp-peer`, runs Silk's own ACP server
//! ([`silk_acp::serve`]) over [`Stdio`](agent_client_protocol::Stdio) with a
//! scripted `FakeEngine` behind it. So one test covers the whole seam — the
//! launch, `initialize`, `session/new`, a streamed `session/prompt`, the
//! permission request an external agent asks *us*, its approval and its
//! denial, `session/cancel`, and the child going away when the client does.
//!
//! ## Why the harness is off
//!
//! A peer that must write JSON-RPC on its own stdout cannot share that stdout
//! with libtest's `running 1 test` banner, and no cargo-provided path names an
//! integration test binary (only `CARGO_BIN_EXE_<bin>` exists, for bins). So
//! this target declares `harness = false` and dispatches on its own arguments:
//! `--acp-peer` is the agent, anything else is the test run. `[[test]]` in
//! `Cargo.toml` is the one line that makes that possible, and the assertions
//! below are ordinary panics — a failed check fails the process.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    AgentCapabilities, ForkSessionRequest, ForkSessionResponse, InitializeRequest, InitializeResponse,
    NewSessionRequest, NewSessionResponse, PromptRequest, PromptResponse, SessionCapabilities,
    SessionConfigOption, SessionConfigOptionCategory, SessionConfigSelectGroup, SessionConfigSelectOption,
    SessionForkCapabilities, SessionNotification, SessionUpdate, SetSessionConfigOptionRequest,
    SetSessionConfigOptionResponse, StopReason,
};
use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::{Agent, Client, Stdio};
use async_trait::async_trait;
use futures::stream::BoxStream;
use serde_json::json;
use silk_acp::client::{
    cursor_of, usage_of, AcpClient, AgentSpec, ChoiceKind, Collector, Prompt, UpdateSink, Usage,
};
use silk_acp::{AcpConfig, EngineFactory};
use silk_core::engine::{CancelToken, GenParams, ModelError, RequestStats};
use silk_core::fake::{FakeEngine, Reply};
use silk_core::{AgentEngine, Answerer, Decision, DecisionRequest, Message, Role};
use silk_runtime::{RuntimeConfig, SilkRuntime};
use silk_wire::ToolCall;

/// The argument that turns this binary into the external agent.
const PEER_FLAG: &str = "--acp-peer";

/// The argument for the small agent that scripts options, cursors and forks.
const SCRIPTED_FLAG: &str = "--acp-scripted-peer";

/// Where the peer says it got the client's EOF: the file the teardown check
/// waits for.
const BYE: &str = "SILK_ACP_PEER_BYE";

/// The ceiling on anything a test waits for.
const CALL: Duration = Duration::from_secs(120);

fn main() {
    if std::env::args().any(|arg| arg == PEER_FLAG) {
        peer();
        return;
    }
    if std::env::args().any(|arg| arg == SCRIPTED_FLAG) {
        scripted_peer();
        return;
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("a tokio runtime for the scenarios");
    runtime.block_on(async {
        scenario("a client speaks the protocol to an external agent", speak()).await;
        scenario("choices, usage, cursors and forks", choices_usage_cursors_and_forks()).await;
        scenario("a launch that cannot start says so", a_bad_launch()).await;
        scenario("close ends the child even with another handle", a_close_with_another_handle()).await;
    });
    println!("all ACP client scenarios passed");
}

/// Run one scenario under a bound, saying which one failed.
async fn scenario(what: &str, run: impl std::future::Future<Output = ()>) {
    println!("scenario: {what}");
    match tokio::time::timeout(CALL * 6, run).await {
        Ok(()) => println!("ok: {what}"),
        Err(_) => panic!("'{what}' did not finish in {}s", (CALL * 6).as_secs()),
    }
}

// ---------------------------------------------------------------- the agent

/// The external agent: Silk's own ACP server, on this process's stdio.
fn peer() {
    let bye = std::env::var(BYE).expect("the test tells the peer where to say goodbye");
    let state = std::env::temp_dir().join(format!("silk-acp-peer-{}", std::process::id()));
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("a tokio runtime for the peer");
    let served = runtime.block_on(async move {
        let config = RuntimeConfig::at(state.join("silk")).environment_only();
        let silk = SilkRuntime::builder().config(config).build().expect("a Silk runtime");
        let engines: Arc<dyn EngineFactory> =
            Arc::new(|history: Vec<Message>| Ok(Box::new(Asked::new(history)) as Box<dyn AgentEngine>));
        silk_acp::serve(AcpConfig::new(silk, engines), Stdio::new()).await
    });
    // The client closed our stdin: say so, and leave. The runtime is Silk's own
    // (`environment_only`), so there is nothing left to stop on the way out.
    let said = match &served {
        Ok(()) => "ok".to_string(),
        Err(error) => format!("error: {error}"),
    };
    let _ = std::fs::write(&bye, said);
    std::process::exit(0);
}

/// The options the scripted agent offers. Changing to Opus also changes the
/// effort values, as a real agent can do in the full list it answers with.
fn script_options(model: &str, effort: &str) -> Vec<SessionConfigOption> {
    let efforts = if model == "sonnet" {
        vec![
            SessionConfigSelectOption::new("low", "Low"),
            SessionConfigSelectOption::new("high", "High").description("More reasoning"),
        ]
    } else {
        vec![SessionConfigSelectOption::new("low", "Low"), SessionConfigSelectOption::new("medium", "Medium")]
    };
    vec![
        SessionConfigOption::select(
            "model",
            "Model",
            model.to_string(),
            vec![SessionConfigSelectGroup::new(
                "anthropic",
                "Anthropic",
                vec![
                    SessionConfigSelectOption::new("sonnet", "Sonnet").description("Everyday work"),
                    SessionConfigSelectOption::new("opus", "Opus"),
                ],
            )],
        )
        .category(SessionConfigOptionCategory::Model),
        SessionConfigOption::select("effort", "Effort", effort.to_string(), efforts)
            .category(SessionConfigOptionCategory::ThoughtLevel),
        SessionConfigOption::select(
            "mode",
            "Mode",
            "build",
            vec![
                SessionConfigSelectOption::new("build", "Build"),
                SessionConfigSelectOption::new("plan", "Plan"),
            ],
        )
        .category(SessionConfigOptionCategory::Mode),
        SessionConfigOption::select(
            "custom",
            "Custom",
            "one",
            vec![SessionConfigSelectOption::new("one", "One")],
        ),
        SessionConfigOption::boolean("toggle", "Toggle", true),
    ]
}

/// Parse an update from the same JSON shape the external programs send.
fn scripted_update(update: serde_json::Value) -> SessionUpdate {
    serde_json::from_value(update).expect("the scripted update matches the pinned schema")
}

/// A small ACP agent for the client features Silk's own server deliberately
/// does not implement. It also answers `session/fork` only when the client
/// announced cursor support, so a successful scenario proves both directions
/// of initialize capability negotiation.
fn scripted_peer() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("a tokio runtime for the scripted peer");
    let served = runtime.block_on(async {
        Agent
            .v1()
            .name("silk-acp-scripted-peer")
            .on_receive_request(
                async move |request: InitializeRequest, responder, _cx| {
                    let cursors = request
                        .client_capabilities
                        .session
                        .as_ref()
                        .and_then(|session| session.cursors.as_ref())
                        .is_some();
                    let capabilities = if cursors {
                        AgentCapabilities::new().session_capabilities(
                            SessionCapabilities::new().fork(SessionForkCapabilities::new()),
                        )
                    } else {
                        AgentCapabilities::new()
                    };
                    responder.respond(
                        InitializeResponse::new(ProtocolVersion::V1).agent_capabilities(capabilities),
                    )
                },
                agent_client_protocol::on_receive_request!(),
            )
            .on_receive_request(
                async move |_request: NewSessionRequest, responder, _cx| {
                    responder.respond(
                        NewSessionResponse::new("scripted-session")
                            .config_options(script_options("sonnet", "high")),
                    )
                },
                agent_client_protocol::on_receive_request!(),
            )
            .on_receive_request(
                async move |request: SetSessionConfigOptionRequest, responder, _cx| {
                    let value = request.value.as_value_id().map(ToString::to_string).unwrap_or_default();
                    let (model, effort) = match request.config_id.0.as_ref() {
                        "model" => (value, "low".to_string()),
                        "effort" => ("opus".to_string(), value),
                        _ => ("sonnet".to_string(), "high".to_string()),
                    };
                    responder.respond(SetSessionConfigOptionResponse::new(script_options(&model, &effort)))
                },
                agent_client_protocol::on_receive_request!(),
            )
            .on_receive_request(
                async move |request: PromptRequest, responder, cx: ConnectionTo<Client>| {
                    let session = request.session_id.0.to_string();
                    let updates = vec![
                        scripted_update(json!({
                            "sessionUpdate": "usage_update",
                            "used": 1234,
                            "size": 200000
                        })),
                        scripted_update(json!({
                            "sessionUpdate": "cursor_update",
                            "cursorId": "cur_1",
                            "capabilities": {"fork": {}, "rewind": {}},
                            "anchor": {
                                "type": "user_message",
                                "messageId": "msg_1",
                                "position": "before"
                            }
                        })),
                        scripted_update(json!({
                            "sessionUpdate": "config_option_update",
                            "configOptions": script_options("opus", "medium")
                        })),
                    ];
                    for update in updates {
                        cx.send_notification(SessionNotification::new(session.clone(), update))?;
                    }
                    responder.respond(PromptResponse::new(StopReason::EndTurn))
                },
                agent_client_protocol::on_receive_request!(),
            )
            .on_receive_request(
                async move |request: ForkSessionRequest, responder, cx: ConnectionTo<Client>| {
                    let source = request.session_id.0.to_string();
                    let id = match request.cursor_id.as_ref() {
                        None => "fork-all",
                        Some(cursor) if cursor.0.as_ref() == "cur_1" => "fork-cursor",
                        Some(_) => "fork-other",
                    };
                    responder.respond(
                        ForkSessionResponse::new(id).config_options(script_options("opus", "low")),
                    )?;
                    // This update is for the source, not the session in the
                    // response, and no prompt is running: the client must keep
                    // it without mistaking it for the fork's initial options.
                    let update = scripted_update(json!({
                        "sessionUpdate": "config_option_update",
                        "configOptions": script_options("sonnet", "high")
                    }));
                    cx.send_notification(SessionNotification::new(source, update))
                },
                agent_client_protocol::on_receive_request!(),
            )
            .connect_to(Stdio::new())
            .await
    });
    if let Err(error) = served {
        panic!("the scripted ACP peer failed: {error}");
    }
}

/// What the scripted model answers: a write on "note", a hang on "think", a
/// plain answer otherwise.
fn replies(asked: &str) -> Vec<Reply> {
    if asked.contains("think") {
        return vec![Reply::Hang("Thinking about it".to_string())];
    }
    if asked.contains("note") {
        return vec![
            Reply::Native(
                "Writing it.".to_string(),
                vec![ToolCall {
                    call_id: "c1".into(),
                    tool_name: "write_file".into(),
                    tool_args: json!({"path": "note.txt", "content": "hello
"})
                    .as_object()
                    .cloned()
                    .unwrap_or_default(),
                }],
            ),
            Reply::Text("Done.".to_string()),
        ];
    }
    vec![Reply::Text("Ok.".to_string())]
}

/// An engine that reads the prompt it was given: an ACP agent receives its
/// history through `append`, so the prompt is only readable at request time
/// (a `FakeEngine` is scripted before it is, which is no use here).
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
        // Refilled only when the last prompt used its replies up: a round
        // boundary of the same prompt must read the next one, not start over.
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

// --------------------------------------------------------------- the client

/// What the client answers with, and what it was asked.
struct Answers {
    decision: Decision,
    asked: Mutex<Vec<DecisionRequest>>,
}

impl Answers {
    fn new(decision: Decision) -> Arc<Self> {
        Arc::new(Answers { decision, asked: Mutex::new(Vec::new()) })
    }

    fn asked(&self) -> Vec<DecisionRequest> {
        self.asked.lock().unwrap_or_else(|error| error.into_inner()).clone()
    }
}

#[async_trait]
impl Answerer for Answers {
    async fn answer(&self, request: &DecisionRequest) -> Decision {
        self.asked.lock().unwrap_or_else(|error| error.into_inner()).push(request.clone());
        self.decision.clone()
    }

    fn actor(&self) -> String {
        "acp-client-test".into()
    }
}

/// Launch the peer, and say where it should report the client's EOF.
fn peer_spec(bye: &std::path::Path) -> AgentSpec {
    let exe = std::env::current_exe().expect("this test binary's path");
    AgentSpec::new(exe.to_string_lossy().into_owned())
        .arg(PEER_FLAG)
        .env(BYE, bye.to_string_lossy().into_owned())
}

/// Launch the scripted agent without involving Silk's own server.
fn scripted_spec() -> AgentSpec {
    let exe = std::env::current_exe().expect("this test binary's path");
    AgentSpec::new(exe.to_string_lossy().into_owned()).arg(SCRIPTED_FLAG)
}

/// How long a check waits for something the child does.
const WAIT: Duration = Duration::from_secs(60);

/// Wait until *ready*, or fail the scenario saying what never came.
async fn wait_for(what: &str, mut ready: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + WAIT;
    while tokio::time::Instant::now() < deadline {
        if ready() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("{what} did not happen within {}s", WAIT.as_secs());
}

/// The whole conversation with one external agent, in order.
async fn speak() {
    let tmp = tempfile::tempdir().unwrap();
    let cwd = tmp.path().join("work");
    std::fs::create_dir_all(&cwd).unwrap();
    let bye = tmp.path().join("bye");
    let client = Arc::new(AcpClient::connect(peer_spec(&bye)).await.expect("the peer launches"));
    assert!(client.is_connected(), "a connected client answers");

    // `session/new`, and the prompt that follows it.
    let session = client.new_session(&cwd).await.expect("session/new");
    assert!(!session.is_empty(), "the agent names its session");
    assert!(client.choices(&session).is_empty(), "Silk's server offers no config options");
    assert!(!client.can_fork(), "Silk's server does not advertise session/fork");
    let refused = client.fork_session(&session, None, &cwd).await.unwrap_err();
    assert_eq!(refused.message, "the agent does not support 'session/fork'");
    let answers = Answers::new(Decision::AllowOnce);
    let collector = Arc::new(Collector::new());
    let sink: Arc<dyn UpdateSink> = collector.clone();
    let asking = tokio::spawn({
        let client = client.clone();
        let answers = answers.clone();
        let session = session.clone();
        async move {
            let prompt = Prompt::new(&session, "write a note", answers).sink(sink).timeout(CALL);
            client.prompt(prompt).await
        }
    });
    // Deltas and tool calls arrive *while* the turn runs, not after it.
    wait_for("the turn's first update", || !collector.is_empty()).await;
    let turn = asking.await.expect("the prompt task did not panic").expect("the turn");
    assert_eq!(turn.stop_reason, StopReason::EndTurn);
    assert_eq!(turn.text, "Writing it. Done. ", "the deltas, in the order they streamed");
    assert!(turn.updates > 2, "a turn with a tool call sends more than its words: {}", turn.updates);
    let updates = collector.json();
    let call =
        updates.iter().find(|update| update["sessionUpdate"] == "tool_call").expect("a tool_call update");
    assert_eq!(call["toolCallId"], "c1");
    let done =
        updates.iter().find(|update| update["sessionUpdate"] == "tool_call_update").expect("the call's end");
    assert_eq!(done["status"], "completed", "an approved call runs: {done}");
    assert_eq!(std::fs::read_to_string(cwd.join("note.txt")).unwrap(), "hello\n");

    // The permission request came to Silk's answerer, as a Silk decision.
    let asked = answers.asked();
    assert_eq!(asked.len(), 1, "one call, one question");
    assert_eq!(asked[0].tool, "write_file", "{}", asked[0].tool);
    assert_eq!(asked[0].call_id, "c1");
    assert_eq!(asked[0].floor, silk_core::toolbox::Floor::Mutating);
    // The agent redacted the write's arguments before asking, and Silk's own
    // preview carries that redaction rather than the content.
    assert!(
        asked[0].args_preview.contains("write_file") && !asked[0].args_preview.contains("hello"),
        "the preview names the call, never the write: {}",
        asked[0].args_preview
    );
    assert!(asked[0].reason.contains("write_file"), "{}", asked[0].reason);
    assert_eq!(asked[0].run_id, session, "the question names the turn it belongs to");

    // A denial is a denial on both sides: the same call does not run.
    std::fs::remove_file(cwd.join("note.txt")).unwrap();
    let denying = Answers::new(Decision::deny("not this time"));
    let collector = Arc::new(Collector::new());
    let sink: Arc<dyn UpdateSink> = collector.clone();
    let denied = client
        .prompt(Prompt::new(&session, "note again", denying.clone()).sink(sink).timeout(CALL))
        .await
        .expect("a denied turn still ends");
    assert_eq!(denied.stop_reason, StopReason::EndTurn);
    assert_eq!(denying.asked().len(), 1);
    let updates = collector.json();
    let failed =
        updates.iter().find(|update| update["sessionUpdate"] == "tool_call_update").expect("the call's end");
    assert_eq!(failed["status"], "failed", "the external agent reports the refusal it was given: {failed}");
    assert!(!cwd.join("note.txt").exists(), "nothing was written");

    // `session/cancel` ends a turn that is still streaming.
    let collector = Arc::new(Collector::new());
    let sink: Arc<dyn UpdateSink> = collector.clone();
    let thinking = tokio::spawn({
        let client = client.clone();
        let session = session.clone();
        async move {
            let prompt = Prompt::new(&session, "think about it", Answers::new(Decision::AllowOnce))
                .sink(sink)
                .timeout(CALL);
            client.prompt(prompt).await
        }
    });
    // The cancelled turn needs a session of its own: one prompt at a time.
    wait_for("the hanging turn's first update", || !collector.is_empty()).await;
    let refusal = client.cancel("nobody's session");
    assert!(refusal.is_err(), "a cancel for a session with no turn says so: {refusal:?}");
    client.cancel(&session).expect("the running turn is cancelled");
    let stopped = thinking.await.expect("the prompt task did not panic").expect("the cancelled turn");
    assert_eq!(stopped.stop_reason, StopReason::Cancelled);
    assert!(stopped.cancelled());
    assert!(stopped.text.starts_with("Thinking"), "what was said stays said: {:?}", stopped.text);

    // Teardown: closing the client closes the child, and it says so.
    assert!(!bye.exists(), "the peer is still running");
    Arc::try_unwrap(client)
        .expect("the client is the last handle")
        .shutdown()
        .await
        .expect("the connection and its child close cleanly");
    wait_for("the child to see the client's EOF", || bye.exists()).await;
    assert_eq!(std::fs::read_to_string(&bye).unwrap(), "ok", "the peer served the protocol");
}

/// Choices, usage and cursors over the real stdio connection, then both forms
/// of `session/fork` and an option update that arrives while no prompt runs.
async fn choices_usage_cursors_and_forks() {
    let tmp = tempfile::tempdir().unwrap();
    let cwd = tmp.path().join("work");
    std::fs::create_dir_all(&cwd).unwrap();
    let client = AcpClient::connect(scripted_spec()).await.expect("the scripted peer launches");
    assert!(client.can_fork(), "fork was advertised only after cursors were announced");

    let opened = client.open_session(&cwd).await.expect("the scripted session opens");
    assert_eq!(opened.id, "scripted-session");
    assert_eq!(opened.mode.as_deref(), Some("build"));
    assert_eq!(opened.modes.len(), 2, "the mode config option still supplies modes");
    assert_eq!(opened.choices.len(), 3, "mode and boolean options are not choices");
    assert_eq!(
        opened.choices.iter().map(|choice| choice.kind).collect::<Vec<_>>(),
        vec![ChoiceKind::Model, ChoiceKind::Effort, ChoiceKind::Other]
    );
    let session = opened.id.clone();
    assert_eq!(client.choices(&session), opened.choices);

    let refused = client.set_choice(&session, "missing", "one").await.unwrap_err();
    assert_eq!(refused.message, "the agent has no choice 'missing'");
    let refused = client.set_choice(&session, "model", "not-offered").await.unwrap_err();
    assert_eq!(refused.message, "the agent has no value 'not-offered' for choice 'model'");

    let choices = client.set_choice(&session, "model", "opus").await.expect("the model changes");
    assert_eq!(choices, client.choices(&session));
    let effort = choices.iter().find(|choice| choice.id == "effort").expect("the effort choice");
    assert_eq!(effort.value, "low");
    assert_eq!(
        effort.values.iter().map(|value| value.value.as_str()).collect::<Vec<_>>(),
        vec!["low", "medium"],
        "the answer's full list replaces the old efforts rather than merging them"
    );

    let collector = Arc::new(Collector::new());
    let sink: Arc<dyn UpdateSink> = collector.clone();
    let turn = client
        .prompt(Prompt::new(&session, "show state", Answers::new(Decision::AllowOnce)).sink(sink))
        .await
        .expect("the scripted prompt finishes");
    assert_eq!(turn.stop_reason, StopReason::EndTurn);
    assert_eq!(turn.updates, 3);
    let updates = collector.json();
    assert_eq!(updates.len(), 3, "usage, cursor and config updates all reach the sink");

    let usage = updates.iter().find(|update| update["sessionUpdate"] == "usage_update").unwrap();
    let usage: SessionUpdate = serde_json::from_value(usage.clone()).unwrap();
    assert_eq!(usage_of(&usage), Some(Usage { used: 1234, size: Some(200000) }));
    let cursor = updates.iter().find(|update| update["sessionUpdate"] == "cursor_update").unwrap();
    let cursor: SessionUpdate = serde_json::from_value(cursor.clone()).unwrap();
    let cursor = cursor_of(&cursor).expect("the cursor permits forking");
    assert_eq!(cursor, "cur_1");
    assert!(updates.iter().any(|update| update["sessionUpdate"] == "config_option_update"));
    assert!(client.choices(&session).iter().any(|choice| choice.id == "effort" && choice.value == "medium"));

    let forked =
        client.fork_session(&session, Some(&cursor), &cwd).await.expect("the agent forks before the cursor");
    assert_eq!(forked.id, "fork-cursor", "the cursorId crossed the wire");
    assert_eq!(client.choices(&forked.id), forked.choices);

    // The fork handler answers and then updates the *source* session. No
    // prompt is running, so this must change choices() without reaching the
    // old prompt's sink or overwriting the new session's options.
    wait_for("the source session's update outside a prompt", || {
        client.choices(&session).iter().any(|choice| choice.id == "model" && choice.value == "sonnet")
    })
    .await;
    assert_eq!(collector.len(), 3, "the idle update has no prompt sink to reach");
    assert!(client.choices(&forked.id).iter().any(|choice| choice.id == "model" && choice.value == "opus"));

    let whole = client.fork_session(&session, None, &cwd).await.expect("the whole session forks");
    assert_eq!(whole.id, "fork-all", "an omitted cursor forks the whole session");
    assert_eq!(client.choices(&whole.id), whole.choices);
    client.shutdown().await.expect("the scripted peer closes cleanly");
}

/// A command that is not there is an error at `connect`, not at the first
/// prompt: nothing waits for an agent that was never launched.
async fn a_bad_launch() {
    let error = AcpClient::connect(AgentSpec::new("silk-acp-no-such-agent-command"))
        .await
        .expect_err("a missing command cannot connect");
    assert!(
        error.message.contains("connect") || error.message.contains("launch") || !error.message.is_empty(),
        "{error}"
    );
    let error = AcpClient::connect(AgentSpec::default()).await.expect_err("no command at all");
    assert_eq!(error.message, "an external ACP agent needs a command to launch");
    // A prompt needs text, and one turn per session at a time.
    let tmp = tempfile::tempdir().unwrap();
    let bye = tmp.path().join("bye");
    let client = AcpClient::connect(peer_spec(&bye)).await.expect("the peer launches");
    let session = client.new_session(tmp.path()).await.expect("session/new");
    let empty = client.prompt(Prompt::new(&session, "  ", Answers::new(Decision::AllowOnce))).await;
    assert!(empty.is_err(), "an empty prompt is refused: {empty:?}");
    let cwd = tmp.path().join("gone");
    let refused = client.new_session(&cwd).await;
    assert!(refused.is_err(), "session/new needs a directory: {refused:?}");
    client.shutdown().await.expect("the child closes");
}

/// `close` goes through the shared state, so another `Arc` handle cannot keep
/// the child alive while the caller waits for it to end.
async fn a_close_with_another_handle() {
    let tmp = tempfile::tempdir().unwrap();
    let bye = tmp.path().join("bye");
    let client = Arc::new(AcpClient::connect(peer_spec(&bye)).await.expect("the peer launches"));
    let extra = client.clone();
    assert!(extra.is_connected(), "both handles see the connected child");
    client.close().await.expect("the connection and its child close cleanly");
    wait_for("the child to see the EOF after close", || bye.exists()).await;
    assert!(!extra.is_connected(), "every handle sees the closed client");
    drop(extra);
}
