// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A small scripted ACP agent for the node's session and option scenarios.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    AgentCapabilities, ContentBlock, ForkSessionRequest, ForkSessionResponse, InitializeRequest,
    InitializeResponse, LoadSessionRequest, LoadSessionResponse, NewSessionRequest, NewSessionResponse,
    PromptRequest, PromptResponse, SessionCapabilities, SessionConfigOption, SessionConfigOptionCategory,
    SessionConfigSelectGroup, SessionConfigSelectOption, SessionForkCapabilities, SessionNotification,
    SessionUpdate, SetSessionConfigOptionRequest, SetSessionConfigOptionResponse, StopReason,
};
use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::{Agent, Client, Stdio};
use serde_json::{json, Value};
use silk_acp::client::AgentSpec;

pub const FLAG: &str = "--acp-scripted-peer";
const NO_CURSORS: &str = "--no-cursors";

#[derive(Clone)]
struct Recorder {
    path: Arc<PathBuf>,
    write: Arc<Mutex<()>>,
}

impl Recorder {
    fn new(path: &Path) -> Self {
        Recorder { path: Arc::new(path.to_path_buf()), write: Arc::new(Mutex::new(())) }
    }

    fn record(&self, value: Value) {
        use std::io::Write;
        let _held = lock(&self.write);
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(&*self.path) {
            let _ = file.write_all(value.to_string().as_bytes());
            let _ = file.write_all(b"\n");
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

/// The program to substitute for a preset in the node and option-ask tests.
pub fn spec(log: &Path, no_cursors: bool) -> AgentSpec {
    let spec =
        AgentSpec::new(std::env::current_exe().expect("this test binary").to_string_lossy().into_owned())
            .arg(FLAG)
            .arg(log.to_string_lossy().into_owned());
    if no_cursors {
        spec.arg(NO_CURSORS)
    } else {
        spec
    }
}

/// The requests the fake has appended so far. A concurrently written last line
/// can be incomplete; the reader ignores it and the next poll sees it whole.
pub fn requests(log: &Path) -> Vec<Value> {
    std::fs::read_to_string(log)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

fn fresh(next: &AtomicU64, prefix: &str) -> String {
    let id = next.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{id}", std::process::id())
}

fn script_options(model: &str, effort: &str) -> Vec<SessionConfigOption> {
    let efforts = if model == "sonnet" {
        vec![SessionConfigSelectOption::new("low", "Low"), SessionConfigSelectOption::new("high", "High")]
    } else {
        vec![SessionConfigSelectOption::new("low", "Low"), SessionConfigSelectOption::new("medium", "Medium")]
    };
    vec![
        SessionConfigOption::select(
            "model-id",
            "Model",
            model.to_string(),
            vec![SessionConfigSelectGroup::new(
                "anthropic",
                "Anthropic",
                vec![
                    SessionConfigSelectOption::new("sonnet", "Sonnet"),
                    SessionConfigSelectOption::new("opus", "Opus"),
                ],
            )],
        )
        .category(SessionConfigOptionCategory::Model),
        SessionConfigOption::select("effort-id", "Effort", effort.to_string(), efforts)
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
            "other",
            "Other",
            "one",
            vec![SessionConfigSelectOption::new("one", "One"), SessionConfigSelectOption::new("two", "Two")],
        ),
    ]
}

type Sessions = Arc<Mutex<HashMap<String, (String, String)>>>;

fn choices(sessions: &Sessions, session: &str) -> (String, String) {
    lock(sessions).get(session).cloned().unwrap_or_else(|| ("sonnet".into(), "high".into()))
}

fn update(value: Value) -> SessionUpdate {
    serde_json::from_value(value).expect("the scripted update matches the schema")
}

fn notify(
    cx: &ConnectionTo<Client>,
    session: &str,
    value: Value,
) -> Result<(), agent_client_protocol::Error> {
    cx.send_notification(SessionNotification::new(session.to_string(), update(value)))
}

fn cursor(cx: &ConnectionTo<Client>, session: &str, id: &str) -> Result<(), agent_client_protocol::Error> {
    notify(
        cx,
        session,
        json!({
            "sessionUpdate": "cursor_update",
            "cursorId": id,
            "capabilities": {"fork": {}, "rewind": {}},
            "anchor": {"type": "user_message", "messageId": "message", "position": "before"}
        }),
    )
}

/// Run the scripted agent until the client closes stdio.
pub fn peer() {
    let log = PathBuf::from(std::env::args().nth(2).expect("the request log path"));
    let no_cursors = std::env::args().any(|arg| arg == NO_CURSORS);
    let recorder = Recorder::new(&log);
    let next = Arc::new(AtomicU64::new(1));
    let sessions: Sessions = Arc::new(Mutex::new(HashMap::new()));
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("a tokio runtime for the scripted peer");
    let served = runtime.block_on(async {
        let initialize_log = recorder.clone();
        let new_log = recorder.clone();
        let new_next = next.clone();
        let new_sessions = sessions.clone();
        let load_log = recorder.clone();
        let load_sessions = sessions.clone();
        let fork_log = recorder.clone();
        let fork_next = next.clone();
        let fork_sessions = sessions.clone();
        let choice_log = recorder.clone();
        let choice_sessions = sessions.clone();
        let prompt_log = recorder.clone();
        let prompt_next = next.clone();
        let prompt_sessions = sessions.clone();
        Agent
            .v1()
            .name("silk-acp-node-scripted-peer")
            .on_receive_request(
                async move |request: InitializeRequest, responder, _cx| {
                    let announced = request
                        .client_capabilities
                        .session
                        .as_ref()
                        .and_then(|session| session.cursors.as_ref())
                        .is_some();
                    initialize_log.record(
                        json!({"request": "initialize", "pid": std::process::id(), "cursors": announced}),
                    );
                    let capabilities = if announced && !no_cursors {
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
                    new_log.record(json!({"request": "session/new", "pid": std::process::id()}));
                    // Leave room for two option asks to overlap.
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    let id = fresh(&new_next, "session");
                    lock(&new_sessions).insert(id.clone(), ("sonnet".into(), "high".into()));
                    new_log.record(
                        json!({"request": "session/opened", "session": id, "pid": std::process::id()}),
                    );
                    responder
                        .respond(NewSessionResponse::new(id).config_options(script_options("sonnet", "high")))
                },
                agent_client_protocol::on_receive_request!(),
            )
            .on_receive_request(
                async move |request: LoadSessionRequest, responder, _cx| {
                    let session = request.session_id.0.to_string();
                    load_log.record(
                        json!({"request": "session/load", "session": session, "pid": std::process::id()}),
                    );
                    if session == "no-such-session" {
                        return responder.respond_with_internal_error("no such session");
                    }
                    let (model, effort) = choices(&load_sessions, &session);
                    responder
                        .respond(LoadSessionResponse::new().config_options(script_options(&model, &effort)))
                },
                agent_client_protocol::on_receive_request!(),
            )
            .on_receive_request(
                async move |request: ForkSessionRequest, responder, _cx| {
                    let source = request.session_id.0.to_string();
                    let cursor = request.cursor_id.as_ref().map(|cursor| cursor.0.to_string());
                    fork_log.record(json!({
                        "request": "session/fork", "session": source, "cursor": cursor,
                        "pid": std::process::id()
                    }));
                    if source == "fail-fork" {
                        return responder.respond_with_internal_error("fork refused");
                    }
                    let id = fresh(&fork_next, "fork");
                    let (model, effort) = choices(&fork_sessions, &source);
                    lock(&fork_sessions).insert(id.clone(), (model.clone(), effort.clone()));
                    responder
                        .respond(ForkSessionResponse::new(id).config_options(script_options(&model, &effort)))
                },
                agent_client_protocol::on_receive_request!(),
            )
            .on_receive_request(
                async move |request: SetSessionConfigOptionRequest, responder, _cx| {
                    let session = request.session_id.0.to_string();
                    let choice = request.config_id.0.to_string();
                    let value = request.value.as_value_id().map(ToString::to_string).unwrap_or_default();
                    choice_log.record(json!({
                        "request": "session/set_config_option", "session": session,
                        "choice": choice, "value": value, "pid": std::process::id()
                    }));
                    let (mut model, mut effort) = choices(&choice_sessions, &session);
                    match choice.as_str() {
                        "model-id" => {
                            model = value;
                            effort = if model == "sonnet" { "high".into() } else { "low".into() };
                        }
                        "effort-id" => effort = value,
                        _ => {}
                    }
                    lock(&choice_sessions).insert(session, (model.clone(), effort.clone()));
                    responder.respond(SetSessionConfigOptionResponse::new(script_options(&model, &effort)))
                },
                agent_client_protocol::on_receive_request!(),
            )
            .on_receive_request(
                async move |request: PromptRequest, responder, cx: ConnectionTo<Client>| {
                    let session = request.session_id.0.to_string();
                    let text = request
                        .prompt
                        .iter()
                        .filter_map(|block| match block {
                            ContentBlock::Text(text) => Some(text.text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    prompt_log.record(json!({
                        "request": "session/prompt", "session": session, "text": text,
                        "pid": std::process::id()
                    }));
                    notify(
                        &cx,
                        &session,
                        json!({"sessionUpdate": "usage_update", "used": 1234, "size": 200000}),
                    )?;
                    if !no_cursors {
                        let id = fresh(&prompt_next, "before");
                        prompt_log.record(
                            json!({"request": "cursor", "phase": "before", "session": session, "id": id}),
                        );
                        cursor(&cx, &session, &id)?;
                    }
                    let waiting = text.ends_with("wait");
                    notify(
                        &cx,
                        &session,
                        json!({
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": if waiting { "Waiting" } else { "Ok" }}
                        }),
                    )?;
                    if waiting {
                        lock(&prompt_sessions).insert(session.clone(), ("opus".into(), "medium".into()));
                        let options = serde_json::to_value(script_options("opus", "medium"))
                            .expect("options serialize");
                        notify(
                            &cx,
                            &session,
                            json!({"sessionUpdate": "config_option_update", "configOptions": options}),
                        )?;
                        tokio::time::sleep(Duration::from_millis(400)).await;
                    }
                    if !no_cursors {
                        let id = fresh(&prompt_next, "after");
                        prompt_log.record(
                            json!({"request": "cursor", "phase": "after", "session": session, "id": id}),
                        );
                        cursor(&cx, &session, &id)?;
                    }
                    responder.respond(PromptResponse::new(StopReason::EndTurn))
                },
                agent_client_protocol::on_receive_request!(),
            )
            .connect_to(Stdio::new())
            .await
    });
    recorder.record(json!({"request": "bye", "pid": std::process::id()}));
    if let Err(error) = served {
        panic!("the scripted ACP peer failed: {error}");
    }
}
