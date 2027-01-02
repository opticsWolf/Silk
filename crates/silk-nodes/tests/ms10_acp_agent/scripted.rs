// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A small scripted ACP agent for the node's session and option scenarios.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio as StdioPipes;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    AgentCapabilities, ContentBlock, ForkSessionRequest, ForkSessionResponse, InitializeRequest,
    InitializeResponse, LoadSessionRequest, LoadSessionResponse, McpServer, McpServerStdio,
    NewSessionRequest, NewSessionResponse, PermissionOption, PermissionOptionKind, PromptRequest,
    PromptResponse, RequestPermissionOutcome, RequestPermissionRequest, SessionCapabilities,
    SessionConfigOption, SessionConfigOptionCategory, SessionConfigSelectGroup, SessionConfigSelectOption,
    SessionForkCapabilities, SessionNotification, SessionUpdate, SetSessionConfigOptionRequest,
    SetSessionConfigOptionResponse, StopReason, ToolCallUpdate, ToolCallUpdateFields, ToolKind,
};
use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::{Agent, Client, Stdio};
use serde_json::{json, Value};
use silk_acp::client::AgentSpec;
use silk_mcp::bridge::TOKEN_ENV;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

pub const FLAG: &str = "--acp-scripted-peer";
const NO_CURSORS: &str = "--no-cursors";
/// List the tools once and ignore `notifications/tools/list_changed`, as an
/// agent with a simpler MCP client does.
pub const LIST_TOOLS_ONCE: &str = "--list-tools-once";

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
#[allow(dead_code)]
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

/// The scripted agent's MCP client for one Silk tool server.
struct McpClient {
    child: Child,
    stdin: ChildStdin,
    lines: BufReader<ChildStdout>,
    next: u64,
}

impl Drop for McpClient {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

impl McpClient {
    async fn spawn(server: &McpServerStdio, token: Option<Option<&str>>) -> Result<Self, String> {
        let mut command = Command::new(&server.command);
        command
            .args(&server.args)
            .stdin(StdioPipes::piped())
            .stdout(StdioPipes::piped())
            .stderr(StdioPipes::null());
        for env in &server.env {
            command.env(&env.name, &env.value);
        }
        match token {
            Some(Some(value)) => {
                command.env(TOKEN_ENV, value);
            }
            Some(None) => {
                command.env_remove(TOKEN_ENV);
            }
            None => {}
        }
        let mut child = command.spawn().map_err(|error| format!("cannot start the bridge: {error}"))?;
        let stdin = child.stdin.take().ok_or_else(|| "the bridge has no stdin".to_string())?;
        let stdout = child.stdout.take().ok_or_else(|| "the bridge has no stdout".to_string())?;
        let mut client = McpClient { child, stdin, lines: BufReader::new(stdout), next: 1 };
        let answer = tokio::time::timeout(
            Duration::from_secs(10),
            client.request(
                "initialize",
                json!({
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "silk-scripted-acp-peer", "version": "1"},
                }),
            ),
        )
        .await
        .map_err(|_| "the bridge did not answer".to_string())??;
        if answer.get("protocolVersion").and_then(Value::as_str).is_none() {
            return Err("the bridge gave no protocol version".to_string());
        }
        client.notify("notifications/initialized", json!({})).await?;
        Ok(client)
    }

    async fn send(&mut self, message: &Value) -> Result<(), String> {
        let mut bytes = serde_json::to_vec(message).map_err(|error| error.to_string())?;
        bytes.push(b'\n');
        self.stdin.write_all(&bytes).await.map_err(|error| error.to_string())?;
        self.stdin.flush().await.map_err(|error| error.to_string())
    }

    async fn notify(&mut self, method: &str, params: Value) -> Result<(), String> {
        self.send(&json!({"jsonrpc": "2.0", "method": method, "params": params})).await
    }

    async fn request(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let id = json!(self.next);
        self.next += 1;
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})).await?;
        loop {
            let mut line = String::new();
            let read = tokio::time::timeout(Duration::from_secs(30), self.lines.read_line(&mut line))
                .await
                .map_err(|_| "the bridge did not answer in time".to_string())?
                .map_err(|error| error.to_string())?;
            if read == 0 {
                return Err("the bridge closed its output".to_string());
            }
            let Ok(value) = serde_json::from_str::<Value>(line.trim()) else { continue };
            if value.get("id") != Some(&id) {
                continue;
            }
            if let Some(error) = value.get("error") {
                return Err(error.get("message").and_then(Value::as_str).unwrap_or("MCP error").to_string());
            }
            return Ok(value.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    /// List the tools, answer the server's `list_changed` notification, and
    /// list again, the way a real MCP client refreshes its registry.
    async fn list_tools_ready(&mut self) -> Result<Value, String> {
        let first = self.request("tools/list", json!({})).await?;
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let mut line = String::new();
                let read = self.lines.read_line(&mut line).await.map_err(|error| error.to_string())?;
                if read == 0 {
                    return Err("the bridge closed before the tool refresh".to_string());
                }
                let Ok(value) = serde_json::from_str::<Value>(line.trim()) else { continue };
                if value.get("method").and_then(Value::as_str) == Some("notifications/tools/list_changed") {
                    return Ok(());
                }
            }
        })
        .await
        .map_err(|_| "the tool refresh notification did not come".to_string())??;
        let second = self.request("tools/list", json!({})).await?;
        let _ = first;
        Ok(second)
    }
}

#[derive(Default)]
struct SessionMcp {
    servers: Vec<McpServerStdio>,
    clients: Vec<McpClient>,
}

type McpSessions = Arc<tokio::sync::Mutex<HashMap<String, SessionMcp>>>;

fn stdio_servers(request: &[McpServer]) -> Vec<McpServerStdio> {
    request
        .iter()
        .filter_map(|server| match server {
            McpServer::Stdio(config) => Some(config.clone()),
            _ => None,
        })
        .collect()
}

async fn open_mcp(
    sessions: &McpSessions,
    retired: &Arc<Mutex<Vec<McpServerStdio>>>,
    session: &str,
    servers: Vec<McpServerStdio>,
    list_once: bool,
) {
    {
        let mut held = sessions.lock().await;
        for entry in held.values() {
            lock(retired).extend(entry.servers.clone());
        }
        held.clear();
    }
    let mut clients = Vec::new();
    for server in &servers {
        if let Ok(mut client) = McpClient::spawn(server, None).await {
            if list_once {
                let _ = client.request("tools/list", json!({})).await;
            } else {
                // Like a real agent: connect and list the tools during session
                // setup, refresh when the server announces a change, so the
                // first prompt already sees them.
                let _ = client.list_tools_ready().await;
            }
            clients.push(client);
        }
    }
    sessions.lock().await.insert(session.to_string(), SessionMcp { servers, clients });
}

fn result_text(result: &Value) -> String {
    result
        .get("content")
        .and_then(Value::as_array)
        .map(|blocks| {
            blocks
                .iter()
                .filter_map(|block| block.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
}

async fn mcp_prompt(
    sessions: &McpSessions,
    retired: &Arc<Mutex<Vec<McpServerStdio>>>,
    log: &Recorder,
    session: &str,
    text: &str,
) -> String {
    let mut command = text.split_whitespace();
    let name = command.next().unwrap_or("");
    let rest = text[name.len()..].trim();
    if name == "mcp-list" {
        let mut held = sessions.lock().await;
        let Some(entry) = held.get_mut(session) else { return "no mcp".into() };
        let Some(client) = entry.clients.first_mut() else { return "no mcp".into() };
        return match client.request("tools/list", json!({})).await {
            Ok(result) => {
                let names: Vec<String> = result
                    .get("tools")
                    .and_then(Value::as_array)
                    .map(|tools| {
                        tools
                            .iter()
                            .filter_map(|tool| tool.get("name").and_then(Value::as_str))
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                log.record(json!({"request": "mcp.list", "session": session, "tools": names}));
                format!("tools: {}", names.join(", "))
            }
            Err(error) => {
                log.record(json!({"request": "mcp.list", "session": session, "error": error}));
                format!("mcp-error: {error}")
            }
        };
    }
    if name == "mcp-call" || name == "mcp-progress-call" {
        let (tool, args_text) = rest.split_once(char::is_whitespace).unwrap_or((rest, "{}"));
        let args: Value = serde_json::from_str(args_text.trim()).unwrap_or(json!({}));
        let mut params = json!({"name": tool, "arguments": args});
        if name == "mcp-progress-call" {
            params["_meta"] = json!({"progressToken": "p1"});
        }
        let mut held = sessions.lock().await;
        let Some(entry) = held.get_mut(session) else { return "no mcp".into() };
        let Some(client) = entry.clients.first_mut() else { return "no mcp".into() };
        return match client.request("tools/call", params).await {
            Ok(result) => {
                let error = result.get("isError").and_then(Value::as_bool).unwrap_or(false);
                let body = result_text(&result);
                log.record(json!({"request": "mcp.call", "session": session, "tool": tool, "error": error, "text": body}));
                format!("mcp: {body}")
            }
            Err(error) => {
                log.record(json!({"request": "mcp.call", "session": session, "tool": tool, "error": true, "text": error}));
                format!("mcp-error: {error}")
            }
        };
    }
    if name == "mcp-wrong-secret" || name == "mcp-no-secret" {
        let config = {
            let held = sessions.lock().await;
            held.get(session).and_then(|entry| entry.servers.first().cloned())
        };
        let Some(config) = config else { return "no mcp".into() };
        let wrong = if name == "mcp-wrong-secret" { Some(Some("wrong-secret")) } else { Some(None) };
        let accepted = McpClient::spawn(&config, wrong).await.is_ok();
        log.record(json!({"request": "mcp.secret", "kind": name, "accepted": accepted}));
        return if accepted { "accepted".into() } else { "refused".into() };
    }
    if name == "mcp-old-secret" {
        let old = lock(retired).first().cloned();
        let Some(config) = old else { return "no old".into() };
        let accepted = McpClient::spawn(&config, None).await.is_ok();
        log.record(json!({"request": "mcp.secret", "kind": name, "accepted": accepted}));
        return if accepted { "accepted".into() } else { "refused".into() };
    }
    if name == "mcp-cancel-call" {
        let (tool, args_text) = rest.split_once(char::is_whitespace).unwrap_or((rest, "{}"));
        let args: Value = serde_json::from_str(args_text.trim()).unwrap_or(json!({}));
        let mut held = sessions.lock().await;
        let Some(entry) = held.get_mut(session) else { return "no mcp".into() };
        let Some(client) = entry.clients.first_mut() else { return "no mcp".into() };
        let id = json!(client.next);
        client.next += 1;
        let sent = client
            .send(&json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": {"name": tool, "arguments": args},
            }))
            .await;
        if let Err(error) = sent {
            return format!("mcp-error: {error}");
        }
        // Give the call time to start its child before cancelling it.
        tokio::time::sleep(Duration::from_secs(3)).await;
        let cancelled =
            client.notify("notifications/cancelled", json!({"requestId": id, "reason": "test cancel"})).await;
        log.record(json!({
            "request": "mcp.cancel",
            "session": session,
            "tool": tool,
            "cancelled": cancelled.is_ok(),
        }));
        return match cancelled {
            Ok(()) => "cancelled".into(),
            Err(error) => format!("mcp-error: {error}"),
        };
    }
    format!("unknown mcp command: {name}")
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
    let list_once = std::env::args().any(|arg| arg == LIST_TOOLS_ONCE);
    let recorder = Recorder::new(&log);
    let next = Arc::new(AtomicU64::new(1));
    let sessions: Sessions = Arc::new(Mutex::new(HashMap::new()));
    let mcp_sessions: McpSessions = Arc::new(tokio::sync::Mutex::new(HashMap::new()));
    let retired: Arc<Mutex<Vec<McpServerStdio>>> = Arc::new(Mutex::new(Vec::new()));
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
        let new_mcp = mcp_sessions.clone();
        let load_mcp = mcp_sessions.clone();
        let fork_mcp = mcp_sessions.clone();
        let prompt_mcp = mcp_sessions.clone();
        let new_retired = retired.clone();
        let load_retired = retired.clone();
        let fork_retired = retired.clone();
        let prompt_retired = retired.clone();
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
                async move |request: NewSessionRequest, responder, _cx| {
                    let mcp = stdio_servers(&request.mcp_servers);
                    new_log.record(json!({
                        "request": "session/new",
                        "pid": std::process::id(),
                        "cwd": request.cwd.display().to_string(),
                    }));
                    // Leave room for two option asks to overlap.
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    let id = fresh(&new_next, "session");
                    lock(&new_sessions).insert(id.clone(), ("sonnet".into(), "high".into()));
                    open_mcp(&new_mcp, &new_retired, &id, mcp, list_once).await;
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
                    let mcp = stdio_servers(&request.mcp_servers);
                    load_log.record(
                        json!({"request": "session/load", "session": session, "pid": std::process::id()}),
                    );
                    if session == "no-such-session" {
                        return responder.respond_with_internal_error("no such session");
                    }
                    open_mcp(&load_mcp, &load_retired, &session, mcp, list_once).await;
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
                    let mcp = stdio_servers(&request.mcp_servers);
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
                    open_mcp(&fork_mcp, &fork_retired, &id, mcp, list_once).await;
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
                    if text.starts_with("mcp-") {
                        let answer =
                            mcp_prompt(&prompt_mcp, &prompt_retired, &prompt_log, &session, &text).await;
                        notify(
                            &cx,
                            &session,
                            json!({
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": answer}
                            }),
                        )?;
                        let _ = responder.respond(PromptResponse::new(StopReason::EndTurn));
                        return Ok(());
                    }
                    if text.starts_with("ask-permission") {
                        let log = prompt_log.clone();
                        let session_task = session.clone();
                        let notify_cx = cx.clone();
                        let ask_cx = cx.clone();
                        let _ = cx.spawn(async move {
                            let fields = ToolCallUpdateFields::new()
                                .title("Allow 'write_file'? {path}")
                                .kind(ToolKind::Edit)
                                .raw_input(json!({"path": "asked.txt"}));
                            let ask = RequestPermissionRequest::new(
                                session_task.clone(),
                                ToolCallUpdate::new("ask-1", fields),
                                vec![PermissionOption::new(
                                    "allow_once",
                                    "Allow once",
                                    PermissionOptionKind::AllowOnce,
                                )],
                            );
                            let allowed = match ask_cx.send_request(ask).block_task().await {
                                Ok(response) => {
                                    matches!(response.outcome, RequestPermissionOutcome::Selected(_))
                                }
                                Err(_) => false,
                            };
                            log.record(json!({
                                "request": "permission.result",
                                "session": session_task,
                                "allowed": allowed,
                            }));
                            let _ = notify(
                                &notify_cx,
                                &session_task,
                                json!({
                                    "sessionUpdate": "agent_message_chunk",
                                    "content": {
                                        "type": "text",
                                        "text": if allowed { "permitted" } else { "refused" }
                                    }
                                }),
                            );
                            let _ = responder.respond(PromptResponse::new(StopReason::EndTurn));
                            Ok(())
                        });
                        return Ok(());
                    }
                    if !text.starts_with("no-usage") {
                        notify(
                            &cx,
                            &session,
                            json!({"sessionUpdate": "usage_update", "used": 1234, "size": 200000}),
                        )?;
                    }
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
