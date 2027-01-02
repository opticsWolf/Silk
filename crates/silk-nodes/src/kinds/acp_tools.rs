// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The local MCP tool server a coding agent is given at session startup.
//!
//! With a toolset wired, `silk.acp_agent` mounts it exactly like the Agent and
//! offers its tools to the external coding agent over MCP. An ACP session is
//! told to start a small stdio bridge (the plugin's hidden `--mcp-bridge` mode)
//! which authenticates to the listener here with a fresh per-session secret from
//! its environment, then only relays lines. Every tool call runs here, inside
//! the running Silk process, through the same `ToolBox` gate as the Agent:
//! role and risk ceiling, schema, hooks, approvals, file permissions and time
//! limits all apply.
//!
//! The listener is local only. One session has one secret and one tool server;
//! dropping the session (or the node) closes the port and every connection, and
//! the secret stops working. Connections and messages are capped.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use serde_json::{json, Map as JsonMap, Value};
use silk_acp::client::McpStdioServer;
use silk_core::{
    Answerer, BatchCtx, Decision, DecisionRequest, DecisionScope, HookChain, QuestionReply, QuestionRequest,
    RoleGate, RoleSpec, RunControl, ToolRegistry, UsageLimits,
};
use silk_mcp::bridge::{BRIDGE_FLAG, TOKEN_ENV};
use silk_runtime::{DecisionRegistry, SilkRuntime};
use silk_wire::{StreamEvent, ToolCall};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader, BufWriter};
use tokio::net::tcp::OwnedWriteHalf;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio::task::AbortHandle;

use crate::kernel::DetachedLive;

use super::agent::{DECISION_CONTROL, EVENTS_PORT, WAITING_TEXT};
use super::clock;
use super::hook_catalog;
use super::mount::{self, ToolMount};

/// The name the coding agent sees for Silk's tool server.
pub const TOOL_SERVER_NAME: &str = "silk";
/// How many bridge connections one session may open at once.
pub const MAX_CONNECTIONS: usize = 8;
/// The largest single JSON-RPC line accepted from a bridge.
pub const MAX_MESSAGE: usize = 4 * 1024 * 1024;
/// How long the bridge has to authenticate after connecting.
const AUTH_WAIT: Duration = Duration::from_secs(10);
/// How often a running tool call reports MCP progress when the client asked.
const PROGRESS_EVERY: Duration = Duration::from_secs(2);
/// How long a session that already listed its tools waits for the agent to
/// refresh after `notifications/tools/list_changed`. An agent that lists once
/// and ignores the refresh still reaches its first prompt soon.
pub const TOOLS_REFRESH_WAIT: Duration = Duration::from_secs(2);
/// How long to let a refreshed tool registry settle before the first prompt.
const TOOLS_REFRESH_SETTLE: Duration = Duration::from_millis(250);

/// The one-line summary of the Silk tools a session was given.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolReport {
    pub wired: bool,
    pub count: usize,
    pub notes: Vec<String>,
}

/// A mounted tool server, and what to tell the person about it.
pub struct StartedTools {
    pub bridge: ToolBridge,
    pub spec: McpStdioServer,
    pub report: ToolReport,
}

/// The per-session secret. It is never printed.
#[derive(Clone)]
struct Secret(String);

impl Secret {
    fn new() -> Result<Self, String> {
        let mut bytes = [0u8; 32];
        getrandom::fill(&mut bytes).map_err(|error| format!("the OS gave no random secret: {error}"))?;
        let mut text = String::with_capacity(bytes.len() * 2);
        for byte in bytes {
            text.push_str(&format!("{byte:02x}"));
        }
        Ok(Secret(text))
    }

    fn matches(&self, candidate: &str) -> bool {
        use subtle::ConstantTimeEq;
        let expected = self.0.as_bytes();
        let given = candidate.as_bytes();
        expected.len() == given.len() && bool::from(expected.ct_eq(given))
    }
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Secret(***)")
    }
}

/// What one ACP run lends its tool server: who answers approvals, the hooks
/// (fresh per run) and the run's control so Stop cancels waiting calls.
struct RunState {
    run_id: String,
    control: RunControl,
    hooks: Arc<HookChain>,
    open: Arc<AtomicUsize>,
    live: Option<Arc<dyn DetachedLive>>,
    limits: Option<Arc<UsageLimits>>,
    /// Set when the run ends so any call still waiting answers with a clear
    /// cancellation instead of hanging the coding agent.
    cancel: watch::Sender<bool>,
}

impl Drop for RunState {
    fn drop(&mut self) {
        let _ = self.cancel.send(true);
    }
}

/// A shared look at the run currently lent by a tool server. Delegation tools
/// mounted once on a kept session read this on every call, so a later run's
/// worker events go to its own live stream and its workers spend its own fresh
/// budget instead of the budget of the run that first opened the session.
#[derive(Clone, Default)]
pub struct RunLender {
    run: Arc<Mutex<Option<Arc<RunState>>>>,
}

impl RunLender {
    fn current(&self) -> Option<Arc<RunState>> {
        lock(&self.run).clone()
    }

    fn lend(&self, state: Arc<RunState>) {
        let old = lock(&self.run).replace(state);
        drop(old);
    }

    fn end(&self, run_id: &str) {
        let ended = {
            let mut held = lock(&self.run);
            if held.as_ref().is_some_and(|run| run.run_id == run_id) {
                held.take()
            } else {
                None
            }
        };
        drop(ended);
    }

    fn take(&self) -> Option<Arc<RunState>> {
        lock(&self.run).take()
    }

    /// The current run's live stream, when one is lent.
    pub fn live(&self) -> Option<Arc<dyn DetachedLive>> {
        self.current().and_then(|run| run.live.clone())
    }

    /// The current run's shared usage ceiling, when one is lent.
    pub fn limits(&self) -> Option<Arc<UsageLimits>> {
        self.current().and_then(|run| run.limits.clone())
    }
}

struct Shared {
    runtime: Arc<SilkRuntime>,
    toolbox: Arc<silk_core::ToolBox>,
    role: RoleGate,
    toolset: Value,
    role_value: Value,
    chain: Vec<String>,
    use_inbox: bool,
    secret: Secret,
    run: RunLender,
    /// Counts authenticated `tools/list` requests. A new, resumed or forked
    /// session waits for the second list before its first prompt: some agents
    /// (OpenCode) return from `session/new` before their MCP servers connect,
    /// miss the first tool-changed event, and are refreshed by a
    /// `notifications/tools/list_changed` sent after the first list.
    tools_lists: watch::Sender<u32>,
}

impl Shared {
    fn run(&self) -> Option<Arc<RunState>> {
        self.run.current()
    }

    fn end_run(&self, run_id: &str) {
        self.run.end(run_id);
    }
}

/// The local tool server for one ACP session.
pub struct ToolBridge {
    addr: SocketAddr,
    shared: Arc<Shared>,
    shutdown: watch::Sender<bool>,
    accept: Mutex<Option<tokio::task::JoinHandle<()>>>,
    connections: Arc<Mutex<Vec<AbortHandle>>>,
    live_connections: Arc<AtomicUsize>,
}

impl std::fmt::Debug for ToolBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolBridge").field("addr", &self.addr).finish_non_exhaustive()
    }
}

impl Drop for ToolBridge {
    fn drop(&mut self) {
        let _ = self.shutdown.send(true);
        if let Some(task) = lock(&self.accept).take() {
            task.abort();
        }
        for connection in lock(&self.connections).drain(..) {
            connection.abort();
        }
        if let Some(run) = self.shared.run.take() {
            drop(run);
        }
    }
}

impl ToolBridge {
    /// Start the listener for a newly opened session that has already been
    /// mounted. The bridge's secret is new for this session.
    #[allow(clippy::too_many_arguments)]
    pub async fn start(
        runtime: &Arc<SilkRuntime>,
        plan: ToolMount,
        mut role: RoleSpec,
        toolset: Value,
        role_value: Value,
        chain: Vec<String>,
        use_inbox: bool,
        lead_run: RunLender,
    ) -> Result<StartedTools, String> {
        let mounted = mount::mount(Some(runtime), &plan).await;
        mount::apply_mounted_role(&mut role, &mounted.mcp_tools);
        let report =
            ToolReport { wired: true, count: mounted.toolbox.names().len(), notes: mounted.mcp_notes };
        let secret = Secret::new()?;
        let (tools_lists, _) = watch::channel(0u32);
        let shared = Arc::new(Shared {
            runtime: runtime.clone(),
            toolbox: Arc::new(mounted.toolbox),
            role: role.gate(),
            toolset,
            role_value,
            chain,
            use_inbox,
            secret: secret.clone(),
            run: lead_run,
            tools_lists,
        });
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .map_err(|error| format!("cannot start the Silk tool server: {error}"))?;
        let addr =
            listener.local_addr().map_err(|error| format!("the tool server has no address: {error}"))?;
        let (shutdown, mut stop) = watch::channel(false);
        let connections: Arc<Mutex<Vec<AbortHandle>>> = Arc::new(Mutex::new(Vec::new()));
        let live_connections = Arc::new(AtomicUsize::new(0));
        let shared_accept = shared.clone();
        let conns = connections.clone();
        let live = live_connections.clone();
        let accept = tokio::spawn(async move {
            loop {
                let accepted = tokio::select! {
                    _ = stop.changed() => {
                        if *stop.borrow() { break; }
                        continue;
                    }
                    accepted = listener.accept() => accepted,
                };
                let Ok((stream, peer)) = accepted else { break };
                if !peer.ip().is_loopback() {
                    continue;
                }
                if live.fetch_add(1, Ordering::AcqRel) >= MAX_CONNECTIONS {
                    live.fetch_sub(1, Ordering::AcqRel);
                    continue;
                }
                let guard = ConnGuard(live.clone());
                lock(&conns).retain(|handle| !handle.is_finished());
                let shared = shared_accept.clone();
                let stop = stop.clone();
                let task = tokio::spawn(async move {
                    let _guard = guard;
                    serve_connection(stream, shared, stop).await;
                });
                lock(&conns).push(task.abort_handle());
            }
        });
        let bridge = ToolBridge {
            addr,
            shared,
            shutdown,
            accept: Mutex::new(Some(accept)),
            connections,
            live_connections,
        };
        let executable = std::env::current_exe()
            .map_err(|error| format!("cannot find this program to offer Silk tools: {error}"))?;
        let spec = McpStdioServer::new(TOOL_SERVER_NAME, executable)
            .arg(BRIDGE_FLAG)
            .arg(addr.to_string())
            .env(TOKEN_ENV, secret.0);
        Ok(StartedTools { bridge, spec, report })
    }

    pub fn address(&self) -> SocketAddr {
        self.addr
    }

    /// Lend this bridge the run that is starting. Its hooks are fresh for the
    /// run, and the run's control cancels calls that are waiting.
    pub fn set_run(
        &self,
        run_id: String,
        control: RunControl,
        open: Arc<AtomicUsize>,
        live: Option<Arc<dyn DetachedLive>>,
        limits: Option<Arc<UsageLimits>>,
    ) {
        let hooks = hook_catalog::chain(Some(&self.shared.toolset), Some(&self.shared.role_value));
        let (cancel, _) = watch::channel(false);
        let state =
            Arc::new(RunState { run_id, control, hooks: Arc::new(hooks), open, live, limits, cancel });
        self.shared.run.lend(state);
    }

    /// The run ended: cancel anything of it still waiting and stop lending it.
    pub fn end_run(&self, run_id: &str) {
        self.shared.end_run(run_id);
    }

    /// Wait, bounded, until an authenticated agent has listed this server's
    /// tools at least once. After that first list, give the agent only
    /// [`TOOLS_REFRESH_WAIT`] to answer the `list_changed` notification and
    /// list again: an agent that lists once and ignores the refresh still
    /// starts soon. Returns `false` only when no list came within *limit*.
    pub async fn wait_tools_listed(&self, limit: Duration) -> bool {
        let mut ready = self.shared.tools_lists.subscribe();
        let listed = tokio::time::timeout(limit, async {
            loop {
                if *ready.borrow() >= 1 {
                    return true;
                }
                if ready.changed().await.is_err() {
                    return false;
                }
            }
        })
        .await
        .unwrap_or(false);
        if !listed {
            return false;
        }
        let refreshed = tokio::time::timeout(TOOLS_REFRESH_WAIT, async {
            loop {
                if *ready.borrow() >= 2 {
                    return true;
                }
                if ready.changed().await.is_err() {
                    return false;
                }
            }
        })
        .await
        .unwrap_or(false);
        if refreshed {
            tokio::time::sleep(TOOLS_REFRESH_SETTLE).await;
        }
        true
    }

    /// How many bridge connections are open now, for a status line or a test.
    pub fn connection_count(&self) -> usize {
        self.live_connections.load(Ordering::Acquire)
    }

    /// The port the bridge is listening on; useful in tests.
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }
}

struct ConnGuard(Arc<AtomicUsize>);

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

/// Read one newline-terminated line, bounded. `Ok(false)` is EOF with nothing
/// buffered.
async fn read_line<R: AsyncRead + Unpin>(
    reader: &mut BufReader<R>,
    line: &mut Vec<u8>,
    max: usize,
) -> Result<bool, String> {
    line.clear();
    loop {
        let available = reader.fill_buf().await.map_err(|error| format!("read failed: {error}"))?;
        if available.is_empty() {
            return Ok(!line.is_empty());
        }
        let (take, found) = match available.iter().position(|byte| *byte == b'\n') {
            Some(index) => (index + 1, true),
            None => (available.len(), false),
        };
        if line.len() + take > max {
            return Err(format!("a message was longer than {max} bytes"));
        }
        line.extend_from_slice(&available[..take]);
        reader.consume(take);
        if found {
            return Ok(true);
        }
    }
}

async fn write_json(writer: &Arc<tokio::sync::Mutex<BufWriter<OwnedWriteHalf>>>, value: &Value) {
    let mut held = writer.lock().await;
    write_locked(&mut held, value).await;
}

async fn write_locked(writer: &mut BufWriter<OwnedWriteHalf>, value: &Value) {
    let Ok(mut bytes) = serde_json::to_vec(value) else { return };
    bytes.push(b'\n');
    let _ = writer.write_all(&bytes).await;
    let _ = writer.flush().await;
}

async fn serve_connection(stream: TcpStream, shared: Arc<Shared>, _stop: watch::Receiver<bool>) {
    let _ = stream.set_nodelay(true);
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let writer = Arc::new(tokio::sync::Mutex::new(BufWriter::new(write_half)));
    let mut line = Vec::new();
    let auth = tokio::time::timeout(AUTH_WAIT, read_line(&mut reader, &mut line, 256)).await;
    let Ok(Ok(true)) = auth else { return };
    let text = String::from_utf8_lossy(&line);
    let Some(token) = text.strip_prefix("SILK-MCP/1 ").map(str::trim_end) else { return };
    if !shared.secret.matches(token) {
        write_locked(&mut *writer.lock().await, &json!("refused")).await;
        return;
    }
    {
        let mut held = writer.lock().await;
        let _ = held.write_all(b"OK\n").await;
        let _ = held.flush().await;
    }
    let calls: Arc<Mutex<HashMap<String, AbortHandle>>> = Arc::new(Mutex::new(HashMap::new()));
    loop {
        match read_line(&mut reader, &mut line, MAX_MESSAGE).await {
            Ok(false) => break,
            Ok(true) => {}
            Err(_) => break,
        }
        let text = String::from_utf8_lossy(&line);
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        let Ok(message) = serde_json::from_str::<Value>(text) else {
            write_json(
                &writer,
                &json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": "parse error"}}),
            )
            .await;
            continue;
        };
        let method = message.get("method").and_then(Value::as_str).unwrap_or_default();
        let params = message.get("params").cloned().unwrap_or(Value::Null);
        let Some(id) = message.get("id").cloned() else {
            if method == "notifications/cancelled" {
                if let Some(request) = params.get("requestId") {
                    let key = request.to_string();
                    if let Some(handle) = lock(&calls).remove(&key) {
                        handle.abort();
                    }
                }
            }
            continue;
        };
        match method {
            "initialize" => {
                let version = params.get("protocolVersion").and_then(Value::as_str).unwrap_or("2025-06-18");
                let result = json!({
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": true}},
                    "serverInfo": {"name": "silk", "version": env!("CARGO_PKG_VERSION")},
                });
                write_json(&writer, &json!({"jsonrpc": "2.0", "id": id, "result": result})).await;
            }
            "ping" => {
                write_json(&writer, &json!({"jsonrpc": "2.0", "id": id, "result": {}})).await;
            }
            "tools/list" => {
                let tools: Vec<Value> = shared
                    .toolbox
                    .schemas(&shared.role)
                    .into_iter()
                    .map(|schema| {
                        json!({
                            "name": schema.name,
                            "description": schema.description,
                            "inputSchema": schema.parameters,
                        })
                    })
                    .collect();
                let seen = {
                    let mut seen = *shared.tools_lists.borrow();
                    seen += 1;
                    shared.tools_lists.send_replace(seen);
                    seen
                };
                write_json(&writer, &json!({"jsonrpc": "2.0", "id": id, "result": {"tools": tools}})).await;
                if seen == 1 {
                    write_json(
                        &writer,
                        &json!({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}),
                    )
                    .await;
                }
            }
            "tools/call" => {
                let key = id.to_string();
                let name = params.get("name").and_then(Value::as_str).unwrap_or_default().to_string();
                let arguments = params.get("arguments").cloned().unwrap_or(Value::Null);
                let progress = params.get("_meta").and_then(|meta| meta.get("progressToken")).cloned();
                let run = shared.run();
                let shared_task = shared.clone();
                let writer_task = writer.clone();
                let calls_task = calls.clone();
                let key_task = key.clone();
                lock(&calls).retain(|_, handle| !handle.is_finished());
                let id_task = id.clone();
                let task = tokio::spawn(async move {
                    let result =
                        call_tool(&shared_task, run, &name, arguments, &id_task, progress, &writer_task)
                            .await;
                    write_json(&writer_task, &json!({"jsonrpc": "2.0", "id": id_task, "result": result}))
                        .await;
                    lock(&calls_task).remove(&key_task);
                });
                lock(&calls).insert(key, task.abort_handle());
            }
            other => {
                write_json(
                    &writer,
                    &json!({
                        "jsonrpc": "2.0", "id": id,
                        "error": {"code": -32601, "message": format!("Method not found: {other}")}
                    }),
                )
                .await;
            }
        }
    }
    for (_, handle) in lock(&calls).drain() {
        handle.abort();
    }
}

/// Answer one `tools/call` with an MCP tool result.
async fn call_tool(
    shared: &Arc<Shared>,
    run: Option<Arc<RunState>>,
    name: &str,
    arguments: Value,
    id: &Value,
    progress: Option<Value>,
    writer: &Arc<tokio::sync::Mutex<BufWriter<OwnedWriteHalf>>>,
) -> Value {
    let Some(run) = run else {
        return tool_text("No coding agent run is active, so Silk cannot run this tool.", true);
    };
    let args: JsonMap<String, Value> = match arguments {
        Value::Null => JsonMap::new(),
        Value::Object(map) => map,
        _ => return tool_text("The tool arguments must be a JSON object.", true),
    };
    let call = ToolCall { call_id: format!("mcp-{id}"), tool_name: name.to_string(), tool_args: args };
    let answerer = CountingAnswerer {
        inbox: shared.runtime.decisions.clone(),
        open: run.open.clone(),
        live: run.live.clone(),
    };
    let mut scope = DecisionScope::new(Arc::new(answerer));
    for label in &shared.chain {
        scope = scope.child(label);
    }
    if !shared.use_inbox {
        scope = DecisionScope::none();
    }
    let (events_tx, events_rx) = tokio::sync::mpsc::unbounded_channel();
    let live = run.live.clone();
    // The guard drains queued events on every way out, including a dropped
    // future (a closed bridge aborts this task) where code after the loop
    // would never run.
    let mut events = EventDrain { rx: events_rx, live: live.clone() };
    let ctx = BatchCtx {
        run_id: run.run_id.clone(),
        role: shared.role.clone(),
        control: run.control.clone(),
        decisions: scope,
        hooks: run.hooks.clone(),
        events: events_tx,
        signals: Default::default(),
    };
    let future = shared.toolbox.execute_batch(vec![call], &ctx);
    let mut future = std::pin::pin!(future);
    let mut cancel = run.cancel.subscribe();
    let mut ticker = tokio::time::interval(PROGRESS_EVERY);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    ticker.tick().await;
    let mut n = 0u64;
    let has_progress = progress.is_some();
    let outcome: Value = loop {
        tokio::select! {
            results = future.as_mut() => {
                break match results.into_iter().next() {
                    Some(result) => tool_text(&result.result, result.error),
                    None => tool_text("The tool produced no result.", true),
                };
            }
            Some(event) = events.recv() => {
                forward_event(live.as_ref(), &event);
            }
            _ = ticker.tick(), if has_progress => {
                if let Some(token) = &progress {
                    n += 1;
                    write_json(writer, &json!({
                        "jsonrpc": "2.0",
                        "method": "notifications/progress",
                        "params": {"progressToken": token, "progress": n, "message": "Silk is still working"},
                    })).await;
                }
            }
            _ = run.control.stopped() => {
                break tool_text("Cancelled: the run was stopped before this call finished.", true);
            }
            changed = cancel.changed() => {
                if changed.is_err() || *cancel.borrow() {
                    break tool_text("Cancelled: the coding agent run ended before this call finished.", true);
                }
            }
        }
    };
    events.drain();
    outcome
}

/// Streams tool events as they arrive and drains whatever is still queued on
/// every exit path, including the drop when a bridge disconnect aborts the call.
struct EventDrain {
    rx: tokio::sync::mpsc::UnboundedReceiver<StreamEvent>,
    live: Option<Arc<dyn DetachedLive>>,
}

impl EventDrain {
    async fn recv(&mut self) -> Option<StreamEvent> {
        self.rx.recv().await
    }

    fn drain(&mut self) {
        while let Ok(event) = self.rx.try_recv() {
            forward_event(self.live.as_ref(), &event);
        }
    }
}

impl Drop for EventDrain {
    fn drop(&mut self) {
        self.drain();
    }
}

fn forward_event(live: Option<&Arc<dyn DetachedLive>>, event: &StreamEvent) {
    let Some(live) = live else { return };
    live.stream(
        EVENTS_PORT,
        json!({"type": event.kind(), "seq": 0, "ts": clock::now(), "body": Value::Object(event.body())}),
    );
}

fn tool_text(text: &str, error: bool) -> Value {
    json!({"content": [{"type": "text", "text": text}], "isError": error})
}

/// Answers a Silk tool call's approval question through the Decisions inbox,
/// pauses the ACP run's work clock while the question is open, and clears the
/// decision strip when it closes.
struct CountingAnswerer {
    inbox: DecisionRegistry,
    open: Arc<AtomicUsize>,
    live: Option<Arc<dyn DetachedLive>>,
}

struct OpenQuestion {
    open: Arc<AtomicUsize>,
    live: Option<Arc<dyn DetachedLive>>,
    /// Approvals also clear the legacy Allow/Deny control they filled; a typed
    /// question never fills that control and must not clear one it did not set.
    clear_decision: bool,
}

impl Drop for OpenQuestion {
    fn drop(&mut self) {
        self.open.fetch_sub(1, Ordering::AcqRel);
        if let Some(live) = &self.live {
            if self.clear_decision {
                live.display(DECISION_CONTROL, Value::Null);
            }
            live.progress(0.0, Some("working"));
        }
    }
}

#[async_trait::async_trait]
impl silk_core::Answerer for CountingAnswerer {
    async fn answer(&self, request: &DecisionRequest) -> Decision {
        self.open.fetch_add(1, Ordering::AcqRel);
        let _open = OpenQuestion { open: self.open.clone(), live: self.live.clone(), clear_decision: true };
        if let Some(live) = &self.live {
            live.progress(0.0, Some("waiting for an answer"));
            live.display(
                DECISION_CONTROL,
                json!({
                    "id": request.id,
                    "kind": "tool",
                    "prompt": format!("Allow '{}'?", request.tool),
                    "tool": request.tool,
                    "args": request.args_preview,
                    "risk": request.risk.as_str(),
                }),
            );
        }
        let ticket = self.inbox.open(request.clone());
        ticket.wait().await
    }

    async fn answer_question(&self, request: &QuestionRequest) -> QuestionReply {
        // A typed question waits for a person just like an approval, so the
        // run's work clock pauses while it is open. It never fills the
        // Allow/Deny decision control: the host shows questions in Decisions.
        self.open.fetch_add(1, Ordering::AcqRel);
        let _open = OpenQuestion { open: self.open.clone(), live: self.live.clone(), clear_decision: false };
        if let Some(live) = &self.live {
            live.progress(0.0, Some(WAITING_TEXT));
        }
        <DecisionRegistry as Answerer>::answer_question(&self.inbox, request).await
    }

    fn actor(&self) -> String {
        <DecisionRegistry as Answerer>::actor(&self.inbox)
    }
}
