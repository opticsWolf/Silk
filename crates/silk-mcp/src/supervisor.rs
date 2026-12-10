// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Sessions owned by their nodes, kept across runs (D19–D21; Python
//! `mcp_session.py`'s lifecycle half).
//!
//! The supervisor is an actor: one tokio task owning a map from
//! `(node_uid, server_id)` to a slot, plus a cheap `Clone` handle that
//! sends it commands. That shape buys the three things the plan asks of
//! every manager (§4.2): no lock is held across an `.await`, the manager can
//! be restarted without touching its callers, and its state can be reported
//! without stopping it. Connects and calls run in their own tasks, so one
//! wedged server cannot stop every other session from answering.
//!
//! What it guarantees, in the words a node shows:
//!
//! * **A session opens when the node evaluates and stays open across
//!   runs.** Nothing here closes a session because a run ended.
//! * **It closes when the node is deleted, or when its config changes.**
//!   [`McpSupervisor::reconcile`] compares the spec a node now describes
//!   with the one its session was opened from, and closes only what really
//!   changed — a graph re-evaluates on every unrelated edit, and dropping a
//!   live session on each of those would undo the whole point of D19.
//! * **A crash reconnects with a backoff,** and the node's state says
//!   `reconnecting (attempt 3, retrying in 1.6s)` while it does.
//! * **A server that cannot be reached does not take the graph down.** The
//!   node reports it and keeps the sessions it already had.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Weak};
use std::time::Duration;

use futures::future::BoxFuture;
use serde_json::{Map as JsonMap, Value as J};
use silk_core::secrets::{SecretResolver, Secrets};
use tokio::sync::{mpsc, oneshot};
use tokio::time::Instant;

use crate::content::Rendered;
use crate::error::McpError;
use crate::reach::ReachReport;
use crate::session::{McpSession, RenderedPrompt, RenderedResource};
use crate::spec::{McpServerSpec, McpSessionRef};

/// `(node_uid, server_id)` — the supervisor's key (D19).
pub type SessionKey = (String, String);

fn key_of(node_uid: &str, server_id: &str) -> SessionKey {
    (node_uid.to_string(), server_id.to_string())
}

/// What a node shows about one of its servers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServerState {
    /// A connect is in flight.
    Connecting,
    /// Connected, with its tools listed.
    Ready,
    /// It was up and the connection died, or it has not come up yet; a
    /// retry is scheduled.
    Reconnecting { attempt: u32, retry_in: Duration },
    /// It will not come up by retrying: the spec or its credential is wrong.
    /// A config change is what clears this.
    Failed { message: String },
    /// Closed on purpose.
    Closed,
}

impl ServerState {
    pub fn is_ready(&self) -> bool {
        matches!(self, ServerState::Ready)
    }

    /// What a status line calls it.
    pub fn label(&self) -> String {
        match self {
            ServerState::Connecting => "connecting".to_string(),
            ServerState::Ready => "connected".to_string(),
            ServerState::Reconnecting { attempt, retry_in } => {
                format!("reconnecting (attempt {attempt}, retrying in {:.1}s)", retry_in.as_secs_f64())
            }
            ServerState::Failed { message } => format!("failed: {message}"),
            ServerState::Closed => "closed".to_string(),
        }
    }
}

impl fmt::Display for ServerState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.label())
    }
}

/// One server, as its node sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct ServerStatus {
    pub node_uid: String,
    pub server_id: String,
    pub state: ServerState,
    pub tools: usize,
    pub resources: usize,
    pub prompts: usize,
    pub last_error: Option<String>,
    /// What the server can reach (G21): the filesystem notice when there is
    /// one. Never a promise that there is nothing else.
    pub notice: String,
    pub reach: ReachReport,
}

impl ServerStatus {
    /// One line for a node's status panel, in Python's shape:
    /// `id: state, N tool(s)`.
    pub fn line(&self) -> String {
        let mut line = format!("{}: {}", self.server_id, self.state.label());
        if self.state.is_ready() {
            line.push_str(&format!(", {} tool(s)", self.tools));
            if self.resources > 0 || self.prompts > 0 {
                line.push_str(&format!(", {} resource(s), {} prompt(s)", self.resources, self.prompts));
            }
        }
        if !self.notice.is_empty() {
            line.push_str(&format!("\n! {}", self.notice));
        }
        line
    }
}

/// How a session is opened. The one seam a test replaces: everything above
/// it — namespacing, reach, the aggregator, the retry policy — is the code
/// under test.
pub trait Connector: Send + Sync + 'static {
    fn connect<'a>(&'a self, spec: McpServerSpec) -> BoxFuture<'a, Result<McpSession, McpError>>;
}

/// The real one: a scrubbed stdio child, or Streamable HTTP.
pub struct LiveConnector {
    secrets: Arc<dyn SecretResolver>,
}

impl LiveConnector {
    pub fn new(secrets: Arc<dyn SecretResolver>) -> Self {
        LiveConnector { secrets }
    }
}

impl Connector for LiveConnector {
    fn connect<'a>(&'a self, spec: McpServerSpec) -> BoxFuture<'a, Result<McpSession, McpError>> {
        Box::pin(async move { McpSession::connect(spec, &*self.secrets).await })
    }
}

/// How patient the supervisor is.
#[derive(Clone)]
pub struct SupervisorConfig {
    /// D22: credentials are resolved here, at connect time.
    pub secrets: Arc<dyn SecretResolver>,
    pub connector: Arc<dyn Connector>,
    /// The first retry's wait; it doubles from there.
    pub backoff_initial: Duration,
    /// The longest a retry waits. A server that stays down is retried for
    /// as long as its node is placed, at this interval.
    pub backoff_max: Duration,
    /// How often the actor looks for dead sessions and due retries.
    pub tick: Duration,
}

impl fmt::Debug for SupervisorConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SupervisorConfig")
            .field("backoff_initial", &self.backoff_initial)
            .field("backoff_max", &self.backoff_max)
            .field("tick", &self.tick)
            .finish_non_exhaustive()
    }
}

impl SupervisorConfig {
    /// The process default: `~/.weave/silk/secrets.json`, 250 ms doubling
    /// to 30 s.
    pub fn new(secrets: Arc<dyn SecretResolver>) -> Self {
        SupervisorConfig {
            connector: Arc::new(LiveConnector::new(secrets.clone())),
            secrets,
            backoff_initial: Duration::from_millis(250),
            backoff_max: Duration::from_secs(30),
            tick: Duration::from_millis(100),
        }
    }

    /// Replace the connector (a test's in-process servers).
    pub fn with_connector(mut self, connector: Arc<dyn Connector>) -> Self {
        self.connector = connector;
        self
    }

    /// A snappier backoff, so a retry test does not take a second.
    pub fn with_backoff(mut self, initial: Duration, max: Duration) -> Self {
        self.backoff_initial = initial;
        self.backoff_max = max;
        self
    }

    /// The wait before attempt `attempt` (0 is the first retry).
    pub fn delay(&self, attempt: u32) -> Duration {
        let factor = 1u64.checked_shl(attempt.min(16)).unwrap_or(u64::MAX);
        let millis = self.backoff_initial.as_millis() as u64;
        Duration::from_millis(millis.saturating_mul(factor)).min(self.backoff_max)
    }
}

impl Default for SupervisorConfig {
    fn default() -> Self {
        SupervisorConfig::new(Arc::new(Secrets::from_home()))
    }
}

/// One server's slot in the actor's map.
struct Slot {
    spec: McpServerSpec,
    session: Option<Arc<McpSession>>,
    state: ServerState,
    /// Bumped whenever a connect starts, so the result of a superseded
    /// attempt is thrown away instead of replacing a newer session.
    generation: u64,
    attempt: u32,
    next_attempt: Option<Instant>,
    last_error: Option<String>,
    /// The caller of `open` is waiting for this attempt's outcome.
    waiting: Option<oneshot::Sender<Result<(), McpError>>>,
}

impl Slot {
    fn new(spec: McpServerSpec) -> Self {
        Slot {
            spec,
            session: None,
            state: ServerState::Connecting,
            generation: 0,
            attempt: 0,
            next_attempt: None,
            last_error: None,
            waiting: None,
        }
    }

    /// Whether the description is the one this slot was opened from.
    fn matches(&self, spec: &McpServerSpec) -> bool {
        self.spec.fingerprint() == spec.fingerprint()
    }

    /// A session that died is not a session, and a node reading its state
    /// should not see `connected` for a process that exited.
    fn live(&self) -> Option<&Arc<McpSession>> {
        self.session.as_ref().filter(|session| !session.is_closed())
    }
}

enum Command {
    Open {
        node_uid: String,
        // Boxed: a spec is much larger than the call variants, and every
        // command travels the same channel.
        spec: Box<McpServerSpec>,
        reply: oneshot::Sender<Result<(), McpError>>,
    },
    Connected {
        key: SessionKey,
        generation: u64,
        /// Boxed for the same reason as the spec: a session is large and a
        /// command should stay cheap to move.
        result: Box<Result<McpSession, McpError>>,
    },
    Died {
        key: SessionKey,
        message: String,
    },
    Call {
        key: SessionKey,
        tool: String,
        args: JsonMap<String, J>,
        reply: oneshot::Sender<Result<Rendered, McpError>>,
    },
    Session {
        key: SessionKey,
        reply: oneshot::Sender<Option<Arc<McpSession>>>,
    },
    Reconcile {
        node_uid: String,
        specs: Vec<McpServerSpec>,
        reply: oneshot::Sender<Vec<ServerStatus>>,
    },
    Close {
        key: SessionKey,
        reply: oneshot::Sender<bool>,
    },
    CloseNode {
        node_uid: String,
        reply: oneshot::Sender<usize>,
    },
    Status {
        node_uid: Option<String>,
        reply: oneshot::Sender<Vec<ServerStatus>>,
    },
    Shutdown {
        reply: oneshot::Sender<usize>,
    },
}

/// The handle every other part of Silk holds.
#[derive(Clone)]
pub struct McpSupervisor {
    tx: mpsc::Sender<Command>,
    /// Dropped when every handle is: the actor watches it and goes away,
    /// closing its children, rather than outliving the runtime that owns it.
    /// Held for its strong count, never read.
    _alive: Arc<()>,
}

impl fmt::Debug for McpSupervisor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpSupervisor").finish_non_exhaustive()
    }
}

impl McpSupervisor {
    /// Start the actor. Call from inside a tokio runtime: every session
    /// lives on it.
    pub fn start(config: SupervisorConfig) -> McpSupervisor {
        let (tx, rx) = mpsc::channel(64);
        let alive = Arc::new(());
        let watch = Arc::downgrade(&alive);
        tokio::spawn(actor(rx, tx.clone(), config, watch));
        McpSupervisor { tx, _alive: alive }
    }

    /// Open, or re-use, the session for one node's server.
    ///
    /// A spec that cannot be connected at all — no command, no URL, a
    /// credential nobody set — fails here and now, with the message a person
    /// needs. A slower failure (a child that dies in `initialize`, a socket
    /// that refuses) comes back when the attempt ends, and is also kept in
    /// the node's state for whoever looks later.
    pub async fn open(&self, node_uid: &str, spec: McpServerSpec) -> Result<McpSessionRef, McpError> {
        let id = spec.id.clone();
        let (reply, answer) = oneshot::channel();
        let command = Command::Open { node_uid: node_uid.to_string(), spec: Box::new(spec), reply };
        self.send(command).await?;
        answer.await.map_err(|_| McpError::Closed("the MCP supervisor stopped".into()))??;
        Ok(McpSessionRef::new(node_uid, id))
    }

    /// The live session for a key, if it is up.
    pub async fn session(&self, key: &SessionKey) -> Option<Arc<McpSession>> {
        let (reply, answer) = oneshot::channel();
        self.send(Command::Session { key: key.clone(), reply }).await.ok()?;
        answer.await.ok().flatten()
    }

    /// Call one tool on one server. A transport failure is reported to the
    /// actor, which schedules the reconnect, and returned to the caller.
    pub async fn call(
        &self,
        key: &SessionKey,
        tool: &str,
        args: JsonMap<String, J>,
    ) -> Result<Rendered, McpError> {
        let (reply, answer) = oneshot::channel();
        self.send(Command::Call { key: key.clone(), tool: tool.to_string(), args, reply }).await?;
        answer.await.map_err(|_| McpError::Closed("the MCP supervisor stopped".into()))?
    }

    /// The live session for a key, or the failure a read reports.
    async fn live(&self, key: &SessionKey) -> Result<Arc<McpSession>, McpError> {
        match self.session(key).await {
            Some(session) => Ok(session),
            None => Err(McpError::NotConnected {
                server: key.1.clone(),
                message: "it has no live session, so there is nothing to answer from".to_string(),
            }),
        }
    }

    /// Tell the actor a session died, so its retry policy applies. The same
    /// rule a tool call follows: only a transport failure asks for a
    /// reconnect, a server that refused does not.
    async fn note_failure<T>(&self, key: &SessionKey, result: &Result<T, McpError>) {
        if let Err(error) = result {
            if error.is_transport() {
                let _ = self.send(Command::Died { key: key.clone(), message: error.to_string() }).await;
            }
        }
    }

    /// Read one resource of one server (M-S10).
    pub async fn read_resource(&self, key: &SessionKey, uri: &str) -> Result<RenderedResource, McpError> {
        let session = self.live(key).await?;
        let result = session.read_resource(uri).await;
        self.note_failure(key, &result).await;
        result
    }

    /// Render one prompt of one server, with the arguments it declares
    /// (M-S10).
    pub async fn get_prompt(
        &self,
        key: &SessionKey,
        name: &str,
        arguments: Option<JsonMap<String, J>>,
    ) -> Result<RenderedPrompt, McpError> {
        let session = self.live(key).await?;
        let result = session.get_prompt(name, arguments).await;
        self.note_failure(key, &result).await;
        result
    }

    /// Close one session (its node was deleted).
    pub async fn close(&self, key: &SessionKey) -> bool {
        let (reply, answer) = oneshot::channel();
        if self.send(Command::Close { key: key.clone(), reply }).await.is_err() {
            return false;
        }
        answer.await.unwrap_or(false)
    }

    /// Close every session one node owns.
    pub async fn close_node(&self, node_uid: &str) -> usize {
        let (reply, answer) = oneshot::channel();
        if self.send(Command::CloseNode { node_uid: node_uid.to_string(), reply }).await.is_err() {
            return 0;
        }
        answer.await.unwrap_or(0)
    }

    /// Bring one node's sessions in line with the specs it now describes:
    /// open what is new, leave what is unchanged, close what changed or went
    /// away.
    pub async fn reconcile(&self, node_uid: &str, specs: Vec<McpServerSpec>) -> Vec<ServerStatus> {
        let (reply, answer) = oneshot::channel();
        let command = Command::Reconcile { node_uid: node_uid.to_string(), specs, reply };
        if self.send(command).await.is_err() {
            return Vec::new();
        }
        answer.await.unwrap_or_default()
    }

    /// Every server's state, or one node's.
    pub async fn status(&self, node_uid: Option<&str>) -> Vec<ServerStatus> {
        let (reply, answer) = oneshot::channel();
        let command = Command::Status { node_uid: node_uid.map(str::to_string), reply };
        if self.send(command).await.is_err() {
            return Vec::new();
        }
        answer.await.unwrap_or_default()
    }

    /// Close every session and stop the actor. Runs on shutdown, before the
    /// sidecars stop (§4.1).
    pub async fn shutdown(&self) -> usize {
        let (reply, answer) = oneshot::channel();
        if self.send(Command::Shutdown { reply }).await.is_err() {
            return 0;
        }
        answer.await.unwrap_or(0)
    }

    async fn send(&self, command: Command) -> Result<(), McpError> {
        self.tx.send(command).await.map_err(|_| McpError::Closed("the MCP supervisor stopped".into()))
    }
}

async fn actor(
    mut rx: mpsc::Receiver<Command>,
    tx: mpsc::Sender<Command>,
    config: SupervisorConfig,
    alive: Weak<()>,
) {
    let mut slots: BTreeMap<SessionKey, Slot> = BTreeMap::new();
    let mut ticker = tokio::time::interval(config.tick);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            command = rx.recv() => match command {
                None => break,
                Some(Command::Shutdown { reply }) => {
                    let closed = close_all(&mut slots).await;
                    let _ = reply.send(closed);
                    break;
                }
                Some(other) => handle(other, &mut slots, &config, &tx).await,
            },
            _ = ticker.tick() => {
                if alive.strong_count() == 0 {
                    // Every handle is gone: nobody can use these sessions.
                    break;
                }
                tick(&mut slots, &config, &tx).await;
            }
        }
    }
    close_all(&mut slots).await;
}

async fn close_all(slots: &mut BTreeMap<SessionKey, Slot>) -> usize {
    let mut closed = 0;
    for slot in slots.values_mut() {
        if let Some(session) = slot.session.take() {
            session.close().await;
            closed += 1;
        }
        if let Some(waiting) = slot.waiting.take() {
            let _ = waiting.send(Err(McpError::Closed("the MCP supervisor shut down".into())));
        }
        slot.state = ServerState::Closed;
    }
    slots.clear();
    closed
}

async fn handle(
    command: Command,
    slots: &mut BTreeMap<SessionKey, Slot>,
    config: &SupervisorConfig,
    tx: &mpsc::Sender<Command>,
) {
    match command {
        Command::Open { node_uid, spec, reply } => {
            open_slot(slots, node_uid, *spec, Some(reply), config, tx).await;
        }
        Command::Connected { key, generation, result } => {
            handle_connected(slots, &key, generation, *result, config).await;
        }
        Command::Died { key, message } => handle_died(slots, &key, message, config),
        Command::Call { key, tool, args, reply } => handle_call(slots, key, tool, args, reply, tx),
        Command::Session { key, reply } => {
            let session = slots.get(&key).and_then(|slot| slot.live().cloned());
            let _ = reply.send(session);
        }
        Command::Reconcile { node_uid, specs, reply } => {
            handle_reconcile(slots, &node_uid, specs, config, tx).await;
            let _ = reply.send(statuses(slots, Some(&node_uid)));
        }
        Command::Close { key, reply } => {
            let closed = handle_close(slots, &key).await;
            let _ = reply.send(closed);
        }
        Command::CloseNode { node_uid, reply } => {
            let closed = handle_close_node(slots, &node_uid).await;
            let _ = reply.send(closed);
        }
        Command::Status { node_uid, reply } => {
            let _ = reply.send(statuses(slots, node_uid.as_deref()));
        }
        Command::Shutdown { .. } => {}
    }
}

/// A connect finished: the session goes in its slot, or the failure is
/// counted. A result for a slot that is gone, or for a superseded attempt,
/// has no owner and is closed.
async fn handle_connected(
    slots: &mut BTreeMap<SessionKey, Slot>,
    key: &SessionKey,
    generation: u64,
    result: Result<McpSession, McpError>,
    config: &SupervisorConfig,
) {
    // The node was deleted while connecting (or a newer attempt replaced
    // this one): the child we just made has no owner.
    let Some(slot) = slots.get_mut(key).filter(|slot| slot.generation == generation) else {
        if let Ok(session) = result {
            session.close().await;
        }
        return;
    };
    match result {
        Ok(session) => {
            slot.session = Some(Arc::new(session));
            slot.state = ServerState::Ready;
            slot.attempt = 0;
            slot.next_attempt = None;
            slot.last_error = None;
            if let Some(reply) = slot.waiting.take() {
                let _ = reply.send(Ok(()));
            }
        }
        Err(error) => {
            slot.session = None;
            slot.last_error = Some(error.to_string());
            schedule_retry(slot, &error, config);
            if let Some(reply) = slot.waiting.take() {
                let _ = reply.send(Err(error));
            }
        }
    }
}

/// A session died under a call: its retry policy applies.
fn handle_died(
    slots: &mut BTreeMap<SessionKey, Slot>,
    key: &SessionKey,
    message: String,
    config: &SupervisorConfig,
) {
    let Some(slot) = slots.get_mut(key) else { return };
    slot.session = None;
    slot.last_error = Some(message.clone());
    schedule_retry(slot, &McpError::Transport(message), config);
}

/// One tool call, on a task of its own so a slow tool does not hold the
/// actor. A transport failure comes back as `Died`.
fn handle_call(
    slots: &BTreeMap<SessionKey, Slot>,
    key: SessionKey,
    tool: String,
    args: JsonMap<String, J>,
    reply: oneshot::Sender<Result<Rendered, McpError>>,
    tx: &mpsc::Sender<Command>,
) {
    let Some(session) = slots.get(&key).and_then(|slot| slot.live().cloned()) else {
        let server = key.1.clone();
        let message = slots
            .get(&key)
            .map(|slot| format!("{}, so there is nothing to call", slot.state.label()))
            .unwrap_or_else(|| "no session was opened for it".to_string());
        let _ = reply.send(Err(McpError::NotConnected { server, message }));
        return;
    };
    let notify = tx.clone();
    tokio::spawn(async move {
        let result = session.call(&tool, args).await;
        if let Err(error) = &result {
            if error.is_transport() {
                let _ = notify.send(Command::Died { key, message: error.to_string() }).await;
            }
        }
        let _ = reply.send(result);
    });
}

/// Bring one node's slots in line with `specs`: close what it no longer
/// describes, open what is new, leave what is unchanged, restart what
/// changed.
async fn handle_reconcile(
    slots: &mut BTreeMap<SessionKey, Slot>,
    node_uid: &str,
    specs: Vec<McpServerSpec>,
    config: &SupervisorConfig,
    tx: &mpsc::Sender<Command>,
) {
    let wanted: BTreeMap<String, McpServerSpec> =
        specs.into_iter().map(|spec| (spec.id.clone(), spec)).collect();
    // Close what the node no longer describes.
    let stale: Vec<SessionKey> = slots
        .keys()
        .filter(|(node, _)| node == node_uid)
        .filter(|(_, server)| !wanted.contains_key(server))
        .cloned()
        .collect();
    for key in stale {
        close_session(slots.remove(&key), "its node's configuration no longer describes this server").await;
    }
    // Open what is new, leave what is unchanged, restart what changed.
    for (server, spec) in wanted {
        let key = key_of(node_uid, &server);
        if needs_open(slots.get(&key), &spec) {
            open_slot(slots, node_uid.to_string(), spec, None, config, tx).await;
        }
    }
}

/// Whether a reconcile has to (re)open the slot `spec` describes.
fn needs_open(slot: Option<&Slot>, spec: &McpServerSpec) -> bool {
    let Some(slot) = slot else { return true };
    if !slot.matches(spec) {
        return true;
    }
    // A failed spec is not retried by re-evaluating: only a config change
    // would help.
    slot.session.is_none() && !matches!(slot.state, ServerState::Failed { .. } | ServerState::Connecting)
}

/// Why a waiter is told its slot went away: the node it belongs to was deleted
/// (or every slot of it was closed) while its server was still connecting.
const NODE_DELETED: &str = "the MCP node was deleted while its server was connecting";

/// Close one slot (its node was deleted): whether it had a session.
async fn handle_close(slots: &mut BTreeMap<SessionKey, Slot>, key: &SessionKey) -> bool {
    close_session(slots.remove(key), NODE_DELETED).await
}

/// Close every slot one node owns: how many sessions went.
async fn handle_close_node(slots: &mut BTreeMap<SessionKey, Slot>, node_uid: &str) -> usize {
    let keys: Vec<SessionKey> = slots.keys().filter(|(node, _)| node == node_uid).cloned().collect();
    let mut closed = 0;
    for key in keys {
        if close_session(slots.remove(&key), NODE_DELETED).await {
            closed += 1;
        }
    }
    closed
}

/// Close a removed slot: whether it had a session.
///
/// The one way a slot goes away — its node was deleted, every slot of a node
/// was closed, or a reconcile stopped describing it — so the caller of `open`
/// is always answered with [`McpError::Closed`] and the reason a person can act
/// on, rather than finding the channel dropped for a reason nobody recorded
/// (R13, AM-7).
async fn close_session(slot: Option<Slot>, reason: &str) -> bool {
    let Some(mut slot) = slot else { return false };
    let had = slot.session.is_some();
    if let Some(session) = slot.session.take() {
        session.close().await;
    }
    if let Some(waiting) = slot.waiting.take() {
        let _ = waiting.send(Err(McpError::Closed(reason.to_string())));
    }
    had
}

// Validate, then start a connect (or re-use a healthy session).
async fn open_slot(
    slots: &mut BTreeMap<SessionKey, Slot>,
    node_uid: String,
    spec: McpServerSpec,
    reply: Option<oneshot::Sender<Result<(), McpError>>>,
    config: &SupervisorConfig,
    tx: &mpsc::Sender<Command>,
) {
    let key = key_of(&node_uid, &spec.id);
    // The fast failures: a spec that names nothing, and a credential nobody
    // has set (D22). Both are answered on the evaluate that caused them.
    let refusal =
        spec.incomplete().map(McpError::Config).or_else(|| spec.resolved_headers(&*config.secrets).err());
    if let Some(error) = refusal {
        let slot = slots.entry(key).or_insert_with(|| Slot::new(spec));
        slot.state = ServerState::Failed { message: error.to_string() };
        slot.last_error = Some(error.to_string());
        slot.next_attempt = None;
        slot.session = None;
        if let Some(reply) = reply {
            let _ = reply.send(Err(error));
        }
        return;
    }
    if let Some(slot) = slots.get_mut(&key) {
        if slot.matches(&spec) && slot.live().is_some() {
            // D19: a re-evaluation must not re-handshake.
            if let Some(reply) = reply {
                let _ = reply.send(Ok(()));
            }
            return;
        }
        // A changed description means the old session is not this server any
        // more: close it before opening the new one.
        if let Some(session) = slot.session.take() {
            session.close().await;
        }
        slot.spec = spec;
        slot.attempt = 0;
        slot.next_attempt = None;
        slot.last_error = None;
    } else {
        slots.insert(key.clone(), Slot::new(spec));
    }
    start_connect(slots, key, config, tx, reply);
}

/// Start a connect for one slot, in a task of its own: a handshake that
/// takes 30 s must not stop the actor from reporting every other server.
fn start_connect(
    slots: &mut BTreeMap<SessionKey, Slot>,
    key: SessionKey,
    config: &SupervisorConfig,
    tx: &mpsc::Sender<Command>,
    reply: Option<oneshot::Sender<Result<(), McpError>>>,
) {
    let Some(slot) = slots.get_mut(&key) else { return };
    slot.generation = slot.generation.wrapping_add(1);
    slot.state = ServerState::Connecting;
    if reply.is_some() {
        slot.waiting = reply;
    }
    let generation = slot.generation;
    let spec = slot.spec.clone();
    let connector = config.connector.clone();
    let tx = tx.clone();
    tokio::spawn(async move {
        let result = connector.connect(spec).await;
        let _ = tx.send(Command::Connected { key, generation, result: Box::new(result) }).await;
    });
}

/// Count the failure and decide whether a retry is worth scheduling.
fn schedule_retry(slot: &mut Slot, error: &McpError, config: &SupervisorConfig) {
    let retry = error.is_transport() || matches!(error, McpError::Timeout { .. });
    if !retry {
        slot.state = ServerState::Failed { message: error.to_string() };
        slot.next_attempt = None;
        return;
    }
    slot.attempt = slot.attempt.saturating_add(1);
    let delay = config.delay(slot.attempt.saturating_sub(1));
    slot.state = ServerState::Reconnecting { attempt: slot.attempt, retry_in: delay };
    slot.next_attempt = Some(Instant::now() + delay);
}

fn statuses(slots: &BTreeMap<SessionKey, Slot>, node_uid: Option<&str>) -> Vec<ServerStatus> {
    slots
        .iter()
        .filter(|((node, _), _)| node_uid.is_none_or(|wanted| wanted == node))
        .map(|((node, server), slot)| {
            let live = slot.live();
            let reach = match live {
                Some(session) => session.reach(),
                None => ReachReport::new(server.clone(), []),
            };
            let notice = reach.notice();
            let state = match (&slot.state, live.is_some()) {
                (ServerState::Ready, false) => {
                    ServerState::Reconnecting { attempt: slot.attempt.max(1), retry_in: Duration::ZERO }
                }
                (state, _) => state.clone(),
            };
            ServerStatus {
                node_uid: node.clone(),
                server_id: server.clone(),
                state,
                tools: live.map(|s| s.tools().len()).unwrap_or(0),
                resources: live.map(|s| s.resources().len()).unwrap_or(0),
                prompts: live.map(|s| s.prompts().len()).unwrap_or(0),
                last_error: slot.last_error.clone(),
                notice,
                reach,
            }
        })
        .collect()
}

/// Notice sessions that died between calls, and start the retries that are
/// due.
async fn tick(slots: &mut BTreeMap<SessionKey, Slot>, config: &SupervisorConfig, tx: &mpsc::Sender<Command>) {
    let now = Instant::now();
    let dead: Vec<SessionKey> = slots
        .iter()
        .filter(|(_, slot)| slot.session.as_ref().is_some_and(|session| session.is_closed()))
        .map(|(key, _)| key.clone())
        .collect();
    for key in dead {
        let Some(slot) = slots.get_mut(&key) else { continue };
        slot.session = None;
        slot.last_error = Some("the connection closed".to_string());
        let error = McpError::Transport("the connection closed".to_string());
        schedule_retry(slot, &error, config);
    }
    let due: Vec<SessionKey> = slots
        .iter()
        .filter(|(_, slot)| {
            matches!(slot.state, ServerState::Reconnecting { .. })
                && slot.session.is_none()
                && slot.next_attempt.is_none_or(|at| at <= now)
        })
        .map(|(key, _)| key.clone())
        .collect();
    for key in due {
        start_connect(slots, key, config, tx, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_backoff_doubles_and_stops_at_the_ceiling() {
        let config = SupervisorConfig::new(Arc::new(Secrets::environment_only()))
            .with_backoff(Duration::from_millis(100), Duration::from_secs(1));
        assert_eq!(config.delay(0), Duration::from_millis(100));
        assert_eq!(config.delay(1), Duration::from_millis(200));
        assert_eq!(config.delay(2), Duration::from_millis(400));
        assert_eq!(config.delay(3), Duration::from_millis(800));
        assert_eq!(config.delay(4), Duration::from_secs(1));
        // A large attempt number must not overflow into a zero wait.
        assert_eq!(config.delay(64), Duration::from_secs(1));
    }

    #[test]
    fn a_state_says_what_a_person_needs_to_read() {
        assert_eq!(ServerState::Connecting.label(), "connecting");
        assert_eq!(ServerState::Ready.label(), "connected");
        assert_eq!(
            ServerState::Reconnecting { attempt: 3, retry_in: Duration::from_secs(4) }.label(),
            "reconnecting (attempt 3, retrying in 4.0s)"
        );
        assert!(ServerState::Failed { message: "no token".into() }.label().contains("no token"));
        assert_eq!(ServerState::Closed.label(), "closed");
        assert!(ServerState::Ready.is_ready());
    }

    #[test]
    fn a_status_line_reads_like_the_node_it_comes_from() {
        let status = ServerStatus {
            node_uid: "n1".into(),
            server_id: "github".into(),
            state: ServerState::Ready,
            tools: 4,
            resources: 1,
            prompts: 0,
            last_error: None,
            notice: "it writes files".into(),
            reach: ReachReport::default(),
        };
        let line = status.line();
        assert!(line.starts_with("github: connected, 4 tool(s)"), "{line}");
        assert!(line.contains("1 resource(s)"), "{line}");
        assert!(line.ends_with("! it writes files"), "{line}");
    }

    /// R13: a slot a reconcile stops describing answers the caller waiting on
    /// its connect with `McpError::Closed` and the reason, the same answer a
    /// deleted node gives. Failing-first: while `close_session` only dropped
    /// the slot, the waiter's channel was dropped instead, so this receiver saw
    /// a bare `RecvError` — "closed" with nothing a person can act on.
    #[tokio::test]
    async fn a_reconciled_away_slot_closes_its_waiter_with_a_reason() {
        let config = SupervisorConfig::new(Arc::new(Secrets::environment_only()));
        // Nothing is sent on this channel: the reconcile describes no server,
        // so it only ever closes what it finds.
        let (tx, _rx) = mpsc::channel(1);
        let key = key_of("n1", "github");
        let mut slot = Slot::new(McpServerSpec::stdio("github", "weave-mcp", &[]));
        let (waiting, answer) = oneshot::channel();
        slot.waiting = Some(waiting);
        let mut slots = BTreeMap::new();
        slots.insert(key.clone(), slot);

        handle_reconcile(&mut slots, "n1", Vec::new(), &config, &tx).await;

        assert!(!slots.contains_key(&key), "a slot it no longer describes is gone");
        let error = answer
            .await
            .expect("the waiter is answered rather than dropped")
            .expect_err("a connect that was closed cannot succeed");
        match error {
            McpError::Closed(reason) => {
                assert!(reason.contains("no longer describes"), "the reason says why: {reason}");
            }
            other => panic!("a closed slot says so: {other:?}"),
        }
    }
}
