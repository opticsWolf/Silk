// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! # `AcpClient`: Silk as an ACP **client** (§14, §20 M-S10)
//!
//! [`AcpClient`] drives an *external* ACP agent — `silk-cli acp`, Claude Code,
//! Codex, any Zed external agent — over stdio. It is the other half of
//! [`crate::serve`]: that one answers the protocol, this one asks it, and a
//! Silk graph can therefore use another agent as a worker the way
//! `silk.worker` uses one of Silk's own.
//!
//! | ACP | What this crate does |
//! |---|---|
//! | a launch command | [`AgentSpec`] → [`AcpAgent`], the child's stdin/stdout |
//! | `initialize` | [`AcpClient::connect`], once per child |
//! | `session/new {cwd}` | [`AcpClient::new_session`] |
//! | `session/load {cwd}` | [`AcpClient::load_session`], replaying the old turns into the sink |
//! | `session/prompt` | [`AcpClient::prompt`] — one turn, streamed to an [`UpdateSink`] |
//! | `session/update` | [`UpdateSink::update`], one call per notification |
//! | `session/request_permission` | the prompt's [`Answerer`], through [`decision_request`] and [`outcome`] |
//! | `session/cancel` | [`AcpClient::cancel`], which ends the turn `cancelled` |
//! | the child process | closed by dropping the client (see *Teardown*) |
//!
//! ## One connection, one driver task
//!
//! The SDK runs a connection for as long as a foreground closure is running
//! ([`connect_with`](agent_client_protocol::v1::Builder::connect_with)), so this
//! module puts that closure in a task and keeps a command channel to it: the
//! handle sends `session/new`, `session/prompt` and the rest, the driver sends
//! the request, and the answer comes back on a `oneshot`. That is what lets
//! `cancel` reach a *running* prompt — it sets a `watch` cell the driver's
//! `select!` is watching, so the `session/cancel` notification is written while
//! the prompt is still in flight rather than after it.
//!
//! ## Permissions are Silk's decisions
//!
//! An external agent's `session/request_permission` is not answered here. It
//! becomes a [`DecisionRequest`] (the tool, the call, a redacted preview, and
//! the [`Floor`] the ACP tool kind implies) and goes
//! through [`DecisionScope::ask`], which is D36's rule with nothing added: no
//! answerer, a stopped turn, a timeout or a failure is a **deny**. A denial is
//! reported back as the `reject` option, so the external agent does not run the
//! tool either — both sides refuse the same call.
//!
//! ## Teardown
//!
//! Dropping the client drops its command sender; the driver's loop ends, the
//! foreground closure returns, and the SDK's `AcpAgent` transport then closes
//! the child's stdin, waits briefly for it to exit and terminates it if it does
//! not ([`agent_client_protocol::AcpAgent`]'s own shutdown, which is why this
//! module does not fork a process itself). [`AcpClient::shutdown`] does the same
//! thing and waits for it, so a test can prove the child is gone.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    CancelNotification, ContentBlock, InitializeRequest, LoadSessionRequest, NewSessionRequest,
    PromptRequest, RequestPermissionOutcome, RequestPermissionRequest, RequestPermissionResponse,
    SelectedPermissionOutcome, SessionNotification, SessionUpdate, ToolKind,
};
use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::{AcpAgent, AcpAgentConfig, Agent, Client};
use serde_json::Value as J;
use silk_core::toolbox::Floor;
use silk_core::{Answerer, Decision, DecisionRequest, DecisionScope, RunControl};
use tokio::sync::{mpsc, oneshot, watch};

use crate::{ALLOW_ALWAYS, ALLOW_ONCE, ALLOW_RUN, REJECT};

/// The turn endings ACP names. Re-exported because [`Turn::stop_reason`] is one
/// of them: a caller reads a `Turn` without depending on the schema crate.
pub use agent_client_protocol::v1::schema::StopReason;

/// Who Silk says it is in `initialize` (`clientInfo`).
pub const CLIENT_NAME: &str = "silk";

/// A permission question's arguments are shown to a person up to here; the
/// agent's own log has the rest.
pub const PREVIEW_CAP: usize = 200;

/// The tool name a permission request gets when the agent names none.
pub const UNNAMED_TOOL: &str = "tool_call";

/// The command an external Silk agent is launched with when nobody says
/// otherwise: `silk-cli acp` is Silk's own ACP server, which is what makes a
/// second Silk a worker of the first.
pub const DEFAULT_COMMAND: &str = "silk-cli";

/// The arguments that go with [`DEFAULT_COMMAND`].
pub const DEFAULT_ARGS: &[&str] = &["acp"];

/// What went wrong, in a sentence a node or a person can act on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcpError {
    pub message: String,
}

impl AcpError {
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into() }
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl std::fmt::Display for AcpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for AcpError {}

/// The child went away, or one message of ours did not reach it.
fn gone() -> AcpError {
    AcpError::new("the ACP agent went away before it answered")
}

/// One request the driver sent and the agent refused.
fn failed(method: &str, error: agent_client_protocol::Error) -> AcpError {
    AcpError::new(format!("the agent refused '{method}': {error}"))
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

/// How an external agent is launched: one command, its arguments, and the
/// environment it inherits by name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AgentSpec {
    /// The executable, or a command name found on `PATH`.
    pub command: PathBuf,
    pub args: Vec<String>,
    /// Variables set for the child whether or not this process has them.
    pub env: BTreeMap<String, String>,
    /// Variables copied from this process's environment at launch, by name.
    /// A name that is not set is left unset rather than emptied.
    pub env_passthrough: Vec<String>,
}

impl AgentSpec {
    /// Silk's own ACP server as the external agent (`silk-cli acp`).
    pub fn silk() -> Self {
        AgentSpec {
            command: PathBuf::from(DEFAULT_COMMAND),
            args: DEFAULT_ARGS.iter().map(|arg| (*arg).to_string()).collect(),
            env: BTreeMap::new(),
            env_passthrough: Vec::new(),
        }
    }

    /// A spec for *command* with no arguments.
    pub fn new(command: impl Into<PathBuf>) -> Self {
        AgentSpec { command: command.into(), ..AgentSpec::default() }
    }

    #[must_use]
    pub fn arg(mut self, arg: impl Into<String>) -> Self {
        self.args.push(arg.into());
        self
    }

    #[must_use]
    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.args.extend(args.into_iter().map(Into::into));
        self
    }

    #[must_use]
    pub fn env(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(name.into(), value.into());
        self
    }

    /// Copy these variables from this process's environment, when it has them.
    #[must_use]
    pub fn passthrough<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.env_passthrough.extend(names.into_iter().map(Into::into));
        self
    }

    /// The environment names in a spec, from text a person typed: commas,
    /// semicolons or whitespace separate them, blanks are dropped.
    pub fn names(text: &str) -> Vec<String> {
        text.split([',', ';', ' ', '\t', '\n'])
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(str::to_string)
            .collect()
    }

    /// Whether anything was named to launch at all.
    pub fn is_empty(&self) -> bool {
        self.command.as_os_str().is_empty()
    }

    /// The launch configuration, with the inherited names resolved.
    pub fn config(&self) -> AcpAgentConfig {
        let mut config = AcpAgentConfig::new(self.command.clone()).args(self.args.clone());
        for (name, value) in &self.env {
            config = config.env(name.clone(), value.clone());
        }
        for name in &self.env_passthrough {
            if let Ok(value) = std::env::var(name) {
                config = config.env(name.clone(), value);
            }
        }
        config
    }

    /// How the launch reads in an error message or a status line.
    pub fn command_line(&self) -> String {
        let mut line = self.command.to_string_lossy().into_owned();
        for arg in &self.args {
            line.push(' ');
            line.push_str(arg);
        }
        line
    }
}

/// Where a prompt's `session/update`s go.
///
/// Called once per notification, while the turn is running: a sink that blocks
/// delays the turn, and one that panics takes the connection with it. A kind
/// records them ([`Collector`]); a detached run forwards them to the host.
pub trait UpdateSink: Send + Sync {
    fn update(&self, session: &str, update: &SessionUpdate);
}

impl<F> UpdateSink for F
where
    F: Fn(&str, &SessionUpdate) + Send + Sync,
{
    fn update(&self, session: &str, update: &SessionUpdate) {
        self(session, update)
    }
}

/// A sink that keeps nothing: a prompt whose updates nobody reads.
pub fn discarding() -> Arc<dyn UpdateSink> {
    Arc::new(|_: &str, _: &SessionUpdate| {})
}

/// An update as the JSON a graph's `events` port carries.
pub fn update_json(update: &SessionUpdate) -> J {
    serde_json::to_value(update).unwrap_or(J::Null)
}

/// Every update a turn sent, in order, as JSON.
#[derive(Debug, Default)]
pub struct Collector {
    updates: Mutex<Vec<J>>,
}

impl Collector {
    pub fn new() -> Self {
        Self::default()
    }

    /// The updates so far, oldest first.
    pub fn take(&self) -> Vec<J> {
        std::mem::take(&mut *lock(&self.updates))
    }

    /// The updates so far, without taking them.
    pub fn json(&self) -> Vec<J> {
        lock(&self.updates).clone()
    }

    pub fn len(&self) -> usize {
        lock(&self.updates).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl UpdateSink for Collector {
    fn update(&self, _session: &str, update: &SessionUpdate) {
        lock(&self.updates).push(update_json(update));
    }
}

/// One prompt, as the caller asks it.
pub struct Prompt<'a> {
    pub session: &'a str,
    pub text: &'a str,
    /// Who answers this turn's permission requests.
    pub answers: Arc<dyn Answerer>,
    /// Where its updates go.
    pub sink: Arc<dyn UpdateSink>,
    /// The ceiling on the turn: on a timeout the turn is cancelled and the
    /// error says so. `None` is a prompt with no bound of its own — the
    /// caller's own timeout still applies, and a person can cancel.
    pub timeout: Option<Duration>,
}

impl<'a> Prompt<'a> {
    pub fn new(session: &'a str, text: &'a str, answers: Arc<dyn Answerer>) -> Self {
        Prompt { session, text, answers, sink: discarding(), timeout: None }
    }

    #[must_use]
    pub fn sink(mut self, sink: Arc<dyn UpdateSink>) -> Self {
        self.sink = sink;
        self
    }

    #[must_use]
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }
}

/// One turn's answer.
#[derive(Clone, Debug, PartialEq)]
pub struct Turn {
    pub session_id: String,
    pub stop_reason: StopReason,
    /// The agent's own words, concatenated as they streamed.
    pub text: String,
    /// How many `session/update`s it sent.
    pub updates: usize,
}

impl Turn {
    /// Whether the turn ended because some Silk asked it to.
    pub fn cancelled(&self) -> bool {
        self.stop_reason == StopReason::Cancelled
    }

    /// What ACP calls the ending, for a status line or a graph's own record:
    /// `end_turn`, `max_tokens`, `max_turn_requests`, `refusal` or `cancelled`.
    pub fn stop_name(&self) -> &'static str {
        match self.stop_reason {
            StopReason::EndTurn => "end_turn",
            StopReason::MaxTokens => "max_tokens",
            StopReason::MaxTurnRequests => "max_turn_requests",
            StopReason::Refusal => "refusal",
            StopReason::Cancelled => "cancelled",
            // `StopReason` is non-exhaustive: a reason a later ACP adds is
            // reported as what this crate knows about it, never guessed at.
            _ => "other",
        }
    }
}

/// What one session's running prompt streams to and asks through.
struct Live {
    sink: Arc<dyn UpdateSink>,
    answers: Arc<dyn Answerer>,
    /// Stops the questions this prompt asked when it ends (D36).
    control: RunControl,
    text: Mutex<String>,
    updates: Mutex<usize>,
}

impl Live {
    fn new(answers: Arc<dyn Answerer>, sink: Arc<dyn UpdateSink>, session: &str) -> Self {
        Live {
            sink,
            answers,
            control: RunControl::new(session),
            text: Mutex::new(String::new()),
            updates: Mutex::new(0),
        }
    }

    fn push(&self, session: &str, update: &SessionUpdate) {
        if let SessionUpdate::AgentMessageChunk(chunk) = update {
            if let ContentBlock::Text(text) = &chunk.content {
                lock(&self.text).push_str(&text.text);
            }
        }
        *lock(&self.updates) += 1;
        self.sink.update(session, update);
    }

    fn said(&self) -> String {
        lock(&self.text).clone()
    }

    fn count(&self) -> usize {
        *lock(&self.updates)
    }
}

/// The connection's own state, reached from the notification handlers and from
/// the handle.
#[derive(Default)]
struct Shared {
    /// The prompt running in each session, by session id.
    live: Mutex<HashMap<String, Arc<Live>>>,
    /// The cancel switch of each running turn: `AcpClient::cancel` sets it and
    /// the driver's `select!` writes the notification.
    switches: Mutex<HashMap<String, watch::Sender<bool>>>,
}

impl Shared {
    fn live(&self, session: &str) -> Option<Arc<Live>> {
        lock(&self.live).get(session).cloned()
    }

    fn attach(&self, session: &str, live: Arc<Live>) {
        lock(&self.live).insert(session.to_string(), live);
    }

    fn detach(&self, session: &str) {
        lock(&self.live).remove(session);
    }

    /// Register a turn's cancel switch; `false` when one is already open, which
    /// is a second prompt on one session and not something ACP allows.
    fn open(&self, session: &str, switch: watch::Sender<bool>) -> bool {
        let mut switches = lock(&self.switches);
        if switches.contains_key(session) {
            return false;
        }
        switches.insert(session.to_string(), switch);
        true
    }

    fn close(&self, session: &str) {
        lock(&self.switches).remove(session);
    }

    /// Ask the turn in *session* to stop. `false` when none is running.
    fn cancel(&self, session: &str) -> bool {
        match lock(&self.switches).get(session) {
            Some(switch) => {
                switch.send_replace(true);
                true
            }
            None => false,
        }
    }

    /// One `session/update`, to the sink of the turn that sent it.
    fn received(&self, notification: &SessionNotification) {
        let session = notification.session_id.0.to_string();
        if let Some(live) = self.live(&session) {
            live.push(&session, &notification.update);
        }
    }
}

/// One command from the handle to the driver.
enum Command {
    New { cwd: PathBuf, reply: Reply<String> },
    Load { session: String, cwd: PathBuf, reply: Reply<()> },
    Prompt { prompt: Ask, cancel: watch::Receiver<bool>, reply: Reply<Turn> },
}

/// The prompt part of a [`Command::Prompt`], owned by the driver.
struct Ask {
    session: String,
    text: String,
    answers: Arc<dyn Answerer>,
    sink: Arc<dyn UpdateSink>,
}

type Reply<T> = oneshot::Sender<Result<T, AcpError>>;

/// The [`Floor`] an ACP tool kind sits on.
///
/// A kind the agent did not name, or one Silk has no row for, is asked about as
/// if it writes: a question that is not asked cannot be refused.
pub fn floor_of(kind: Option<ToolKind>) -> Floor {
    match kind.unwrap_or_default() {
        ToolKind::Read | ToolKind::Search | ToolKind::Think | ToolKind::SwitchMode => Floor::ReadOnly,
        ToolKind::Fetch => Floor::External,
        ToolKind::Execute => Floor::Process,
        _ => Floor::Mutating,
    }
}

/// What ACP calls a tool kind, when the agent named no tool.
fn kind_name(kind: Option<ToolKind>) -> &'static str {
    match kind.unwrap_or_default() {
        ToolKind::Read => "read",
        ToolKind::Edit => "edit",
        ToolKind::Delete => "delete",
        ToolKind::Move => "move",
        ToolKind::Search => "search",
        ToolKind::Execute => "execute",
        ToolKind::Think => "think",
        ToolKind::Fetch => "fetch",
        ToolKind::SwitchMode => "switch_mode",
        // `ToolKind` is non-exhaustive: a kind a later ACP adds is unnamed here.
        _ => UNNAMED_TOOL,
    }
}

/// The two quote marks a title may wrap a name in.
const QUOTES: [char; 2] = ['\'', '"'];

/// The first quoted word of *text*, `'write_file'` in `Allow 'write_file'? …`.
///
/// ACP's `title` is prose a person reads, and Silk's own server quotes the tool
/// in it; a quote is the one part of a title that is a name rather than a
/// sentence, so it is the only part taken from it.
fn quoted_word(text: &str) -> Option<String> {
    for quote in QUOTES {
        let open = text.find(quote)?;
        let rest = &text[open + quote.len_utf8()..];
        if let Some(close) = rest.find(quote) {
            let word = rest[..close].trim();
            if !word.is_empty() && !word.contains(char::is_whitespace) {
                return Some(word.to_string());
            }
        }
    }
    None
}

/// The name a permission request's tool is reported under.
///
/// The programmatic name when the agent sent one, else the quoted name in the
/// title, else the kind. Never a word of prose: `Allow` is not a tool.
fn tool_name(request: &RequestPermissionRequest) -> String {
    let fields = &request.tool_call.fields;
    if let Some(name) = fields.name.as_deref().filter(|name| !name.is_empty()) {
        return name.to_string();
    }
    if let Some(title) = fields.title.as_deref() {
        if let Some(word) = quoted_word(title) {
            return word;
        }
    }
    kind_name(fields.kind).to_string()
}

/// *text* cut at [`PREVIEW_CAP`], with an ellipsis when it was cut.
fn cut(text: &str) -> String {
    if text.chars().count() <= PREVIEW_CAP {
        return text.to_string();
    }
    let mut short: String = text.chars().take(PREVIEW_CAP).collect();
    short.push('…');
    short
}

/// The arguments a person is shown, cut at [`PREVIEW_CAP`].
fn preview(raw: &J) -> String {
    cut(&raw.to_string())
}

/// The question an external agent's permission request becomes.
///
/// `run_id` is the label of the [`RunControl`] the prompt was started with, so
/// a cancelled turn's open questions can be denied by that id (`cancel_run`).
pub fn decision_request(request: &RequestPermissionRequest, run_id: &str) -> DecisionRequest {
    let fields = &request.tool_call.fields;
    let title = fields.title.clone().unwrap_or_default();
    // ACP lets an agent send the call's arguments (`raw_input`), its prose
    // title, or both. What a person is shown is the arguments when there are
    // any, and the agent's own description of the call when there are not.
    let preview = match &fields.raw_input {
        Some(raw) => preview(raw),
        None => cut(title.trim()),
    };
    let reason = if title.trim().is_empty() {
        "an external ACP agent asks".to_string()
    } else {
        format!("an external ACP agent asks: {title}")
    };
    DecisionRequest {
        id: DecisionScope::next_id(),
        run_id: run_id.to_string(),
        chain: Vec::new(),
        tool: tool_name(request),
        call_id: request.tool_call.tool_call_id.0.to_string(),
        args_preview: preview,
        floor: floor_of(fields.kind),
        reason,
    }
}

/// The option a Silk decision answers an external agent with.
pub fn outcome(decision: &Decision) -> RequestPermissionOutcome {
    let option = match decision {
        Decision::AllowOnce => ALLOW_ONCE,
        Decision::AllowRun => ALLOW_RUN,
        Decision::AllowAlways => ALLOW_ALWAYS,
        Decision::Deny { .. } => REJECT,
    };
    RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(option))
}

/// Ask Silk's answerer, and answer the external agent with what it said.
async fn bridge(live: Arc<Live>, request: &RequestPermissionRequest) -> RequestPermissionOutcome {
    let asked = decision_request(request, live.control.label());
    let scope = DecisionScope::new(live.answers.clone());
    let decision = scope.ask(&asked, &live.control).await;
    outcome(&decision)
}

/// Take the initialization waiter out of its cell, at most once.
fn take_ready(
    cell: &Mutex<Option<oneshot::Sender<Result<(), AcpError>>>>,
) -> Option<oneshot::Sender<Result<(), AcpError>>> {
    lock(cell).take()
}

/// Serve one command from the handle.
async fn serve(cx: &ConnectionTo<Agent>, shared: &Shared, command: Command) {
    match command {
        Command::New { cwd, reply } => {
            let asked = cx.send_request(NewSessionRequest::new(cwd)).block_task().await;
            let answer = asked
                .map(|response| response.session_id.0.to_string())
                .map_err(|error| failed("session/new", error));
            let _ = reply.send(answer);
        }
        Command::Load { session, cwd, reply } => {
            let asked = cx.send_request(LoadSessionRequest::new(session, cwd)).block_task().await;
            let answer = asked.map(|_| ()).map_err(|error| failed("session/load", error));
            let _ = reply.send(answer);
        }
        Command::Prompt { prompt: ask, mut cancel, reply } => {
            let live = Arc::new(Live::new(ask.answers, ask.sink, &ask.session));
            shared.attach(&ask.session, live.clone());
            let request = PromptRequest::new(ask.session.clone(), vec![ContentBlock::from(ask.text)]);
            let mut sending = std::pin::pin!(cx.send_request(request).block_task());
            // A cancel that arrived before the request did still answers this
            // turn: the switch is read before the first await, not after it.
            if *cancel.borrow_and_update() {
                let _ = cx.send_notification(CancelNotification::new(ask.session.clone()));
            }
            let answered = loop {
                tokio::select! {
                    answered = sending.as_mut() => break answered,
                    _ = cancel.changed() => {
                        // One notification per cancel: the agent ends the turn
                        // and answers `cancelled`, and asking twice would be a
                        // second stop for a turn that is already ending.
                        let _ = cx.send_notification(CancelNotification::new(ask.session.clone()));
                    }
                }
            };
            // D36: nothing still open belongs to a turn that is over.
            live.control.request_stop(true);
            shared.detach(&ask.session);
            shared.close(&ask.session);
            let answer = match answered {
                Ok(response) => Ok(Turn {
                    session_id: ask.session,
                    stop_reason: response.stop_reason,
                    text: live.said(),
                    updates: live.count(),
                }),
                Err(error) => Err(failed("session/prompt", error)),
            };
            let _ = reply.send(answer);
        }
    }
}

/// Drive one connection: initialize, then serve commands until the handle goes.
async fn drive(
    spec: AgentSpec,
    shared: Arc<Shared>,
    mut commands: mpsc::UnboundedReceiver<Command>,
    ready: oneshot::Sender<Result<(), AcpError>>,
) -> Result<(), AcpError> {
    let ready = Arc::new(Mutex::new(Some(ready)));
    let updates = shared.clone();
    let asks = shared.clone();
    let started = ready.clone();
    let served = shared.clone();
    let connection = Client
        .v1()
        .name(CLIENT_NAME)
        .on_receive_notification(
            async move |notification: SessionNotification, _cx| {
                updates.received(&notification);
                Ok(())
            },
            agent_client_protocol::on_receive_notification!(),
        )
        .on_receive_request(
            async move |request: RequestPermissionRequest, responder, cx: ConnectionTo<Agent>| {
                let live = asks.live(&request.session_id.0);
                // Spawned, so the answerer's own wait never holds up the
                // connection's incoming traffic (the prompt is still streaming).
                cx.spawn(async move {
                    let answered = match live {
                        Some(live) => bridge(live, &request).await,
                        // D36: nobody to ask is a deny, and the external agent
                        // is told so rather than left waiting.
                        None => outcome(&Decision::deny("no prompt is running in this session")),
                    };
                    responder.respond(RequestPermissionResponse::new(answered))
                })
            },
            agent_client_protocol::on_receive_request!(),
        )
        .connect_with(AcpAgent::new(spec.config()), async move |cx: ConnectionTo<Agent>| {
            match cx.send_request(InitializeRequest::new(ProtocolVersion::V1)).block_task().await {
                Ok(_) => {
                    if let Some(ready) = take_ready(&started) {
                        let _ = ready.send(Ok(()));
                    }
                }
                Err(error) => {
                    if let Some(ready) = take_ready(&started) {
                        let _ = ready
                            .send(Err(AcpError::new(format!("the agent refused 'initialize': {error}"))));
                    }
                    return Err(error);
                }
            }
            while let Some(command) = commands.recv().await {
                serve(&cx, &served, command).await;
            }
            Ok(())
        })
        .await;
    if let Some(ready) = take_ready(&ready) {
        let message = match &connection {
            Ok(()) => "the ACP agent closed the connection".to_string(),
            Err(error) => format!("the ACP connection ended: {error}"),
        };
        let _ = ready.send(Err(AcpError::new(message)));
    }
    connection.map_err(|error| AcpError::new(format!("the ACP connection ended: {error}")))
}

/// An external ACP agent, connected and ready for sessions (§14, M-S10).
///
/// One client is one child process: [`connect`](AcpClient::connect) launches it
/// and answers `initialize`, and every session and prompt of that child goes
/// through this handle. Dropping it closes the child; see the module's
/// *Teardown*.
pub struct AcpClient {
    spec: AgentSpec,
    shared: Arc<Shared>,
    commands: Option<mpsc::UnboundedSender<Command>>,
    driver: Mutex<Option<tokio::task::JoinHandle<Result<(), AcpError>>>>,
}

impl std::fmt::Debug for AcpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcpClient")
            .field("command", &self.spec.command_line())
            .field("connected", &self.commands.is_some())
            .finish_non_exhaustive()
    }
}

impl AcpClient {
    /// Launch *spec* and shake its hand: the child is spawned, `initialize`
    /// answered, and the connection is held by a driver task from here on.
    ///
    /// A launch that fails is an `Err` here and never a handle that cannot
    /// answer, because the first prompt would otherwise be the one to say the
    /// command was wrong.
    pub async fn connect(spec: AgentSpec) -> Result<Self, AcpError> {
        if spec.is_empty() {
            return Err(AcpError::new("an external ACP agent needs a command to launch"));
        }
        let (commands, inbox) = mpsc::unbounded_channel();
        let shared = Arc::new(Shared::default());
        let (ready, started) = oneshot::channel();
        let task = tokio::spawn(drive(spec.clone(), shared.clone(), inbox, ready));
        match started.await {
            Ok(Ok(())) => {
                Ok(AcpClient { spec, shared, commands: Some(commands), driver: Mutex::new(Some(task)) })
            }
            Ok(Err(error)) => {
                let _ = task.await;
                Err(error)
            }
            Err(_) => {
                Err(AcpError::new(format!("'{}' stopped before it answered initialize", spec.command_line())))
            }
        }
    }

    /// How this client was launched.
    pub fn spec(&self) -> &AgentSpec {
        &self.spec
    }

    /// `session/new`: a fresh conversation in *cwd*.
    pub async fn new_session(&self, cwd: impl AsRef<Path>) -> Result<String, AcpError> {
        let cwd = session_dir(cwd.as_ref())?;
        let (reply, answer) = oneshot::channel();
        self.send(Command::New { cwd, reply })?;
        answer.await.map_err(|_| gone())?
    }

    /// `session/load`: reopen *session* in *cwd*. Its stored turns are replayed
    /// as updates, so they reach no sink: this handle has not been told of a
    /// running prompt yet. A caller that wants them calls `new_session`.
    pub async fn load_session(&self, session: &str, cwd: impl AsRef<Path>) -> Result<(), AcpError> {
        let cwd = session_dir(cwd.as_ref())?;
        let (reply, answer) = oneshot::channel();
        self.send(Command::Load { session: session.to_string(), cwd, reply })?;
        answer.await.map_err(|_| gone())?
    }

    /// `session/prompt`: one turn, streamed to the prompt's sink and answered
    /// with what the agent said.
    ///
    /// One turn per session at a time: ACP has no notion of two prompts in
    /// flight on one session, so a second `prompt` for a session already
    /// running is an `Err` and not a queue. The driver also serves one command
    /// at a time, so a `session/new` asked for mid-turn is answered when the
    /// turn ends.
    pub async fn prompt(&self, prompt: Prompt<'_>) -> Result<Turn, AcpError> {
        if prompt.text.trim().is_empty() {
            return Err(AcpError::new("a prompt needs text to send"));
        }
        let (switch, cancel) = watch::channel(false);
        if !self.shared.open(prompt.session, switch) {
            return Err(AcpError::new(format!(
                "a prompt is already running in session '{}'",
                prompt.session
            )));
        }
        let (reply, answer) = oneshot::channel();
        let ask = Ask {
            session: prompt.session.to_string(),
            text: prompt.text.to_string(),
            answers: prompt.answers,
            sink: prompt.sink,
        };
        let sent = self.send(Command::Prompt { prompt: ask, cancel, reply });
        if let Err(error) = sent {
            self.shared.close(prompt.session);
            return Err(error);
        }
        let answered = match prompt.timeout {
            None => answer.await.map_err(|_| gone())?,
            Some(limit) => match tokio::time::timeout(limit, answer).await {
                Ok(answered) => answered.map_err(|_| gone())?,
                Err(_) => {
                    // The turn is still running in the child: ask it to stop,
                    // so the next prompt does not meet a wedged agent.
                    self.shared.cancel(prompt.session);
                    return Err(AcpError::new(format!(
                        "the agent did not finish the prompt within {}s and the turn was cancelled",
                        limit.as_secs_f64()
                    )));
                }
            },
        };
        answered
    }

    /// `session/cancel`: end the turn running in *session*.
    ///
    /// The notification is written by the driver while the prompt is still in
    /// flight, so the prompt's own answer is the `cancelled` stop reason rather
    /// than an error.
    pub fn cancel(&self, session: &str) -> Result<(), AcpError> {
        if self.shared.cancel(session) {
            return Ok(());
        }
        Err(AcpError::new(format!("no prompt is running in session '{session}'")))
    }

    /// Whether this client is still connected.
    pub fn is_connected(&self) -> bool {
        self.commands.is_some()
    }

    /// Close the connection and the child with it, and report how it ended.
    ///
    /// Dropping the client does the same thing without waiting; this is for a
    /// caller that has to know the child is gone before it returns.
    pub async fn shutdown(mut self) -> Result<(), AcpError> {
        self.commands = None;
        let driver = self.driver.get_mut().unwrap_or_else(|error| error.into_inner()).take();
        match driver {
            None => Ok(()),
            Some(task) => match task.await {
                Ok(ended) => ended,
                Err(error) => Err(AcpError::new(format!("the ACP driver stopped: {error}"))),
            },
        }
    }

    fn send(&self, command: Command) -> Result<(), AcpError> {
        let Some(commands) = &self.commands else {
            return Err(AcpError::new("the client was shut down"));
        };
        commands.send(command).map_err(|_| gone())
    }
}

/// The directory a session is opened in: absolute, and a directory, because
/// `session/new` says so and a relative path would land wherever the child is.
fn session_dir(cwd: &Path) -> Result<PathBuf, AcpError> {
    let resolved = std::path::absolute(cwd)
        .map_err(|error| AcpError::new(format!("'{}' cannot be resolved: {error}", cwd.display())))?;
    if !resolved.is_dir() {
        return Err(AcpError::new(format!("'{}' is not a directory", resolved.display())));
    }
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_client_protocol::v1::schema::{
        PermissionOption, PermissionOptionKind, SessionId, ToolCallUpdate, ToolCallUpdateFields,
    };

    fn ask(fields: ToolCallUpdateFields, call_id: &str) -> RequestPermissionRequest {
        RequestPermissionRequest::new(
            SessionId::new("s1"),
            ToolCallUpdate::new(call_id.to_string(), fields),
            vec![PermissionOption::new(ALLOW_ONCE, "Allow once", PermissionOptionKind::AllowOnce)],
        )
    }

    #[test]
    fn a_permission_request_becomes_a_silk_decision() {
        let fields = ToolCallUpdateFields::new()
            .title("Allow 'write_file'? {path}")
            .kind(ToolKind::Edit)
            .raw_input(serde_json::json!({"path": "note.txt"}));
        let request = ask(fields, "c1");
        let decision = decision_request(&request, "run-7");
        assert_eq!(decision.tool, "write_file", "the quoted name in the title is the tool");
        assert_eq!(decision.call_id, "c1");
        assert_eq!(decision.run_id, "run-7");
        assert_eq!(decision.floor, Floor::Mutating);
        assert!(decision.args_preview.contains("note.txt"), "{}", decision.args_preview);
        assert!(decision.reason.contains("write_file"), "{}", decision.reason);
        assert!(decision.id.starts_with('d'), "the inbox's own id: {}", decision.id);
    }

    #[test]
    fn a_programmatic_tool_name_wins_over_the_title() {
        let fields = ToolCallUpdateFields::new().title("Editing a note").name("edit_file");
        let decision = decision_request(&ask(fields, "c1"), "run-1");
        assert_eq!(decision.tool, "edit_file");
    }

    #[test]
    fn a_prose_title_names_the_kind_rather_than_a_word_of_the_sentence() {
        let fields = ToolCallUpdateFields::new().title("Write the note to disk").kind(ToolKind::Edit);
        assert_eq!(decision_request(&ask(fields, "c1"), "run-1").tool, "edit");
        let fields = ToolCallUpdateFields::new().title("Allow 'write_file'? {}").kind(ToolKind::Edit);
        assert_eq!(decision_request(&ask(fields, "c1"), "run-1").tool, "write_file");
    }

    #[test]
    fn an_unnamed_call_is_named_and_asked_about_as_if_it_writes() {
        let decision = decision_request(&ask(ToolCallUpdateFields::new(), "c9"), "run-1");
        assert_eq!(decision.tool, UNNAMED_TOOL);
        assert_eq!(decision.floor, Floor::Mutating, "a question nobody names still gets asked");
        assert_eq!(decision.args_preview, "");
    }

    #[test]
    fn each_acp_tool_kind_sits_on_its_own_floor() {
        assert_eq!(floor_of(Some(ToolKind::Read)), Floor::ReadOnly);
        assert_eq!(floor_of(Some(ToolKind::Search)), Floor::ReadOnly);
        assert_eq!(floor_of(Some(ToolKind::Think)), Floor::ReadOnly);
        assert_eq!(floor_of(Some(ToolKind::Fetch)), Floor::External);
        assert_eq!(floor_of(Some(ToolKind::Execute)), Floor::Process);
        assert_eq!(floor_of(Some(ToolKind::Edit)), Floor::Mutating);
        assert_eq!(floor_of(Some(ToolKind::Delete)), Floor::Mutating);
        assert_eq!(floor_of(Some(ToolKind::Move)), Floor::Mutating);
        assert_eq!(floor_of(Some(ToolKind::Other)), Floor::Mutating);
        assert_eq!(floor_of(None), Floor::Mutating);
    }

    #[test]
    fn a_yes_is_the_option_it_asked_for_and_a_no_is_a_reject() {
        let selected = |decision: Decision| match outcome(&decision) {
            RequestPermissionOutcome::Selected(selected) => selected.option_id.0.to_string(),
            other => panic!("a decision is an option, got {other:?}"),
        };
        assert_eq!(selected(Decision::AllowOnce), ALLOW_ONCE);
        assert_eq!(selected(Decision::AllowRun), ALLOW_RUN);
        assert_eq!(selected(Decision::AllowAlways), ALLOW_ALWAYS);
        assert_eq!(selected(Decision::deny("no")), REJECT);
    }

    #[test]
    fn a_readable_preview_is_cut_at_the_cap() {
        let short = preview(&serde_json::json!({"path": "a.txt"}));
        assert_eq!(short, "{\"path\":\"a.txt\"}");
        let long = preview(&J::String("x".repeat(PREVIEW_CAP * 2)));
        assert_eq!(long.chars().count(), PREVIEW_CAP + 1, "the cap plus one ellipsis");
        assert!(long.ends_with('…'));
    }

    #[test]
    fn environment_names_are_read_from_what_a_person_typed() {
        assert_eq!(
            AgentSpec::names(" ANTHROPIC_API_KEY, GH_TOKEN ;HOME\n"),
            vec!["ANTHROPIC_API_KEY".to_string(), "GH_TOKEN".to_string(), "HOME".to_string()]
        );
        assert!(AgentSpec::names("  ").is_empty());
    }

    #[test]
    fn a_spec_carries_its_arguments_and_the_names_it_inherits() {
        let spec = AgentSpec::silk()
            .arg("--flag")
            .env("NO_COLOR", "1")
            .passthrough(["PATH", "SILK_ACP_TEST_MISSING_VARIABLE"]);
        assert_eq!(spec.command_line(), "silk-cli acp --flag");
        let config = spec.config();
        assert_eq!(config.command(), Path::new("silk-cli"));
        assert_eq!(config.arguments(), ["acp", "--flag"]);
        assert_eq!(config.environment().get("NO_COLOR").map(String::as_str), Some("1"));
        assert!(
            !config.environment().contains_key("SILK_ACP_TEST_MISSING_VARIABLE"),
            "a name this process does not have is left unset, not emptied"
        );
        assert!(!spec.is_empty());
        assert!(AgentSpec::default().is_empty());
    }

    #[test]
    fn a_collector_keeps_every_update_in_order() {
        let collector = Collector::new();
        assert!(collector.is_empty());
        let chunk = SessionUpdate::AgentMessageChunk(agent_client_protocol::v1::schema::ContentChunk::new(
            ContentBlock::from("hello".to_string()),
        ));
        collector.update("s1", &chunk);
        collector.update("s1", &chunk);
        assert_eq!(collector.len(), 2);
        let json = collector.take();
        assert_eq!(json[0]["sessionUpdate"], "agent_message_chunk");
        assert_eq!(json[0]["content"]["text"], "hello");
        assert!(collector.is_empty(), "take empties the collector");
    }

    #[test]
    fn a_session_directory_must_exist_and_be_absolute() {
        let dir = tempfile::tempdir().unwrap();
        let resolved = session_dir(dir.path()).unwrap();
        assert!(resolved.is_absolute());
        let missing = dir.path().join("nothing here");
        let error = session_dir(&missing).unwrap_err();
        assert!(error.message.contains("is not a directory"), "{error}");
    }

    #[test]
    fn connecting_with_no_command_says_so() {
        let error = futures::executor::block_on(AcpClient::connect(AgentSpec::default())).unwrap_err();
        assert_eq!(error.message, "an external ACP agent needs a command to launch");
    }
}
