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
//! | `initialize` | [`AcpClient::connect`], once per child; announces `session.cursors` and remembers `session.fork` |
//! | `session/new {cwd}` | [`AcpClient::open_session`] — [`AcpClient::new_session`] answers with just the id |
//! | `session/load {cwd}` | [`AcpClient::load_session`], replaying the old turns into the sink |
//! | `session/prompt` | [`AcpClient::prompt`] — one turn, streamed to an [`UpdateSink`] |
//! | `session/set_mode` | [`AcpClient::set_mode`], by `session/set_mode` or the mode's config option |
//! | `session/set_config_option` | [`AcpClient::set_choice`], for the model, effort and other select options |
//! | `session/fork` | [`AcpClient::fork_session`], for the whole session or before a cursor |
//! | `session/update` | [`UpdateSink::update`], one call per notification; choices are also remembered, and [`usage_of`] and [`cursor_of`] read usage and cursors |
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

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    CancelNotification, ClientCapabilities, ClientSessionCapabilities, ContentBlock, CursorId, EnvVariable,
    ForkSessionRequest, ImageContent, InitializeRequest, LoadSessionRequest, McpServer, McpServerStdio,
    NewSessionRequest, PermissionOption, PermissionOptionKind, PromptRequest, RequestPermissionOutcome,
    RequestPermissionRequest, RequestPermissionResponse, SelectedPermissionOutcome, SessionConfigKind,
    SessionConfigOption, SessionConfigOptionCategory, SessionConfigOptionValue, SessionConfigSelectOption,
    SessionConfigSelectOptions, SessionCursorsCapabilities, SessionModeState, SessionNotification,
    SetSessionConfigOptionRequest, SetSessionModeRequest, ToolKind,
};
use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::{AcpAgent, AcpAgentConfig, Agent, Client};
use base64::Engine as _;
use serde_json::Value as J;
use silk_core::toolbox::{Floor, Risk};
use silk_core::{Answerer, Decision, DecisionRequest, DecisionScope, RunControl};
use tokio::sync::{mpsc, oneshot, watch};

use crate::ALLOW_RUN;

/// The turn endings ACP names. Re-exported because [`Turn::stop_reason`] is one
/// of them: a caller reads a `Turn` without depending on the schema crate.
pub use agent_client_protocol::v1::schema::StopReason;

/// What an [`UpdateSink`] receives, for the crates that write one.
pub use agent_client_protocol::v1::schema::SessionUpdate;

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
        let mut config = AcpAgentConfig::new(program(&self.command)).args(self.args.clone());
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

    /// The arguments in text a person typed: whitespace separates them, and
    /// text between double quotes is one argument with the quotes removed, so
    /// `--file "C:/My Files/a.js" ""` is three arguments, the last one empty.
    /// A backslash is an ordinary character; an unclosed quote runs to the end.
    pub fn split_args(text: &str) -> Vec<String> {
        let mut args = Vec::new();
        let mut current = String::new();
        let mut quoted = false;
        // Whether the argument being built has begun: an empty quoted string
        // is still an argument.
        let mut started = false;
        for c in text.chars() {
            match c {
                '"' => {
                    quoted = !quoted;
                    started = true;
                }
                c if quoted || !c.is_whitespace() => {
                    current.push(c);
                    started = true;
                }
                _ => {
                    if started {
                        args.push(std::mem::take(&mut current));
                        started = false;
                    }
                }
            }
        }
        if started {
            args.push(current);
        }
        args
    }
}

/// A local stdio MCP server an ACP session is told to start.
///
/// The environment is part of the ACP message so the agent passes it to the
/// child; its values are never printed by this type's `Debug`.
#[derive(Clone, PartialEq, Eq)]
pub struct McpStdioServer {
    pub name: String,
    pub command: PathBuf,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
}

impl McpStdioServer {
    pub fn new(name: impl Into<String>, command: impl Into<PathBuf>) -> Self {
        McpStdioServer { name: name.into(), command: command.into(), args: Vec::new(), env: BTreeMap::new() }
    }

    #[must_use]
    pub fn arg(mut self, arg: impl Into<String>) -> Self {
        self.args.push(arg.into());
        self
    }

    #[must_use]
    pub fn env(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(name.into(), value.into());
        self
    }

    fn to_acp(&self) -> McpServer {
        McpServer::Stdio(
            McpServerStdio::new(self.name.clone(), self.command.clone()).args(self.args.clone()).env(
                self.env.iter().map(|(name, value)| EnvVariable::new(name.clone(), value.clone())).collect(),
            ),
        )
    }
}

impl std::fmt::Debug for McpStdioServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpStdioServer")
            .field("name", &self.name)
            .field("command", &self.command)
            .field("args", &self.args)
            .field("env", &self.env.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// The command to launch. On Windows a bare name — no directory part, no
/// extension — is resolved through `PATH` with the extensions
/// `std::process::Command` does not try, so `npx` finds `npx.cmd`. Anything
/// else, and every command on other systems, is returned unchanged.
fn program(command: &Path) -> PathBuf {
    if cfg!(windows) && command.components().count() == 1 && command.extension().is_none() {
        let folders: Vec<PathBuf> =
            std::env::var_os("PATH").map(|path| std::env::split_paths(&path).collect()).unwrap_or_default();
        if let Some(found) = search_program(&folders, command) {
            return found;
        }
    }
    command.to_path_buf()
}

/// The first `folder/command` with an extension of `.exe`, `.cmd`, `.bat` — in
/// that order, folders in `PATH` order — that exists. Takes the folders as an
/// argument and is compiled on every system so the search is testable
/// everywhere; only [`program`] acts on the answer, on Windows.
fn search_program(folders: &[PathBuf], command: &Path) -> Option<PathBuf> {
    for folder in folders {
        for extension in ["exe", "cmd", "bat"] {
            let candidate = folder.join(command).with_extension(extension);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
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

/// A picture that goes with a prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub mime: String,
    pub bytes: Vec<u8>,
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
    /// The run this prompt's questions belong to, when the caller names one;
    /// the session id is used when it is `None`.
    pub run_id: Option<String>,
    /// The pictures that go with the text.
    pub pictures: Vec<Picture>,
}

impl<'a> Prompt<'a> {
    pub fn new(session: &'a str, text: &'a str, answers: Arc<dyn Answerer>) -> Self {
        Prompt {
            session,
            text,
            answers,
            sink: discarding(),
            timeout: None,
            run_id: None,
            pictures: Vec::new(),
        }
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

    #[must_use]
    pub fn run_id(mut self, id: impl Into<String>) -> Self {
        self.run_id = Some(id.into());
        self
    }

    #[must_use]
    pub fn pictures(mut self, pictures: Vec<Picture>) -> Self {
        self.pictures = pictures;
        self
    }
}

/// A mode an agent offers for a session, such as Claude Code's "Manual".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModeInfo {
    pub id: String,
    pub name: String,
}

/// One value of a [`Choice`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChoiceValue {
    pub value: String,
    pub name: String,
    pub note: Option<String>,
}

/// Something the agent lets a person pick for a session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    /// The agent's id for it, what `set_choice` takes.
    pub id: String,
    pub name: String,
    pub kind: ChoiceKind,
    pub value: String,
    pub values: Vec<ChoiceValue>,
}

/// The kind of a [`Choice`], from its config option category.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChoiceKind {
    Model,
    Effort,
    Other,
}

/// A new session, with the modes and choices the agent offers for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenedSession {
    pub id: String,
    pub modes: Vec<ModeInfo>,
    /// The mode it starts in.
    pub mode: Option<String>,
    pub choices: Vec<Choice>,
}

/// How full the session is, from a `usage_update`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    pub used: u64,
    pub size: Option<u64>,
}

/// The usage *update* tells, when it is one. A zero size means the agent does
/// not know the context window's size.
pub fn usage_of(update: &SessionUpdate) -> Option<Usage> {
    match update {
        SessionUpdate::UsageUpdate(update) => {
            Some(Usage { used: update.used, size: (update.size != 0).then_some(update.size) })
        }
        _ => None,
    }
}

/// The cursor *update* tells, when it is one and currently permits forking.
pub fn cursor_of(update: &SessionUpdate) -> Option<String> {
    let SessionUpdate::CursorUpdate(update) = update else {
        return None;
    };
    let capabilities = update.capabilities.value()?;
    capabilities.fork.as_ref()?;
    Some(update.cursor_id.0.to_string())
}

/// How a session's mode is set: the request the agent answers.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ModeRoute {
    /// `session/set_mode`: the agent sent its modes in `session/new`.
    Modes,
    /// `session/set_config_option`: the agent offered the modes as a config
    /// option, under this option's id.
    ConfigOption(String),
}

/// The modes one session offered and how a later `set_mode` reaches them.
struct SessionModes {
    route: ModeRoute,
    offered: Vec<String>,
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
    /// Tools the person allowed for the rest of this prompt (`AllowRun`);
    /// agents but Silk have no option for that, so the yes is kept here. The
    /// set dies with the prompt.
    run_allowed: Mutex<HashSet<String>>,
    text: Mutex<String>,
    updates: Mutex<usize>,
}

impl Live {
    fn new(
        answers: Arc<dyn Answerer>,
        sink: Arc<dyn UpdateSink>,
        session: &str,
        run_id: Option<String>,
    ) -> Self {
        Live {
            sink,
            answers,
            // The prompt's questions carry the caller's run id when it named
            // one, else the session id, as before.
            control: RunControl::new(run_id.unwrap_or_else(|| session.to_string())),
            run_allowed: Mutex::new(HashSet::new()),
            text: Mutex::new(String::new()),
            updates: Mutex::new(0),
        }
    }

    /// Whether the person allowed *tool* for the rest of this prompt.
    fn allowed_for_run(&self, tool: &str) -> bool {
        lock(&self.run_allowed).contains(tool)
    }

    /// Remember *tool* as allowed for the rest of this prompt.
    fn remember_for_run(&self, tool: String) {
        lock(&self.run_allowed).insert(tool);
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
    /// How each session's mode is set, remembered from its `session/new`
    /// answer: agents answer `session/set_mode` or only a config option.
    modes: Mutex<HashMap<String, SessionModes>>,
    /// The select config options each session last offered, including updates
    /// that arrive while no prompt is running.
    choices: Mutex<HashMap<String, Vec<Choice>>>,
    /// Whether the initialize answer advertised `session.fork`.
    can_fork: Mutex<bool>,
    /// Set by `AcpClient::close` so every clone of the handle stops the driver.
    closed: AtomicBool,
    stop: Arc<tokio::sync::Notify>,
}

impl Shared {
    fn request_stop(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.stop.notify_one();
    }

    fn is_stopped(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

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

    /// Remember the full select-option list an agent sent for *session*.
    fn remember_choices(&self, session: &str, options: &[SessionConfigOption]) -> Vec<Choice> {
        let choices = choices_of(options);
        lock(&self.choices).insert(session.to_string(), choices.clone());
        choices
    }

    /// One `session/update`, to the sink of the turn that sent it. Config
    /// options are remembered even when no turn is running.
    fn received(&self, notification: &SessionNotification) {
        let session = notification.session_id.0.to_string();
        if let SessionUpdate::ConfigOptionUpdate(update) = &notification.update {
            self.remember_choices(&session, &update.config_options);
        }
        if let Some(live) = self.live(&session) {
            live.push(&session, &notification.update);
        }
    }
}

/// One command from the handle to the driver.
enum Command {
    New {
        cwd: PathBuf,
        mcp: Vec<McpServer>,
        reply: Reply<OpenedSession>,
    },
    Load {
        session: String,
        cwd: PathBuf,
        mcp: Vec<McpServer>,
        reply: Reply<OpenedSession>,
    },
    Fork {
        session: String,
        cursor: Option<String>,
        cwd: PathBuf,
        mcp: Vec<McpServer>,
        reply: Reply<OpenedSession>,
    },
    Prompt {
        prompt: Ask,
        cancel: watch::Receiver<bool>,
        reply: Reply<Turn>,
    },
    SetMode {
        session: String,
        mode: String,
        route: ModeRoute,
        reply: Reply<()>,
    },
    SetChoice {
        session: String,
        id: String,
        value: String,
        reply: Reply<Vec<Choice>>,
    },
}

/// The prompt part of a [`Command::Prompt`], owned by the driver.
struct Ask {
    session: String,
    text: String,
    answers: Arc<dyn Answerer>,
    sink: Arc<dyn UpdateSink>,
    run_id: Option<String>,
    pictures: Vec<Picture>,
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

/// How a question's reason begins. Who knows the agent's name can put it here.
pub const ASKS: &str = "an external ACP agent asks";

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
    let reason = if title.trim().is_empty() { ASKS.to_string() } else { format!("{ASKS}: {title}") };
    let floor = floor_of(fields.kind);
    DecisionRequest {
        id: DecisionScope::next_id(),
        run_id: run_id.to_string(),
        chain: Vec::new(),
        tool: tool_name(request),
        call_id: request.tool_call.tool_call_id.0.to_string(),
        args_preview: preview,
        floor,
        risk: Risk::from_floor(floor),
        reason,
    }
}

/// The option a Silk decision answers an external agent with, chosen from the
/// options the agent offered: an agent refuses an id it did not offer, so
/// Silk's own ids are never sent to another agent. An allow with no allow
/// option offered, and a deny with no reject option offered, is `Cancelled`.
/// An option is picked by its kind, never by position or name text, and an
/// allow once or for the run is never answered with an `AllowAlways` option.
pub fn outcome(decision: &Decision, options: &[PermissionOption]) -> RequestPermissionOutcome {
    let of_kind = |kind: PermissionOptionKind| options.iter().find(|option| option.kind == kind);
    let allow_once = || of_kind(PermissionOptionKind::AllowOnce);
    let selected = |option: &PermissionOption| {
        RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(option.option_id.clone()))
    };
    let option = match decision {
        Decision::AllowOnce => allow_once(),
        // `AllowRun` is Silk's own notion: the option whose id is exactly
        // `allow_run` when the agent offered it (Silk's own server), else the
        // once answer — the run's memory in `bridge` keeps the person's yes.
        Decision::AllowRun => {
            options.iter().find(|option| &*option.option_id.0 == ALLOW_RUN).or_else(allow_once)
        }
        Decision::AllowAlways => of_kind(PermissionOptionKind::AllowAlways).or_else(allow_once),
        Decision::Deny { .. } => {
            of_kind(PermissionOptionKind::RejectOnce).or_else(|| of_kind(PermissionOptionKind::RejectAlways))
        }
    };
    option.map_or(RequestPermissionOutcome::Cancelled, selected)
}

/// Ask Silk's answerer, and answer the external agent with what it said.
async fn bridge(live: Arc<Live>, request: &RequestPermissionRequest) -> RequestPermissionOutcome {
    let tool = tool_name(request);
    // The name may be a word of a title the agent wrote, so the kind counts
    // too: a yes to an edit never lets a command through.
    let remembered = format!("{} {tool}", kind_name(request.tool_call.fields.kind));
    // A tool the person allowed for this prompt is not asked again; an
    // unnamed call is never remembered, so it is always asked.
    if tool != UNNAMED_TOOL && live.allowed_for_run(&remembered) {
        return outcome(&Decision::AllowOnce, &request.options);
    }
    let asked = decision_request(request, live.control.label());
    let scope = DecisionScope::new(live.answers.clone());
    let decision = scope.ask(&asked, &live.control).await;
    let answered = outcome(&decision, &request.options);
    // The person's `AllowRun` yes is remembered here when the agent could be
    // answered with an allow at all.
    if decision == Decision::AllowRun
        && tool != UNNAMED_TOOL
        && matches!(answered, RequestPermissionOutcome::Selected(_))
    {
        live.remember_for_run(remembered);
    }
    answered
}

/// The values of a select config option, grouped or flat.
fn select_values(options: &SessionConfigSelectOptions) -> Vec<ChoiceValue> {
    let value = |option: &SessionConfigSelectOption| ChoiceValue {
        value: option.value.0.to_string(),
        name: option.name.clone(),
        note: option.description.clone(),
    };
    match options {
        SessionConfigSelectOptions::Ungrouped(values) => values.iter().map(value).collect(),
        SessionConfigSelectOptions::Grouped(groups) => {
            groups.iter().flat_map(|group| group.options.iter()).map(value).collect()
        }
        // `SessionConfigSelectOptions` is non-exhaustive: a shape a later ACP
        // adds offers no values here rather than ones guessed at.
        _ => Vec::new(),
    }
}

/// The select config options a person can pick, excluding the mode option,
/// which has its own [`ModeInfo`] API.
fn choices_of(options: &[SessionConfigOption]) -> Vec<Choice> {
    options
        .iter()
        .filter_map(|option| {
            let kind = match option.category.as_ref() {
                Some(SessionConfigOptionCategory::Mode) => return None,
                Some(SessionConfigOptionCategory::Model) => ChoiceKind::Model,
                Some(SessionConfigOptionCategory::ThoughtLevel) => ChoiceKind::Effort,
                _ => ChoiceKind::Other,
            };
            let SessionConfigKind::Select(select) = &option.kind else {
                return None;
            };
            Some(Choice {
                id: option.id.0.to_string(),
                name: option.name.clone(),
                kind,
                value: select.current_value.0.to_string(),
                values: select_values(&select.options),
            })
        })
        .collect()
}

/// The modes a `session/new` answer offers, the one it starts in, and how a
/// later `set_mode` reaches them. The answer's `modes` win; when it has none,
/// the mode category's select config option answers instead (OpenCode sends
/// only that), its values flattened out of any groups.
fn offered_modes(
    state: Option<&SessionModeState>,
    options: Option<&[SessionConfigOption]>,
) -> (Vec<ModeInfo>, Option<String>, Option<ModeRoute>) {
    if let Some(state) = state {
        let modes = state
            .available_modes
            .iter()
            .map(|mode| ModeInfo { id: mode.id.0.to_string(), name: mode.name.clone() })
            .collect();
        return (modes, Some(state.current_mode_id.0.to_string()), Some(ModeRoute::Modes));
    }
    for option in options.into_iter().flatten() {
        if option.category != Some(SessionConfigOptionCategory::Mode) {
            continue;
        }
        let SessionConfigKind::Select(select) = &option.kind else {
            continue;
        };
        let modes = select_values(&select.options)
            .into_iter()
            .map(|value| ModeInfo { id: value.value, name: value.name })
            .collect();
        let current = select.current_value.0.to_string();
        let route = ModeRoute::ConfigOption(option.id.0.to_string());
        return (modes, Some(current), Some(route));
    }
    (Vec::new(), None, None)
}

/// A session answer as an [`OpenedSession`], remembering in the shared state
/// how that session's modes are set and the choices it last offered.
fn opened(
    shared: &Shared,
    id: String,
    state: Option<&SessionModeState>,
    options: Option<&[SessionConfigOption]>,
) -> OpenedSession {
    let (modes, mode, route) = offered_modes(state, options);
    if let Some(route) = route {
        let offered = modes.iter().map(|mode| mode.id.clone()).collect();
        lock(&shared.modes).insert(id.clone(), SessionModes { route, offered });
    }
    let choices = shared.remember_choices(&id, options.unwrap_or_default());
    OpenedSession { id, modes, mode, choices }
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
        Command::New { cwd, mcp, reply } => {
            let request = NewSessionRequest::new(cwd).mcp_servers(mcp);
            let asked = cx.send_request(request).block_task().await;
            let answer = asked
                .map(|response| {
                    let id = response.session_id.0.to_string();
                    opened(shared, id, response.modes.as_ref(), response.config_options.as_deref())
                })
                .map_err(|error| failed("session/new", error));
            let _ = reply.send(answer);
        }
        Command::Load { session, cwd, mcp, reply } => {
            let request = LoadSessionRequest::new(session.clone(), cwd).mcp_servers(mcp);
            let asked = cx.send_request(request).block_task().await;
            let answer = asked
                .map(|response| {
                    opened(shared, session, response.modes.as_ref(), response.config_options.as_deref())
                })
                .map_err(|error| failed("session/load", error));
            let _ = reply.send(answer);
        }
        Command::Fork { session, cursor, cwd, mcp, reply } => {
            let request = ForkSessionRequest::new(session, cwd).mcp_servers(mcp);
            let request = match cursor {
                Some(cursor) => request.cursor_id(CursorId::new(cursor)),
                None => request,
            };
            let asked = cx.send_request(request).block_task().await;
            let answer = asked
                .map(|response| {
                    let id = response.session_id.0.to_string();
                    opened(shared, id, response.modes.as_ref(), response.config_options.as_deref())
                })
                .map_err(|error| failed("session/fork", error));
            let _ = reply.send(answer);
        }
        Command::SetMode { session, mode, route, reply } => {
            let answer = match route {
                ModeRoute::Modes => cx
                    .send_request(SetSessionModeRequest::new(session, mode))
                    .block_task()
                    .await
                    .map(|_| ())
                    .map_err(|error| failed("session/set_mode", error)),
                ModeRoute::ConfigOption(id) => {
                    let asked = cx
                        .send_request(SetSessionConfigOptionRequest::new(
                            session.clone(),
                            id,
                            SessionConfigOptionValue::value_id(mode),
                        ))
                        .block_task()
                        .await;
                    asked
                        .map(|response| {
                            shared.remember_choices(&session, &response.config_options);
                        })
                        .map_err(|error| failed("session/set_config_option", error))
                }
            };
            let _ = reply.send(answer);
        }
        Command::SetChoice { session, id, value, reply } => {
            let asked = cx
                .send_request(SetSessionConfigOptionRequest::new(
                    session.clone(),
                    id,
                    SessionConfigOptionValue::value_id(value),
                ))
                .block_task()
                .await;
            let answer = asked
                .map(|response| shared.remember_choices(&session, &response.config_options))
                .map_err(|error| failed("session/set_config_option", error));
            let _ = reply.send(answer);
        }
        Command::Prompt { prompt: ask, mut cancel, reply } => {
            let live = Arc::new(Live::new(ask.answers, ask.sink, &ask.session, ask.run_id));
            shared.attach(&ask.session, live.clone());
            let mut blocks = vec![ContentBlock::from(ask.text)];
            blocks.extend(ask.pictures.iter().map(|picture| {
                let data = base64::engine::general_purpose::STANDARD.encode(&picture.bytes);
                ContentBlock::Image(ImageContent::new(data, picture.mime.clone()))
            }));
            let request = PromptRequest::new(ask.session.clone(), blocks);
            let mut sending = std::pin::pin!(cx.send_request(request).block_task());
            // A cancel that arrived before the request did still answers this
            // turn: the switch is read before the first await, not after it.
            if *cancel.borrow_and_update() {
                let _ = cx.send_notification(CancelNotification::new(ask.session.clone()));
            }
            let stop = shared.stop.clone();
            let answered = loop {
                if shared.is_stopped() {
                    break None;
                }
                tokio::select! {
                    answered = sending.as_mut() => break Some(answered),
                    _ = stop.notified() => {
                        if shared.is_stopped() {
                            break None;
                        }
                    }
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
                Some(Ok(response)) => Ok(Turn {
                    session_id: ask.session,
                    stop_reason: response.stop_reason,
                    text: live.said(),
                    updates: live.count(),
                }),
                Some(Err(error)) => Err(failed("session/prompt", error)),
                // The handle closed while the turn was in flight; returning
                // from the driver lets the SDK shut its child down instead of
                // waiting on an answer that no one will read.
                None => Err(AcpError::new("the ACP connection was closed")),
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
                        None => {
                            outcome(&Decision::deny("no prompt is running in this session"), &request.options)
                        }
                    };
                    responder.respond(RequestPermissionResponse::new(answered))
                })
            },
            agent_client_protocol::on_receive_request!(),
        )
        .connect_with(AcpAgent::new(spec.config()), async move |cx: ConnectionTo<Agent>| {
            let capabilities = ClientCapabilities::new()
                .session(ClientSessionCapabilities::new().cursors(SessionCursorsCapabilities::new()));
            let initialize = InitializeRequest::new(ProtocolVersion::V1).client_capabilities(capabilities);
            match cx.send_request(initialize).block_task().await {
                Ok(response) => {
                    *lock(&served.can_fork) = response.agent_capabilities.session_capabilities.fork.is_some();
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
            let stop = served.stop.clone();
            loop {
                if served.is_stopped() {
                    break;
                }
                tokio::select! {
                    _ = stop.notified() => {
                        if served.is_stopped() {
                            break;
                        }
                    }
                    command = commands.recv() => match command {
                        Some(command) => serve(&cx, &served, command).await,
                        None => break,
                    },
                }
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
    /// The runtime the driver lives on, so a drop outside an async context can
    /// still let it settle its child instead of aborting it abruptly.
    runtime: Option<tokio::runtime::Handle>,
}

impl std::fmt::Debug for AcpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcpClient")
            .field("command", &self.spec.command_line())
            .field("connected", &self.commands.is_some())
            .finish_non_exhaustive()
    }
}

/// A program that has not answered yet. Dropping it, because the caller gave
/// up waiting, ends the driver and the program with it.
struct Starting(Option<tokio::task::JoinHandle<Result<(), AcpError>>>);

impl Drop for Starting {
    fn drop(&mut self) {
        if let Some(task) = &self.0 {
            task.abort();
        }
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
        let mut starting = Starting(Some(tokio::spawn(drive(spec.clone(), shared.clone(), inbox, ready))));
        let answered = started.await;
        let Some(task) = starting.0.take() else { return Err(gone()) };
        match answered {
            Ok(Ok(())) => Ok(AcpClient {
                spec,
                shared,
                commands: Some(commands),
                driver: Mutex::new(Some(task)),
                runtime: Some(tokio::runtime::Handle::current()),
            }),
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

    /// `session/new`: a fresh conversation in *cwd*, with the modes and choices
    /// the agent offers for it.
    pub async fn open_session(&self, cwd: impl AsRef<Path>) -> Result<OpenedSession, AcpError> {
        self.open_session_with_mcp(cwd, &[]).await
    }

    /// `session/new` with the local MCP servers the session should start.
    pub async fn open_session_with_mcp(
        &self,
        cwd: impl AsRef<Path>,
        mcp: &[McpStdioServer],
    ) -> Result<OpenedSession, AcpError> {
        let cwd = session_dir(cwd.as_ref())?;
        let (reply, answer) = oneshot::channel();
        self.send(Command::New { cwd, mcp: mcp.iter().map(McpStdioServer::to_acp).collect(), reply })?;
        answer.await.map_err(|_| gone())?
    }

    /// `session/new`: a fresh conversation in *cwd*, answered with its id.
    pub async fn new_session(&self, cwd: impl AsRef<Path>) -> Result<String, AcpError> {
        Ok(self.open_session(cwd).await?.id)
    }

    /// Set the session's mode: `session/set_mode` for an agent that sent its
    /// modes, or the mode's config option (`session/set_config_option`) for
    /// one that sent only that. A mode the agent did not offer is refused
    /// here, before anything is sent.
    pub async fn set_mode(&self, session: &str, mode: &str) -> Result<(), AcpError> {
        let route = {
            let modes = lock(&self.shared.modes);
            match modes.get(session) {
                Some(found) if found.offered.iter().any(|offered| offered == mode) => found.route.clone(),
                _ => return Err(AcpError::new(format!("the agent has no mode '{mode}'"))),
            }
        };
        let (reply, answer) = oneshot::channel();
        self.send(Command::SetMode { session: session.to_string(), mode: mode.to_string(), route, reply })?;
        answer.await.map_err(|_| gone())?
    }

    /// The choices of *session* as the agent last said them.
    pub fn choices(&self, session: &str) -> Vec<Choice> {
        lock(&self.shared.choices).get(session).cloned().unwrap_or_default()
    }

    /// Pick *value* for the choice *id*, answered with the choices afterwards.
    /// A value or an id the agent did not offer is refused here, before
    /// anything is sent.
    pub async fn set_choice(&self, session: &str, id: &str, value: &str) -> Result<Vec<Choice>, AcpError> {
        let choices = self.choices(session);
        let Some(choice) = choices.iter().find(|choice| choice.id == id) else {
            return Err(AcpError::new(format!("the agent has no choice '{id}'")));
        };
        if !choice.values.iter().any(|offered| offered.value == value) {
            return Err(AcpError::new(format!("the agent has no value '{value}' for choice '{id}'")));
        }
        let (reply, answer) = oneshot::channel();
        self.send(Command::SetChoice {
            session: session.to_string(),
            id: id.to_string(),
            value: value.to_string(),
            reply,
        })?;
        answer.await.map_err(|_| gone())?
    }

    /// `session/load`: reopen *session* in *cwd*. Its stored turns are replayed
    /// as updates, so they reach no sink: this handle has not been told of a
    /// running prompt yet. A caller that wants them calls `new_session`.
    pub async fn load_session(&self, session: &str, cwd: impl AsRef<Path>) -> Result<(), AcpError> {
        self.resume_session(session, cwd).await.map(|_| ())
    }

    /// `session/load`, answered with the modes and choices the agent offers.
    pub async fn resume_session(
        &self,
        session: &str,
        cwd: impl AsRef<Path>,
    ) -> Result<OpenedSession, AcpError> {
        self.resume_session_with_mcp(session, cwd, &[]).await
    }

    /// `session/load` with the local MCP servers the session should start.
    pub async fn resume_session_with_mcp(
        &self,
        session: &str,
        cwd: impl AsRef<Path>,
        mcp: &[McpStdioServer],
    ) -> Result<OpenedSession, AcpError> {
        let cwd = session_dir(cwd.as_ref())?;
        let (reply, answer) = oneshot::channel();
        self.send(Command::Load {
            session: session.to_string(),
            cwd,
            mcp: mcp.iter().map(McpStdioServer::to_acp).collect(),
            reply,
        })?;
        answer.await.map_err(|_| gone())?
    }

    /// Whether the agent said it can copy a session with `session/fork`.
    pub fn can_fork(&self) -> bool {
        *lock(&self.shared.can_fork)
    }

    /// `session/fork`: a new session that remembers *session*, either all of
    /// it or what came before *cursor*.
    pub async fn fork_session(
        &self,
        session: &str,
        cursor: Option<&str>,
        cwd: impl AsRef<Path>,
    ) -> Result<OpenedSession, AcpError> {
        self.fork_session_with_mcp(session, cursor, cwd, &[]).await
    }

    /// `session/fork` with the local MCP servers the new session should start.
    pub async fn fork_session_with_mcp(
        &self,
        session: &str,
        cursor: Option<&str>,
        cwd: impl AsRef<Path>,
        mcp: &[McpStdioServer],
    ) -> Result<OpenedSession, AcpError> {
        let cwd = session_dir(cwd.as_ref())?;
        if !self.can_fork() {
            return Err(AcpError::new("the agent does not support 'session/fork'"));
        }
        let (reply, answer) = oneshot::channel();
        self.send(Command::Fork {
            session: session.to_string(),
            cursor: cursor.map(str::to_string),
            cwd,
            mcp: mcp.iter().map(McpStdioServer::to_acp).collect(),
            reply,
        })?;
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
            run_id: prompt.run_id,
            pictures: prompt.pictures,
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

    /// Whether this client is still connected: not shut down, and its program
    /// has not gone away.
    pub fn is_connected(&self) -> bool {
        !self.shared.is_stopped() && self.commands.as_ref().is_some_and(|commands| !commands.is_closed())
    }

    /// Close the connection and the child with it, and report how it ended.
    ///
    /// Unlike dropping a handle, this works through the shared state and waits
    /// for the driver, so the child is gone even when another `Arc` clone of
    /// this client still exists. A turn still running is interrupted rather
    /// than waited for; if the driver does not settle, it is aborted and the
    /// SDK kills the child.
    pub async fn close(&self) -> Result<(), AcpError> {
        self.shared.request_stop();
        let driver = self.driver.lock().unwrap_or_else(|error| error.into_inner()).take();
        let Some(mut task) = driver else { return Ok(()) };
        match tokio::time::timeout(CLOSE_WAIT, &mut task).await {
            Ok(Ok(ended)) => ended,
            Ok(Err(error)) => Err(AcpError::new(format!("the ACP driver stopped: {error}"))),
            Err(_) => {
                task.abort();
                let _ = task.await;
                Err(AcpError::new("the ACP driver did not close in time and was terminated"))
            }
        }
    }

    /// Close the connection and the child with it, and report how it ended.
    ///
    /// Dropping the client does the same thing without waiting; this is for a
    /// caller that has to know the child is gone before it returns.
    pub async fn shutdown(self) -> Result<(), AcpError> {
        self.close().await
    }

    fn send(&self, command: Command) -> Result<(), AcpError> {
        if self.shared.is_stopped() {
            return Err(AcpError::new("the client was shut down"));
        }
        let Some(commands) = &self.commands else {
            return Err(AcpError::new("the client was shut down"));
        };
        commands.send(command).map_err(|_| gone())
    }
}

/// How long a closing driver gets to end its child gracefully before the task
/// is aborted and the SDK kills it.
const CLOSE_WAIT: Duration = Duration::from_secs(5);

/// End a driver task left by a dropped last handle: let it stop its child
/// gracefully, then abort it so an unresponsive prompt cannot keep either the
/// task or the child alive.
async fn settle_driver(mut task: tokio::task::JoinHandle<Result<(), AcpError>>) {
    if tokio::time::timeout(CLOSE_WAIT, &mut task).await.is_err() {
        task.abort();
        let _ = task.await;
    }
}

impl Drop for AcpClient {
    fn drop(&mut self) {
        self.shared.request_stop();
        let driver = self.driver.lock().unwrap_or_else(|error| error.into_inner()).take();
        let Some(task) = driver else { return };
        match self.runtime.clone().or_else(|| tokio::runtime::Handle::try_current().ok()) {
            Some(handle) => {
                handle.spawn(settle_driver(task));
            }
            None => task.abort(),
        }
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
    use crate::{ALLOW_ALWAYS, ALLOW_ONCE, REJECT};
    use agent_client_protocol::v1::schema::{
        ConfigOptionUpdate, NewSessionResponse, SessionConfigSelectGroup, SessionId, SessionMode,
        ToolCallUpdate, ToolCallUpdateFields,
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
        assert_eq!(decision.risk, Risk::Medium, "the question carries the floor's risk");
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
        let options = crate::permission_options();
        let selected = |decision: Decision| match outcome(&decision, &options) {
            RequestPermissionOutcome::Selected(selected) => selected.option_id.0.to_string(),
            other => panic!("a decision is an option, got {other:?}"),
        };
        assert_eq!(selected(Decision::AllowOnce), ALLOW_ONCE, "the first allow-once, not allow_run");
        assert_eq!(selected(Decision::AllowRun), ALLOW_RUN);
        assert_eq!(selected(Decision::AllowAlways), ALLOW_ALWAYS);
        assert_eq!(selected(Decision::deny("no")), REJECT);
    }

    /// Claude Code's options: ids Silk does not use, so the answer must be
    /// one of these or the agent refuses it.
    fn claude_options() -> Vec<PermissionOption> {
        vec![
            PermissionOption::new("allow-once", "Allow once", PermissionOptionKind::AllowOnce),
            PermissionOption::new(
                "allow-with-updates",
                "Allow with updates",
                PermissionOptionKind::AllowAlways,
            ),
            PermissionOption::new("reject", "Reject", PermissionOptionKind::RejectOnce),
        ]
    }

    /// OpenCode's options.
    fn opencode_options() -> Vec<PermissionOption> {
        vec![
            PermissionOption::new("once", "Once", PermissionOptionKind::AllowOnce),
            PermissionOption::new("always", "Always", PermissionOptionKind::AllowAlways),
            PermissionOption::new("reject", "Reject", PermissionOptionKind::RejectOnce),
        ]
    }

    fn selected_id(decision: Decision, options: &[PermissionOption]) -> String {
        match outcome(&decision, options) {
            RequestPermissionOutcome::Selected(selected) => selected.option_id.0.to_string(),
            other => panic!("expected a selected option, got {other:?}"),
        }
    }

    #[test]
    fn an_answer_uses_the_options_the_agent_offered() {
        let claude = claude_options();
        assert_eq!(selected_id(Decision::AllowOnce, &claude), "allow-once");
        assert_eq!(
            selected_id(Decision::AllowRun, &claude),
            "allow-once",
            "no allow_run id was offered: the once option, never the always one"
        );
        assert_eq!(selected_id(Decision::AllowAlways, &claude), "allow-with-updates");
        assert_eq!(selected_id(Decision::deny("no"), &claude), "reject");

        let opencode = opencode_options();
        assert_eq!(selected_id(Decision::AllowOnce, &opencode), "once");
        assert_eq!(selected_id(Decision::AllowRun, &opencode), "once");
        assert_eq!(selected_id(Decision::AllowAlways, &opencode), "always");
        assert_eq!(selected_id(Decision::deny("no"), &opencode), "reject");

        // Silk's own server offers two allow-once options; the first is the
        // plain once, and allow_run is picked by its exact id.
        let silk = crate::permission_options();
        assert_eq!(selected_id(Decision::AllowOnce, &silk), ALLOW_ONCE);
        assert_eq!(selected_id(Decision::AllowRun, &silk), ALLOW_RUN);
        assert_eq!(selected_id(Decision::AllowAlways, &silk), ALLOW_ALWAYS);
        assert_eq!(selected_id(Decision::deny("no"), &silk), REJECT);
    }

    #[test]
    fn an_answer_without_a_matching_option_is_cancelled() {
        let none: Vec<PermissionOption> = Vec::new();
        for decision in [Decision::AllowOnce, Decision::AllowRun, Decision::AllowAlways, Decision::deny("no")]
        {
            assert_eq!(outcome(&decision, &none), RequestPermissionOutcome::Cancelled, "{decision:?}");
        }
        // An allow with no allow option offered is cancelled, never answered
        // with a reject or with an always option.
        let rejects = vec![PermissionOption::new("reject", "Reject", PermissionOptionKind::RejectOnce)];
        assert_eq!(outcome(&Decision::AllowOnce, &rejects), RequestPermissionOutcome::Cancelled);
        assert_eq!(outcome(&Decision::AllowRun, &rejects), RequestPermissionOutcome::Cancelled);
        assert_eq!(outcome(&Decision::AllowAlways, &rejects), RequestPermissionOutcome::Cancelled);
        let always = vec![PermissionOption::new("always", "Always", PermissionOptionKind::AllowAlways)];
        assert_eq!(outcome(&Decision::AllowOnce, &always), RequestPermissionOutcome::Cancelled);
        assert_eq!(outcome(&Decision::AllowRun, &always), RequestPermissionOutcome::Cancelled);
        // A deny with no reject option offered is cancelled; a reject-always
        // is taken when that is all the agent offered.
        let allows = vec![PermissionOption::new("once", "Once", PermissionOptionKind::AllowOnce)];
        assert_eq!(outcome(&Decision::deny("no"), &allows), RequestPermissionOutcome::Cancelled);
        let reject_always =
            vec![PermissionOption::new("reject", "Reject", PermissionOptionKind::RejectAlways)];
        assert_eq!(selected_id(Decision::deny("no"), &reject_always), "reject");
        // An allow-always falls back to a once option when no always was offered.
        assert_eq!(selected_id(Decision::AllowAlways, &allows), "once");
    }

    /// An answerer that says one thing and records what it was asked.
    struct CountingAnswers {
        decision: Decision,
        asked: Mutex<Vec<DecisionRequest>>,
    }

    #[async_trait::async_trait]
    impl Answerer for CountingAnswers {
        async fn answer(&self, request: &DecisionRequest) -> Decision {
            lock(&self.asked).push(request.clone());
            self.decision.clone()
        }

        fn actor(&self) -> String {
            "client-test".into()
        }
    }

    fn counting(decision: Decision) -> Arc<CountingAnswers> {
        Arc::new(CountingAnswers { decision, asked: Mutex::new(Vec::new()) })
    }

    #[test]
    fn an_allow_for_the_run_is_asked_once_per_tool() {
        let answers = counting(Decision::AllowRun);
        let live = Arc::new(Live::new(answers.clone(), discarding(), "s1", None));
        let options = crate::permission_options();
        let call = |name: &str, id: &str| {
            RequestPermissionRequest::new(
                SessionId::new("s1"),
                ToolCallUpdate::new(id.to_string(), ToolCallUpdateFields::new().name(name)),
                options.clone(),
            )
        };
        let unnamed = || {
            RequestPermissionRequest::new(
                SessionId::new("s1"),
                ToolCallUpdate::new("c9", ToolCallUpdateFields::new()),
                options.clone(),
            )
        };
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        runtime.block_on(async {
            // The first call is asked, and the yes is remembered for the prompt.
            let first = bridge(live.clone(), &call("write_file", "c1")).await;
            assert_eq!(first, RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(ALLOW_RUN)));
            // The second call of the same tool is answered once, without asking.
            let second = bridge(live.clone(), &call("write_file", "c2")).await;
            assert_eq!(
                second,
                RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(ALLOW_ONCE))
            );
            // Another tool is still asked.
            bridge(live.clone(), &call("read_file", "c3")).await;
            // An unnamed call is never remembered: it is asked every time.
            bridge(live.clone(), &unnamed()).await;
            bridge(live.clone(), &unnamed()).await;
        });
        let asked = lock(&answers.asked);
        assert_eq!(asked.len(), 4, "write_file once, read_file once, unnamed twice: {asked:?}");
        assert_eq!(asked[0].tool, "write_file");
        assert_eq!(asked[1].tool, "read_file");
        assert_eq!(asked[2].tool, UNNAMED_TOOL);
        assert_eq!(asked[3].tool, UNNAMED_TOOL);
    }

    #[test]
    fn a_prompt_can_name_the_run_its_questions_belong_to() {
        let answers = counting(Decision::AllowOnce);
        let named = Live::new(answers.clone(), discarding(), "s1", Some("run-7".to_string()));
        assert_eq!(named.control.label(), "run-7");
        let unnamed = Live::new(answers.clone(), discarding(), "s1", None);
        assert_eq!(unnamed.control.label(), "s1", "the session id when no run is named");
        let prompt = Prompt::new("s1", "text", answers).run_id("run-9");
        assert_eq!(prompt.run_id.as_deref(), Some("run-9"));
        let plain = Prompt::new("s1", "text", counting(Decision::AllowOnce));
        assert_eq!(plain.run_id, None);
    }

    #[test]
    fn modes_come_from_the_answer_or_its_mode_config_option() {
        // An agent that sent `modes` (Claude Code).
        let response = NewSessionResponse::new("s1").modes(SessionModeState::new(
            "manual",
            vec![SessionMode::new("manual", "Manual"), SessionMode::new("auto", "Auto")],
        ));
        let (modes, current, route) =
            offered_modes(response.modes.as_ref(), response.config_options.as_deref());
        assert_eq!(
            modes,
            vec![
                ModeInfo { id: "manual".to_string(), name: "Manual".to_string() },
                ModeInfo { id: "auto".to_string(), name: "Auto".to_string() },
            ]
        );
        assert_eq!(current.as_deref(), Some("manual"));
        assert_eq!(route, Some(ModeRoute::Modes));

        // An agent that sent only a config option (OpenCode), its grouped
        // values flattened into the modes.
        let option = SessionConfigOption::select(
            "mode",
            "Mode",
            "build",
            vec![SessionConfigSelectGroup::new(
                "modes",
                "Modes",
                vec![
                    SessionConfigSelectOption::new("build", "Build"),
                    SessionConfigSelectOption::new("plan", "Plan"),
                ],
            )],
        )
        .category(SessionConfigOptionCategory::Mode);
        let response = NewSessionResponse::new("s2").config_options(vec![option]);
        let (modes, current, route) =
            offered_modes(response.modes.as_ref(), response.config_options.as_deref());
        assert_eq!(
            modes,
            vec![
                ModeInfo { id: "build".to_string(), name: "Build".to_string() },
                ModeInfo { id: "plan".to_string(), name: "Plan".to_string() },
            ]
        );
        assert_eq!(current.as_deref(), Some("build"));
        assert_eq!(route, Some(ModeRoute::ConfigOption("mode".to_string())));

        // An agent that offered no modes at all.
        assert_eq!(offered_modes(None, None), (Vec::new(), None, None));
    }

    /// Select options in the shapes Claude Code and OpenCode send: grouped
    /// and flat values, a mode, and an option with no category.
    fn real_options() -> Vec<SessionConfigOption> {
        serde_json::from_value(serde_json::json!([
            {
                "id": "model",
                "name": "Model",
                "category": "model",
                "type": "select",
                "currentValue": "sonnet",
                "options": [{
                    "group": "anthropic",
                    "name": "Anthropic",
                    "options": [
                        {"value": "sonnet", "name": "Sonnet", "description": "Everyday work"},
                        {"value": "opus", "name": "Opus"}
                    ]
                }]
            },
            {
                "id": "effort",
                "name": "Effort",
                "category": "thought_level",
                "type": "select",
                "currentValue": "high",
                "options": [
                    {"value": "low", "name": "Low"},
                    {"value": "high", "name": "High", "description": "More reasoning"}
                ]
            },
            {
                "id": "mode",
                "name": "Mode",
                "category": "mode",
                "type": "select",
                "currentValue": "build",
                "options": [{"value": "build", "name": "Build"}]
            },
            {
                "id": "custom",
                "name": "Custom",
                "type": "select",
                "currentValue": "one",
                "options": [{"value": "one", "name": "One"}]
            },
            {
                "id": "toggle",
                "name": "Toggle",
                "category": "model",
                "type": "boolean",
                "currentValue": true
            }
        ]))
        .unwrap()
    }

    #[test]
    fn choices_flatten_select_options_and_leave_modes_alone() {
        let options = real_options();
        let choices = choices_of(&options);
        assert_eq!(choices.len(), 3, "the mode and boolean are not choices: {choices:?}");
        assert_eq!(choices[0].id, "model");
        assert_eq!(choices[0].kind, ChoiceKind::Model);
        assert_eq!(choices[0].value, "sonnet");
        assert_eq!(
            choices[0].values,
            vec![
                ChoiceValue {
                    value: "sonnet".to_string(),
                    name: "Sonnet".to_string(),
                    note: Some("Everyday work".to_string()),
                },
                ChoiceValue { value: "opus".to_string(), name: "Opus".to_string(), note: None },
            ]
        );
        assert_eq!(choices[1].kind, ChoiceKind::Effort);
        assert_eq!(choices[1].value, "high");
        assert_eq!(choices[1].values.len(), 2, "flat values are kept in order");
        assert_eq!(choices[2].kind, ChoiceKind::Other, "a missing category is still a choice");
        assert_eq!(choices[2].id, "custom");

        let shared = Shared::default();
        let opened = opened(&shared, "s1".to_string(), None, Some(&options));
        assert_eq!(opened.choices, choices);
        assert_eq!(lock(&shared.choices).get("s1"), Some(&choices));
    }

    #[test]
    fn config_option_updates_replace_choices_with_or_without_a_prompt() {
        let shared = Shared::default();
        let options = real_options();
        shared.received(&SessionNotification::new(
            "s1",
            SessionUpdate::ConfigOptionUpdate(ConfigOptionUpdate::new(options.clone())),
        ));
        assert_eq!(
            lock(&shared.choices).get("s1").cloned(),
            Some(choices_of(&options)),
            "an update outside a prompt is not lost"
        );

        let collector = Arc::new(Collector::new());
        let sink: Arc<dyn UpdateSink> = collector.clone();
        let live = Live::new(counting(Decision::AllowOnce), sink, "s1", None);
        shared.attach("s1", Arc::new(live));
        let replacement = vec![SessionConfigOption::select(
            "model",
            "Model",
            "opus",
            vec![SessionConfigSelectOption::new("opus", "Opus")],
        )
        .category(SessionConfigOptionCategory::Model)];
        shared.received(&SessionNotification::new(
            "s1",
            SessionUpdate::ConfigOptionUpdate(ConfigOptionUpdate::new(replacement.clone())),
        ));
        assert_eq!(
            lock(&shared.choices).get("s1").cloned(),
            Some(choices_of(&replacement)),
            "the full new list replaces the old one rather than merging with it"
        );
        assert_eq!(collector.len(), 1, "the same update still reaches the prompt's sink");
        assert_eq!(collector.json()[0]["sessionUpdate"], "config_option_update");
    }

    #[test]
    fn a_choice_the_agent_did_not_offer_is_refused_before_sending() {
        let client = AcpClient {
            spec: AgentSpec::default(),
            shared: Arc::new(Shared::default()),
            commands: None,
            driver: Mutex::new(None),
            runtime: None,
        };
        lock(&client.shared.choices).insert("s1".to_string(), choices_of(&real_options()));
        let refused = futures::executor::block_on(client.set_choice("s1", "missing", "one")).unwrap_err();
        assert_eq!(refused.message, "the agent has no choice 'missing'");
        let refused =
            futures::executor::block_on(client.set_choice("s1", "model", "not-offered")).unwrap_err();
        assert_eq!(refused.message, "the agent has no value 'not-offered' for choice 'model'");
        assert!(client.choices("unknown").is_empty());
    }

    #[test]
    fn a_mode_the_agent_did_not_offer_is_refused() {
        let client = AcpClient {
            spec: AgentSpec::default(),
            shared: Arc::new(Shared::default()),
            commands: None,
            driver: Mutex::new(None),
            runtime: None,
        };
        let refused = futures::executor::block_on(client.set_mode("s1", "plan")).unwrap_err();
        assert_eq!(refused.message, "the agent has no mode 'plan'");
        // A session that offered modes, but not this one.
        lock(&client.shared.modes).insert(
            "s1".to_string(),
            SessionModes { route: ModeRoute::Modes, offered: vec!["build".to_string()] },
        );
        let refused = futures::executor::block_on(client.set_mode("s1", "plan")).unwrap_err();
        assert_eq!(refused.message, "the agent has no mode 'plan'");
    }

    #[test]
    fn a_bare_command_is_searched_with_its_windows_extensions() {
        let dir = tempfile::tempdir().unwrap();
        let folders = vec![dir.path().to_path_buf()];
        assert_eq!(search_program(&folders, Path::new("npx")), None, "nothing there yet");
        std::fs::write(dir.path().join("npx.cmd"), "").unwrap();
        assert_eq!(search_program(&folders, Path::new("npx")), Some(dir.path().join("npx.cmd")));
        // Within one folder .exe wins over .cmd, and .cmd over .bat.
        std::fs::write(dir.path().join("npx.bat"), "").unwrap();
        assert_eq!(search_program(&folders, Path::new("npx")), Some(dir.path().join("npx.cmd")));
        std::fs::write(dir.path().join("npx.exe"), "").unwrap();
        assert_eq!(search_program(&folders, Path::new("npx")), Some(dir.path().join("npx.exe")));
        // The folders are tried in order.
        let other = tempfile::tempdir().unwrap();
        std::fs::write(other.path().join("npx.exe"), "").unwrap();
        let both = vec![other.path().to_path_buf(), dir.path().to_path_buf()];
        assert_eq!(search_program(&both, Path::new("npx")), Some(other.path().join("npx.exe")));
    }

    #[test]
    fn a_command_that_is_not_bare_is_left_alone() {
        assert_eq!(program(Path::new("some/dir/npx")), PathBuf::from("some/dir/npx"));
        assert_eq!(program(Path::new("npx.cmd")), PathBuf::from("npx.cmd"));
    }

    #[test]
    fn arguments_are_split_on_whitespace_and_quotes_keep_one_together() {
        assert_eq!(
            AgentSpec::split_args("--file \"C:/My Files/a.js\" \"\""),
            vec!["--file".to_string(), "C:/My Files/a.js".to_string(), "".to_string()]
        );
        assert_eq!(
            AgentSpec::split_args("a  b\tc\n"),
            vec!["a".to_string(), "b".to_string(), "c".to_string()]
        );
        assert!(AgentSpec::split_args("").is_empty());
        assert!(AgentSpec::split_args("   ").is_empty());
        assert_eq!(AgentSpec::split_args("\"\""), vec!["".to_string()]);
        // A backslash is an ordinary character; an unclosed quote runs to the end.
        assert_eq!(AgentSpec::split_args("a\\b \"c d"), vec!["a\\b".to_string(), "c d".to_string()]);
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
        // By name, or the one built next to this program.
        assert_eq!(config.command().file_stem(), Path::new("silk-cli").file_stem());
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
    fn usage_comes_from_an_update_and_a_zero_size_is_unknown() {
        let update: SessionUpdate = serde_json::from_value(serde_json::json!({
            "sessionUpdate": "usage_update",
            "used": 1234,
            "size": 200000,
            "cost": {"amount": 1.25, "currency": "USD"}
        }))
        .unwrap();
        assert_eq!(usage_of(&update), Some(Usage { used: 1234, size: Some(200000) }));
        assert_eq!(cursor_of(&update), None);

        let unknown: SessionUpdate = serde_json::from_value(serde_json::json!({
            "sessionUpdate": "usage_update",
            "used": 1234,
            "size": 0
        }))
        .unwrap();
        assert_eq!(usage_of(&unknown), Some(Usage { used: 1234, size: None }));
    }

    #[test]
    fn only_a_cursor_that_can_fork_is_returned() {
        let update: SessionUpdate = serde_json::from_value(serde_json::json!({
            "sessionUpdate": "cursor_update",
            "cursorId": "cur_1",
            "capabilities": {"fork": {}, "rewind": {}},
            "anchor": {"type": "user_message", "messageId": "msg_1", "position": "before"}
        }))
        .unwrap();
        assert_eq!(cursor_of(&update).as_deref(), Some("cur_1"));
        assert_eq!(usage_of(&update), None);

        for capabilities in
            [serde_json::json!({}), serde_json::json!({"rewind": {}}), serde_json::json!(null)]
        {
            let update: SessionUpdate = serde_json::from_value(serde_json::json!({
                "sessionUpdate": "cursor_update",
                "cursorId": "cur_2",
                "capabilities": capabilities,
                "anchor": {
                    "type": "user_message",
                    "messageId": "msg_2",
                    "position": "before"
                }
            }))
            .unwrap();
            assert_eq!(cursor_of(&update), None, "capabilities: {capabilities}");
        }
        let omitted: SessionUpdate = serde_json::from_value(serde_json::json!({
            "sessionUpdate": "cursor_update",
            "cursorId": "cur_3"
        }))
        .unwrap();
        assert_eq!(cursor_of(&omitted), None, "an omitted patch proves no fork capability");
    }

    #[test]
    fn a_fork_the_agent_did_not_advertise_is_refused_before_sending() {
        let client = AcpClient {
            spec: AgentSpec::default(),
            shared: Arc::new(Shared::default()),
            commands: None,
            driver: Mutex::new(None),
            runtime: None,
        };
        assert!(!client.can_fork());
        let dir = tempfile::tempdir().unwrap();
        let refused = futures::executor::block_on(client.fork_session("s1", None, dir.path())).unwrap_err();
        assert_eq!(refused.message, "the agent does not support 'session/fork'");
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
