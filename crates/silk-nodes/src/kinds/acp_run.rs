// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! One run of an external ACP agent: what `silk.acp_agent` starts.
//!
//! ```text
//! AcpJob::run ─► connect (or keep the connection) ─► set the mode ─► prompt ─┐
//!                                                        ▲                  │
//!                                                        └── a message waits ┘
//! ```
//!
//! A run is registered in `runtime.runs` like one of Silk's own, so Stop, the
//! Run Queue and messages sent while it works all reach it through its
//! [`RunControl`]. ACP has no way to put a message into a running turn: a queued
//! or a steering message is the next turn, and an interrupting one ends the
//! current turn first.
//!
//! ## What outlives a run
//!
//! [`Memory`] is the node's and the run's together: the connection (a child
//! process with its current session) and the shared [`Talk`](super::talk::Talk).
//! A run that was replaced by a newer one may still be ending; it finds another
//! run's id there and leaves everything as it is.
//!
//! ## The time limit counts work
//!
//! The clock stands still while a question waits for the person. Ten minutes
//! away from the desk are not ten minutes of work.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::{json, Value};
use silk_acp::client::{
    cursor_of, usage_of, AcpClient, AgentSpec, Choice, McpStdioServer, OpenedSession, Picture, Prompt,
    SessionUpdate, Turn, UpdateSink,
};
use silk_core::control::merge_texts;
use silk_core::limits::LimitKind;
use silk_core::{
    pictures, Answerer, Decision, DecisionRequest, RoleSpec, RunControl, StopLevel, UsageLimits,
};
use silk_runtime::{DecisionRegistry, RunRegistration, SilkRuntime};
use silk_wire::RunId;
use tokio::sync::watch;

use crate::kernel::{DetachedLive, DetachedOutcome, NodeError, Outputs};
use crate::ports;
use crate::workspace::{self, Workspace};

use super::acp_agent::{DONE_PORT, EVENTS_PORT, RESPONSE_PORT, SESSION_PORT, STATUS_CONTROL};
use super::acp_presets::{mode_of, Approval, Preset};
use super::acp_session::{
    choice_for, choice_name, conversation_text, first_choices, last_cursor, remember_cursor, resume_of,
    set_resume, sync_options, Resume,
};
use super::acp_team::{TeamSpec, WORKERS_OUT_PORT};
use super::acp_told::{Heard, Told};
use super::acp_tools::{RunLender, StartedTools, ToolBridge, ToolReport};
use super::agent::{CHAT_CONTROL, DECISION_CONTROL};
use super::mount::ToolMount;
use super::orchestrator::WorkerSpec;
use super::talk::{Branch, Origin, SharedTalk, Talk, Usage as TalkUsage};

/// How long starting the program and opening a session may take. The first start
/// of Claude Code's adapter downloads it.
pub const LAUNCH_WAIT: Duration = Duration::from_secs(180);

/// How long an agent that was asked to stop may take. After that its process is
/// closed.
pub const STOP_WAIT: Duration = Duration::from_secs(10);

/// How often a running turn looks for a stop, an interrupt and the time limit.
const LOOK: Duration = Duration::from_millis(100);

/// How long a tool call's arguments must be quiet to be shown.
const SETTLED: Duration = Duration::from_millis(300);

/// How long a new, resumed or forked session waits for its agent to connect to
/// Silk's tool server and list its tools before the first prompt.
pub const TOOLS_READY_WAIT: Duration = Duration::from_secs(15);

/// What a question is answered with when its turn is over before the person was.
const WITHDRAWN: &str = "the turn ended before this was answered";

/// The team inputs that shape the delegated tools on a lead's tool server.
/// The shared usage ceiling is not here: it is fresh per run and the tools
/// read the current run's ceiling from the tool server.
#[derive(Clone, Debug, PartialEq)]
struct TeamFingerprint {
    workers: Vec<WorkerSpec>,
    depth: usize,
    workspace: Option<Workspace>,
}

/// Everything that decides what a session's Silk tool server offers. When any
/// of it changes between runs on a kept session, the old server is closed and
/// the session is reopened with a new one.
#[derive(Clone, Debug, PartialEq)]
struct ToolsFingerprint {
    wired: bool,
    toolset: Value,
    permissions: Value,
    role: RoleSpec,
    role_value: Value,
    chain: Vec<String>,
    workspace: Option<Workspace>,
    team: Option<TeamFingerprint>,
    conv_id: String,
}

/// One child process, and the session this run holds for this node.
pub struct Connection {
    client: Arc<AcpClient>,
    spec: AgentSpec,
    cwd: PathBuf,
    session: String,
    /// The mode and choices the session started with, to return to.
    first_mode: Option<String>,
    first_choices: BTreeMap<String, String>,
    /// This node set another mode.
    moved: bool,
    /// The local MCP server this session's Silk tools live behind. Dropping the
    /// connection closes it and its secret stops working.
    tools: Option<ToolBridge>,
    tools_report: Option<ToolReport>,
    /// What the current tool server was built from, to notice a changed toolset,
    /// role, permissions, workspace or team on the next run.
    tools_fingerprint: ToolsFingerprint,
}

impl Connection {
    fn new(
        client: Arc<AcpClient>,
        spec: AgentSpec,
        cwd: PathBuf,
        opened: OpenedSession,
        tools: Option<ToolBridge>,
        tools_report: Option<ToolReport>,
        tools_fingerprint: ToolsFingerprint,
    ) -> Self {
        Connection {
            client,
            spec,
            cwd,
            session: opened.id,
            first_mode: opened.mode,
            first_choices: first_choices(&opened.choices),
            moved: false,
            tools,
            tools_report,
            tools_fingerprint,
        }
    }

    /// Move the same process to another session. Everything belonging to the
    /// old session's initial state is reset.
    fn use_session(
        &mut self,
        opened: OpenedSession,
        tools: Option<ToolBridge>,
        report: Option<ToolReport>,
        tools_fingerprint: ToolsFingerprint,
    ) {
        self.session = opened.id;
        self.first_mode = opened.mode;
        self.first_choices = first_choices(&opened.choices);
        self.moved = false;
        self.tools = tools;
        self.tools_report = report;
        self.tools_fingerprint = tools_fingerprint;
    }
}

/// What a node keeps between its runs.
pub struct Memory {
    /// The run this belongs to now.
    pub run: Option<RunId>,
    pub connection: Option<Connection>,
    /// Messages nobody answered yet: the next run's prompt.
    pub pending: Option<String>,
    /// Clear was pressed during the run.
    pub clear: bool,
    /// The conversations, shared with the panel for the kernel's whole life.
    pub talk: SharedTalk,
    /// How many Silk tools the live session was given, and mounting notes.
    pub tools_report: Option<ToolReport>,
}

impl Default for Memory {
    fn default() -> Self {
        Memory {
            run: None,
            connection: None,
            pending: None,
            clear: false,
            talk: Arc::new(Mutex::new(Talk::new(super::acp_agent::new_conversation()))),
            tools_report: None,
        }
    }
}

impl Memory {
    /// Keep *text* for the next run, after what already waits for it.
    pub fn wait_for_next(&mut self, text: &str) {
        self.pending = Some(match self.pending.take() {
            Some(before) => format!("{before}\n\n{text}"),
            None => text.to_string(),
        });
    }

    /// The node's saved state. The released top-level `acp` key is read by the
    /// kernel, but never written again.
    pub fn to_state(&self) -> Value {
        let mut state = lock(&self.talk).to_state();
        if let Some(fields) = state.as_object_mut() {
            fields.remove("acp");
        }
        state["pending_prompt"] = json!(self.pending);
        state
    }
}

/// [`Memory`], shared by the node and its run.
pub type SharedMemory = Arc<Mutex<Memory>>;

/// A lock that a panic elsewhere does not close for good.
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

/// Close the session and program a fresh delegated run kept in *memory*.
///
/// Dropping the tool bridge closes its local port; awaiting the client's
/// shutdown makes sure the child program is gone before the delegation returns.
pub async fn close_memory(memory: &SharedMemory) {
    let connection = {
        let mut held = lock(memory);
        held.connection.take()
    };
    let Some(connection) = connection else { return };
    let Connection { client, tools, .. } = connection;
    drop(tools);
    // `close` (not just dropping the handle) ends the command channel, waits
    // for the driver, and the driver shuts the child down; it works through the
    // shared handle, so any other clone of the `Arc` cannot keep the child
    // alive. Dropping the last handle also ends it, but does not wait.
    let _ = client.close().await;
}

/// Change the current branch only while *run* still owns it and *session* is
/// the session that branch names. The memory lock always precedes the talk lock.
fn with_session_talk<T>(
    memory: &SharedMemory,
    run: &RunId,
    session: &str,
    change: impl FnOnce(&mut Talk) -> T,
) -> Option<T> {
    let held = lock(memory);
    if held.run.as_ref() != Some(run) {
        return None;
    }
    let mut talk = lock(&held.talk);
    if talk.current().extra.get("session").and_then(Value::as_str) != Some(session) {
        return None;
    }
    Some(change(&mut talk))
}

/// What the ports ask for.
#[derive(Clone, Debug)]
pub struct Order {
    pub prompt: String,
    pub preset: Preset,
    pub approval: Approval,
    pub spec: AgentSpec,
    pub cwd: PathBuf,
    /// How long one turn may work.
    pub limit: Duration,
    /// The worktree this run takes its turn in, when a Workspace is wired.
    pub workspace: Option<Workspace>,
    /// The toolset offered to the coding agent over MCP; `Null` when unwired.
    pub toolset: Value,
    /// The raw role wire, for the hooks the role ticks.
    pub role_value: Value,
    /// The role narrowing the Silk tools and their risk ceiling.
    pub role: RoleSpec,
    /// The wired file grant, or `Null` when the toolset's own is used.
    pub permissions: Value,
    /// Whether a Silk tool server should be started for this session.
    pub tools_wired: bool,
    /// The chain written to the `workers` output after this run.
    pub workers_in: Value,
    /// The relay chain this run's questions carry, outermost first.
    pub decision_chain: Vec<String>,
    /// The roster and ceiling when this agent is a team lead.
    pub team: Option<TeamSpec>,
    /// The shared ceiling this agent's reported token use counts against.
    pub usage_limits: Option<Arc<UsageLimits>>,
}

impl Order {
    /// Which agent this is, as [`Resume`] names it. What a permission setting
    /// adds to the launch does not make it another one.
    pub fn agent(&self) -> String {
        format!("{} {}", self.preset.id(), self.spec.command_line())
    }

    fn cwd_text(&self) -> String {
        self.cwd.to_string_lossy().into_owned()
    }
}

/// How the last turn ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    /// The person stopped the run.
    Stopped,
    /// A message interrupted the turn.
    Interrupted,
    /// It worked longer than it may.
    TimedOut,
    /// The agent ended it because the person said no to a question.
    Refused,
}

/// The agent's questions, asked in Silk's own inbox.
///
/// The panel is told when a question opens and when it is gone, and how many are
/// open decides whether the time limit counts.
struct Questions {
    inbox: DecisionRegistry,
    ears: Arc<Ears>,
    open: Arc<AtomicUsize>,
    /// Set when the turn is being cut: nobody waits for an answer any more.
    cut: watch::Sender<bool>,
    /// The last answer was the person's no.
    refused: AtomicBool,
    /// Who asks.
    name: &'static str,
    /// The relay chain this question belongs to, innermost last.
    chain: Vec<String>,
}

/// One open question; dropping it is the end of it, answered or not.
struct Open<'a>(&'a Questions);

impl Drop for Open<'_> {
    fn drop(&mut self) {
        self.0.open.fetch_sub(1, Ordering::AcqRel);
        self.0.ears.live.display(DECISION_CONTROL, Value::Null);
        self.0.ears.doing("working");
    }
}

#[async_trait]
impl Answerer for Questions {
    async fn answer(&self, request: &DecisionRequest) -> Decision {
        let mut cut = self.cut.subscribe();
        self.ears.before_question();
        self.open.fetch_add(1, Ordering::AcqRel);
        // Declared before the ticket, so the ticket goes first: when the panel
        // is told that the question is gone, it is.
        let _open = Open(self);
        // A person reads who asks, not how the two programs are connected.
        let mut request = request.clone();
        if let Some(asked) = request.reason.strip_prefix(silk_acp::client::ASKS) {
            request.reason = format!("{} asks{asked}", self.name);
        }
        if !self.chain.is_empty() {
            request.chain = self.chain.clone();
        }
        let ticket = self.inbox.open(request.clone());
        self.ears.doing("waiting for an answer");
        self.ears.live.display(
            DECISION_CONTROL,
            json!({
                "id": request.id,
                "kind": "tool",
                "prompt": request.reason,
                "tool": request.tool,
                "args": request.args_preview,
                "risk": request.risk.as_str(),
            }),
        );
        tokio::select! {
            decision = ticket.wait() => {
                self.refused.store(matches!(decision, Decision::Deny { .. }), Ordering::Release);
                decision
            }
            _ = cut.wait_for(|cut| *cut) => Decision::deny(WITHDRAWN),
        }
    }
}

/// Hears the agent's updates, changes the shared session state, and tells the host.
struct Ears {
    live: Arc<dyn DetachedLive>,
    told: Mutex<Told>,
    doing: Mutex<&'static str>,
    memory: SharedMemory,
    run_id: RunId,
    agent: &'static str,
    client: Mutex<Weak<AcpClient>>,
    session: Mutex<String>,
    can_fork: AtomicBool,
    /// The team's shared ceiling, when this run is part of a team.
    limits: Option<Arc<UsageLimits>>,
    /// The last reported context `used`, so only increases are counted.
    last_used: Mutex<u64>,
    /// Whether the agent reported any token use at all.
    saw_usage: AtomicBool,
    /// Set when the reported token use takes the run over its team's ceiling.
    over_budget: Mutex<Option<String>>,
}

impl Ears {
    /// What the agent is doing now, said once per change.
    fn doing(&self, what: &'static str) {
        let mut doing = lock(&self.doing);
        if *doing != what {
            *doing = what;
            self.live.progress(0.0, Some(what));
        }
    }

    fn tell(&self, heard: Vec<Heard>) {
        for one in heard {
            match one {
                Heard::Text(text) => {
                    self.doing("writing");
                    self.live.stream(RESPONSE_PORT, json!(text));
                    self.live.display(CHAT_CONTROL, json!(text));
                }
                Heard::Thinking => self.doing("thinking"),
                Heard::Event(event) => {
                    if event["type"] == "tool.call" {
                        self.doing("using a tool");
                    }
                    self.live.stream(EVENTS_PORT, event);
                }
            }
        }
    }

    /// Make this run's updates name the opened connection and session.
    fn use_connection(&self, connection: &Connection) {
        *lock(&self.client) = Arc::downgrade(&connection.client);
        *lock(&self.session) = connection.session.clone();
        self.can_fork.store(connection.client.can_fork(), Ordering::Release);
        let choices = connection.client.choices(&connection.session);
        with_session_talk(&self.memory, &self.run_id, &connection.session, |talk| {
            sync_options(talk, self.agent, &choices);
        });
    }

    fn asked(&self, text: &str, first: bool) {
        let event = lock(&self.told).asked(text, first);
        self.live.stream(EVENTS_PORT, event);
    }

    /// Say where the session stands before the message just asked: the newest
    /// cursor known, until the agent sends another one before its first output.
    fn place(&self) {
        let session = lock(&self.session).clone();
        let cursor = with_session_talk(&self.memory, &self.run_id, &session, |talk| {
            last_cursor(talk.current(), &session)
        });
        if let Some(origin) = cursor.flatten() {
            lock(&self.told).cursor(&origin);
        }
    }

    fn settled(&self) {
        let heard = lock(&self.told).settled(SETTLED);
        self.tell(heard);
    }

    fn before_question(&self) {
        let heard = lock(&self.told).questioned();
        self.tell(heard);
    }

    fn ended(&self, cut: bool) {
        let heard = lock(&self.told).ended(cut);
        self.tell(heard);
    }

    fn status(&self, text: impl Into<String>) {
        self.live.display(STATUS_CONTROL, json!(text.into()));
    }

    fn budget_hit(&self) -> Option<String> {
        lock(&self.over_budget).clone()
    }

    fn saw_usage(&self) -> bool {
        self.saw_usage.load(Ordering::Acquire)
    }

    /// Count a reported context-token increase against the team's budget.
    fn record_usage(&self, used: u64) {
        let Some(limits) = &self.limits else { return };
        let increase = {
            let mut last = lock(&self.last_used);
            if used > *last {
                let increase = used - *last;
                *last = used;
                increase
            } else {
                0
            }
        };
        if increase == 0 {
            return;
        }
        // ACP reports one total context token count (`used`), not separate
        // input and output totals. Count the increase against the token caps
        // the team actually set, and record it in `input_tokens` otherwise.
        let kinds: Vec<LimitKind> =
            match (limits.caps.input_tokens.is_some(), limits.caps.output_tokens.is_some()) {
                (true, true) => vec![LimitKind::InputTokens, LimitKind::OutputTokens],
                (true, false) | (false, false) => vec![LimitKind::InputTokens],
                (false, true) => vec![LimitKind::OutputTokens],
            };
        for kind in kinds {
            if let Err(error) = limits.reserve(kind, increase as f64) {
                let mut held = lock(&self.over_budget);
                if held.is_none() {
                    *held = Some(format!("the team's token budget was reached: {error}"));
                }
                break;
            }
        }
    }

    /// Apply the parts of an update that belong to the shared branch, not to
    /// the Transcript. The client has already remembered a config answer here.
    fn observe(&self, session: &str, update: &SessionUpdate, cursor: Option<Origin>) {
        if let Some(usage) = usage_of(update) {
            self.saw_usage.store(true, Ordering::Release);
            self.record_usage(usage.used);
            with_session_talk(&self.memory, &self.run_id, session, |talk| {
                talk.current_mut().usage = Some(TalkUsage { used: usage.used, size: usage.size });
            });
        }
        if let Some(origin) = cursor {
            let can_fork = self.can_fork.load(Ordering::Acquire);
            with_session_talk(&self.memory, &self.run_id, session, |talk| {
                if let Some(cursor) = origin.cursor.as_deref() {
                    remember_cursor(talk.current_mut(), &origin.session, cursor);
                }
                if can_fork {
                    talk.cursors = true;
                }
            });
        }
        if matches!(update, SessionUpdate::ConfigOptionUpdate(_)) {
            let choices =
                lock(&self.client).upgrade().map(|client| client.choices(session)).unwrap_or_default();
            with_session_talk(&self.memory, &self.run_id, session, |talk| {
                sync_options(talk, self.agent, &choices);
            });
        }
    }
}

impl UpdateSink for Ears {
    fn update(&self, session: &str, update: &SessionUpdate) {
        if lock(&self.session).as_str() != session {
            return;
        }
        let cursor = cursor_of(update).map(|id| Origin { session: session.to_string(), cursor: Some(id) });
        let heard = {
            let mut told = lock(&self.told);
            let heard = told.heard(update);
            if let Some(origin) = &cursor {
                told.cursor(origin);
            }
            heard
        };
        self.observe(session, update, cursor);
        self.tell(heard);
    }
}

/// One run, with everything it needs: it borrows nothing from the node.
pub struct AcpJob {
    pub runtime: Arc<SilkRuntime>,
    pub order: Order,
    pub memory: SharedMemory,
    pub run_id: RunId,
    /// The branch this run started on, with its origin and session metadata.
    pub branch: Branch,
    /// A test's engine seam for model workers this coding agent leads.
    pub worker_engines: Option<super::agent::EngineFactory>,
}

/// What a run has to show when it ends.
struct Ending {
    turn: Turn,
    cut: Option<Cut>,
    session: String,
    note: Option<String>,
}

/// A session opened for the first turn, and any context its prompt needs.
struct Opening {
    connection: Connection,
    note: Option<String>,
    /// The actual first prompt when a new session got the history as text.
    prompt: Option<String>,
    /// A brand-new session: role instructions go ahead of its first prompt.
    fresh: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SessionRoute {
    Reuse,
    Fork,
    Resume,
    New,
}

fn pick_rank(pick: &str) -> u8 {
    match pick {
        "model" => 0,
        "effort" => 1,
        _ => 2,
    }
}

fn missing_pick_note(pick: &str, value: &str, choice: Option<&Choice>) -> String {
    let kind = match pick {
        "model" | "effort" => pick,
        _ => "option",
    };
    let uses = choice.map(choice_name).unwrap_or_else(|| "the session's own value".to_string());
    format!("It has no {kind} '{value}' and uses {uses}.")
}

impl AcpJob {
    /// Run to the end, and finish *live* exactly once on every way out.
    pub async fn run(self, registration: RunRegistration, live: Arc<dyn DetachedLive>) {
        let ears = Arc::new(Ears {
            live: live.clone(),
            told: Mutex::new(Told::with_history(&self.branch.turns)),
            doing: Mutex::new(""),
            memory: self.memory.clone(),
            run_id: self.run_id.clone(),
            agent: self.order.preset.id(),
            client: Mutex::new(Weak::new()),
            session: Mutex::new(String::new()),
            can_fork: AtomicBool::new(false),
            limits: self.order.usage_limits.clone(),
            last_used: Mutex::new(0),
            saw_usage: AtomicBool::new(false),
            over_budget: Mutex::new(None),
        });
        let control = registration.control().clone();
        // A delegated run's control is a child of its delegating run's, so the
        // workspace lease can still see its parent's turn without a copy on Order.
        let parent_control = control.parent();
        // Before the program starts, which may take a while or fail.
        ears.asked(&self.order.prompt, true);
        let _turn = match self.order.workspace.as_ref() {
            Some(workspace) => {
                let waiting = Arc::clone(&ears);
                match workspace::take_turn(
                    workspace,
                    self.order.preset.label(),
                    Some(&control),
                    parent_control.as_ref(),
                    move |line| waiting.status(line),
                    control.stopped(),
                )
                .await
                {
                    Ok(turn) => Some(turn),
                    Err(error) => {
                        let message = error.to_string();
                        let waiting = merge_texts(&control.end());
                        let (_state, cleared) = self.keep(self.branch.turns.clone(), &waiting);
                        if cleared {
                            live.stream(EVENTS_PORT, json!({"type": "context_cleared"}));
                        }
                        drop(registration);
                        let name = self.order.preset.label();
                        ears.status(format!("{name}: {message}"));
                        live.finish(DetachedOutcome::failed(&NodeError::new(message)));
                        return;
                    }
                }
            }
            None => None,
        };
        let ended = self.converse(&ears, &control).await;
        let waiting = merge_texts(&control.end());
        let (turns, tools, steps) = {
            let told = lock(&ears.told);
            (told.turns(), told.tools(), told.turn().clone())
        };
        let (state, cleared) = self.keep(turns, &waiting);
        if cleared {
            live.stream(EVENTS_PORT, json!({"type": "context_cleared"}));
        }
        // The run is over for everyone who looks before the host hears of it.
        drop(registration);
        let report = lock(&self.memory).tools_report.clone();
        let name = self.order.preset.label();
        match ended {
            Err(message) => {
                let message = explained(self.order.preset, &message);
                ears.status(append_tool_status(format!("{name}: {message}"), report.as_ref()));
                live.finish(DetachedOutcome::failed(&NodeError::new(message)));
            }
            Ok(ending) => {
                let mut line = ending_line(name, &ending.turn, ending.cut, tools);
                if let Some(note) = ending.note {
                    line = format!("{line} {note}");
                }
                let token_budget = self.order.usage_limits.as_ref().is_some_and(|limits| {
                    limits.caps.input_tokens.is_some() || limits.caps.output_tokens.is_some()
                });
                if token_budget && !ears.saw_usage() {
                    line.push_str(" The agent did not report token use.");
                }
                line.push_str(&format!(" Worked in {}.", self.order.cwd.display()));
                if !waiting.is_empty() && !cleared {
                    line.push_str(" Your waiting message goes out with the next run.");
                }
                line = append_tool_status(line, report.as_ref());
                let stop =
                    if ending.cut == Some(Cut::TimedOut) { "timeout" } else { ending.turn.stop_name() };
                let more = json!({
                    "updates": ending.turn.updates,
                    "tool_calls": tools,
                    "stop_reason": stop,
                    "cancelled": ending.turn.cancelled(),
                });
                let run = self.run_id.to_string();
                let said = if cleared {
                    json!({"type": "context_cleared"})
                } else {
                    steps.finish(&run, &self.order.prompt, &ending.turn.text, more)
                };
                let outputs = Outputs::new()
                    .with(RESPONSE_PORT, json!(ending.turn.text))
                    .with(SESSION_PORT, json!(ending.session))
                    .with(EVENTS_PORT, said)
                    .with(WORKERS_OUT_PORT, self.order.workers_in.clone());
                live.finish(DetachedOutcome::Complete {
                    outputs,
                    pulses: vec![(DONE_PORT.to_string(), json!(true))],
                    displays: vec![(STATUS_CONTROL.to_string(), json!(line))],
                    state: Some(state),
                });
            }
        }
    }

    /// Whether the node still looks at this run.
    fn is_current(&self, memory: &Memory) -> bool {
        memory.run.as_ref() == Some(&self.run_id)
    }

    /// Stamp the conversation into the branch this run started on, then build
    /// the saved state from the shared talk so newer picks and branches stay.
    fn keep(&self, turns: Vec<Value>, waiting: &str) -> (Value, bool) {
        let mut memory = lock(&self.memory);
        if !self.is_current(&memory) {
            return (memory.to_state(), false);
        }
        memory.run = None;
        let mut cleared = false;
        let mut stamped = false;
        {
            let mut talk = lock(&memory.talk);
            if talk.current().id == self.branch.id {
                cleared = memory.clear;
                if cleared {
                    let conv = super::acp_agent::fresh_conversation(&talk);
                    talk.clear(conv);
                } else {
                    talk.stamp(turns, silk_ledger::now_timestamp());
                    stamped = true;
                }
            }
        }
        memory.clear = false;
        if cleared {
            memory.pending = None;
            // The conversation is over: its session and tool-server secret end.
            memory.connection = None;
            memory.tools_report = None;
        } else if stamped && !waiting.is_empty() {
            memory.wait_for_next(waiting);
        }
        (memory.to_state(), cleared)
    }

    /// The turns of this run: the prompt's, and one for what was written while
    /// the one before it worked.
    async fn converse(&self, ears: &Arc<Ears>, control: &RunControl) -> Result<Ending, String> {
        let opened = tokio::select! {
            opened = tokio::time::timeout(LAUNCH_WAIT, self.connection(ears)) => match opened {
                Ok(opened) => opened?,
                Err(_) => return Err(format!("it did not start within {} s", LAUNCH_WAIT.as_secs())),
            },
            () = control.stopped() => return Ok(Ending::before_it_began()),
        };
        let Opening { mut connection, note, prompt, fresh } = opened;
        ears.use_connection(&connection);
        let mut notes: Vec<String> = note.into_iter().collect();
        let mut text = prompt.unwrap_or_else(|| self.order.prompt.clone());
        if fresh {
            let instructions = self.order.role.instructions.trim();
            if !instructions.is_empty() {
                text = format!("{instructions}\n\n{text}");
            }
        }
        let mut said = self.order.prompt.clone();
        loop {
            notes.extend(self.aim(&mut connection).await?);
            ears.status(format!("{} is working in {}…", self.order.preset.label(), self.order.cwd.display()));
            ears.doing("working");
            ears.place();
            // A turn that fails takes its connection with it: the next run
            // starts a new process and opens the session again.
            let (turn, cut) = self.turn(&connection, &text, &said, ears, control).await?;
            ears.ended(turn.cancelled());
            let next = match cut {
                Some(Cut::Stopped | Cut::TimedOut) => Vec::new(),
                _ => control.next_or_end(),
            };
            if next.is_empty() {
                let session = connection.session.clone();
                let mut memory = lock(&self.memory);
                // Stop only cancels the turn; the process and session stay open
                // for the next run, like an interrupt. A turn that failed takes
                // the connection with it on the error path below.
                if self.is_current(&memory) {
                    memory.connection = Some(connection);
                }
                drop(memory);
                let note = notes.into_iter().reduce(|one, two| format!("{one} {two}"));
                return Ok(Ending { turn, cut, session, note });
            }
            text = merge_texts(&next);
            said = text.clone();
            lock(&ears.told).answered(&turn.text);
            ears.asked(&said, false);
        }
    }

    /// What the tool server for this run must be built from.
    fn tools_fingerprint(&self) -> ToolsFingerprint {
        let order = &self.order;
        ToolsFingerprint {
            wired: order.tools_wired,
            toolset: order.toolset.clone(),
            permissions: order.permissions.clone(),
            role: order.role.clone(),
            role_value: order.role_value.clone(),
            chain: order.decision_chain.clone(),
            workspace: order.workspace.clone(),
            team: order.team.as_ref().map(|team| TeamFingerprint {
                workers: team.workers.clone(),
                depth: team.depth,
                workspace: team.workspace.clone(),
            }),
            conv_id: self.branch.id.clone(),
        }
    }

    /// Mount the Silk toolset for a new session and start its local MCP server.
    async fn start_tools(
        &self,
        conv_id: &str,
        live: Option<Arc<dyn DetachedLive>>,
    ) -> Result<Option<StartedTools>, String> {
        if !self.order.tools_wired {
            return Ok(None);
        }
        let mut plan = ToolMount::from_toolset(&self.order.toolset);
        if ports::truthy(&self.order.permissions) {
            plan = plan.with_permissions(self.order.permissions.clone());
        }
        plan =
            plan.resolve(self.order.workspace.clone()).map_err(|message| format!("'workspace' {message}"))?;
        plan = plan.with_session(conv_id.to_string());
        let lead_run = RunLender::default();
        if let Some(team) = &self.order.team {
            for tool in super::orchestrator::delegation_tools_for_lead(
                Some(self.runtime.clone()),
                team.workers.clone(),
                team.depth,
                team.limits.clone(),
                live,
                self.worker_engines.clone(),
                team.workspace.clone(),
                lead_run.clone(),
            ) {
                plan = plan.with_extra(tool);
            }
        }
        ToolBridge::start(
            &self.runtime,
            plan,
            self.order.role.clone(),
            self.order.toolset.clone(),
            self.order.role_value.clone(),
            self.order.decision_chain.clone(),
            true,
            lead_run,
        )
        .await
        .map(Some)
    }

    /// Open the session this branch needs. A compatible child process is kept
    /// while its `Connection.session` changes; an origin is not taken unless a
    /// fork, resume, or new session actually opened.
    async fn connection(&self, ears: &Ears) -> Result<Opening, String> {
        let order = &self.order;
        let wanted = self.tools_fingerprint();
        let mut kept = {
            let mut memory = lock(&self.memory);
            if !self.is_current(&memory) {
                return Err("this run was replaced by a newer one".to_string());
            }
            memory.connection.take()
        };
        if kept.as_ref().is_some_and(|connection| {
            connection.spec != order.spec || connection.cwd != order.cwd || !connection.client.is_connected()
        }) {
            kept = None;
        }
        let mut client = match kept.as_ref() {
            Some(connection) => connection.client.clone(),
            None => {
                ears.status(format!("Starting {} in {}…", order.preset.label(), order.cwd.display()));
                ears.doing("starting");
                Arc::new(AcpClient::connect(order.spec.clone()).await.map_err(|error| error.message)?)
            }
        };
        let mut tools_changed = false;
        if let Some(old) = kept.as_ref() {
            // Without a Silk tool server on either side there is nothing to
            // rebuild: switching branches changes the conversation id but must
            // still resume the branch's session, not open a new one.
            let has_tools = old.tools_fingerprint.wired || wanted.wired;
            if has_tools && old.tools_fingerprint != wanted {
                tools_changed = true;
                // Close the old tool server and drop its secret, but keep the
                // child process so the session can be reopened in it.
                if let Some(old) = kept.take() {
                    let Connection { client: same, .. } = old;
                    client = same;
                }
            }
        }
        let known = resume_of(&self.branch)
            .filter(|known| known.agent == order.agent() && known.cwd == order.cwd_text());
        let mut route = SessionRoute::New;
        let mut opened: Option<(OpenedSession, Option<StartedTools>)> = None;
        if known.is_some() {
            if let Some(origin) = self.branch.origin.clone() {
                if client.can_fork() {
                    let started = self.start_tools(&self.branch.id, Some(ears.live.clone())).await?;
                    let mcp = mcp_servers(&started);
                    if let Ok(found) = client
                        .fork_session_with_mcp(&origin.session, origin.cursor.as_deref(), &order.cwd, &mcp)
                        .await
                    {
                        opened = Some((found, started));
                        route = SessionRoute::Fork;
                    }
                }
            } else if let Some(known) = known {
                if !tools_changed
                    && kept.as_ref().is_some_and(|connection| connection.session == known.session)
                {
                    route = SessionRoute::Reuse;
                } else if !tools_changed || order.tools_wired {
                    // A changed tool server is reloaded onto the same session
                    // with `session/load` and the new server config; if the
                    // agent refuses that, the fallback below opens a new session
                    // and hands it the conversation as text. Removing the whole
                    // toolset is never left to a load an agent could keep stale.
                    let started = self.start_tools(&self.branch.id, Some(ears.live.clone())).await?;
                    let mcp = mcp_servers(&started);
                    if let Ok(found) = client.resume_session_with_mcp(&known.session, &order.cwd, &mcp).await
                    {
                        opened = Some((found, started));
                        route = SessionRoute::Resume;
                    }
                }
            }
        }

        if route == SessionRoute::Reuse {
            let Some(connection) = kept.take() else {
                return Err("the open session disappeared before the turn".to_string());
            };
            let choices = client.choices(&connection.session);
            self.commit_session(&connection.session, &choices, route);
            lock(&self.memory).tools_report = connection.tools_report.clone();
            return Ok(Opening { connection, note: None, prompt: None, fresh: false });
        }

        let (opened, started) = match opened {
            Some(opened) => opened,
            None => {
                route = SessionRoute::New;
                let started = self.start_tools(&self.branch.id, Some(ears.live.clone())).await?;
                let mcp = mcp_servers(&started);
                let opened =
                    client.open_session_with_mcp(&order.cwd, &mcp).await.map_err(|error| error.message)?;
                (opened, started)
            }
        };
        let (tools, report) = match started {
            Some(started) => {
                let StartedTools { bridge, report, .. } = started;
                let mut report = report;
                if !bridge.wait_tools_listed(TOOLS_READY_WAIT).await {
                    report.notes.push("The agent did not connect to Silk's tools.".to_string());
                }
                (Some(bridge), Some(report))
            }
            None => (None, None),
        };
        let session = opened.id.clone();
        self.commit_session(&session, &opened.choices, route);
        lock(&self.memory).tools_report = report.clone();
        let connection = match kept.take() {
            Some(mut connection) => {
                connection.use_session(opened, tools, report, wanted);
                connection
            }
            None => {
                Connection::new(client, order.spec.clone(), order.cwd.clone(), opened, tools, report, wanted)
            }
        };
        let prompt = (route == SessionRoute::New && !self.branch.turns.is_empty())
            .then(|| conversation_text(&self.branch.turns, &self.order.prompt));
        let note = prompt
            .as_ref()
            .map(|_| "It started a new session and got the conversation so far as text.".to_string());
        Ok(Opening { connection, note, prompt, fresh: route == SessionRoute::New })
    }

    /// Record an opened session on the run's branch and publish its choices.
    fn commit_session(&self, session: &str, choices: &[Choice], route: SessionRoute) {
        let memory = lock(&self.memory);
        if !self.is_current(&memory) {
            return;
        }
        let mut talk = lock(&memory.talk);
        if talk.current().id != self.branch.id {
            return;
        }
        let resume =
            Resume { session: session.to_string(), agent: self.order.agent(), cwd: self.order.cwd_text() };
        {
            let current = talk.current_mut();
            current.origin = None;
            if route == SessionRoute::New {
                current.usage = None;
            }
            set_resume(current, &resume);
        }
        sync_options(&mut talk, self.order.preset.id(), choices);
    }

    /// Put the session into the person's permission mode and apply its picks.
    /// The model goes first because changing it can replace the effort list.
    /// A pick the agent does not offer is dropped with a note, never a failed run.
    async fn aim(&self, connection: &mut Connection) -> Result<Vec<String>, String> {
        let (preset, approval) = (self.order.preset, self.order.approval);
        let mut notes = Vec::new();
        match mode_of(preset, approval) {
            Some(mode) => match connection.client.set_mode(&connection.session, mode).await {
                Ok(()) => connection.moved = true,
                Err(_) if preset == Preset::Custom && approval != Approval::Plan => {
                    notes.push("It has no such permission setting and follows its own rules.".to_string());
                }
                Err(error) => {
                    return Err(format!("the permission setting could not be applied: {}", error.message));
                }
            },
            None => {
                if approval == Approval::Plan {
                    return Err("it has no mode that only plans; choose another permission".to_string());
                }
                if let (true, Some(first)) = (connection.moved, connection.first_mode.clone()) {
                    connection
                        .client
                        .set_mode(&connection.session, &first)
                        .await
                        .map_err(|error| error.message)?;
                    connection.moved = false;
                }
            }
        }

        let session = connection.session.clone();
        let choices = connection.client.choices(&session);
        with_session_talk(&self.memory, &self.run_id, &session, |talk| {
            sync_options(talk, preset.id(), &choices);
        });
        let picks = with_session_talk(&self.memory, &self.run_id, &session, |talk| talk.picks.clone())
            .unwrap_or_default();
        let mut picks: Vec<(String, String)> = picks.into_iter().collect();
        picks.sort_by(|left, right| {
            pick_rank(&left.0).cmp(&pick_rank(&right.0)).then_with(|| left.0.cmp(&right.0))
        });
        for (pick, value) in picks {
            let choices = connection.client.choices(&session);
            let target = if value.is_empty() {
                connection.first_choices.get(&pick).cloned()
            } else {
                Some(value.clone())
            };
            let choice = choice_for(&choices, &pick);
            let invalid = match (choice, target.as_deref()) {
                (Some(choice), Some(target)) => {
                    target != choice.value && !choice.values.iter().any(|offered| offered.value == target)
                }
                _ => true,
            };
            if invalid {
                with_session_talk(&self.memory, &self.run_id, &session, |talk| {
                    if talk.picks.get(&pick) == Some(&value) {
                        talk.picks.remove(&pick);
                    }
                });
                notes.push(missing_pick_note(&pick, target.as_deref().unwrap_or(&value), choice));
                continue;
            }
            let (Some(choice), Some(target)) = (choice, target.as_deref()) else { continue };
            if target == choice.value {
                continue;
            }
            let answered = connection
                .client
                .set_choice(&session, &choice.id, target)
                .await
                .map_err(|error| error.message)?;
            with_session_talk(&self.memory, &self.run_id, &session, |talk| {
                sync_options(talk, preset.id(), &answered);
            });
        }
        Ok(notes)
    }

    /// One prompt, until the agent ends it or it is cut.
    async fn turn(
        &self,
        connection: &Connection,
        text: &str,
        said: &str,
        ears: &Arc<Ears>,
        control: &RunControl,
    ) -> Result<(Turn, Option<Cut>), String> {
        let open = Arc::new(AtomicUsize::new(0));
        if let Some(bridge) = &connection.tools {
            bridge.set_run(
                self.run_id.to_string(),
                control.clone(),
                open.clone(),
                Some(ears.live.clone()),
                self.order.usage_limits.clone(),
            );
        }
        let questions = Arc::new(Questions {
            inbox: self.runtime.decisions.clone(),
            ears: ears.clone(),
            open: open.clone(),
            cut: watch::Sender::new(false),
            refused: AtomicBool::new(false),
            name: self.order.preset.label(),
            chain: self.order.decision_chain.clone(),
        });
        // Only the person's new message contributes pictures. Any fallback
        // history before it stays plain text, including old picture references.
        let (prefix, message) = match text.strip_suffix(said) {
            Some(prefix) => (prefix, said),
            None => ("", text),
        };
        let (words, shown) = pictures::named(message);
        let words = format!("{prefix}{words}");
        let pictures = shown.iter().filter(|one| one.is_raster()).filter_map(|one| {
            let bytes = pictures::bytes(&one.blob)?;
            Some(Picture { mime: one.mime.clone(), bytes: bytes.to_vec() })
        });
        let prompt = Prompt::new(&connection.session, &words, questions.clone())
            .sink(ears.clone())
            .pictures(pictures.collect())
            .run_id(self.run_id.to_string());
        let mut asking = std::pin::pin!(connection.client.prompt(prompt));
        let mut look = tokio::time::interval(LOOK);
        look.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let (mut worked, mut before) = (Duration::ZERO, Instant::now());
        let mut cut: Option<(Cut, Instant)> = None;
        loop {
            tokio::select! {
                answer = asking.as_mut() => {
                    if let Some(bridge) = &connection.tools {
                        bridge.end_run(&self.run_id.to_string());
                    }
                    if let Some(message) = ears.budget_hit() {
                        return Err(message);
                    }
                    let turn = answer.map_err(|error| error.message)?;
                    let mut cut = cut.map(|(cut, _)| cut);
                    if cut.is_none() && control.stop_level() > StopLevel::None {
                        cut = Some(Cut::Stopped);
                    } else if cut.is_none() && control.interrupt_pending() {
                        cut = Some(Cut::Interrupted);
                    }
                    // Some agents end the turn on a no.
                    let refused = turn.cancelled() && questions.refused.load(Ordering::Acquire);
                    return Ok((turn, cut.or(refused.then_some(Cut::Refused))));
                }
                _ = look.tick() => {}
            }
            ears.settled();
            if let Some(message) = ears.budget_hit() {
                let _ = connection.client.cancel(&connection.session);
                questions.cut.send_replace(true);
                if let Some(bridge) = &connection.tools {
                    bridge.end_run(&self.run_id.to_string());
                }
                return Err(message);
            }
            let now = Instant::now();
            if questions.open.load(Ordering::Acquire) == 0 {
                worked += now - before;
            }
            before = now;
            if let Some((_, since)) = cut {
                if now - since > STOP_WAIT {
                    return Err("it did not stop when asked, so it was closed".to_string());
                }
                continue;
            }
            let wanted = if control.stop_level() > StopLevel::None {
                Cut::Stopped
            } else if control.interrupt_pending() {
                Cut::Interrupted
            } else if worked > self.order.limit {
                Cut::TimedOut
            } else {
                continue;
            };
            // Refused only while the prompt is not on its way yet; then the
            // next look asks again.
            if connection.client.cancel(&connection.session).is_ok() {
                questions.cut.send_replace(true);
                if let Some(bridge) = &connection.tools {
                    bridge.end_run(&self.run_id.to_string());
                }
                cut = Some((wanted, now));
            }
        }
    }
}

impl Ending {
    /// Stopped while the program was still starting.
    fn before_it_began() -> Self {
        Ending {
            turn: Turn {
                session_id: String::new(),
                stop_reason: silk_acp::client::StopReason::Cancelled,
                text: String::new(),
                updates: 0,
            },
            cut: Some(Cut::Stopped),
            session: String::new(),
            note: None,
        }
    }
}

/// How a run ended, in one line under the node.
fn ending_line(name: &str, turn: &Turn, cut: Option<Cut>, tools: usize) -> String {
    let ending = match (cut, turn.stop_name()) {
        (Some(Cut::TimedOut), _) => "was stopped at the time limit",
        (Some(Cut::Refused), _) => "stopped after your no",
        (Some(Cut::Stopped), _) | (_, "cancelled") => "was stopped",
        (_, "max_tokens") => "reached its token limit",
        (_, "max_turn_requests") => "reached its limit of steps",
        (_, "refusal") => "refused to answer",
        _ => "finished",
    };
    let words = match turn.text.split_whitespace().count() {
        1 => "1 word".to_string(),
        words => format!("{words} words"),
    };
    let tools = match tools {
        0 => String::new(),
        1 => ", 1 tool call".to_string(),
        tools => format!(", {tools} tool calls"),
    };
    format!("{name} {ending}: {words}{tools}.")
}

/// The MCP server entries a new session should start, when a tool server is up.
fn mcp_servers(started: &Option<StartedTools>) -> Vec<McpStdioServer> {
    started.as_ref().map(|started| vec![started.spec.clone()]).unwrap_or_default()
}

/// `2 Silk tools mounted`.
pub fn silk_tool_count_note(count: usize) -> String {
    let noun = if count == 1 { "tool" } else { "tools" };
    format!("{count} Silk {noun} mounted")
}

/// Add the Silk tool count and mounting notes to a status line, keeping it
/// within four lines.
fn append_tool_status(line: String, report: Option<&ToolReport>) -> String {
    let Some(report) = report.filter(|report| report.wired) else { return line };
    let mut lines: Vec<String> = line.lines().map(str::to_string).collect();
    lines.push(silk_tool_count_note(report.count));
    if !report.notes.is_empty() {
        lines.push(report.notes.join(" ").replace(['\n', '\r'], " "));
    }
    if lines.len() > 4 {
        let tail = lines.split_off(3).join(" ");
        lines.push(tail);
    }
    lines.join("\n")
}

/// *message*, with what to do about it where that is known.
pub(crate) fn explained(preset: Preset, message: &str) -> String {
    let low = message.to_ascii_lowercase();
    let login = ["authenticat", "unauthorized", "log in", "login"].iter().any(|word| low.contains(word));
    let missing = ["program not found", "no such file", "cannot find", "not recognized"]
        .iter()
        .any(|word| low.contains(word));
    let advice = match preset {
        Preset::ClaudeCode if login => "Sign in first: run `claude` once in a terminal.",
        Preset::OpenCode if login => "Sign in first: run `opencode auth login` in a terminal.",
        Preset::ClaudeCode if missing => "Claude Code is started with `npx`, which comes with Node.js.",
        Preset::OpenCode if missing => "Install OpenCode first.",
        Preset::Silk if missing => "`silk-cli` must be in a folder of PATH.",
        Preset::Custom if missing => "Check the program in Command.",
        _ => return message.to_string(),
    };
    format!("{} {advice}", with_stop(message))
}

fn with_stop(message: &str) -> String {
    let message = message.trim_end();
    if message.ends_with(['.', '!', '?']) {
        message.to_string()
    } else {
        format!("{message}.")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use silk_acp::client::StopReason;

    fn turn(stop_reason: StopReason, text: &str) -> Turn {
        Turn { session_id: "s1".into(), stop_reason, text: text.into(), updates: 1 }
    }

    #[test]
    fn the_ending_is_one_sentence() {
        let done = turn(StopReason::EndTurn, "All done");
        assert_eq!(ending_line("OpenCode", &done, None, 0), "OpenCode finished: 2 words.");
        assert_eq!(ending_line("OpenCode", &done, None, 1), "OpenCode finished: 2 words, 1 tool call.");
        let cut = turn(StopReason::Cancelled, "Half");
        assert_eq!(
            ending_line("Silk", &cut, Some(Cut::Stopped), 3),
            "Silk was stopped: 1 word, 3 tool calls."
        );
        assert!(ending_line("Silk", &cut, Some(Cut::TimedOut), 0).contains("time limit"));
        assert!(ending_line("Silk", &cut, Some(Cut::Refused), 0).contains("after your no"));
    }

    #[test]
    fn a_failure_says_what_to_do() {
        let said = explained(Preset::ClaudeCode, "the agent refused 'session/new': Authentication required");
        assert!(said.ends_with("Sign in first: run `claude` once in a terminal."), "{said}");
        assert!(explained(Preset::ClaudeCode, "program not found").contains("Node.js"));
        assert_eq!(explained(Preset::OpenCode, "it broke"), "it broke");
    }

    #[test]
    fn the_state_brings_the_session_back() {
        let resume = Resume { session: "s1".into(), agent: "opencode x".into(), cwd: "/w".into() };
        assert_eq!(Resume::from_value(&resume.to_value()), Some(resume));
        assert_eq!(Resume::from_value(&Value::Null), None);
    }

    #[test]
    fn waiting_messages_are_kept_in_order_and_clear_forgets_them() {
        let mut memory = Memory::default();
        lock(&memory.talk).current_mut().id = "c1".into();
        memory.wait_for_next("one");
        memory.wait_for_next("two");
        assert_eq!(memory.to_state()["pending_prompt"], "one\n\ntwo");
        let conv = crate::kinds::acp_agent::fresh_conversation(&lock(&memory.talk));
        lock(&memory.talk).clear(conv);
        memory.pending = None;
        let state = memory.to_state();
        assert_ne!(state["conv_id"], "c1");
        assert_eq!(state["history"], json!([]));
        assert_eq!(state["pending_prompt"], Value::Null);
        assert!(state.get("acp").is_none());
    }
}
