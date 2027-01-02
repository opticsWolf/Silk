// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.agent` (§15.1 row 1): `SilkAgentNode`, form **R** — a declaration, a
//! kernel, and the controls a renderer draws.
//!
//! The autonomous tool-calling agent as a graph node: a model, a toolset and a
//! role wired into `silk_core`'s `AgentLoop`, which streams one model response,
//! executes the tool calls through the toolset (with hard role enforcement at
//! dispatch), feeds the results back, and repeats until the model answers. The
//! loop is `silk-core`'s; nothing here re-implements it.
//!
//! ## The prompt comes from outside
//!
//! Three ways, in this order: a message pulse on `run` (a Silk Prompt's `chat`
//! carries it), else `user_prompt`, else an `inbox` message's own content. The
//! reply is read downstream (`events` → a Chat Log Display), and a run's end
//! pulses `done`, so agent networks chain by wiring `response` → the next agent's
//! `user_prompt` and `done` → its `run`.
//!
//! ## Two ways to run, and the seam between them
//!
//! A run is minutes long, so this kind answers through
//! [`SilkKernel::compute_or_detach`] (§15.3):
//!
//! * **detached** — the host gave [`SilkCx::detached_live`] a sink, so the run is
//!   registered in the process's [`RunRegistry`](silk_runtime::RunRegistry),
//!   spawned on the runtime, and the token goes back **immediately**; the run
//!   forwards its events to the sink and `finish`es with the answer. Zero
//!   compute-pool blocking, and Stop, Steer and Cancel all reach it because the
//!   registry owns the control;
//! * **synchronous** — no detached sink, so `compute` drives the same run under
//!   [`SilkCx::wait`] and answers with the outputs. The events are replayed onto
//!   the node's own sink when the run returns: the one sync→async bridge is
//!   `wait`'s, and a kind that opened a second channel to stream *during* a
//!   blocking `compute` would be a second timeout policy (§15.2 says so, and
//!   M-S9a paid for it).
//!
//! Both paths run the *same* loop, registered the same way: one code path with
//! one place the engine comes from, so a fix reaches both.
//!
//! ## Everything is refused before it starts
//!
//! A run that cannot start says so in its `NodeError` and never leaves a token
//! behind: a missing model, an unreadable budget, a broken `agent_message`, no
//! runtime for a detached run. That is why [`prepare`] is a pure function of the
//! ports — every refusal is a unit test, and none of them needs a model.
//!
//! ## Where the engine comes from
//!
//! `runtime.models.engine(&handle, session, system)` — the registry's own client
//! pool, so no kind builds a socket (§5). A test injects
//! [`AgentKernel::with_engine_factory`] instead and drives the *whole* lifecycle
//! with `silk_core::fake::FakeEngine`: detached, streaming, finish, cancel, and
//! the pulse handling, with no network at all.
//!
//! ## What is remembered (§7.4, §15.4, T11)
//!
//! With a sandbox root wired, the run's turns are also written to
//! `<sandbox_root>/.silk/session.okf`: the file the ACP server
//! (`silk-acp`) keeps its sessions in, so one conversation format serves both.
//! Three rules decide it:
//!
//! * **on by default, and off with one toggle.** `transcript_ledger` is an
//!   `INTERNAL` control (`true` unless a person unticked it), so no new input
//!   port appears and a saved v7 graph is unchanged;
//! * **nothing is created until there is something to write.** A scratch node —
//!   no `toolset`, so no root — and a node with the toggle off stay pure
//!   in-memory: no `.silk/`, no file, no disk write at all. Even a node that can
//!   persist does nothing on instantiation or [`AgentKernel::prepare`]; the
//!   directory appears with the first turn;
//! * **a ledger never costs an answer.** A `.silk/` that cannot be written (a
//!   read-only project, a file where the directory goes) is a status line and an
//!   `events` note, after the run has already answered.
//!
//! The ledger is opened through `runtime.ledgers`
//! ([`TranscriptLedger::open_at`]), never beside it: D62 is one handle per file
//! per process, and a second handle would be a second writer.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use serde_json::{json, Value};
use silk_core::agent_loop::{AgentLoop, RunEvent, RunIds, RunInput, DEFAULT_MAX_ROUNDS};
use silk_core::control::{merge_texts, Mode, RunControl, StopLevel};
use silk_core::message::Message;
use silk_core::outcome::RunOutcome;
use silk_core::pictures;
use silk_core::toolbox::{ApprovalPolicy, AutoPass, Risk, Tool, ToolBox, ToolSet};
use silk_core::{AgentEngine, Caps, DecisionScope, HookChain, RoleSpec, UsageLimits};
use silk_ledger::registry::{LedgerKind, LedgerRegistry};
use silk_ledger::transcript::{Links, TranscriptLedger};
use silk_mcp::McpBundle;
use silk_models::ModelHandle;
use silk_runtime::{RunHandle, RunSpec, SilkRuntime};
use silk_sandbox::{FileGrants, Sandbox};
use silk_wire::{RunId, StreamEvent};

use crate::kernel::{
    detached_error, ActionOutcome, ComputeOutcome, DetachedLive, DetachedOutcome, NodeError, Outputs,
    PortValues, SilkCx, SilkKernel,
};
use crate::ports;
use crate::registry::KindEntry;
use crate::workspace::{self, Workspace};

use super::chat_turn::ChatTurn;
use super::controls;
use super::hook_catalog;
use super::model_wire;
use super::mount::{self, Mounted};
use super::parse_declaration;
use super::prompt::{self, ACTION_CLEAR, ACTION_STOP, MODE_INTERRUPT, MODE_STEER};
use super::talk::{turn_id, Branch as TalkBranch, SharedTalk, Talk, TalkEdit, Usage as TalkUsage};
use super::toolbox;
use super::worker;

/// The kind's declaration (`declarations/silk.agent.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.agent.json");

/// The pulse/exec input a run starts on.
pub const RUN_PORT: &str = "run";
/// The answer, streamed and complete.
pub const RESPONSE_PORT: &str = "response";
/// The self-describing reply.
pub const OUTBOX_PORT: &str = "outbox";
/// The run's own events.
pub const EVENTS_PORT: &str = "events";
/// The one-shot end-of-run pulse.
pub const DONE_PORT: &str = "done";
/// The status display control.
pub const STATUS_CONTROL: &str = "status";
/// The decision display control.
pub const DECISION_CONTROL: &str = "decision";
/// What a run's progress says while a person is asked an approval or a question.
pub const WAITING_TEXT: &str = "waiting for an answer";
/// The chat control a delta is shown on (the renderer's own transcript).
pub const CHAT_CONTROL: &str = "chat";

/// What the status line says before anything ran (V6's own default).
pub const IDLE_STATUS: &str = "Idle.";

/// How long building the engine may take: the model registry resolving a pool or
/// an endpoint answers in milliseconds, and a wedged one is an error, not a hang.
pub const ENGINE_WAIT: Duration = Duration::from_secs(120);

/// How long one synchronous run may take. A detached run has no bound of its own
/// (a person can stop it); a `compute` holds a compute thread, so it does.
pub const RUN_WAIT: Duration = Duration::from_secs(1800);

/// The agent's name when its role does not give one.
pub const AGENT_NAME: &str = "agent";

/// The `INTERNAL` checkbox that keeps the run's turns in the sandbox root's
/// transcript ledger (§7.4). `true` unless a person unticked it: an
/// `INTERNAL` control is also an input on the canvas, so no port was added for
/// it and a saved v7 graph is unchanged.
pub const TRANSCRIPT_LEDGER_CONTROL: &str = "transcript_ledger";

/// The folder under a sandbox root that holds Silk's own state — the one
/// `silk-acp` writes its sessions into (`<root>/.silk/session.okf`).
pub const STATE_DIR: &str = ".silk";

/// What `<root>/.silk/` gets so a project's own git does not commit a
/// conversation: `.silk/` is Silk's, and every file in it is Silk's.
pub const STATE_IGNORE: &str = ".gitignore";

/// What that file says: every file in the folder, the ignore file included.
pub const STATE_IGNORE_TEXT: &str = "*\n";

/// How long saving the turns may take. It happens after the answer, on the
/// runtime, so a wedged ledger is a note rather than a hang.
pub const LEDGER_WAIT: Duration = Duration::from_secs(30);

/// What [`SilkCx::wait`] names for reading a saved conversation back, in both of
/// its errors.
pub const RESTORING: &str = "reading this node's transcript";

/// What [`SilkCx::wait`] names for writing a run's turns, in both of its errors.
pub const SAVING: &str = "saving this node's transcript";

/// A factory for the engine a run generates with.
///
/// The production path is the runtime's model registry, which is `async`; this
/// seam exists so a test can hand a `FakeEngine` over instead and prove the whole
/// lifecycle without a socket. `(model, session, system)` is exactly what
/// `ModelRegistry::engine` takes.
pub type EngineFactory =
    Arc<dyn Fn(&ModelHandle, &str, &str) -> Result<Box<dyn AgentEngine>, String> + Send + Sync>;

/// `silk.agent`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.agent", declaration: DECLARATION, make: new_kernel };

/// A new `silk.agent` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(AgentKernel::new())
}

/// A fresh id for a conversation, a session or a run.
fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// The first candidate conversation id this talk does not already hold.
fn unused_conv_id(talk: &Talk, mut candidate: impl FnMut() -> String) -> String {
    loop {
        let id = candidate();
        if talk.branch(&id).is_none() {
            return id;
        }
    }
}

/// The first candidate session id no branch already holds.
fn unused_session_id(talk: &Talk, mut candidate: impl FnMut() -> String) -> String {
    loop {
        let id = candidate();
        if talk.branches().iter().all(|branch| session_of(branch).as_deref() != Some(id.as_str())) {
            return id;
        }
    }
}

/// A correlation message the run answers: what arrived on `inbox`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inbound {
    /// The message's body, which is a prompt too when nothing else is wired.
    pub content: String,
    pub sender: String,
    pub correlation_id: String,
    pub kind: String,
    pub id: String,
}

/// Where the prompt came from, for the status line and for `outbox`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptSource {
    /// A message pulse on `run` (`silk.prompt`'s `chat`).
    Pulse,
    /// The `user_prompt` port.
    Port,
    /// The `inbox` message.
    Inbox,
}

impl PromptSource {
    pub fn as_str(self) -> &'static str {
        match self {
            PromptSource::Pulse => "the run pulse",
            PromptSource::Port => "user_prompt",
            PromptSource::Inbox => "inbox",
        }
    }
}

/// Everything one run needs, decided from the ports alone.
///
/// Pure on purpose: every refusal a person can act on (no model, an unreadable
/// budget, a broken message) is decided here, in one sentence, before a run is
/// registered — so a test needs no runtime and a node never leaves a token it
/// cannot settle.
#[derive(Clone, Debug)]
pub struct Prepared {
    pub prompt: String,
    pub source: PromptSource,
    pub inbound: Option<Inbound>,
    pub model: ModelHandle,
    pub system: String,
    pub role: RoleSpec,
    pub caps: Option<Caps>,
    /// The tools the wired toolset ticks, in name order.
    pub selection: Vec<String>,
    /// The sandbox roots the toolset names; `roots[0]` is the working root.
    pub roots: Vec<String>,
    /// The grant, already narrowed to the sandbox ceiling.
    pub permissions: Value,
    /// Whether the run's turns should be kept in the sandbox root's transcript
    /// ledger ([`TRANSCRIPT_LEDGER_CONTROL`], `true` by default).
    pub transcript_ledger: bool,
    /// The knowledge-graph recipe a `silk.okf_tools` toolset names, if any.
    pub knowledge: Option<toolbox::KnowledgeRecipe>,
    /// The toolchains wired into the toolset's box.
    pub toolchains: Vec<silk_tools::ToolchainEnv>,
    /// The MCP bundle wired into the toolset's box.
    pub mcp: McpBundle,
    /// The hooks the toolset and the role tick, fresh for this run.
    pub hooks: HookChain,
    /// The worktree this run works in, when a Workspace is wired.
    pub workspace: Option<Workspace>,
    /// Up to which risk a call runs without a question, unless the role says.
    pub auto_pass: AutoPass,
}

impl Prepared {
    /// The name a run registers under: the role's, or [`AGENT_NAME`].
    pub fn agent_name(&self) -> String {
        let name = self.role.name.trim();
        if name.is_empty() {
            AGENT_NAME.to_string()
        } else {
            name.to_string()
        }
    }

    /// The sandbox root whose `.silk/` holds this run's transcript ledger, when
    /// the node keeps one and that root is a directory *now*.
    ///
    /// An agent in a worktree keeps its conversation with the *project*: the
    /// worktree is meant to be removed, and the conversation is not. It also
    /// keeps the session database's program from holding a file open in there,
    /// which on Windows blocks the removal.
    ///
    /// A root that was deleted since the graph was saved keeps the run
    /// answering in memory: the same rule `toolbox_for` applies to a sandbox it
    /// cannot build.
    pub fn ledger_root(&self) -> Option<PathBuf> {
        if !self.transcript_ledger {
            return None;
        }
        let root = match &self.workspace {
            Some(workspace) => PathBuf::from(&workspace.project),
            None => PathBuf::from(self.roots.first()?),
        };
        root.is_dir().then_some(root)
    }
}

/// Where this node's turns are being kept: the conversation in the sandbox
/// root's transcript ledger, and how much of `history` it already holds.
///
/// Saved with the node ([`AgentKernel::state_value`]), so a reload appends to
/// the same conversation at the same offset instead of starting a second one or
/// repeating the turns it already has.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TranscriptState {
    /// The conversation `transcript.create` opened, once one has been opened.
    pub conv_id: Option<String>,
    /// The sandbox root whose `.silk/session.okf` holds it.
    pub root: Option<PathBuf>,
    /// How many of `history`'s turns it already holds, oldest first.
    pub persisted_turns: usize,
    /// Whether that persisted prefix already carries the ledger's row ids.
    /// A released graph's synthetic `hN` ids need one reconciliation read.
    pub row_ids: bool,
}

fn lock_talk(talk: &SharedTalk) -> MutexGuard<'_, Talk> {
    talk.lock().unwrap_or_else(|error| error.into_inner())
}

fn transcript_of(branch: &TalkBranch) -> TranscriptState {
    TranscriptState {
        conv_id: branch
            .extra
            .get("ledger_conv_id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .map(str::to_string),
        root: branch
            .extra
            .get("ledger_root")
            .and_then(Value::as_str)
            .filter(|root| !root.is_empty())
            .map(PathBuf::from),
        persisted_turns: branch
            .extra
            .get("persisted_turns")
            .and_then(Value::as_u64)
            .map(|turns| turns as usize)
            .unwrap_or_default(),
        row_ids: branch.extra.get("ledger_row_ids").and_then(Value::as_bool).unwrap_or(false),
    }
}

fn store_transcript(branch: &mut TalkBranch, transcript: &TranscriptState) {
    branch.extra["ledger_conv_id"] = json!(transcript.conv_id);
    branch.extra["ledger_root"] = json!(transcript.root.as_ref().map(|root| root.display().to_string()));
    branch.extra["persisted_turns"] = json!(transcript.persisted_turns);
    if transcript.row_ids {
        branch.extra["ledger_row_ids"] = json!(true);
    } else if let Some(fields) = branch.extra.as_object_mut() {
        fields.remove("ledger_row_ids");
    }
}

fn session_of(branch: &TalkBranch) -> Option<String> {
    branch
        .extra
        .get("session")
        .and_then(Value::as_str)
        .filter(|session| !session.is_empty())
        .map(str::to_string)
}

fn set_session(branch: &mut TalkBranch, session: &str) {
    branch.extra["session"] = json!(session);
}

fn shared_talk(conv: String, session: String) -> SharedTalk {
    let mut talk = Talk::new(conv);
    talk.cursors = true;
    set_session(talk.current_mut(), &session);
    Arc::new(Mutex::new(talk))
}

/// A run's point-in-time view of the current branch.
#[derive(Clone, Debug)]
struct RunSnapshot {
    conv: String,
    session: String,
    history: Vec<Value>,
    transcript: TranscriptState,
}

/// Take the current branch's snapshot and the origin a fork or rewind left for
/// its next run. Silk's engine receives the kept turns in full; the origin's
/// session still names the model-affinity session, and its cursor remains on
/// the turn for an agent that can use it.
fn snapshot(talk: &SharedTalk) -> RunSnapshot {
    let mut held = lock_talk(talk);
    let origin = held.current().origin.clone();
    let mut session = session_of(held.current())
        .unwrap_or_else(|| unused_session_id(&held, || format!("session-{}", next_id())));
    if let Some(origin) = origin {
        if !origin.session.is_empty() {
            session = origin.session;
        }
    }
    let current = held.current_mut();
    current.origin = None;
    set_session(current, &session);
    RunSnapshot {
        conv: current.id.clone(),
        session,
        history: current.turns.clone(),
        transcript: transcript_of(current),
    }
}

fn aim_shared_transcript(talk: &SharedTalk, root: Option<&Path>) {
    let mut held = lock_talk(talk);
    let current = held.current_mut();
    let mut transcript = transcript_of(current);
    aim_transcript(&mut transcript, root);
    store_transcript(current, &transcript);
}

/// Clear only the shared current branch, preserving its ledger root and every
/// other branch. New ids keep model affinity away from the cleared prefix.
fn clear_shared(talk: &SharedTalk) {
    let mut held = lock_talk(talk);
    let root = transcript_of(held.current()).root;
    let conv = unused_conv_id(&held, || format!("conv-{}", next_id()));
    let session = unused_session_id(&held, || format!("session-{}", next_id()));
    held.clear(conv);
    let current = held.current_mut();
    set_session(current, &session);
    store_transcript(current, &TranscriptState { root, ..TranscriptState::default() });
}

/// Stamp a run's turns into the shared current branch and answer the turns and
/// ledger cursor a persist step needs.
fn stamp_shared(talk: &SharedTalk, turns: Vec<Value>, now: &str) -> (Vec<Value>, TranscriptState) {
    let mut held = lock_talk(talk);
    held.stamp(turns, now);
    (held.current().turns.clone(), transcript_of(held.current()))
}

/// Publish persisted turns and apply each temporary-id -> ledger-row-id mapping
/// in every branch, so turns two branches share keep one id.
/// Apply temporary-id -> ledger-row-id mappings to every branch, so turns two
/// branches share keep one id.
fn remap_turn_ids(talk: &mut Talk, persisted_ids: &[(String, String)]) {
    let ids: HashMap<String, String> = persisted_ids.iter().cloned().collect();
    if ids.is_empty() {
        return;
    }
    for branch in talk.branches_mut() {
        for turn in &mut branch.turns {
            let Some(fields) = turn.as_object_mut() else { continue };
            let Some(before) = fields.get("id").and_then(Value::as_str).map(str::to_string) else {
                continue;
            };
            if let Some(after) = ids.get(&before) {
                fields.insert("id".to_string(), json!(after));
            }
        }
    }
}

fn store_persisted(
    talk: &SharedTalk,
    turns: Vec<Value>,
    transcript: TranscriptState,
    persisted_ids: &[(String, String)],
    now: &str,
) {
    let mut held = lock_talk(talk);
    remap_turn_ids(&mut held, persisted_ids);
    let current = held.current_mut();
    current.turns = turns;
    current.at = Some(now.to_string());
    store_transcript(current, &transcript);
}

enum LedgerEdit {
    Fork { conv: String, at: Option<String>, label: String },
    Rewind { conv: String, at: Option<String> },
}

struct PendingLedger {
    branch: String,
    root: PathBuf,
    kept: usize,
    edit: LedgerEdit,
}

async fn change_ledger(ledgers: &LedgerRegistry, root: &Path, edit: LedgerEdit) -> Result<String, String> {
    let path = LedgerKind::Transcript.path_in(root);
    let ledger = TranscriptLedger::open_at(ledgers, &path).await.map_err(|error| at(&path, error))?;
    match edit {
        LedgerEdit::Fork { conv, at: kept, label } => {
            ledger.fork_in_place(&conv, kept.as_deref(), &label).await.map_err(|error| at(&path, error))
        }
        LedgerEdit::Rewind { conv, at: kept } => {
            ledger.rewind(&conv, kept.as_deref(), None).await.map_err(|error| at(&path, error))?;
            Ok(conv)
        }
    }
}

fn edit_error(error: super::talk::TalkError) -> NodeError {
    NodeError::new(error.message)
}

/// Change the shared conversations first, then try to make the branch's ledger
/// match. A ledger refusal never undoes the person's edit: the cleared cursor
/// makes the next run open a fresh conversation and persist the kept turns.
fn edit_shared_talk(
    talk: &SharedTalk,
    edit: &TalkEdit,
    cx: &mut SilkCx<'_>,
) -> Result<Option<String>, NodeError> {
    if matches!(edit, TalkEdit::Fork { .. } | TalkEdit::Rewind { .. }) {
        let root = transcript_of(lock_talk(talk).current()).root;
        if let Some(message) = restore_ledger(talk, root, cx) {
            cx.stream(EVENTS_PORT, json!({"type": "transcript_ledger_failed", "message": message}));
        }
    }
    let now = silk_ledger::now_timestamp();
    let (draft, pending) = {
        let mut held = lock_talk(talk);
        match edit {
            TalkEdit::Fork { entry } => {
                let old = transcript_of(held.current());
                let new_id = unused_conv_id(&held, || format!("conv-{}", next_id()));
                let draft = held.fork(entry, new_id, &now).map_err(edit_error)?;
                let branch = held.current().id.clone();
                let at = held.current().turns.last().and_then(turn_id).map(str::to_string);
                let kept = held.current().turns.len();
                let label = held.label_of(&branch);
                {
                    let current = held.current_mut();
                    store_transcript(
                        current,
                        &TranscriptState { root: old.root.clone(), ..TranscriptState::default() },
                    );
                }
                let pending = match (old.root, old.conv_id) {
                    (Some(root), Some(conv)) => {
                        Some(PendingLedger { branch, root, kept, edit: LedgerEdit::Fork { conv, at, label } })
                    }
                    _ => None,
                };
                (draft, pending)
            }
            TalkEdit::Rewind { entry } => {
                let old = transcript_of(held.current());
                let draft = held.rewind(entry, &now).map_err(edit_error)?;
                let branch = held.current().id.clone();
                let at = held.current().turns.last().and_then(turn_id).map(str::to_string);
                let kept = held.current().turns.len();
                {
                    let current = held.current_mut();
                    store_transcript(
                        current,
                        &TranscriptState { root: old.root.clone(), ..TranscriptState::default() },
                    );
                }
                let pending = match (old.root, old.conv_id) {
                    (Some(root), Some(conv)) => {
                        Some(PendingLedger { branch, root, kept, edit: LedgerEdit::Rewind { conv, at } })
                    }
                    _ => None,
                };
                (draft, pending)
            }
            TalkEdit::Switch { branch } => {
                held.switch(branch).map_err(edit_error)?;
                (None, None)
            }
            TalkEdit::Remove { branch } => {
                held.remove(branch).map_err(edit_error)?;
                (None, None)
            }
        }
    };
    let Some(PendingLedger { branch, root, kept, edit }) = pending else {
        return Ok(draft);
    };
    let Some(runtime) = cx.runtime_arc().cloned() else {
        cx.stream(
            EVENTS_PORT,
            json!({"type": "transcript_ledger_failed", "message": "this node has no runtime for its transcript ledger"}),
        );
        return Ok(draft);
    };
    let wait_root = root.clone();
    let waited = cx.wait("changing this node's transcript", LEDGER_WAIT, async move {
        change_ledger(&runtime.ledgers, &wait_root, edit).await
    });
    match waited {
        Ok(Ok(conv)) => {
            let mut held = lock_talk(talk);
            if let Some(branch) = held.branches_mut().iter_mut().find(|candidate| candidate.id == branch) {
                store_transcript(
                    branch,
                    &TranscriptState {
                        conv_id: Some(conv),
                        root: Some(root),
                        persisted_turns: kept,
                        row_ids: true,
                    },
                );
            }
        }
        Ok(Err(message)) => {
            cx.stream(EVENTS_PORT, json!({"type": "transcript_ledger_failed", "message": message}));
        }
        Err(error) => {
            cx.stream(EVENTS_PORT, json!({"type": "transcript_ledger_failed", "message": error.message}));
        }
    }
    Ok(draft)
}

/// The kernel: the conversation, the run in flight, and what waits behind it.
pub struct AgentKernel {
    /// The conversations, shared with the panel and this node's runs.
    talk: SharedTalk,
    /// The run this node started, while it is live.
    active: Option<RunId>,
    /// A message that arrived while nothing was running: the next evaluation's
    /// prompt.
    pending_prompt: Option<String>,
    /// A bare pulse arrived during a run: the run after this one was asked for.
    run_queued: bool,
    /// Clear was pressed during a run: it happens when the run ends. Shared
    /// with the detached task, which cannot borrow the kernel.
    clear_pending: Arc<AtomicBool>,
    /// How the last synchronous run ended, for the status line.
    last_outcome: Option<String>,
    /// A test's engine seam; `None` is the runtime's model registry.
    engines: Option<EngineFactory>,
    /// Tools the kind mounts on top of the toolset (the Orchestrator's
    /// delegation tools). Empty for a plain agent.
    mounts: Vec<Arc<dyn Tool>>,
    /// Instructions composed after the role's and before the `system_prompt`
    /// port's: the Orchestrator's delegation note lives here.
    extra_instruction: String,
    /// The limits the loop runs under, when a kind shares one with its children:
    /// the Orchestrator's fan-out is one budget, not a cap per worker (D26).
    /// `None` builds them from the ports.
    shared_limits: Option<Arc<UsageLimits>>,
}

impl Default for AgentKernel {
    fn default() -> Self {
        Self {
            talk: shared_talk(format!("conv-{}", next_id()), format!("session-{}", next_id())),
            active: None,
            pending_prompt: None,
            run_queued: false,
            clear_pending: Arc::new(AtomicBool::new(false)),
            last_outcome: None,
            engines: None,
            mounts: Vec::new(),
            extra_instruction: String::new(),
            shared_limits: None,
        }
    }
}

impl std::fmt::Debug for AgentKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let held = lock_talk(&self.talk);
        let current = held.current();
        let transcript = transcript_of(current);
        f.debug_struct("AgentKernel")
            .field("conv_id", &current.id)
            .field("session_id", &session_of(current))
            .field("history", &current.turns.len())
            .field("active", &self.active)
            .field("pending", &self.pending_prompt.is_some())
            .field("persisted_turns", &transcript.persisted_turns)
            .finish_non_exhaustive()
    }
}

impl AgentKernel {
    /// A kernel with a fresh conversation and no run.
    pub fn new() -> Self {
        Self::default()
    }

    /// This kernel with *factory* where the runtime's model registry would be.
    #[must_use]
    pub fn with_engine_factory(mut self, factory: EngineFactory) -> Self {
        self.engines = Some(factory);
        self
    }

    /// The conversation's id (D47's affinity key).
    pub fn conv_id(&self) -> String {
        lock_talk(&self.talk).current().id.clone()
    }

    /// The run session's id.
    pub fn session_id(&self) -> String {
        let held = lock_talk(&self.talk);
        session_of(held.current()).unwrap_or_default()
    }

    /// The restored or completed history, as JSON turns.
    pub fn history(&self) -> Vec<Value> {
        lock_talk(&self.talk).current().turns.clone()
    }

    /// Where this node's turns are kept, and how many are in the ledger.
    pub fn transcript(&self) -> TranscriptState {
        transcript_of(lock_talk(&self.talk).current())
    }

    /// The conversation this node appends to, once one has been opened.
    pub fn ledger_conv_id(&self) -> Option<String> {
        self.transcript().conv_id
    }

    /// How many of [`history`](Self::history)'s turns the ledger already holds.
    pub fn persisted_turns(&self) -> usize {
        self.transcript().persisted_turns
    }

    /// The run this node started, while it is live.
    pub fn active_run(&self) -> Option<&RunId> {
        self.active.as_ref()
    }

    /// How the last run ended, when this kernel ran it synchronously.
    pub fn last_outcome(&self) -> Option<&str> {
        self.last_outcome.as_deref()
    }

    /// Whether a message or a pulse is waiting for the run to end.
    pub fn is_queued(&self) -> bool {
        self.run_queued || self.pending_prompt.is_some()
    }

    /// Whether Clear is waiting for the run to end.
    pub fn is_clear_pending(&self) -> bool {
        self.clear_pending.load(Ordering::Acquire)
    }

    /// Tools this kind mounts on top of the wired toolset.
    pub fn set_mounts(&mut self, mounts: Vec<Arc<dyn Tool>>) {
        self.mounts = mounts;
    }

    /// Instructions composed into the system prompt after the role's.
    pub fn set_extra_instruction(&mut self, instruction: impl Into<String>) {
        self.extra_instruction = instruction.into();
    }

    /// Share one budget with the runs this kernel starts (§6.5, D26).
    pub fn set_shared_limits(&mut self, limits: Arc<UsageLimits>) {
        self.shared_limits = Some(limits);
    }

    /// Drop any shared budget (e.g. when an orchestrator's workers are unwired).
    pub fn clear_shared_limits(&mut self) {
        self.shared_limits = None;
    }

    /// The limits this kernel's loop runs under, if one was shared.
    pub fn shared_limits(&self) -> Option<&Arc<UsageLimits>> {
        self.shared_limits.as_ref()
    }

    /// The engine factory, for a test that wants to check what was handed over.
    pub fn engine_factory(&self) -> Option<&EngineFactory> {
        self.engines.as_ref()
    }

    /// The state a run leaves behind: the conversation, its ids, and where its
    /// turns are kept.
    ///
    /// The three ledger fields travel with the history so a reload continues the
    /// same conversation at the same offset: `persisted_turns` is how much of
    /// `history` the file already has, which is what keeps a resumed node from
    /// appending the turns it was saved with a second time.
    pub fn state_value(&self) -> Value {
        let mut state = lock_talk(&self.talk).to_state();
        state["session_id"] = json!(self.session_id());
        if let Some(prompt) = &self.pending_prompt {
            state["pending_prompt"] = json!(prompt);
        }
        state
    }

    /// Whether a run is live right now.
    pub fn is_running(&mut self, cx: &SilkCx<'_>) -> bool {
        active_handle(&mut self.active, cx).is_some()
    }

    /// Show *text* on the status control.
    pub fn show_status(&self, cx: &mut SilkCx<'_>, text: impl Into<String>) {
        show_status(cx, text);
    }

    /// Decide everything one run needs from the ports, or say what is missing.
    ///
    /// The order is the order a person would fix them: the message, the model,
    /// the role, the budget, the tools.
    pub fn prepare(&self, inputs: &PortValues) -> Result<Prepared, String> {
        let inbox_value = inputs.get("inbox").cloned().unwrap_or(Value::Null);
        ports::validate("agent_message", &inbox_value).map_err(|error| error.message)?;
        let inbound = inbound_of(&inbox_value);

        let port_prompt = inputs.text("user_prompt").map_err(|error| error.message)?;
        let (prompt, source) = match (&self.pending_prompt, port_prompt.is_empty()) {
            (Some(pending), _) if !pending.trim().is_empty() => {
                (pending.trim().to_string(), PromptSource::Pulse)
            }
            (_, false) => (port_prompt, PromptSource::Port),
            _ => match inbound.as_ref().map(|message| message.content.trim()) {
                Some(content) if !content.is_empty() => (content.to_string(), PromptSource::Inbox),
                _ => {
                    return Err(
                        "this agent has nothing to answer: wire a Silk Prompt's `chat` into `run`, or \
                         text into `user_prompt`"
                            .to_string(),
                    )
                }
            },
        };

        let model_value = inputs.get("model_obj").cloned().unwrap_or(Value::Null);
        ports::validate("model_handle", &model_value).map_err(|error| error.message)?;
        let model = model_wire::from_value(&model_value).ok_or_else(|| {
            "no model connected: wire a GGUF Loader or a Model node into `model_obj`, so the run has \
             something to generate with"
                .to_string()
        })?;

        let role = role_spec(inputs.get("role"));
        let system_text = inputs.text("system_prompt").map_err(|error| error.message)?;
        let system = compose_system(&role.instructions, &self.extra_instruction, &system_text);

        let caps = worker::parse_budget(inputs.get("budget").cloned().unwrap_or(Value::Null))?;

        let toolset = inputs.get("toolset").cloned().unwrap_or(Value::Null);
        if !toolset.is_null() {
            ports::validate("silk_toolset", &toolset).map_err(|error| error.message)?;
        }
        let wired_workspace = inputs.get("workspace").cloned().unwrap_or(Value::Null);
        ports::validate("silk_workspace", &wired_workspace).map_err(|error| error.message)?;
        let wired_workspace =
            Workspace::from_value(&wired_workspace).map_err(|message| format!("'workspace' {message}"))?;

        let transcript_ledger =
            controls::flag(inputs, TRANSCRIPT_LEDGER_CONTROL, true).map_err(|error| error.message)?;

        let wired = inputs.get("permissions").cloned().unwrap_or(Value::Null);
        ports::validate("file_permissions", &wired).map_err(|error| error.message)?;
        // D16/D18: the sandbox roots are the hard ceiling, and a grant outside
        // them is dropped rather than honoured. Narrowing is the only direction
        // a port may ever move a grant. A wired grant wins over the toolset's
        // own; with nothing wired the toolset's travels on.
        let plan = mount::ToolMount::from_toolset(&toolset);
        let plan = if ports::truthy(&wired) { plan.with_permissions(wired) } else { plan };
        let plan = plan.resolve(wired_workspace)?;
        let mount::ToolMount {
            selection,
            roots,
            permissions,
            knowledge,
            toolchains,
            mcp,
            workspace,
            auto_pass,
            ..
        } = plan;

        Ok(Prepared {
            prompt,
            source,
            inbound,
            model,
            system,
            role,
            caps,
            selection,
            roots,
            permissions,
            transcript_ledger,
            knowledge,
            toolchains,
            mcp,
            hooks: hook_catalog::chain(Some(&toolset), inputs.get("role")),
            workspace,
            auto_pass,
        })
    }

    /// Stop the live run: soft first, force on a second ask (Python's
    /// press-twice, reaching the same [`RunControl`] the registry holds).
    pub fn stop(&mut self, force: bool, cx: &mut SilkCx<'_>) -> ActionOutcome {
        match active_handle(&mut self.active, cx) {
            Some(handle) => {
                let escalate = force || handle.control().stop_level() >= StopLevel::Soft;
                handle.request_stop(escalate);
                let line = if escalate {
                    "Cutting the action now."
                } else {
                    "Stopping after this action; press Stop again to cut it now."
                };
                self.show_status(cx, line);
            }
            None => self.show_status(cx, "Nothing is running."),
        }
        ActionOutcome::Continue
    }

    /// Clear the conversation, now or as soon as the run ends.
    ///
    /// The ids rotate with the history: D47 keys model affinity by the session,
    /// and a cleared conversation must not keep the old prefix warm.
    pub fn clear(&mut self, cx: &mut SilkCx<'_>) -> ActionOutcome {
        if active_handle(&mut self.active, cx).is_some() {
            self.clear_pending.store(true, Ordering::Release);
            self.show_status(cx, "Clear queued: this happens when the run ends.");
            return ActionOutcome::Continue;
        }
        clear_shared(&self.talk);
        // §7.4: the next run opens a fresh conversation in the ledger. The one
        // that was cleared stays in the file — a transcript is a record, not a
        // window — so only this node's pointer moves.
        self.pending_prompt = None;
        self.run_queued = false;
        self.clear_pending.store(false, Ordering::Release);
        self.last_outcome = None;
        cx.stream(EVENTS_PORT, json!({"type": "context_cleared"}));
        self.show_status(cx, "Context cleared.");
        ActionOutcome::Continue
    }

    /// A message arrived: steer or interrupt the run, or wait for the next one.
    pub fn message(&mut self, text: &str, mode: &str, cx: &mut SilkCx<'_>) -> ActionOutcome {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return ActionOutcome::Continue;
        }
        match active_handle(&mut self.active, cx) {
            Some(handle) => {
                let (mode, line) = match mode {
                    MODE_STEER => (Mode::Steer, format!("Steering: {trimmed}")),
                    MODE_INTERRUPT => (Mode::Interrupt, format!("Interrupting with: {trimmed}")),
                    _ => (Mode::Queue, format!("Answered next: {trimmed}")),
                };
                if handle.control().post(trimmed, mode).is_none() {
                    // The run has given its last answer and is being saved.
                    self.wait_for_next(trimmed);
                    return ActionOutcome::Reevaluate;
                }
                self.show_status(cx, line);
                ActionOutcome::Continue
            }
            None => {
                // Nothing to steer: the message becomes the next run's prompt,
                // which is what a queued send means when the agent is idle.
                self.wait_for_next(trimmed);
                ActionOutcome::Reevaluate
            }
        }
    }

    /// Keep *text* for the next run, after what already waits for it.
    fn wait_for_next(&mut self, text: &str) {
        self.pending_prompt = Some(match self.pending_prompt.take() {
            Some(before) if !before.trim().is_empty() => format!("{before}\n\n{text}"),
            _ => text.to_string(),
        });
    }

    /// A pulse with no payload: start a run, or queue one behind the live run.
    pub fn bare_pulse(&mut self, cx: &mut SilkCx<'_>) -> ActionOutcome {
        if active_handle(&mut self.active, cx).is_some() {
            self.run_queued = true;
            self.show_status(cx, "A run is queued for when this one ends.");
            ActionOutcome::Continue
        } else {
            ActionOutcome::Reevaluate
        }
    }

    /// Start the run detached, or refuse before anything is registered.
    ///
    /// The registration happens **synchronously**, before the task is spawned, so
    /// a Stop issued a microsecond after the token went back still finds its
    /// control (that is `RunRegistry::start`'s whole rule). The task then
    /// resolves the engine, runs the loop, forwards every event to `live`, and
    /// `finish`es exactly once — including when it cannot start at all, which is
    /// the one case that would otherwise be a stuck node.
    pub fn run_detached(
        &mut self,
        inputs: &PortValues,
        cx: &mut SilkCx<'_>,
    ) -> Result<ComputeOutcome, NodeError> {
        let live = cx
            .detached_live()
            .ok_or_else(|| NodeError::new("this node was asked to detach without a live sink"))?;
        let runtime = runtime_of(cx)?;
        let mut prepared = ready(self.prepare(inputs), cx)?;
        let mounted = mount_for(&self.mounts, &prepared, &self.conv_id(), cx)?;
        mount::apply_mounted_role(&mut prepared.role, &mounted.mcp_tools);
        let mcp_wired = prepared.mcp.enabled().next().is_some();
        let Mounted { toolbox, mcp_tools, mcp_notes } = mounted;
        let ledger_root = prepared.ledger_root();
        aim_shared_transcript(&self.talk, ledger_root.as_deref());
        let snapshot = snapshot(&self.talk);
        let job = RunJob::open(
            cx,
            runtime,
            prepared,
            toolbox,
            DeliveryMode::Detached(live),
            self.talk.clone(),
            self.clear_pending.clone(),
        )
        .with_mcp(mcp_wired, mcp_tools.len(), mcp_notes)
        .identified(
            &snapshot.conv,
            &snapshot.session,
            &snapshot.history,
            self.engines.clone(),
            self.shared_limits.clone(),
        );
        let run_id = job.deliver_detached(snapshot.transcript, cx)?;
        self.active = Some(run_id.clone());
        self.pending_prompt = None;
        Ok(ComputeOutcome::Detached { token: run_id.to_string() })
    }

    /// Run synchronously, through [`SilkCx::wait`], and answer with the outputs.
    pub fn run_sync(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let runtime = runtime_of(cx)?;
        let mut prepared = ready(self.prepare(inputs), cx)?;
        let mounted = mount_for(&self.mounts, &prepared, &self.conv_id(), cx)?;
        mount::apply_mounted_role(&mut prepared.role, &mounted.mcp_tools);
        let mcp_wired = prepared.mcp.enabled().next().is_some();
        let Mounted { toolbox, mcp_tools, mcp_notes } = mounted;
        let ledger_root = prepared.ledger_root();
        aim_shared_transcript(&self.talk, ledger_root.as_deref());
        // A saved node whose turns are not in its state resumes from the file,
        // here rather than inside the run: this path answers in place, so its
        // history has to be complete before the run snapshots it.
        if let Some(message) = restore_ledger(&self.talk, ledger_root.clone(), cx) {
            cx.stream(EVENTS_PORT, json!({"type": "transcript_ledger_failed", "message": message}));
        }
        let snapshot = snapshot(&self.talk);
        let job = RunJob::open(
            cx,
            runtime,
            prepared,
            toolbox,
            DeliveryMode::Sync,
            self.talk.clone(),
            self.clear_pending.clone(),
        )
        .with_mcp(mcp_wired, mcp_tools.len(), mcp_notes)
        .identified(
            &snapshot.conv,
            &snapshot.session,
            &snapshot.history,
            self.engines.clone(),
            self.shared_limits.clone(),
        );
        let delivered = job.deliver_sync(snapshot.transcript, cx)?;
        self.active = None;
        self.pending_prompt = None;
        self.run_queued = false;
        self.last_outcome = Some(delivered.outcome);
        if delivered.cleared {
            self.clear_pending.store(false, Ordering::Release);
        }
        self.show_status(cx, delivered.line);
        Ok(delivered.outputs)
    }
}

impl SilkKernel for AgentKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        self.run_sync(inputs, cx)
    }

    fn compute_or_detach(
        &mut self,
        inputs: &PortValues,
        cx: &mut SilkCx<'_>,
    ) -> Result<ComputeOutcome, NodeError> {
        if cx.detached_live().is_some() {
            self.run_detached(inputs, cx)
        } else {
            self.run_sync(inputs, cx).map(ComputeOutcome::Done)
        }
    }

    fn on_pulse(
        &mut self,
        port: &str,
        payload: &Value,
        cx: &mut SilkCx<'_>,
    ) -> Result<ActionOutcome, NodeError> {
        if port != RUN_PORT {
            return Ok(ActionOutcome::Continue);
        }
        match pulse_action(payload) {
            Some(ACTION_STOP) => {
                let force = payload.get("force").and_then(Value::as_bool).unwrap_or(false);
                Ok(self.stop(force, cx))
            }
            Some(ACTION_CLEAR) => Ok(self.clear(cx)),
            _ => match prompt::text_of(payload) {
                Ok(Some(text)) => {
                    let mode = prompt::mode_of(payload);
                    Ok(self.message(&text, &mode, cx))
                }
                Ok(None) => Ok(self.bare_pulse(cx)),
                Err(error) => Err(error),
            },
        }
    }

    fn on_action(&mut self, action: &str, cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        match action {
            "btn_run" | "run" => {
                if self.is_running(cx) {
                    // A second press of Run on a live run is a stop, escalating
                    // exactly as the Stop button does.
                    Ok(self.stop(false, cx))
                } else {
                    Ok(ActionOutcome::Reevaluate)
                }
            }
            "btn_clear" | "clear" => Ok(self.clear(cx)),
            _ => Ok(ActionOutcome::Continue),
        }
    }

    fn cancel_detached(&mut self, token: &str, cx: &mut SilkCx<'_>) {
        let id = RunId::from(token);
        if let Some(runtime) = cx.runtime() {
            if let Some(handle) = runtime.runs.get(&id) {
                // Force and abort: a cancel says "now", and a run that ignores it
                // past its bound is the Python behaviour G8 complains about.
                handle.request_stop(true);
                handle.abort();
            }
        }
        if self.active.as_ref() == Some(&id) {
            self.active = None;
            self.show_status(cx, "Cancelled.");
        }
    }

    fn get_state(&self) -> Value {
        self.state_value()
    }

    fn talk(&self) -> Option<SharedTalk> {
        Some(self.talk.clone())
    }

    fn restore_talk(&mut self, cx: &mut SilkCx<'_>) -> Result<(), NodeError> {
        let root = transcript_of(lock_talk(&self.talk).current()).root;
        if let Some(message) = restore_ledger(&self.talk, root, cx) {
            cx.stream(EVENTS_PORT, json!({"type": "transcript_ledger_failed", "message": message}));
        }
        Ok(())
    }

    fn edit_talk(&mut self, edit: &TalkEdit, cx: &mut SilkCx<'_>) -> Result<Option<String>, NodeError> {
        edit_shared_talk(&self.talk, edit, cx)
    }

    fn set_state(&mut self, state: &Value) {
        let mut normalized = state.clone();
        if normalized.get("history").and_then(Value::as_array).is_none() {
            // A V6 node's own blob: `state.silk_agent.history`.
            normalized["history"] = json!(saved_history(state));
        }
        let mut talk = Talk::from_state(&normalized);
        talk.cursors = true;
        // This kind's model comes over a wire; it has no option list of its own.
        talk.options.clear();
        for branch in talk.branches_mut() {
            let legacy = branch
                .extra
                .get("session_id")
                .and_then(Value::as_str)
                .filter(|session| !session.is_empty())
                .map(str::to_string);
            if session_of(branch).is_none() {
                if let Some(session) = legacy {
                    set_session(branch, &session);
                }
            }
            if let Some(fields) = branch.extra.as_object_mut() {
                fields.remove("session_id");
                fields.remove("pending_prompt");
            }
        }
        *lock_talk(&self.talk) = talk;
        // A restored node is idle: nothing is live, while a queued prompt
        // persisted via `set_state` survives the restore.
        self.active = None;
        self.pending_prompt =
            state.get("pending_prompt").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
        self.run_queued = false;
        self.clear_pending.store(false, Ordering::Release);
    }
}

/// What one spawned run builds its loop from: the ports it answers with, the
/// conversation its events are stamped with, and the turns it restores.
struct RunContext<'a> {
    prepared: &'a Prepared,
    conv: &'a str,
    history: &'a [Value],
}

/// How a run's answer reaches the graph.
enum DeliveryMode {
    /// Inside a blocking `compute`: the events are collected and replayed
    /// when it returns.
    Sync,
    /// On a task of its own: each event goes to the live sink as it lands.
    Detached(Arc<dyn DetachedLive>),
}

/// The event times a run's turns need when its history is stamped. Only the
/// small identity of an event is kept, not another copy of its payload.
#[derive(Default)]
struct TurnClock {
    users: Vec<(String, String)>,
    calls: HashMap<String, String>,
    results: HashMap<String, String>,
    answers: Vec<(String, String)>,
}

impl TurnClock {
    fn note(&mut self, event: &RunEvent) {
        let at = || silk_ledger::time::iso_at(event.ts).unwrap_or_else(silk_ledger::now_timestamp);
        match &event.event {
            StreamEvent::Steered { text, .. } => self.users.push((text.clone(), at())),
            StreamEvent::ToolCall { call_id, .. } => {
                self.calls.insert(call_id.clone(), at());
            }
            StreamEvent::ToolResult { call_id, .. } => {
                self.results.insert(call_id.clone(), at());
            }
            StreamEvent::FinalResult { text, .. } | StreamEvent::RunResult { text, .. } => {
                self.answers.push((text.clone(), at()));
            }
            _ => {}
        }
    }

    fn apply(&mut self, turns: &mut [Value], previous_len: usize, started_at: &str, ended_at: &str) {
        let mut initial = true;
        for (index, turn) in turns.iter_mut().enumerate() {
            let role = turn.get("role").and_then(Value::as_str).unwrap_or_default();
            let content = turn.get("content").and_then(Value::as_str).unwrap_or_default();
            let at = match role {
                "user" if initial && index >= previous_len => {
                    initial = false;
                    started_at.to_string()
                }
                "user" => take_time(&mut self.users, content).unwrap_or_else(|| ended_at.to_string()),
                "tool" => turn
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .and_then(|call| self.results.get(call).cloned())
                    .unwrap_or_else(|| ended_at.to_string()),
                "assistant" => {
                    let call = turn
                        .get("tool_calls")
                        .and_then(Value::as_array)
                        .and_then(|calls| calls.first())
                        .and_then(|call| call.get("call_id"))
                        .and_then(Value::as_str);
                    match call {
                        Some(call) => self.calls.get(call).cloned().unwrap_or_else(|| ended_at.to_string()),
                        None => take_time(&mut self.answers, content).unwrap_or_else(|| ended_at.to_string()),
                    }
                }
                _ => ended_at.to_string(),
            };
            turn["at"] = json!(at);
        }
    }
}

fn take_time(times: &mut Vec<(String, String)>, text: &str) -> Option<String> {
    let at = times.iter().position(|(candidate, _)| candidate == text)?;
    Some(times.remove(at).1)
}

/// How one run's frames reach the host, and the two things its answer is built
/// from: the text that streamed, and the tally of what happened.
///
/// A run owns one and hands it the events — the task a detached run gets, or the
/// replay a synchronous one makes when it returns — so no delivery borrows the
/// kernel that started it.
struct AgentDelivery {
    /// Where a frame goes while the run is live.
    mode: DeliveryMode,
    /// The text the run streamed, in order: the answer when the model's own
    /// text is empty.
    streamed: String,
    /// What the run did, counted.
    tally: Tally,
    /// The shared branch live usage and model are written to.
    talk: SharedTalk,
    /// Event times for the turns stamped when the run ends.
    clock: TurnClock,
}

impl AgentDelivery {
    fn new(mode: DeliveryMode, talk: SharedTalk) -> AgentDelivery {
        AgentDelivery {
            mode,
            streamed: String::new(),
            tally: Tally::default(),
            talk,
            clock: TurnClock::default(),
        }
    }

    /// The host's sink, when this run is detached.
    fn sink(&self) -> Option<Arc<dyn DetachedLive>> {
        match &self.mode {
            DeliveryMode::Sync => None,
            DeliveryMode::Detached(live) => Some(Arc::clone(live)),
        }
    }

    fn observe(&mut self, event: &RunEvent) {
        self.clock.note(event);
        match &event.event {
            StreamEvent::RunStart { model, input_tokens, context_length, .. } => {
                let mut held = lock_talk(&self.talk);
                if let Some(model) = model {
                    held.model = Some(model.clone());
                }
                if let Some(input) = input_tokens {
                    held.current_mut().usage = Some(TalkUsage { used: *input, size: *context_length });
                }
            }
            StreamEvent::FinalResult { input_tokens, tokens, .. }
            | StreamEvent::RunResult { input_tokens, tokens, .. } => {
                let mut held = lock_talk(&self.talk);
                let size = held.current().usage.and_then(|usage| usage.size);
                held.current_mut().usage =
                    Some(TalkUsage { used: (*input_tokens).saturating_add(*tokens), size });
            }
            _ => {}
        }
    }

    /// Count one collected frame: a synchronous run hands over what it has when
    /// it returns, so nothing is streamed from here.
    fn note(&mut self, event: &RunEvent) {
        self.observe(event);
        self.streamed.push_str(&delta_of(event).unwrap_or_default());
        self.tally.note(event);
    }

    /// Take one frame as it lands, forwarding it to the host.
    fn take(&mut self, live: &Arc<dyn DetachedLive>, event: &RunEvent) {
        self.observe(event);
        forward(live, event, &mut self.streamed, &mut self.tally);
    }

    /// Hand a synchronous run's collected frames to this node's own sink, in
    /// order, once.
    fn replay(&self, events: &[RunEvent], cx: &mut SilkCx<'_>) {
        for event in events {
            match delta_of(event) {
                Some(delta) => cx.stream(RESPONSE_PORT, json!(delta)),
                None => cx.stream(EVENTS_PORT, wire_of(event)),
            }
        }
    }

    /// The answer the run produced: the model's own text, or what it streamed
    /// when it was stopped short.
    fn answer(&self, outcome: &RunOutcome) -> String {
        answer(outcome, &self.streamed)
    }

    /// One run's outputs, from that answer and what it did.
    fn outputs(&self, run: &str, prepared: &Prepared, text: &str, outcome: &RunOutcome) -> Outputs {
        final_outputs(run, prepared, text, outcome, &self.tally)
    }
}

/// What a synchronous run leaves the node: the turns to keep, the ledger cursor
/// they were written through, and the two lines it reports.
struct Delivered {
    outputs: Outputs,
    /// How the run ended, for [`AgentKernel::last_outcome`].
    outcome: String,
    /// The status line: the outcome, plus the note a failed ledger write adds.
    line: String,
    /// Whether Clear was pressed during the run, and has now happened.
    cleared: bool,
}

/// Where one run's turns are written, and the names they are filed under: the
/// sandbox root whose `.silk/` holds the ledger, the run that produced them, and
/// the agent that wrote them.
struct LedgerWrite<'a> {
    root: &'a Path,
    run_id: &'a str,
    agent: &'a str,
}

/// One run, from the node's own state to the host: the runtime it registers on,
/// the identity it registers under, the conversation it continues, and how its
/// frames reach the host.
///
/// It owns everything a run needs and borrows nothing from the kernel, so the
/// task a detached run gets takes it away while the node answers. Conversation
/// write-back goes through the shared talk; the delivery's answer carries the
/// outputs and the finished state built from that talk.
struct RunJob {
    runtime: Arc<SilkRuntime>,
    prepared: Prepared,
    toolbox: ToolBox,
    ledger_root: Option<PathBuf>,
    run_id: RunId,
    /// The node this run is registered under.
    node: String,
    /// The node's display title, cleaned; names the root of the relay chain
    /// when the host gave one.
    title: Option<String>,
    session: String,
    conv: String,
    history: Vec<Value>,
    engines: Option<EngineFactory>,
    limits: Option<Arc<UsageLimits>>,
    delivery: AgentDelivery,
    /// The shared conversations this run stamps when it ends.
    talk: SharedTalk,
    /// Clear pressed while this run was live.
    clear_pending: Arc<AtomicBool>,
    /// When the run began, for its first user turn.
    started_at: String,
    /// Whether the run's toolset had any enabled MCP server wired.
    mcp_wired: bool,
    /// How many MCP tools were really mounted on the box.
    mcp_tools: usize,
    /// Notes a person should see from mounting MCP tools.
    mcp_notes: Vec<String>,
}

impl RunJob {
    /// The run a delivery is about to make: the runtime it registers on, the
    /// ports already prepared, the toolbox their mounts add, and how its frames
    /// reach the host.
    ///
    /// The node it registers under is the context's, and the ledger it aims at
    /// is the ports' own root — read here as well as at the node's cursor, so a
    /// job can never write to a ledger its ports do not name.
    fn open(
        cx: &SilkCx<'_>,
        runtime: Arc<SilkRuntime>,
        prepared: Prepared,
        toolbox: ToolBox,
        mode: DeliveryMode,
        talk: SharedTalk,
        clear_pending: Arc<AtomicBool>,
    ) -> RunJob {
        let ledger_root = prepared.ledger_root();
        RunJob {
            runtime,
            prepared,
            toolbox,
            ledger_root,
            run_id: RunId::new(format!("agent-{}", next_id())),
            node: cx.node_uid().to_string(),
            title: cx.title().map(str::to_string),
            session: String::new(),
            conv: String::new(),
            history: Vec::new(),
            engines: None,
            limits: None,
            delivery: AgentDelivery::new(mode, talk.clone()),
            talk,
            clear_pending,
            started_at: silk_ledger::now_timestamp(),
            mcp_wired: false,
            mcp_tools: 0,
            mcp_notes: Vec::new(),
        }
    }

    /// Record what mounting MCP tools produced, for the run's status line.
    fn with_mcp(mut self, wired: bool, tools: usize, notes: Vec<String>) -> RunJob {
        self.mcp_wired = wired;
        self.mcp_tools = tools;
        self.mcp_notes = notes;
        self
    }

    /// Name the conversation this run continues, the turns it restores, and the
    /// two seams a test replaces (its engine and its budget).
    fn identified(
        mut self,
        conv: &str,
        session: &str,
        history: &[Value],
        engines: Option<EngineFactory>,
        limits: Option<Arc<UsageLimits>>,
    ) -> RunJob {
        self.conv = conv.to_string();
        self.session = session.to_string();
        self.history = history.to_vec();
        self.engines = engines;
        self.limits = limits;
        self
    }

    /// The registration this run goes into the registry under.
    fn spec(&self) -> RunSpec {
        RunSpec::new(self.run_id.clone()).node(self.node.clone()).agent(self.prepared.agent_name())
    }

    /// Run inside [`SilkCx::wait`], then replay the collected events and answer
    /// what the run left behind. The shared talk is stamped and published here;
    /// the caller only settles its run flags and status.
    fn deliver_sync(self, transcript: TranscriptState, cx: &mut SilkCx<'_>) -> Result<Delivered, NodeError> {
        let spec = self.spec();
        let RunJob {
            runtime,
            prepared,
            toolbox,
            ledger_root,
            run_id,
            session,
            conv,
            history,
            engines,
            limits,
            mut delivery,
            talk,
            clear_pending,
            started_at,
            mcp_wired,
            mcp_tools,
            mcp_notes,
            ..
        } = self;
        let link = run_id.to_string();
        show_status(cx, format!("Running ({})…", prepared.source.as_str()));
        // Registered before the wait, as the detached path does: the turn
        // carries this run's control, so a worker of a blocking orchestrator
        // is nested into its parent's turn, and a stop ends a waiting turn.
        let registration = match runtime.runs.start(spec) {
            Ok(registration) => registration,
            Err(error) => {
                let message = format!("this agent cannot start a run: {error}");
                show_status(cx, format!("Cannot run: {message}"));
                return Err(NodeError::new(message));
            }
        };
        let control = registration.control().clone();
        let prepared_for_task = prepared.clone();
        let previous_len = history.len();
        let ran = cx.wait("an agent run", RUN_WAIT, async move {
            let turn = match prepared_for_task.workspace.as_ref() {
                Some(workspace) => {
                    let agent_name = prepared_for_task.agent_name();
                    Some(
                        workspace::take_turn(
                            workspace,
                            &agent_name,
                            Some(&control),
                            None,
                            |_| {},
                            control.stopped(),
                        )
                        .await
                        .map_err(|error| error.to_string())?,
                    )
                }
                None => None,
            };
            let engine = resolve_engine(engines.as_ref(), &runtime, &prepared_for_task, &session).await?;
            let context = RunContext { prepared: &prepared_for_task, conv: &conv, history: &history };
            let (task, events) =
                spawn_run(registration, engine, toolbox, &context, limits, DecisionScope::none());
            let mut collected = Vec::new();
            let (lp, outcome) = drive(task, events, |event| collected.push(event)).await?;
            let history = serde_json::to_value(lp.engine.history()).unwrap_or(Value::Null);
            Ok::<_, String>((collected, outcome, history, turn))
        })?;
        let (events, outcome, history, _turn) = ran.map_err(|message| {
            show_status(cx, format!("Cannot run: {message}"));
            NodeError::new(message)
        })?;

        // Replayed in order, once: this path answered inside a blocking
        // `compute`, so its frames are handed over when it returns.
        for event in &events {
            delivery.note(event);
        }
        cx.stream(EVENTS_PORT, prompt_event(&prepared.prompt));
        delivery.replay(&events, cx);
        let text = delivery.answer(&outcome);
        let mut history: Vec<Value> = match &history {
            Value::Array(turns) => turns.clone(),
            _ => Vec::new(),
        };
        let ended_at = silk_ledger::now_timestamp();
        let mut cleared = clear_pending.swap(false, Ordering::AcqRel);
        let outcome_line = describe(&outcome);
        let mut line = outcome_line.clone();
        if cleared {
            clear_shared(&talk);
            cx.stream(EVENTS_PORT, json!({"type": "context_cleared"}));
        } else {
            delivery.clock.apply(&mut history, previous_len, &started_at, &ended_at);
            let (mut stamped, _) = stamp_shared(&talk, history, &ended_at);
            let mut cursor = transcript;
            let mut persisted_ids = Vec::new();
            let agent = prepared.agent_name();
            let wire = ledger_root.as_deref().map(|root| LedgerWrite { root, run_id: &link, agent: &agent });
            if let Some(note) = save_turns(&mut cursor, &mut stamped, &mut persisted_ids, wire.as_ref(), cx) {
                line = format!("{line} {note}");
            }
            store_persisted(&talk, stamped, cursor, &persisted_ids, &ended_at);
        }
        // Clear can arrive while the ledger is being saved. It still wins over
        // the state this run is about to return.
        if clear_pending.swap(false, Ordering::AcqRel) && !cleared {
            clear_shared(&talk);
            cx.stream(EVENTS_PORT, json!({"type": "context_cleared"}));
            cleared = true;
        }
        line = mount::append_mcp_status(line, mcp_wired, mcp_tools, &mcp_notes);
        show_status(cx, line.clone());
        let outputs = delivery.outputs(&link, &prepared, &text, &outcome);
        cx.pulse(DONE_PORT, json!(true));
        Ok(Delivered { outputs, outcome: outcome_line, line, cleared })
    }

    /// Register the run now, then run it on a task of its own that forwards
    /// every event to the host and finishes it exactly once. Answers the run's
    /// id, which the node files as its active run.
    fn deliver_detached(self, transcript: TranscriptState, cx: &mut SilkCx<'_>) -> Result<RunId, NodeError> {
        let live = self.delivery.sink().ok_or_else(|| NodeError::new("a detached run needs a live sink"))?;
        // Refused (shutting down, or an id already live): a run that cannot be
        // registered cannot be stopped, so it must not be started either.
        let registration = match self.runtime.runs.start(self.spec()) {
            Ok(registration) => registration,
            Err(error) => {
                show_status(cx, format!("Cannot run: {error}"));
                return Err(NodeError::new(format!("this agent cannot start a run: {error}")));
            }
        };
        show_status(cx, format!("Running ({})…", self.prepared.source.as_str()));
        // What was asked, before anything the run answers: a person reading along
        // sees their own words, and still does when no model resolves.
        live.stream(EVENTS_PORT, prompt_event(&self.prepared.prompt));
        let run_id = self.run_id.clone();
        let link = run_id.to_string();
        let runtime = self.runtime.clone();
        runtime.handle().spawn(async move { self.delivered(registration, live, transcript, link).await });
        Ok(run_id)
    }

    /// The task a detached run gets: resume what it continues, resolve its
    /// engine, hand every event the loop makes to the host as it lands, then
    /// settle what the run produced.
    ///
    /// Every way out ends the host's wait exactly once: a run that could not
    /// resolve a model, or one that failed, says so rather than leaving a token
    /// behind.
    async fn delivered(
        mut self,
        registration: silk_runtime::RunRegistration,
        live: Arc<dyn DetachedLive>,
        mut transcript: TranscriptState,
        link: String,
    ) {
        let agent_name = self.prepared.agent_name();
        let control = registration.control().clone();
        let _turn = match self.prepared.workspace.clone() {
            Some(workspace) => {
                let live_status = live.clone();
                let waited = workspace::take_turn(
                    &workspace,
                    &agent_name,
                    Some(&control),
                    None,
                    move |line| {
                        live_status.display(STATUS_CONTROL, json!(line));
                    },
                    control.stopped(),
                )
                .await;
                match waited {
                    Ok(turn) => Some(turn),
                    Err(error) => {
                        finish_failed(&live, &error.to_string(), &self.talk, &self.clear_pending);
                        drop(registration);
                        return;
                    }
                }
            }
            None => None,
        };
        // §7.4: a node saved with a conversation but no turns resumes from the
        // file, here rather than before the token goes back.
        self.resume(&live, &mut transcript).await;
        let engine =
            match resolve_engine(self.engines.as_ref(), &self.runtime, &self.prepared, &self.session).await {
                Ok(engine) => engine,
                Err(message) => {
                    // Never a stuck token: a run that could not even resolve a
                    // model says so, ends, and drops its registration — which is
                    // also what takes its entry out of the registry.
                    finish_failed(&live, &message, &self.talk, &self.clear_pending);
                    drop(registration);
                    return;
                }
            };
        let ended = match self.drain(registration, engine, &live).await {
            Ok(ended) => ended,
            Err(message) => {
                finish_failed(&live, &message, &self.talk, &self.clear_pending);
                return;
            }
        };
        let (lp, outcome) = ended;
        // A run that was stopped or hit a limit does not go on with what waited
        // behind it; the node keeps that for its next run.
        let waiting = merge_texts(&lp.control.end());
        let mut turns = match serde_json::to_value(lp.engine.history()) {
            Ok(Value::Array(turns)) => turns,
            _ => Vec::new(),
        };
        let ended_at = silk_ledger::now_timestamp();
        let cleared = self.clear_pending.swap(false, Ordering::AcqRel);
        let mut line = describe(&outcome);
        if cleared {
            clear_shared(&self.talk);
            live.stream(EVENTS_PORT, json!({"type": "context_cleared"}));
        } else {
            let previous_len = self.history.len();
            self.delivery.clock.apply(&mut turns, previous_len, &self.started_at, &ended_at);
            let (mut stamped, _) = stamp_shared(&self.talk, turns, &ended_at);
            let mut persisted_ids = Vec::new();
            if let Some(note) =
                self.write_turns(&live, &mut transcript, &mut stamped, &mut persisted_ids, &link).await
            {
                line = format!("{line} {note}");
            }
            store_persisted(&self.talk, stamped, transcript, &persisted_ids, &ended_at);
        }
        if self.clear_pending.swap(false, Ordering::AcqRel) {
            clear_shared(&self.talk);
            live.stream(EVENTS_PORT, json!({"type": "context_cleared"}));
        }
        // The finished state comes from the shared talk after stamping, so
        // branches, picks and options a run did not know about are not lost.
        let mut state = lock_talk(&self.talk).to_state();
        state["session_id"] = json!(self.session);
        if !waiting.is_empty() {
            state["pending_prompt"] = json!(waiting);
            line = format!("{line} Your waiting message goes out with the next run.");
        }
        let text = self.delivery.answer(&outcome);
        let line = mount::append_mcp_status(line, self.mcp_wired, self.mcp_tools, &self.mcp_notes);
        live.finish(DetachedOutcome::Complete {
            outputs: self.delivery.outputs(&link, &self.prepared, &text, &outcome),
            pulses: vec![(DONE_PORT.to_string(), json!(true))],
            displays: vec![(STATUS_CONTROL.to_string(), json!(line))],
            state: Some(state),
        });
    }

    /// Take the turns a saved node kept in its ledger, and reconcile a released
    /// graph's synthetic turn ids with the ledger rows once.
    async fn resume(&mut self, live: &Arc<dyn DetachedLive>, transcript: &mut TranscriptState) {
        if !self.history.is_empty() && transcript.row_ids {
            if let Some(root) = &self.ledger_root {
                recall_pictures(&LedgerKind::Transcript.path_in(root), &self.history);
            }
            return;
        }
        let (Some(root), Some(conv_id)) = (self.ledger_root.clone(), transcript.conv_id.clone()) else {
            if !self.history.is_empty() {
                if let Some(root) = &self.ledger_root {
                    recall_pictures(&LedgerKind::Transcript.path_in(root), &self.history);
                }
            }
            return;
        };
        match restore_transcript(&self.runtime.ledgers, transcript, &root, &conv_id).await {
            Ok(turns) => {
                let now = silk_ledger::now_timestamp();
                let (restored, cursor) =
                    restore_shared(&self.talk, &self.history, turns, transcript.clone(), &now);
                self.history = restored;
                *transcript = cursor;
            }
            Err(message) => {
                live.stream(EVENTS_PORT, json!({"type": "transcript_ledger_failed", "message": message}));
            }
        }
    }

    /// Spawn the run's loop and hand every event it makes to the host as it
    /// lands, then wait for the loop to come back.
    async fn drain(
        &mut self,
        registration: silk_runtime::RunRegistration,
        engine: Box<dyn AgentEngine>,
        live: &Arc<dyn DetachedLive>,
    ) -> Result<(AgentLoop, RunOutcome), String> {
        // The loop takes the toolbox; nothing on this side of the spawn reads it.
        let toolbox = std::mem::take(&mut self.toolbox);
        let context = RunContext { prepared: &self.prepared, conv: &self.conv, history: &self.history };
        // A detached run can wait for a person: approvals and questions go to
        // the runtime's open decisions, which the Decisions panel shows. The
        // chain starts with this node's display title (or its agent name when
        // the host has no title).
        let label = self
            .title
            .clone()
            .filter(|title| !title.is_empty())
            .unwrap_or_else(|| self.prepared.agent_name());
        let decisions = DecisionScope::new(Arc::new(self.runtime.decisions.clone())).named(&label);
        let (task, events) =
            spawn_run(registration, engine, toolbox, &context, self.limits.clone(), decisions);
        drive(task, events, |event| self.delivery.take(live, &event)).await
    }

    /// Write the turns the run produced to its ledger, and answer the note the
    /// status line carries when they could not be written — `None` when they
    /// were, or when this run keeps no ledger.
    ///
    /// A ledger is never an error a person loses an answer to (§7.4, "never
    /// fails a run"): the host is told on `events`, and the run's own answer
    /// still finishes the delivery.
    async fn write_turns(
        &self,
        live: &Arc<dyn DetachedLive>,
        transcript: &mut TranscriptState,
        turns: &mut [Value],
        persisted_ids: &mut Vec<(String, String)>,
        link: &str,
    ) -> Option<String> {
        let root = self.ledger_root.as_deref()?;
        let agent = self.prepared.agent_name();
        let wire = LedgerWrite { root, run_id: link, agent: &agent };
        let message =
            persist_transcript(&self.runtime.ledgers, transcript, &wire, turns, persisted_ids).await.err()?;
        let note = not_saved(&message);
        live.stream(EVENTS_PORT, json!({"type": "transcript_ledger_failed", "message": message}));
        Some(note)
    }
}

/// Show *text* on the status control.
fn show_status(cx: &mut SilkCx<'_>, text: impl Into<String>) {
    cx.display(STATUS_CONTROL, json!(text.into()));
}

/// The runtime a run registers on, or the refusal a kind outside one gets.
fn runtime_of(cx: &SilkCx<'_>) -> Result<Arc<SilkRuntime>, NodeError> {
    cx.runtime_arc().cloned().ok_or_else(|| detached_error("running an agent"))
}

/// The ports' answer, with a refusal shown where a person reads it: every
/// reason to not start a run is one sentence, and the status line is where it
/// goes before the run's own error reaches the host.
fn ready(prepared: Result<Prepared, String>, cx: &mut SilkCx<'_>) -> Result<Prepared, NodeError> {
    prepared.map_err(|message| {
        show_status(cx, format!("Cannot run: {message}"));
        NodeError::new(message)
    })
}

/// The live run, as the registry has it — `None` when it has ended or this
/// context has no runtime.
///
/// *active* is the field it clears, not the kernel: when a run finished while
/// nothing was looking, the node is idle again and a stale id would make Stop
/// look broken.
fn active_handle(active: &mut Option<RunId>, cx: &SilkCx<'_>) -> Option<RunHandle> {
    let id = active.clone()?;
    let runtime = cx.runtime()?;
    match runtime.runs.get(&id) {
        Some(handle) => Some(handle),
        None => {
            *active = None;
            None
        }
    }
}

/// How long mounting the agent's toolset may take before the node reports
/// that Silk's runtime did not answer.
const MOUNT_WAIT: Duration = Duration::from_secs(15);

/// The `ToolBox` one run gets: the shared mount of everything the wired
/// toolset names, plus this kind's own mounts.
///
/// No toolset and nothing mounted is an empty box — pure chat, which is what an
/// unwired `toolset` has always meant. A sandbox that cannot be built (a root
/// that is not a directory any more) leaves the mounts and says so on the status
/// line rather than failing the run: a graph saved on one machine and opened on
/// another should still answer, with no file tools.
fn mount_for(
    mounts: &[Arc<dyn Tool>],
    prepared: &Prepared,
    conv_id: &str,
    cx: &SilkCx<'_>,
) -> Result<Mounted, NodeError> {
    let runtime = cx
        .runtime_arc()
        .cloned()
        .ok_or_else(|| NodeError::new("mounting the agent's tools needs Silk's runtime"))?;
    let plan = mount::ToolMount {
        selection: prepared.selection.clone(),
        roots: prepared.roots.clone(),
        permissions: prepared.permissions.clone(),
        knowledge: prepared.knowledge.clone(),
        toolchains: prepared.toolchains.clone(),
        mcp: prepared.mcp.clone(),
        workspace: prepared.workspace.clone(),
        auto_pass: prepared.auto_pass,
        session: Some(conv_id.to_string()),
        extras: mounts.to_vec(),
    };
    cx.wait(
        "mounting the agent's tools",
        MOUNT_WAIT,
        async move { mount::mount(Some(&runtime), &plan).await },
    )
}

/// The `code` tools (OKFGRAPH plan §8.2) a toolset ticks, over the runtime's
/// `craie.*` client and acting on the working sandbox root (`roots[0]`).
///
/// Nothing without a root or without a `code_*` tick: CodeRadar needs a
/// project, and an agent only gets the code tools its toolbox selected.
/// *session* is the conversation id the mutations carry as `session_id`.
pub fn code_tools(
    runtime: &SilkRuntime,
    selection: &[String],
    roots: &[String],
    session: Option<&str>,
) -> Vec<Arc<dyn Tool>> {
    let Some(root) = roots.first().map(|root| root.trim()).filter(|root| !root.is_empty()) else {
        return Vec::new();
    };
    if !selection.iter().any(|name| silk_tools::code::is_code_tool(name)) {
        return Vec::new();
    }
    let mut env = silk_tools::CodeEnv::new(root);
    if let Some(session) = session {
        env = env.with_session(session);
    }
    silk_tools::code_tools_selected(runtime.craie.clone(), env, selection)
}

/// The tools of the wired toolchains that *selection* keeps, working in
/// `roots[0]` like the file tools and under the same file permissions.
pub fn toolchain_tools(
    runtime: &SilkRuntime,
    selection: &[String],
    roots: &[String],
    permissions: &Value,
    toolchains: &[silk_tools::ToolchainEnv],
) -> Vec<Arc<dyn Tool>> {
    if toolchains.is_empty() {
        return Vec::new();
    }
    let Some(Ok(sandbox)) = roots.first().map(|root| sandbox_for(root, permissions)) else {
        return Vec::new();
    };
    silk_tools::toolchain_tools(runtime.protected(sandbox), toolchains, &[])
        .into_iter()
        .filter(|tool| selection.iter().any(|name| name == tool.name()))
        .collect()
}

/// The Brocart-backed tools a knowledge recipe names, mounted on a run's
/// toolbox with the runtime's Brocart client.
pub fn knowledge_tools(runtime: &SilkRuntime, recipe: &toolbox::KnowledgeRecipe) -> Vec<Arc<dyn Tool>> {
    let offered = |name: &str| recipe.tools.iter().any(|tool| tool == name);
    super::okf_tools::knowledge_tools(
        runtime.brocart.clone(),
        silk_okf::BrocartGraphOptions::new(&recipe.db_path),
        offered(super::okf_tools::TOOL_SEARCH),
        offered(super::okf_tools::TOOL_READ),
        offered(super::okf_tools::TOOL_INGEST),
        super::okf_tools::tool_floor(&recipe.approval_floor),
    )
}

/// Point a node's ledger cursor at the root this run writes to.
///
/// A run wired a *different* sandbox root starts a new conversation in the new
/// root's `.silk/`: the id it held belongs to another file, and appending to it
/// here would be a conversation that file never opened. The same root keeps the
/// cursor, which is what makes the second run append instead of starting over. A
/// node with nothing to write to keeps whatever it had: turning the toggle off
/// for one run and on again later resumes the same conversation at the same
/// offset.
fn aim_transcript(transcript: &mut TranscriptState, root: Option<&Path>) {
    let Some(root) = root else { return };
    if transcript.root.as_deref() != Some(root) {
        *transcript = TranscriptState { root: Some(root.to_path_buf()), ..TranscriptState::default() };
    }
}

/// Match a saved prefix to the ledger's hydrated turns by position and message
/// identity. The saved tail past the ledger is unsaved work and stays untouched.
fn reconcile_restored(history: &[Value], restored: &[Value]) -> (Vec<Value>, Vec<(String, String)>, bool) {
    let mut turns = history.to_vec();
    let mut ids = Vec::new();
    let mut complete = true;
    for index in 0..history.len().min(restored.len()) {
        let Some(stored) = restored[index].as_object() else {
            complete = false;
            continue;
        };
        let Some(fields) = turns[index].as_object_mut() else {
            complete = false;
            continue;
        };
        if !same_stored_turn(fields, stored) {
            complete = false;
            continue;
        }
        if let Some(id) = stored.get("id").and_then(Value::as_str) {
            let before = fields.get("id").and_then(Value::as_str).map(str::to_string);
            fields.insert("id".to_string(), json!(id));
            if let Some(before) = before.filter(|before| before.as_str() != id) {
                ids.push((before, id.to_string()));
            }
        } else {
            complete = false;
        }
        if let Some(at) = stored.get("at") {
            fields.insert("at".to_string(), at.clone());
        }
    }
    if complete && turns.len() < restored.len() {
        turns.extend_from_slice(&restored[turns.len()..]);
    }
    (turns, ids, complete)
}

/// Put turns read from the ledger into the shared talk. Empty memory keeps the
/// original stamping path; a legacy nonempty prefix adopts row ids directly so
/// `stamp` cannot restore its synthetic `hN` ids over them.
fn restore_shared(
    talk: &SharedTalk,
    history: &[Value],
    restored: Vec<Value>,
    cursor: TranscriptState,
    now: &str,
) -> (Vec<Value>, TranscriptState) {
    if history.is_empty() {
        {
            let mut held = lock_talk(talk);
            store_transcript(held.current_mut(), &cursor);
        }
        let (turns, cursor) = stamp_shared(talk, restored, now);
        let mut held = lock_talk(talk);
        store_transcript(held.current_mut(), &cursor);
        return (turns, cursor);
    }
    if restored.is_empty() {
        let mut held = lock_talk(talk);
        store_transcript(held.current_mut(), &cursor);
        return (history.to_vec(), cursor);
    }
    let (turns, ids, complete) = reconcile_restored(history, &restored);
    let mut cursor = cursor;
    cursor.row_ids &= complete;
    let mut held = lock_talk(talk);
    remap_turn_ids(&mut held, &ids);
    let current = held.current_mut();
    current.turns = turns.clone();
    current.at = Some(now.to_string());
    store_transcript(current, &cursor);
    (turns, cursor)
}

/// Restore a saved conversation's turns, or reconcile a released graph's `hN`
/// turn ids with its ledger rows once. Answers the sentence to report when the
/// file could not be read; `None` means nothing was asked of it or it succeeded.
fn restore_ledger(talk: &SharedTalk, root: Option<PathBuf>, cx: &SilkCx<'_>) -> Option<String> {
    let root = root?;
    let (history, mut cursor) = {
        let held = lock_talk(talk);
        (held.current().turns.clone(), transcript_of(held.current()))
    };
    if !history.is_empty() && cursor.row_ids {
        recall_pictures(&LedgerKind::Transcript.path_in(&root), &history);
        return None;
    }
    let Some(conv) = cursor.conv_id.clone() else {
        if !history.is_empty() {
            recall_pictures(&LedgerKind::Transcript.path_in(&root), &history);
        }
        return None;
    };
    let runtime = cx.runtime_arc()?.clone();
    let waited = cx.wait(RESTORING, LEDGER_WAIT, async move {
        let turns = restore_transcript(&runtime.ledgers, &mut cursor, &root, &conv).await;
        (cursor, turns)
    });
    match waited {
        Ok((cursor, Ok(turns))) => {
            let now = silk_ledger::now_timestamp();
            let _ = restore_shared(talk, &history, turns, cursor, &now);
            None
        }
        Ok((cursor, Err(message))) => {
            let mut held = lock_talk(talk);
            store_transcript(held.current_mut(), &cursor);
            Some(message)
        }
        Err(error) => Some(error.message),
    }
}

/// Save the turns a run produced, and answer the note to show when they could
/// not be saved.
///
/// `None` is "saved, or nothing to save"; `Some(note)` is what the status line
/// appends, and the `events` port is told either way — the run has already
/// answered, so a ledger is never an error a person loses an answer to (§7.4,
/// "never fails a run").
fn save_turns(
    transcript: &mut TranscriptState,
    history: &mut Vec<Value>,
    persisted_ids: &mut Vec<(String, String)>,
    wire: Option<&LedgerWrite<'_>>,
    cx: &mut SilkCx<'_>,
) -> Option<String> {
    let wire = wire?;
    let root = wire.root.to_path_buf();
    let mut cursor = transcript.clone();
    let mut working = history.clone();
    let mut ids = persisted_ids.clone();
    let agent = wire.agent.to_string();
    let run = wire.run_id.to_string();
    let runtime = cx.runtime_arc()?.clone();
    let waited = cx.wait(SAVING, LEDGER_WAIT, async move {
        let wire = LedgerWrite { root: &root, run_id: &run, agent: &agent };
        let saved = persist_transcript(&runtime.ledgers, &mut cursor, &wire, &mut working, &mut ids).await;
        (cursor, working, ids, saved)
    });
    let note = match waited {
        Ok((cursor, saved_history, saved_ids, saved)) => {
            // The cursor and row ids come back even from a failed write, so the
            // turns that did land are not appended twice by the next run.
            *transcript = cursor;
            *history = saved_history;
            *persisted_ids = saved_ids;
            saved.err()
        }
        Err(error) => Some(error.message),
    };
    if let Some(message) = &note {
        cx.stream(EVENTS_PORT, json!({"type": "transcript_ledger_failed", "message": message}));
    }
    note.map(|message| not_saved(&message))
}

/// Register *spec* and spawn *loop* on the runtime, with the registry's control.
/// The one place a run starts, so both paths agree. *decisions* is who answers
/// a call that needs approval; a blocking run has nobody (its frames are only
/// shown when it returns), so there every such call is refused.
fn spawn_run(
    registration: silk_runtime::RunRegistration,
    engine: Box<dyn AgentEngine>,
    toolbox: ToolBox,
    context: &RunContext<'_>,
    shared: Option<Arc<UsageLimits>>,
    decisions: DecisionScope,
) -> (silk_runtime::RunTask, tokio::sync::mpsc::UnboundedReceiver<RunEvent>) {
    let prepared = context.prepared;
    let mut engine = engine;
    for message in restored(context.history) {
        engine.append(message);
    }
    let mut lp = AgentLoop::new(engine)
        .role(prepared.role.clone())
        .decisions(decisions)
        .hooks(prepared.hooks.clone())
        .max_rounds(prepared.role.max_rounds.unwrap_or(DEFAULT_MAX_ROUNDS))
        .follow_ups(true);
    if !toolbox.names().is_empty() {
        lp = lp.tools(Arc::new(toolbox));
    }
    let limits = match (shared, &prepared.caps) {
        (Some(shared), _) => shared,
        (None, Some(caps)) => Arc::new(UsageLimits::new(caps.clone())),
        (None, None) => Arc::new(UsageLimits::unlimited()),
    };
    lp = lp.limits(limits).ids(RunIds {
        run_id: registration.run_id().clone(),
        agent: prepared.agent_name(),
        agent_id: context.conv.to_string(),
        worker: None,
    });
    registration.spawn(lp, RunInput::text(prepared.prompt.clone()))
}

/// The port a `run` pulse arrives on, read the way `silk.prompt` writes it.
fn pulse_action(payload: &Value) -> Option<&str> {
    match payload.get("action").and_then(Value::as_str) {
        Some(ACTION_STOP) => Some(ACTION_STOP),
        Some(ACTION_CLEAR) => Some(ACTION_CLEAR),
        _ => None,
    }
}

/// End a detached run that could not even get going: the node says why where a
/// person reads it, and the run answers as failed rather than hanging. Clear
/// pressed while it was live still wins, and never leaks into the next run.
fn finish_failed(live: &Arc<dyn DetachedLive>, message: &str, talk: &SharedTalk, clear_pending: &AtomicBool) {
    if clear_pending.swap(false, Ordering::AcqRel) {
        clear_shared(talk);
        live.stream(EVENTS_PORT, json!({"type": "context_cleared"}));
    }
    let failed = NodeError::new(message);
    live.display(STATUS_CONTROL, json!(format!("Cannot run: {failed}")));
    live.finish(DetachedOutcome::failed(&failed));
}

/// Hand every event of a spawned run to `on_event`, in order, then wait for
/// the loop to come back.
async fn drive(
    task: silk_runtime::RunTask,
    mut events: tokio::sync::mpsc::UnboundedReceiver<RunEvent>,
    mut on_event: impl FnMut(RunEvent),
) -> Result<(AgentLoop, RunOutcome), String> {
    while let Some(event) = events.recv().await {
        on_event(event);
    }
    task.wait().await.map_err(|error| format!("the run failed: {error}"))
}

/// The conversation a V6 node saved: `state["silk_agent"]["history"]`, oldest
/// turn first.
///
/// Empty when there was none — a fresh node, a node that was never recorded, or
/// one whose `silk_agent` map is something other than a map. Each turn is carried
/// as it came: V6 wrote `{role, content}` dicts, and this kernel's own shape is
/// the same `silk_core::Message` JSON, so a saved turn is a run turn.
fn saved_history(state: &Value) -> Vec<Value> {
    match state.get("silk_agent").and_then(|saved| saved.get("history")) {
        Some(Value::Array(turns)) => turns.clone(),
        _ => Vec::new(),
    }
}

/// The `Message`s a saved history turns into, ready to append to an engine.
fn restored(history: &[Value]) -> Vec<Message> {
    history.iter().filter_map(|turn| serde_json::from_value::<Message>(turn.clone()).ok()).collect()
}

/// The composed system prompt: the role's instructions, the kind's, the port's.
pub fn compose_system(role: &str, extra: &str, port: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for text in [role, extra, port] {
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            parts.push(trimmed);
        }
    }
    parts.join("\n\n")
}

/// The `AgentLoop`'s role, read off a `silk_role` wire (or unrestricted when
/// nothing is wired).
///
/// A role's `selector` is what this kind can honour: `allow_all` is every tool,
/// `allow_names` is the list, and `max_risk` is the ceiling the core gate
/// enforces. An unknown saved ceiling reads as low, never as no ceiling.
pub fn role_spec(wire: Option<&Value>) -> RoleSpec {
    let Some(wire) = wire.filter(|value| ports::truthy(value)) else {
        return RoleSpec::default();
    };
    let text = |key: &str| wire.get(key).and_then(Value::as_str).unwrap_or_default().to_string();
    let selector = wire.get("selector");
    let allow_all =
        selector.and_then(|selector| selector.get("allow_all")).and_then(Value::as_bool).unwrap_or(false);
    let allow = if allow_all {
        None
    } else {
        selector
            .and_then(|selector| selector.get("allow_names"))
            .and_then(Value::as_array)
            .map(|names| names.iter().filter_map(Value::as_str).map(str::to_string).collect::<Vec<String>>())
    };
    let max_risk = match selector.and_then(|selector| selector.get("max_risk")) {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Risk::ceiling(text),
        // A saved ceiling that is not text is unknown, never no ceiling.
        Some(_) => Some(Risk::Low),
    };
    // Nothing said follows the toolbox; what is no level lets nothing pass.
    let auto_pass = selector
        .and_then(|selector| selector.get("auto_pass"))
        .filter(|level| !level.is_null())
        .map(|level| AutoPass::parse(level.as_str().unwrap_or_default()));
    let max_rounds = wire
        .get("max_rounds")
        .and_then(Value::as_i64)
        .filter(|rounds| *rounds > 0)
        .map(|rounds| rounds.min(u32::MAX as i64) as u32);
    let names = |value: Option<&Value>| -> Vec<String> {
        value
            .and_then(Value::as_array)
            .map(|items| items.iter().filter_map(Value::as_str).map(str::to_string).collect())
            .unwrap_or_default()
    };
    let mut deny = names(wire.get("deny"));
    for key in ["deny", "deny_names"] {
        for name in names(selector.and_then(|selector| selector.get(key))) {
            if !deny.contains(&name) {
                deny.push(name);
            }
        }
    }
    let name = {
        let name = text("name");
        if name.trim().is_empty() {
            text("id")
        } else {
            name
        }
    };
    RoleSpec { name, instructions: text("instructions"), allow, deny, max_risk, auto_pass, max_rounds }
}

/// The message *value* carries, when it is one.
fn inbound_of(value: &Value) -> Option<Inbound> {
    let map = value.as_object()?;
    if map.is_empty() {
        return None;
    }
    let text = |key: &str| map.get(key).and_then(Value::as_str).unwrap_or_default().to_string();
    let id = text("id");
    let mut correlation = text("correlation_id");
    if correlation.is_empty() {
        // Python's `__post_init__`: a first message opens the thread its replies
        // join, so an unset correlation id is its own id.
        correlation = id.clone();
    }
    Some(Inbound {
        content: text("content"),
        sender: text("sender"),
        correlation_id: correlation,
        kind: {
            let kind = text("kind");
            if kind.is_empty() {
                "task".to_string()
            } else {
                kind
            }
        },
        id,
    })
}

/// The `ToolBox` a toolset value names: the runtime catalog's tools, narrowed to
/// *selection*, over a sandbox built from *roots* and the narrowed *permissions*.
///
/// Empty when nothing is selected, when there is no runtime, and when the first
/// root is not a directory any more: a graph saved on one machine and opened on
/// another still answers, with no file tools and a status line. Nothing here can
/// widen — the grant was narrowed to the ceiling before it arrived (§6.5).
pub fn toolbox_for(
    runtime: Option<&Arc<SilkRuntime>>,
    selection: &[String],
    roots: &[String],
    permissions: &Value,
) -> ToolBox {
    if selection.is_empty() {
        return ToolBox::new();
    }
    let (Some(runtime), Some(root)) = (runtime, roots.first()) else {
        return ToolBox::new();
    };
    let Ok(sandbox) = sandbox_for(root, permissions) else {
        return ToolBox::new();
    };
    match runtime.toolbox(sandbox, ApprovalPolicy::standard()) {
        Ok(catalog) => catalog.restricted(&ToolSet::of(selection.iter().cloned())),
        // A runtime on its way out refuses to build one, and a run that cannot
        // have tools is still a run: nothing to add.
        Err(_) => ToolBox::new(),
    }
}

/// A sandbox over *root*, with *grant*'s rules — or a read-only one over the root
/// when the grant is something the sandbox cannot read.
fn sandbox_for(root: &str, grant: &Value) -> Result<Arc<Sandbox>, String> {
    let path = std::path::Path::new(root);
    let grants: FileGrants = serde_json::from_value(grant.clone()).unwrap_or_else(|_| {
        silk_sandbox::grants_from_paths(vec![root.to_string()], silk_sandbox::Mode::Read, root)
    });
    Sandbox::with_grants(path, &grants).map(Arc::new)
}

/// The engine one run generates with: the injected factory, or the runtime's
/// model registry (its own client pool, §5).
async fn resolve_engine(
    factory: Option<&EngineFactory>,
    runtime: &Arc<SilkRuntime>,
    prepared: &Prepared,
    session: &str,
) -> Result<Box<dyn AgentEngine>, String> {
    match factory {
        Some(factory) => factory(&prepared.model, session, &prepared.system),
        None => match runtime.models.engine(&prepared.model, session, &prepared.system).await {
            Ok(engine) => Ok(Box::new(engine)),
            Err(message) => Err(format!("this agent's model did not resolve: {message}")),
        },
    }
}

/// Append the turns in *history* past *cursor*'s offset to *wire*'s transcript
/// ledger, creating `<root>/.silk/` with the first turn that needs it.
///
/// The one place both paths write (§7.4): a synchronous run calls it through
/// [`SilkCx::wait`], a detached one on the runtime's own task, so the offset, the
/// `.gitignore` and the conversation rule cannot drift apart. Nothing is created
/// until there is a turn to put somewhere — a run that produced none leaves the
/// project exactly as it found it.
///
/// `Ok(())` also covers "nothing to write"; `Err` is a ledger that could not be
/// written, which the caller reports and never lets cost the run's answer.
async fn persist_transcript(
    ledgers: &LedgerRegistry,
    cursor: &mut TranscriptState,
    wire: &LedgerWrite<'_>,
    history: &mut [Value],
    persisted_ids: &mut Vec<(String, String)>,
) -> Result<(), String> {
    if history.len() <= cursor.persisted_turns {
        return Ok(());
    }
    let state_dir = wire.root.join(STATE_DIR);
    let path = LedgerKind::Transcript.path_in(wire.root);
    // D4: open the session database before creating anything here; with no
    // `okf` binary the refusal leaves the project as it was.
    let transcript = TranscriptLedger::open_at(ledgers, &path).await.map_err(|error| at(&path, error))?;
    std::fs::create_dir_all(&state_dir).map_err(|error| at(&state_dir, error))?;
    // §7.4: a conversation is not a source file. The folder is Silk's, so it
    // says so to the project's own git the first time it appears.
    let ignore = state_dir.join(STATE_IGNORE);
    if !ignore.exists() {
        std::fs::write(&ignore, STATE_IGNORE_TEXT).map_err(|error| at(&ignore, error))?;
    }
    // D62: the process's one handle per session database, never a second one
    // beside it.
    let conv = match cursor.conv_id.clone() {
        // A conversation that is still there is appended to; one that was
        // deleted under us is opened again rather than failing every run.
        Some(id) if transcript.head(&id, None).await.map_err(|error| at(&path, error))?.is_some() => id,
        _ => {
            let id = transcript
                .create(&format!("{} conversation", wire.agent), wire.agent)
                .await
                .map_err(|error| at(&path, error))?;
            cursor.conv_id = Some(id.clone());
            // A conversation that had to be opened holds nothing yet, whatever
            // the cursor claimed: the whole history goes into the new file
            // rather than the tail of a conversation it does not have.
            cursor.persisted_turns = 0;
            id
        }
    };
    // A picture that cannot be kept costs the picture, never the turns.
    let mut lost: Option<String> = None;
    let start = cursor.persisted_turns;
    if start == 0 {
        cursor.row_ids = true;
    }
    for (index, turn) in history.iter_mut().enumerate().skip(start) {
        // Only a turn the loop can read back is a turn: a saved blob may carry
        // something that is not a message, and it must not stall the offset.
        let Some(mut message) = turn.as_object().cloned() else {
            cursor.persisted_turns = index + 1;
            cursor.row_ids = false;
            continue;
        };
        // A newly persisted turn takes its row's id. The payload leaves that id
        // out, so a ledger page and the state both fall back to the same row id.
        let before = message.get("id").and_then(Value::as_str).map(str::to_string);
        message.remove("id");
        // The pictures first, so a turn never refers to bytes that are not
        // there. The turn also lists them: its text may be moved into a blob
        // of its own, and a viewer shows them without reading that.
        let shown = pictures::find(message.get("content").and_then(Value::as_str).unwrap_or_default());
        if !shown.is_empty() {
            for picture in &shown {
                if let Err(why) = pictures::save(&path, picture) {
                    lost.get_or_insert(format!("the picture {} was not kept: {why}", picture.name));
                }
            }
            let list: Vec<String> = shown.iter().map(pictures::Picture::reference).collect();
            message.insert(PICTURES_KEY.to_string(), json!(list));
        }
        let row = transcript
            .append(&conv, message, Links { run_id: Some(wire.run_id), files: &[] })
            .await
            .map_err(|error| at(&path, error))?;
        if let Some(before) = before.filter(|before| before != &row) {
            persisted_ids.push((before, row.clone()));
        }
        if let Some(fields) = turn.as_object_mut() {
            fields.insert("id".to_string(), json!(row));
        }
        cursor.persisted_turns = index + 1;
    }
    lost.map_or(Ok(()), Err)
}

/// The key a saved turn lists its picture references under.
pub const PICTURES_KEY: &str = "pictures";

/// How many of the newest pictures are read back before a run.
const RECALLED: usize = 12;

/// Read the newest pictures *turns* refer to back into memory from beside
/// *database*, so the next request can carry them. One that cannot be read is
/// told to the model as "no longer stored"; it stops nothing.
fn recall_pictures(database: &Path, turns: &[Value]) {
    turns
        .iter()
        .rev()
        .flat_map(|turn| pictures::find(turn.get("content").and_then(Value::as_str).unwrap_or_default()))
        .take(RECALLED)
        .for_each(|picture| {
            pictures::load(&pictures::file_of(database, &picture), &picture.blob);
        });
}

/// The turns *conv* already holds in *root*'s transcript ledger, with the row
/// ids and times the page shows. The offset moves to the number of turns read,
/// so the next write appends after them instead of over them. A legacy saved
/// prefix uses the same read once to replace its synthetic ids.
async fn restore_transcript(
    ledgers: &LedgerRegistry,
    cursor: &mut TranscriptState,
    root: &Path,
    conv: &str,
) -> Result<Vec<Value>, String> {
    let path = LedgerKind::Transcript.path_in(root);
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let transcript = TranscriptLedger::open_at(ledgers, &path).await.map_err(|error| at(&path, error))?;
    if transcript.head(conv, None).await.map_err(|error| at(&path, error))?.is_none() {
        return Ok(Vec::new());
    }
    let context = transcript.build_context(conv, None).await.map_err(|error| at(&path, error))?;
    let rows = transcript.path(conv, None).await.map_err(|error| at(&path, error))?;
    let mut row_at = rows.len();
    let mut turns = Vec::with_capacity(context.len());
    let mut row_ids = true;
    for mut turn in context.into_iter().rev() {
        let mut matched = false;
        while row_at > 0 {
            row_at -= 1;
            let row = &rows[row_at];
            if same_stored_turn(&turn, &row.message) {
                matched = true;
                let id = row
                    .message
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                    .unwrap_or(&row.id);
                let at = row.message.get("at").and_then(Value::as_str).unwrap_or(&row.at);
                if !turn.contains_key("id") {
                    turn.insert("id".to_string(), json!(id));
                }
                if !turn.contains_key("at") {
                    turn.insert("at".to_string(), json!(at));
                }
                break;
            }
        }
        row_ids &= matched;
        turn.remove(PICTURES_KEY);
        turns.push(Value::Object(turn));
    }
    turns.reverse();
    recall_pictures(&path, &turns);
    cursor.persisted_turns = turns.len();
    cursor.row_ids = row_ids;
    Ok(turns)
}

/// Whether a hydrated context turn and a path row are the same message. Blob
/// content is hydrated in the context but still a reference in the row, so the
/// role and call identity decide that case.
fn same_stored_turn(turn: &serde_json::Map<String, Value>, row: &serde_json::Map<String, Value>) -> bool {
    let content = match (turn.get("content"), row.get("content")) {
        (Some(left), Some(right)) => left == right,
        _ => true,
    };
    content
        && turn.get("role") == row.get("role")
        && turn.get("tool_calls") == row.get("tool_calls")
        && turn.get("tool_call_id") == row.get("tool_call_id")
        && turn.get("name") == row.get("name")
}

/// `<what>: <error>`, the sentence a status line and an `events` note carry.
fn at(what: &Path, error: impl std::fmt::Display) -> String {
    format!("{}: {error}", what.display())
}

/// The status line a run appends when its turns could not be kept: the answer is
/// already there, so this is a note about the record, not a failed run.
fn not_saved(message: &str) -> String {
    format!("The transcript was not saved ({message}).")
}

/// What a run produced, counted.
#[derive(Debug, Default)]
struct Tally {
    events: usize,
    rounds: u32,
    tools: usize,
    decisions: usize,
    /// The steps, for the turn the run ends as.
    turn: ChatTurn,
    /// What was said since the last step.
    words: String,
}

impl Tally {
    fn note(&mut self, event: &RunEvent) {
        self.events += 1;
        match &event.event {
            StreamEvent::ModelRequest { round } => self.rounds = self.rounds.max(*round),
            StreamEvent::Delta { delta, .. } => self.words.push_str(delta),
            StreamEvent::ToolCall { .. } => {
                self.tools += 1;
                // What a model writes before a call may hold the call itself.
                self.words.clear();
                self.step(event);
            }
            StreamEvent::ToolResult { .. } => self.step(event),
            StreamEvent::Steered { .. } => {
                self.turn.said(&std::mem::take(&mut self.words));
                self.step(event);
            }
            StreamEvent::DecisionRequest { .. } => self.decisions += 1,
            _ => {}
        }
    }

    fn step(&mut self, event: &RunEvent) {
        self.turn.note(event.kind(), &Value::Object(event.event.body()));
    }

    fn kind(&self) -> Value {
        json!({
            "events": self.events,
            "rounds": self.rounds,
            "tool_calls": self.tools,
            "decisions": self.decisions,
        })
    }
}

/// The run event as the wire carries it: `{type, seq, ts, body}`.
pub fn wire_of(event: &RunEvent) -> Value {
    json!({
        "type": event.kind(),
        "seq": event.seq,
        "ts": event.ts,
        "body": Value::Object(event.event.body()),
    })
}

/// What a run was asked, as the first thing `events` says about it. The loop
/// itself never says it: its `run.start` carries no content.
fn prompt_event(prompt: &str) -> Value {
    json!({"type": "run.prompt", "ts": super::clock::now(), "body": {"text": prompt}})
}

/// A delta's text, when the event is one.
fn delta_of(event: &RunEvent) -> Option<String> {
    match &event.event {
        StreamEvent::Delta { delta, .. } => Some(delta.clone()),
        _ => None,
    }
}

/// Forward one event to a detached run's sink (§15.3).
///
/// A text delta goes two places, as Python's did: the `response` port's stream
/// (which is what a downstream node reads) and the `chat` display (which is what
/// a person watches). Everything else goes on `events`, and a decision request
/// also sets the `decision` control — the strip a person answers it from.
fn forward(live: &Arc<dyn DetachedLive>, event: &RunEvent, streamed: &mut String, tally: &mut Tally) {
    tally.note(event);
    match &event.event {
        StreamEvent::Delta { delta, .. } => {
            streamed.push_str(delta);
            live.stream(RESPONSE_PORT, json!(delta));
            live.display(CHAT_CONTROL, json!(delta));
        }
        StreamEvent::ModelRequest { .. } => {
            // How many rounds a run takes is not known, so no share of it is claimed.
            live.progress(0.0, Some("generating"));
            live.stream(EVENTS_PORT, wire_of(event));
        }
        StreamEvent::ToolCall { tool_name, .. } => {
            live.progress(0.0, Some(&format!("using {tool_name}")));
            live.stream(EVENTS_PORT, wire_of(event));
        }
        StreamEvent::DecisionRequest { decision_id, kind, prompt: question, tool_name, tool_args, risk } => {
            live.progress(0.0, Some(WAITING_TEXT));
            live.display(
                DECISION_CONTROL,
                json!({
                    "id": decision_id,
                    "kind": kind,
                    "prompt": question,
                    "tool": tool_name,
                    "args": tool_args,
                    "risk": risk,
                }),
            );
            live.stream(EVENTS_PORT, wire_of(event));
        }
        _ => {
            live.stream(EVENTS_PORT, wire_of(event));
        }
    }
}

/// The answer a run produced: the model's own text, or what it had streamed when
/// it was stopped short.
fn answer(outcome: &RunOutcome, streamed: &str) -> String {
    let text = outcome.text();
    // The engine's text keeps the deltas' own edges (`"word "` per word in
    // `FakeEngine`, a trailing space in a real stream); a `response` port is the
    // answer, so its outer whitespace goes.
    if text.trim().is_empty() {
        streamed.trim().to_string()
    } else {
        text.trim().to_string()
    }
}

/// How a run ended, in the sentence the status line shows.
pub fn describe(outcome: &RunOutcome) -> String {
    match outcome {
        RunOutcome::Final { .. } => "Done.".to_string(),
        RunOutcome::Stopped { soft: true, .. } => "Stopped after the current action.".to_string(),
        RunOutcome::Stopped { soft: false, .. } => "Stopped.".to_string(),
        RunOutcome::RoundsExhausted { rounds, .. } => {
            format!("Stopped after {rounds} model requests: the round limit.")
        }
        RunOutcome::UsageLimit { limit } => {
            format!("Stopped: the {} budget ran out.", limit.as_str().replace('_', " "))
        }
        RunOutcome::OutputInvalid { attempts, last_error } => {
            format!("Stopped after {attempts} attempt(s): {last_error}")
        }
        RunOutcome::ModelError { message, .. } => format!("The model failed: {message}"),
        RunOutcome::SignoffParked { plan } => format!("Parked for sign-off: {plan}"),
    }
}

/// The self-describing reply: an `agent_message` in the inbound one's thread, or
/// a fresh one when nothing was wired into `inbox`.
pub fn outbox(prepared: &Prepared, text: &str, ending: &str) -> Value {
    let id = format!("{}-{}", prepared.agent_name(), next_id());
    match &prepared.inbound {
        Some(inbound) => json!({
            "id": id,
            "correlation_id": inbound.correlation_id,
            "parent_id": if inbound.id.is_empty() { Value::Null } else { json!(inbound.id) },
            "sender": prepared.agent_name(),
            "recipient": if inbound.sender.is_empty() { "*".to_string() } else { inbound.sender.clone() },
            "kind": if ending == "final" { "result" } else { "error" },
            "content": text,
            "artifacts": {"ending": ending},
            "ts": 0.0,
        }),
        None => json!({
            "id": id,
            "correlation_id": id,
            "parent_id": Value::Null,
            "sender": prepared.agent_name(),
            "recipient": "*",
            "kind": "result",
            "content": text,
            "artifacts": {"ending": ending},
            "ts": 0.0,
        }),
    }
}

/// One run's four outputs, as both paths build them.
fn final_outputs(run: &str, prepared: &Prepared, text: &str, outcome: &RunOutcome, tally: &Tally) -> Outputs {
    let ending = ending_of(outcome);
    let more = json!({"ending": ending, "summary": tally.kind()});
    Outputs::new()
        .with(RESPONSE_PORT, json!(text))
        .with(OUTBOX_PORT, outbox(prepared, text, &ending))
        .with(EVENTS_PORT, tally.turn.finish(run, &prepared.prompt, text, more))
}

/// The runaway word for how a run ended: `final`, `stopped`, `limited`, `error`.
pub fn ending_of(outcome: &RunOutcome) -> String {
    match outcome {
        RunOutcome::Final { .. } => "final",
        RunOutcome::Stopped { .. } => "stopped",
        RunOutcome::UsageLimit { .. } => "limited",
        RunOutcome::SignoffParked { .. } => "parked",
        _ => "error",
    }
    .to_string()
}

/// `queue`, `steer` or `interrupt`, as `silk-core` spells it.
pub fn mode_of(mode: &str) -> Mode {
    match mode {
        MODE_STEER => Mode::Steer,
        MODE_INTERRUPT => Mode::Interrupt,
        _ => Mode::Queue,
    }
}

/// The `RunControl` a child run is given: the delegator's own, one level down, so
/// a stop on the orchestrator reaches every worker below it.
pub fn child_control(parent: &RunControl, label: &str) -> RunControl {
    parent.child(label)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kinds::prompt::MODE_QUEUE;
    use crate::sinks::RecordingSink;

    #[test]
    fn generated_conversation_and_session_ids_skip_restored_ones() {
        let talk = Talk::from_state(&json!({
            "conv_id": "conv-3",
            "session": "session-8",
            "history": [],
            "branches": [{"id": "conv-4", "turns": [], "extra": {"session": "session-9"}}]
        }));
        let mut convs = ["conv-3", "conv-4", "conv-5"].into_iter();
        assert_eq!(unused_conv_id(&talk, || convs.next().unwrap().to_string()), "conv-5");
        let mut sessions = ["session-8", "session-9", "session-10"].into_iter();
        assert_eq!(unused_session_id(&talk, || sessions.next().unwrap().to_string()), "session-10");
    }

    #[test]
    fn an_empty_ledger_path_still_corrects_the_saved_cursor() {
        let talk = shared_talk("conv".to_string(), "session".to_string());
        {
            let mut held = lock_talk(&talk);
            held.current_mut().turns = vec![json!({"id": "h0", "role": "user", "content": "kept"})];
            store_transcript(
                held.current_mut(),
                &TranscriptState {
                    conv_id: Some("ledger".to_string()),
                    root: None,
                    persisted_turns: 4,
                    row_ids: false,
                },
            );
        }
        let history = lock_talk(&talk).current().turns.clone();
        let cursor = TranscriptState {
            conv_id: Some("ledger".to_string()),
            root: None,
            persisted_turns: 0,
            row_ids: true,
        };
        let (turns, cursor) = restore_shared(&talk, &history, Vec::new(), cursor, "now");
        assert_eq!(turns, history, "the memory is untouched");
        assert_eq!(cursor.persisted_turns, 0);
        let held = lock_talk(&talk);
        let stored = transcript_of(held.current());
        assert_eq!(stored.persisted_turns, 0, "the corrected offset is published");
        assert!(stored.row_ids);
    }

    #[test]
    fn the_first_new_user_turn_gets_the_run_start_even_when_its_text_repeats() {
        let mut turns = vec![
            json!({"role": "user", "content": "same", "at": "old"}),
            json!({"role": "assistant", "content": "old", "at": "old"}),
            json!({"role": "user", "content": "same"}),
            json!({"role": "assistant", "content": "answer"}),
            json!({"role": "user", "content": "steer"}),
        ];
        let mut clock = TurnClock::default();
        clock.users.push(("steer".to_string(), "steering-at".to_string()));
        clock.apply(&mut turns, 2, "start", "end");
        assert_eq!(turns[2]["at"], "start");
        assert_eq!(turns[4]["at"], "steering-at");

        let mut rewritten = vec![
            json!({"role": "user", "content": "before"}),
            json!({"role": "user", "content": "the engine's wording"}),
        ];
        TurnClock::default().apply(&mut rewritten, 1, "start", "end");
        assert_eq!(rewritten[1]["at"], "start");
    }

    #[test]
    fn a_prompt_that_is_not_text_names_its_port() {
        let kernel = AgentKernel::new();
        let inputs = PortValues::new().with("user_prompt", json!({"a": 1}));
        assert_eq!(kernel.prepare(&inputs).unwrap_err(), "'user_prompt' needs text, got a map");
    }

    #[test]
    fn nothing_to_answer_is_one_sentence_a_person_can_act_on() {
        let kernel = AgentKernel::new();
        let error = kernel.prepare(&PortValues::new()).unwrap_err();
        assert!(error.starts_with("this agent has nothing to answer"), "{error}");
        // A broken message is its port's own sentence.
        let error = kernel.prepare(&PortValues::new().with("inbox", json!({"sender": "x"}))).unwrap_err();
        assert!(error.contains("needs \"content\""), "{error}");
    }

    #[test]
    fn an_unwired_model_is_refused_with_the_fix() {
        let kernel = AgentKernel::new();
        let error = kernel.prepare(&PortValues::new().with("user_prompt", "hi")).unwrap_err();
        assert!(error.contains("no model connected"), "{error}");
        assert!(error.contains("GGUF Loader"), "{error}");
        // A dict Python wrote is refused by the port itself, in its own sentence:
        // nothing there names a route a run could resolve.
        let error = kernel
            .prepare(
                &PortValues::new().with("user_prompt", "hi").with("model_obj", json!({"backend": "gguf"})),
            )
            .unwrap_err();
        assert!(error.contains("needs a ModelHandle with \"route\""), "{error}");
    }

    #[test]
    fn the_prompt_comes_from_the_pulse_then_the_port_then_the_inbox() {
        let mut kernel = AgentKernel::new();
        let model = crate::kinds::model_wire::to_value(&crate::kinds::model_wire::pool("gguf:p", None));
        let base = || PortValues::new().with("model_obj", model.clone()).with("user_prompt", "from the port");
        let prepared = kernel.prepare(&base()).unwrap();
        assert_eq!(prepared.prompt, "from the port");
        assert_eq!(prepared.source, PromptSource::Port);
        // A pulse wins over the port while it is pending.
        kernel.pending_prompt = Some("from the pulse".into());
        let prepared = kernel.prepare(&base()).unwrap();
        assert_eq!(prepared.prompt, "from the pulse");
        assert_eq!(prepared.source, PromptSource::Pulse);
        // The inbox is the last resort, with its correlation kept.
        kernel.pending_prompt = None;
        let prepared = kernel
            .prepare(
                &PortValues::new()
                    .with("model_obj", model)
                    .with("inbox", json!({"content": " hello ", "sender": "planner", "id": "m1"})),
            )
            .unwrap();
        assert_eq!(prepared.prompt, "hello");
        assert_eq!(prepared.source, PromptSource::Inbox);
        let inbound = prepared.inbound.expect("an inbound message");
        assert_eq!(inbound.sender, "planner");
        assert_eq!(inbound.correlation_id, "m1", "an unset correlation is the message's own id");
        assert_eq!(inbound.kind, "task");
    }

    #[test]
    fn an_unreadable_budget_is_refused_before_anything_starts() {
        let kernel = AgentKernel::new();
        let model = crate::kinds::model_wire::to_value(&crate::kinds::model_wire::pool("gguf:p", None));
        let error = kernel
            .prepare(
                &PortValues::new().with("user_prompt", "hi").with("model_obj", model).with("budget", "req=5"),
            )
            .unwrap_err();
        assert!(error.starts_with("'req' is not a limit name"), "{error}");
    }

    #[test]
    fn the_role_is_read_off_the_wire_and_defaults_to_unrestricted() {
        let open = role_spec(None);
        assert_eq!(open, RoleSpec::default());
        assert!(open.allow.is_none(), "an unwired role permits every tool");
        let wired = role_spec(Some(&json!({
            "name": "planner",
            "instructions": "plan",
            "selector": {"allow_names": ["delegate", "read_file"], "allow_all": false, "max_risk": "medium"},
            "max_rounds": 4,
        })));
        assert_eq!(wired.name, "planner");
        assert_eq!(wired.instructions, "plan");
        assert_eq!(wired.allow.as_deref(), Some(&["delegate".to_string(), "read_file".to_string()][..]));
        assert_eq!(wired.max_risk, Some(silk_core::Risk::Medium));
        assert_eq!(wired.max_rounds, Some(4));
        // An unknown saved ceiling fails closed to low, never to no ceiling.
        let unknown = role_spec(Some(&json!({"selector": {"max_risk": "almost-certainly"}})));
        assert_eq!(unknown.max_risk, Some(silk_core::Risk::Low));
        let odd = role_spec(Some(&json!({"selector": {"max_risk": true}})));
        assert_eq!(odd.max_risk, Some(silk_core::Risk::Low));
        let none = role_spec(Some(&json!({"selector": {"max_risk": ""}})));
        assert_eq!(none.max_risk, None);
        // `allow_all` is every tool, whatever names sat beside it.
        let all = role_spec(Some(&json!({"selector": {"allow_all": true, "allow_names": ["a"]}})));
        assert!(all.allow.is_none());
        assert_eq!(all.name, "");
    }

    #[test]
    fn the_system_prompt_is_the_three_parts_in_order() {
        assert_eq!(compose_system(" role ", "", " port "), "role\n\nport");
        assert_eq!(compose_system("", "", ""), "");
        assert_eq!(compose_system("a", "b", "c"), "a\n\nb\n\nc");
    }

    #[test]
    fn a_run_gets_the_hooks_its_toolset_and_its_role_tick() {
        let model = crate::kinds::model_wire::to_value(&crate::kinds::model_wire::pool("gguf:p", None));
        let base = || PortValues::new().with("user_prompt", "hi").with("model_obj", model.clone());
        let hooks =
            |extra: PortValues| format!("{:?}", AgentKernel::default().prepare(&extra).expect("a run").hooks);
        assert_eq!(hooks(base()), "[]");
        let toolset = json!({
            "recipe": [{"source": "hooks", "names": ["timing", "redact_secrets"], "configs": {}}],
            "selection": ["read_file"],
        });
        let role = json!({"name": "r", "hooks": {"names": ["tool_budget"], "configs": {}}});
        assert_eq!(
            hooks(base().with("toolset", toolset).with("role", role)),
            r#"["redact_secrets", "tool_budget", "timing"]"#
        );
    }

    #[test]
    fn the_outbox_answers_in_the_inbound_thread() {
        let prepared = Prepared {
            prompt: "hi".into(),
            source: PromptSource::Inbox,
            inbound: Some(Inbound {
                content: "hi".into(),
                sender: "planner".into(),
                correlation_id: "c1".into(),
                kind: "task".into(),
                id: "m1".into(),
            }),
            model: crate::kinds::model_wire::pool("gguf:p", None),
            system: String::new(),
            role: RoleSpec { name: "worker".into(), ..RoleSpec::default() },
            caps: None,
            selection: Vec::new(),
            roots: Vec::new(),
            permissions: Value::Null,
            transcript_ledger: false,
            knowledge: None,
            toolchains: Vec::new(),
            mcp: McpBundle::default(),
            hooks: HookChain::new(),
            workspace: None,
            auto_pass: AutoPass::Low,
        };
        let message = outbox(&prepared, "done", "final");
        ports::validate("agent_message", &message).expect("an agent_message");
        assert_eq!(message["correlation_id"], "c1");
        assert_eq!(message["parent_id"], "m1");
        assert_eq!(message["sender"], "worker");
        assert_eq!(message["recipient"], "planner");
        assert_eq!(message["kind"], "result");
        assert_eq!(message["artifacts"]["ending"], "final");
        // A stopped run is an error answer, and a node with no inbox opens its
        // own thread.
        assert_eq!(outbox(&prepared, "half", "stopped")["kind"], "error");
        let lonely = Prepared { inbound: None, ..prepared };
        let message = outbox(&lonely, "hi", "final");
        assert_eq!(message["recipient"], "*");
        assert_eq!(message["correlation_id"], message["id"], "a first message opens its own thread");
        ports::validate("agent_message", &message).expect("an agent_message");
    }

    #[test]
    fn the_outcomes_are_described_in_sentences() {
        assert_eq!(describe(&RunOutcome::Final { text: "x".into() }), "Done.");
        assert_eq!(
            describe(&RunOutcome::Stopped { soft: true, text_so_far: String::new() }),
            "Stopped after the current action."
        );
        assert_eq!(
            describe(&RunOutcome::RoundsExhausted { text_so_far: String::new(), rounds: 3 }),
            "Stopped after 3 model requests: the round limit."
        );
        assert_eq!(
            describe(&RunOutcome::UsageLimit { limit: silk_core::LimitKind::OutputTokens }),
            "Stopped: the output tokens budget ran out."
        );
        assert_eq!(
            describe(&RunOutcome::ModelError {
                kind: silk_core::ModelErrorKind::Retryable,
                message: "boom".into()
            }),
            "The model failed: boom"
        );
        assert_eq!(ending_of(&RunOutcome::Final { text: String::new() }), "final");
        assert_eq!(ending_of(&RunOutcome::Stopped { soft: true, text_so_far: String::new() }), "stopped");
    }

    #[test]
    fn a_message_with_no_run_becomes_the_next_prompt() {
        let mut kernel = AgentKernel::new();
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-agent", &mut sink);
        assert_eq!(kernel.message(" go ", MODE_QUEUE, &mut cx), ActionOutcome::Reevaluate);
        assert_eq!(kernel.pending_prompt.as_deref(), Some("go"));
        // An empty message does nothing at all.
        assert_eq!(kernel.message("   ", MODE_QUEUE, &mut cx), ActionOutcome::Continue);
    }

    #[test]
    fn clear_rotates_the_ids_and_empties_the_history() {
        let mut kernel = AgentKernel::new();
        kernel.set_state(&json!({"history": [{"role": "user", "content": "hi"}]}));
        let before = (kernel.conv_id(), kernel.session_id());
        let mut sink = RecordingSink::new();
        {
            let mut cx = SilkCx::detached("uid-agent", &mut sink);
            assert_eq!(kernel.clear(&mut cx), ActionOutcome::Continue);
        }
        assert!(kernel.history().is_empty());
        assert_ne!(kernel.conv_id(), before.0);
        assert_ne!(kernel.session_id(), before.1);
        assert_eq!(sink.last_display(STATUS_CONTROL), Some(&json!("Context cleared.")));
        assert_eq!(
            sink.frames().iter().find_map(|frame| match frame {
                crate::sinks::Frame::Stream { port, value } if port == EVENTS_PORT => Some(value.clone()),
                _ => None,
            }),
            Some(json!({"type": "context_cleared"}))
        );
    }

    /// A wired model handle, so a test can reach [`AgentKernel::prepare`]
    /// without a runtime.
    fn model() -> Value {
        crate::kinds::model_wire::to_value(&crate::kinds::model_wire::pool("gguf:p", None))
    }

    /// A toolset that names *root* and ticks nothing: the roots are what the
    /// transcript ledger needs, and an empty selection needs no catalog.
    fn toolset(root: &Path) -> Value {
        json!({"recipe": {}, "roots": [root.display().to_string()]})
    }

    fn agent_inputs(root: Option<&Path>, toggle: Value) -> PortValues {
        let mut inputs = PortValues::new().with("model_obj", model()).with("user_prompt", "hi");
        if let Some(root) = root {
            inputs = inputs.with("toolset", toolset(root));
        }
        inputs.with(TRANSCRIPT_LEDGER_CONTROL, toggle)
    }

    #[test]
    fn a_wired_workspace_is_the_working_root_and_a_shared_folder_alone_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let direct = tmp.path().join("direct-worktree");
        let other = tmp.path().join("other");
        std::fs::create_dir_all(&direct).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        let project = tmp.path().join("project");
        std::fs::create_dir_all(&project).unwrap();
        let workspace = Workspace {
            project: project.display().to_string(),
            folder: direct.display().to_string(),
            branch: "feature/one".to_string(),
            shared: true,
        };
        let value = workspace.to_value();
        let inputs = PortValues::new()
            .with("model_obj", model())
            .with("user_prompt", "hi")
            .with("toolset", toolset(&other))
            .with("workspace", value.clone());
        let prepared = AgentKernel::new().prepare(&inputs).expect("a direct workspace prepares");
        assert_eq!(prepared.workspace, Some(workspace.clone()));
        assert_eq!(prepared.roots[0], direct.display().to_string());
        assert_eq!(prepared.roots[1], other.display().to_string());
        // The conversation outlives the worktree, so it is kept with the project.
        assert_eq!(prepared.ledger_root(), Some(project));

        let mut carried = toolset(&other);
        carried["workspace"] = value.clone();
        let inputs =
            PortValues::new().with("model_obj", model()).with("user_prompt", "hi").with("toolset", carried);
        let prepared = AgentKernel::new().prepare(&inputs).expect("a toolset workspace prepares");
        assert_eq!(prepared.workspace, Some(workspace));
        assert_eq!(prepared.roots[0], direct.display().to_string());

        let container = tmp.path().join("container");
        let shared = container.join(workspace::git::SHARED_FOLDER);
        std::fs::create_dir_all(&shared).unwrap();
        workspace::meta::put(
            &container,
            &shared,
            workspace::meta::WorktreeRecord {
                project: tmp.path().join("project").display().to_string(),
                folder: shared.display().to_string(),
                base: "main".to_string(),
                base_commit: "0123456789abcdef".to_string(),
                shared: true,
                branch: "feature/one".to_string(),
            },
        )
        .unwrap();
        let inputs = PortValues::new()
            .with("model_obj", model())
            .with("user_prompt", "hi")
            .with("toolset", toolset(&shared));
        let error = AgentKernel::new().prepare(&inputs).unwrap_err();
        assert!(error.contains("shared worktree"), "{error}");
        assert!(error.contains("Connect the Workspace node"), "{error}");
    }

    #[test]
    fn the_transcript_toggle_is_on_by_default_and_reads_the_control() {
        let kernel = AgentKernel::new();
        assert!(kernel.prepare(&agent_inputs(None, Value::Null)).unwrap().transcript_ledger);
        // The one opt-out: the checkbox, in its two falsy spellings.
        assert!(!kernel.prepare(&agent_inputs(None, json!(false))).unwrap().transcript_ledger);
        assert!(!kernel.prepare(&agent_inputs(None, json!(0))).unwrap().transcript_ledger);
        assert!(kernel.prepare(&agent_inputs(None, json!(true))).unwrap().transcript_ledger);
    }

    #[test]
    fn a_scratch_node_has_nowhere_to_write_a_transcript() {
        let kernel = AgentKernel::new();
        let root = tempfile::tempdir().unwrap();
        // No toolset: no root, so nothing to write even with the toggle on.
        assert!(kernel.prepare(&agent_inputs(None, Value::Null)).unwrap().ledger_root().is_none());
        // A wired root is where the turns go...
        assert_eq!(
            kernel.prepare(&agent_inputs(Some(root.path()), Value::Null)).unwrap().ledger_root(),
            Some(root.path().to_path_buf())
        );
        // ...unless the toggle says no, or the root is not a directory any more.
        assert!(kernel
            .prepare(&agent_inputs(Some(root.path()), json!(false)))
            .unwrap()
            .ledger_root()
            .is_none());
        let gone = root.path().join("gone");
        assert!(kernel.prepare(&agent_inputs(Some(&gone), Value::Null)).unwrap().ledger_root().is_none());
    }

    #[test]
    fn clear_rotates_the_ledger_conversation_with_the_ids() {
        let mut kernel = AgentKernel::new();
        kernel.set_state(&json!({
            "ledger_conv_id": "an-earlier-conversation",
            "ledger_root": "D:/project",
            "persisted_turns": 4
        }));
        let mut sink = RecordingSink::new();
        {
            let mut cx = SilkCx::detached("uid-agent", &mut sink);
            assert_eq!(kernel.clear(&mut cx), ActionOutcome::Continue);
        }
        assert_eq!(kernel.ledger_conv_id(), None, "the next run opens a new conversation");
        assert_eq!(kernel.persisted_turns(), 0);
        assert_eq!(
            kernel.transcript().root.as_deref(),
            Some(Path::new("D:/project")),
            "the cleared turns are not a reason to leave the project"
        );
        // And the state a person saves says the same thing.
        assert_eq!(kernel.state_value()["ledger_conv_id"], Value::Null);
        assert_eq!(kernel.state_value()["persisted_turns"], 0);
    }

    #[test]
    fn the_state_carries_the_ledger_cursor_and_round_trips_it() {
        let mut kernel = AgentKernel::new();
        kernel.set_state(&json!({
            "history": [{"role": "user", "content": "hi"}],
            "ledger_conv_id": "c-1",
            "ledger_root": "D:/project",
            "persisted_turns": 1
        }));
        let state = kernel.state_value();
        assert_eq!(state["ledger_conv_id"], "c-1");
        assert_eq!(state["ledger_root"], json!("D:/project"));
        assert_eq!(state["persisted_turns"], 1);

        let mut restored = AgentKernel::new();
        restored.set_state(&state);
        assert_eq!(restored.transcript(), kernel.transcript());
        assert_eq!(restored.state_value(), state);
        // A state written before the ledger existed is a node that keeps
        // nothing: the fields are absent, not a refusal.
        let mut older = AgentKernel::new();
        older.set_state(&json!({"history": [{"role": "user", "content": "old"}]}));
        assert_eq!(older.transcript(), TranscriptState::default());
        assert_eq!(older.history().len(), 1);
    }

    #[test]
    fn stop_swithout_a_run_says_so() {
        let mut kernel = AgentKernel::new();
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-agent", &mut sink);
        assert_eq!(kernel.stop(false, &mut cx), ActionOutcome::Continue);
        assert_eq!(sink.last_display(STATUS_CONTROL), Some(&json!("Nothing is running.")));
    }

    #[test]
    fn a_synchronous_run_without_a_runtime_is_the_seams_own_sentence() {
        let mut kernel = AgentKernel::new();
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-agent", &mut sink);
        let error = kernel.compute(&PortValues::new(), &mut cx).unwrap_err();
        assert_eq!(
            error.message,
            "running an agent needs Silk's runtime and this node was computed without one"
        );
    }

    #[test]
    fn a_detached_run_without_a_runtime_never_leaves_a_token() {
        let mut kernel = AgentKernel::new();
        let live = crate::sinks::RecordingDetachedLive::shared();
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-agent", &mut sink).with_detached_live(live.clone());
        let error = kernel.compute_or_detach(&PortValues::new(), &mut cx).unwrap_err();
        assert_eq!(
            error.message,
            "running an agent needs Silk's runtime and this node was computed without one"
        );
        assert_eq!(live.outcome(), None, "nothing was started, so nothing finishes");
        assert!(kernel.active_run().is_none());
    }

    #[test]
    fn a_knowledge_recipe_is_read_by_prepare_and_mounted_from_the_runtimes_brocart() {
        let recipe = crate::kinds::toolbox::KnowledgeRecipe {
            db_path: "knowledge/db.db".into(),
            tools: vec![
                crate::kinds::okf_tools::TOOL_SEARCH.into(),
                crate::kinds::okf_tools::TOOL_INGEST.into(),
            ],
            approval_floor: "write".into(),
        };
        let descriptor = crate::kinds::okf_tools::toolset(
            &recipe.db_path,
            &[crate::kinds::okf_tools::TOOL_SEARCH, crate::kinds::okf_tools::TOOL_INGEST],
            &recipe.approval_floor,
            true,
            false,
            true,
        );
        let inputs = PortValues::new()
            .with("model_obj", model())
            .with("user_prompt", "hi")
            .with("toolset", descriptor);
        let prepared = AgentKernel::new().prepare(&inputs).expect("a knowledge toolset prepares");
        assert_eq!(prepared.knowledge, Some(recipe.clone()));

        let state = tempfile::tempdir().unwrap();
        let config = silk_runtime::RuntimeConfig::at(state.path().join("silk")).environment_only();
        let runtime = SilkRuntime::builder().config(config).build().expect("a runtime");
        let tools = knowledge_tools(&runtime, &recipe);
        let names: Vec<&str> = tools.iter().map(|tool| tool.name()).collect();
        assert_eq!(
            names,
            [crate::kinds::okf_tools::TOOL_SEARCH, crate::kinds::okf_tools::TOOL_INGEST],
            "only the recipe's offered tools are mounted"
        );
        assert_eq!(
            tools[0].floor(),
            silk_core::Floor::Mutating,
            "approval_floor=write raises okf_search to Mutating"
        );
        assert_eq!(tools[1].floor(), silk_core::Floor::Mutating, "ingest asks for approval");

        let read_recipe = crate::kinds::toolbox::KnowledgeRecipe { approval_floor: "read".into(), ..recipe };
        let read_tools = knowledge_tools(&runtime, &read_recipe);
        assert_eq!(read_tools[0].floor(), silk_core::Floor::ReadOnly, "search stays ReadOnly at read floor");
        assert_eq!(read_tools[1].floor(), silk_core::Floor::Mutating, "ingest stays Mutating at read floor");
    }

    /// OKFGRAPH plan §8.2: a toolbox's `code_*` ticks mount exactly those
    /// tools over the runtime's `craie` client, acting on the working root.
    #[test]
    fn the_code_tools_a_toolbox_ticks_are_mounted_from_the_runtimes_craie_client() {
        let state = tempfile::tempdir().unwrap();
        let config = silk_runtime::RuntimeConfig::at(state.path().join("silk")).environment_only();
        let runtime = SilkRuntime::builder().config(config).build().expect("a runtime");
        let selection: Vec<String> =
            ["read_file", "code_search", "code_plan_rename", "code_rename"].map(String::from).to_vec();
        let roots = vec![state.path().to_string_lossy().into_owned()];

        let tools = code_tools(&runtime, &selection, &roots, Some("conv-1"));
        let names: Vec<&str> = tools.iter().map(|tool| tool.name()).collect();
        assert_eq!(names, ["code_search", "code_plan_rename", "code_rename"], "only the ticked code tools");
        let floor = |name: &str| tools.iter().find(|tool| tool.name() == name).unwrap().floor();
        assert_eq!(floor("code_plan_rename"), silk_core::Floor::ReadOnly, "a dry run asks nobody");
        assert_eq!(floor("code_rename"), silk_core::Floor::Mutating, "an apply asks for approval");

        assert!(code_tools(&runtime, &selection, &[], None).is_empty(), "no root, no project");
        assert!(
            code_tools(&runtime, &["read_file".to_string()], &roots, None).is_empty(),
            "no code tick, no code tools"
        );
    }

    /// A wired toolchain's tools reach the run: those the selection keeps and
    /// the pencil leaves on.
    #[test]
    fn the_wired_toolchains_tools_are_mounted() {
        let state = tempfile::tempdir().unwrap();
        let config = silk_runtime::RuntimeConfig::at(state.path().join("silk")).environment_only();
        let runtime = SilkRuntime::builder().config(config).build().expect("a runtime");
        let roots = vec![state.path().to_string_lossy().into_owned()];
        let toolset = json!({"recipe": [{"source": "toolchains", "toolchains": [
            {"id": "git", "executable": "git", "settings": {"git_push": false}},
            {"id": "python", "executable": "python"},
            {"id": "cargo", "executable": "cargo"},
        ]}]});
        let envs = toolbox::toolchains_of(&toolset);
        let selection: Vec<String> =
            ["git_fetch", "git_push", "run_python", "cargo_test"].map(String::from).to_vec();
        let tools = toolchain_tools(&runtime, &selection, &roots, &Value::Null, &envs);
        let names: Vec<&str> = tools.iter().map(|tool| tool.name()).collect();
        assert_eq!(names, ["git_fetch", "run_python", "cargo_test"]);
        assert!(tools[1].always_ask(), "any code is asked about each time");
        assert!(toolchain_tools(&runtime, &selection, &[], &Value::Null, &envs).is_empty(), "no folder");
    }

    #[test]
    fn the_state_round_trips_and_reads_the_v6_blob() {
        let mut kernel = AgentKernel::new();
        kernel.set_state(&json!({"history": [{"role": "user", "content": "hi"}]}));
        let state = kernel.get_state();
        assert_eq!(state["history"].as_array().expect("a list").len(), 1);
        let mut restored = AgentKernel::new();
        restored.set_state(&state);
        assert_eq!(restored.conv_id(), kernel.conv_id());
        assert_eq!(restored.history().len(), 1);

        // V6's own blob.
        let mut v6 = AgentKernel::new();
        v6.set_state(&json!({
            "widget_data": {"btn_run": "Start", "budget": ""},
            "silk_agent": {"history": [{"role": "user", "content": "old"}]},
        }));
        assert_eq!(v6.history().len(), 1);
        assert_eq!(v6.history()[0]["content"], "old");
    }

    #[test]
    fn a_turn_is_restored_as_the_loops_own_message() {
        let history = vec![json!({"role": "user", "content": "hi"}), json!("nonsense")];
        let messages = restored(&history);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0], Message::user("hi"));
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = AgentKernel::declaration();
        assert_eq!(declaration["kind"], "silk.agent");
        assert_eq!(declaration["execution"], "threaded_manual");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "SilkAgentNode: a v7 declaration aliases no V6 class"
        );
        assert_eq!(declaration["state"]["api"], 4, "V6's node_state_api");
        let inputs: Vec<&str> = declaration["ports"]["inputs"]
            .as_array()
            .expect("ports")
            .iter()
            .filter_map(|port| port["name"].as_str())
            .collect();
        assert_eq!(
            inputs,
            [
                "model_obj",
                "toolset",
                "role",
                "system_prompt",
                "user_prompt",
                "inbox",
                "run",
                "permissions",
                "budget",
                "classifier",
                "workspace"
            ],
            "V6's order, which a saved wire is read in"
        );
        assert_eq!(declaration["ports"]["outputs"][2]["name"], "events");
        assert_eq!(declaration["ports"]["outputs"][2]["type"], "events", "the v7 upgrade from V6's `dict`");
        for control in declaration["controls"].as_array().expect("controls") {
            assert!(control.get("widget_class").is_none(), "{control}");
        }
        // §7.4: the ledger is a checkbox on the node, not a port — so a v7 graph
        // saved before it existed still loads, and the default is to keep it.
        let control = crate::declaration::control(&declaration, TRANSCRIPT_LEDGER_CONTROL)
            .expect("the transcript_ledger control");
        assert_eq!(control.kind, "bool");
        assert_eq!(control.datatype, Some("bool"));
        assert!(control.persisted, "a person's opt-out has to survive a save");
        let raw = declaration["controls"]
            .as_array()
            .expect("controls")
            .iter()
            .find(|control| control["name"] == TRANSCRIPT_LEDGER_CONTROL)
            .expect("the control's own row");
        assert_eq!(raw["role"], "INTERNAL", "drawn on the node, never a port");
        assert_eq!(raw["default"], json!(true), "on by default when a root is wired");
        assert_eq!(raw["text"], "Persist transcript in the session database (.silk/session.okf)");
        assert!(
            crate::declaration::inputs(&declaration)
                .iter()
                .all(|port| port.name != TRANSCRIPT_LEDGER_CONTROL),
            "an INTERNAL control is not an input port, so a saved graph keeps loading"
        );
    }
}
