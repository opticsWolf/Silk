// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! §16.1: the one seam between Silk's views and whatever answers them.
//!
//! Every view in this crate reads through [`SilkUiBackend`] and writes through
//! its `&mut App` methods: `silk-gpui` knows nothing of runs, ledgers or
//! extension hosts, so the same views are drawn over a live host in
//! `weave-silk` and over [`FakeBackend`] in these views' own tests. What
//! travels is this module's types -- a queue item, a decision, a grant, a
//! build pin, a tool catalog -- and nothing else: a view never holds a socket,
//! a run or a thread, exactly as `silk-wire`'s values never do (§5).
//!
//! Three shapes are worth a note.
//!
//! * [`RunAction`] is *one* command enum rather than a method per command, so
//!   a host implements one dispatch (`silk.agent.run` with an action object)
//!   and a new command never breaks an existing implementation. It carries
//!   the composer's four submit modes, the two stop flavours, `clear`,
//!   `continue` (the `RoundsExhausted` banner's button), and the pending
//!   item and worker operations the queue view offers.
//! * [`RunOutcome`] is this crate's own small enum: `silk-core`'s
//!   `RunOutcome` never crosses into a view, because a view may only depend
//!   on `silk-wire`, and `run.finished` carries the ending as JSON anyway
//!   (G13). [`RunOutcome::from_ending`] reads that JSON, and an ending it
//!   does not know reads as [`RunOutcome::Failed`] rather than disappearing.
//! * [`ParamCallback`] is what the six `x-silk.*` controls emit through. A
//!   `ControlRenderer` in `weave-gpui-ext` builds one over
//!   `ExtensionHost::set_param` in three lines, and this crate keeps its
//!   distance from `weave-gpui-ext` (M-S9c).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;

use gpui_kit::{App, AppContext as _, Context, Entity, EventEmitter, Subscription};
use serde::{Deserialize, Serialize};
use serde_json::Value as J;
use silk_wire::NodeUid;

/// What the six `x-silk.*` controls call when the user changes them.
///
/// The value is the control's whole new parameter value, as
/// `ExtensionHost::set_param` takes it, so a renderer wires a control with
/// one line: `let on_change: ParamCallback = Rc::new(move |value, cx| host
/// .set_param(&uid, &field, value, cx));` -- and `silk-gpui` needs no
/// knowledge of a host.
///
/// `Arc`, not `Rc`: a control's callback is also handed to a render-once
/// element built per frame, and `Arc` keeps those elements `Send`-agnostic
/// while staying copyable. GPUI itself is single-threaded, so no callback
/// runs off the main thread.
pub type ParamCallback = Arc<dyn Fn(J, &mut App)>;

/// A decision's id, as `decision.request` carries it.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DecisionId(pub String);

/// A grant's id.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GrantId(pub String);

/// A build pin's id.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PinId(pub String);

macro_rules! id_impls {
    ($($name:ident),*) => {
        $(
            impl $name {
                /// The id as it came.
                pub fn new(id: impl Into<String>) -> Self {
                    Self(id.into())
                }
                /// The id as a string slice.
                pub fn as_str(&self) -> &str {
                    &self.0
                }
            }

            impl fmt::Display for $name {
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str(&self.0)
                }
            }

            impl From<&str> for $name {
                fn from(s: &str) -> Self {
                    Self(s.to_string())
                }
            }

            impl From<String> for $name {
                fn from(s: String) -> Self {
                    Self(s)
                }
            }
        )*
    };
}

id_impls!(DecisionId, GrantId, PinId);

/// A run-level command: what the composer, the queue view, the stop button and
/// the outcome banner send, in one enum (see this module's docs).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum RunAction {
    /// Submit the composer's text as a new run.
    Send { text: String },
    /// Queue it for after the current run.
    Queue { text: String },
    /// Steer the current run with it.
    Steer { text: String },
    /// Stop the current run and start one with it.
    Interrupt { text: String },
    /// The stop button's first press.
    SoftStop,
    /// The stop button's second press, or a worker's stop.
    ForceStop,
    /// Drop the queue and the transcript.
    Clear,
    /// Run again where the round budget ran out.
    Continue,
    /// Change one pending item's mode.
    SetMode { item: String, mode: QueueMode },
    /// Drop one pending item.
    Remove { item: String },
    /// Steer or stop one orchestrator worker.
    Worker { worker: String, op: WorkerOp },
}

impl RunAction {
    /// A short name for the action, for a host's log and a recorded call.
    pub fn kind(&self) -> &'static str {
        match self {
            RunAction::Send { .. } => "send",
            RunAction::Queue { .. } => "queue",
            RunAction::Steer { .. } => "steer",
            RunAction::Interrupt { .. } => "interrupt",
            RunAction::SoftStop => "soft_stop",
            RunAction::ForceStop => "force_stop",
            RunAction::Clear => "clear",
            RunAction::Continue => "continue",
            RunAction::SetMode { .. } => "set_mode",
            RunAction::Remove { .. } => "remove",
            RunAction::Worker { .. } => "worker",
        }
    }

    /// The text an action carries, if it carries one.
    pub fn text(&self) -> Option<&str> {
        match self {
            RunAction::Send { text }
            | RunAction::Queue { text }
            | RunAction::Steer { text }
            | RunAction::Interrupt { text } => Some(text),
            _ => None,
        }
    }

    /// The submit mode an action is, for the ones that submit text.
    pub fn submit_mode(&self) -> Option<SubmitMode> {
        Some(match self {
            RunAction::Send { .. } => SubmitMode::Send,
            RunAction::Queue { .. } => SubmitMode::Queue,
            RunAction::Steer { .. } => SubmitMode::Steer,
            RunAction::Interrupt { .. } => SubmitMode::Interrupt,
            _ => return None,
        })
    }
}

/// The composer's mode: what Enter does (`nodes/prompt.py`'s segmented
/// control, in the same order).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubmitMode {
    /// Start a run now, replacing nothing.
    #[default]
    Send,
    /// Queue it for after the current run.
    Queue,
    /// Steer the current run.
    Steer,
    /// Stop the current run and start one with the text.
    Interrupt,
}

impl SubmitMode {
    /// Every mode, in the segmented control's order.
    pub const ALL: [SubmitMode; 4] =
        [SubmitMode::Send, SubmitMode::Queue, SubmitMode::Steer, SubmitMode::Interrupt];

    /// The button's label.
    pub fn label(self) -> &'static str {
        match self {
            SubmitMode::Send => "Send",
            SubmitMode::Queue => "Queue",
            SubmitMode::Steer => "Steer",
            SubmitMode::Interrupt => "Interrupt",
        }
    }

    /// The action this mode sends *text* as.
    pub fn action(self, text: impl Into<String>) -> RunAction {
        let text = text.into();
        match self {
            SubmitMode::Send => RunAction::Send { text },
            SubmitMode::Queue => RunAction::Queue { text },
            SubmitMode::Steer => RunAction::Steer { text },
            SubmitMode::Interrupt => RunAction::Interrupt { text },
        }
    }
}

/// A pending item's mode: a queued item is never "send" (it is already in the
/// queue), which `widgets/run_queue.py`'s badge menu shows the same way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueueMode {
    /// Runs after the current run.
    #[default]
    Queue,
    /// Joins the current run.
    Steer,
    /// Stops the current run when it reaches the front.
    Interrupt,
}

impl QueueMode {
    /// Every mode, in the badge menu's order.
    pub const ALL: [QueueMode; 3] = [QueueMode::Queue, QueueMode::Steer, QueueMode::Interrupt];

    /// The badge's text.
    pub fn label(self) -> &'static str {
        match self {
            QueueMode::Queue => "Queue",
            QueueMode::Steer => "Steer",
            QueueMode::Interrupt => "Interrupt",
        }
    }

    /// The mode after this one, which a click on the badge moves to.
    pub fn next(self) -> QueueMode {
        match self {
            QueueMode::Queue => QueueMode::Steer,
            QueueMode::Steer => QueueMode::Interrupt,
            QueueMode::Interrupt => QueueMode::Queue,
        }
    }
}

impl From<SubmitMode> for QueueMode {
    fn from(mode: SubmitMode) -> Self {
        match mode {
            SubmitMode::Send | SubmitMode::Queue => QueueMode::Queue,
            SubmitMode::Steer => QueueMode::Steer,
            SubmitMode::Interrupt => QueueMode::Interrupt,
        }
    }
}

/// What a worker's stop or steer does.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WorkerOp {
    /// Steer the worker with this text.
    Steer { text: String },
    /// Stop the worker.
    Stop,
}

/// One item waiting its turn (`widgets/run_queue.py`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PendingItem {
    /// Its id, which `SetMode` and `Remove` name it by.
    pub id: String,
    /// What it will submit.
    pub text: String,
    /// What it will do when its turn comes.
    pub mode: QueueMode,
}

impl PendingItem {
    /// A queue item.
    pub fn new(id: impl Into<String>, text: impl Into<String>, mode: QueueMode) -> Self {
        Self { id: id.into(), text: text.into(), mode }
    }

    /// The text's first line, cut to *chars*, for a one-line row.
    pub fn preview(&self, chars: usize) -> String {
        let line = self.text.lines().next().unwrap_or_default();
        if line.chars().count() <= chars {
            return line.to_string();
        }
        let mut cut: String = line.chars().take(chars.saturating_sub(1)).collect();
        cut.push('…');
        cut
    }
}

/// What an orchestrator worker is doing, as the worker tree shows it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerState {
    /// Working.
    #[default]
    Running,
    /// Waiting for work.
    Idle,
    /// Stopped, or finished.
    Stopped,
}

impl WorkerState {
    /// The row's badge text.
    pub fn label(self) -> &'static str {
        match self {
            WorkerState::Running => "running",
            WorkerState::Idle => "idle",
            WorkerState::Stopped => "stopped",
        }
    }

    /// Whether the worker's stop button does anything.
    pub fn stoppable(self) -> bool {
        !matches!(self, WorkerState::Stopped)
    }
}

/// One orchestrator worker, in the queue view's worker tree.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkerItem {
    /// Its id, which a steer or a stop names it by.
    pub id: String,
    /// Its name, as the orchestrator gave it.
    pub label: String,
    /// What it is doing.
    pub state: WorkerState,
}

impl WorkerItem {
    /// A worker.
    pub fn new(id: impl Into<String>, label: impl Into<String>, state: WorkerState) -> Self {
        Self { id: id.into(), label: label.into(), state }
    }
}

/// The four answers to a decision (`widgets/decision_strip.py`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    /// Refuse this call.
    Deny,
    /// Allow this one call.
    AllowOnce,
    /// Allow every call of this tool for the rest of the run.
    AllowRun,
    /// Allow it from now on, as a grant.
    AlwaysAllow,
}

impl Decision {
    /// Every answer, in the strip's button order and its 1-4 order.
    pub const ALL: [Decision; 4] =
        [Decision::Deny, Decision::AllowOnce, Decision::AllowRun, Decision::AlwaysAllow];

    /// The button's label.
    pub fn label(self) -> &'static str {
        match self {
            Decision::Deny => "Deny",
            Decision::AllowOnce => "Allow once",
            Decision::AllowRun => "Allow this run",
            Decision::AlwaysAllow => "Always allow",
        }
    }

    /// The `decision.response` kind this answer is sent as, as Python's
    /// `answer_decision` writes it.
    pub fn kind(self) -> &'static str {
        match self {
            Decision::Deny => "deny",
            Decision::AllowOnce => "allow_once",
            Decision::AllowRun => "allow_run",
            Decision::AlwaysAllow => "always_allow",
        }
    }

    /// The answer a `1`-`4` key is, and `None` for any other key. This is the
    /// strip's keyboard mapping, kept here so the view and its test agree.
    pub fn from_digit(digit: char) -> Option<Decision> {
        match digit {
            '1' => Some(Decision::Deny),
            '2' => Some(Decision::AllowOnce),
            '3' => Some(Decision::AllowRun),
            '4' => Some(Decision::AlwaysAllow),
            _ => None,
        }
    }

    /// The digit that answers this decision, for the button's hint.
    pub fn digit(self) -> char {
        match self {
            Decision::Deny => '1',
            Decision::AllowOnce => '2',
            Decision::AllowRun => '3',
            Decision::AlwaysAllow => '4',
        }
    }
}

/// A decision waiting for a human (§6.6's `decision.request`, D59's inbox).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionRequest {
    /// Its id, which the answer names it by.
    pub id: DecisionId,
    /// The node that asked.
    pub uid: NodeUid,
    /// The agent that asked, for the inbox's row.
    pub agent: String,
    /// The tool it wants to call.
    pub tool: String,
    /// The arguments, previewed: one line, cut.
    pub args_preview: String,
    /// Why it asked, as the requesting graph wrote it.
    pub reason: String,
    /// The relay chain that carried the question up to the human, outermost
    /// last (`["orchestrator", "worker-2"]` reads "worker-2 → orchestrator"
    /// once [`DecisionRequest::chain_label`] reverses it).
    pub chain: Vec<String>,
}

impl DecisionRequest {
    /// A decision.
    pub fn new(id: impl Into<DecisionId>, uid: impl Into<NodeUid>, tool: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            uid: uid.into(),
            agent: String::new(),
            tool: tool.into(),
            args_preview: String::new(),
            reason: String::new(),
            chain: Vec::new(),
        }
    }

    /// The relay chain, innermost first, as the strip and the inbox show it;
    /// empty when the question went straight to a human.
    pub fn chain_label(&self) -> String {
        if self.chain.is_empty() {
            return "direct".to_string();
        }
        let mut parts: Vec<&str> = self.chain.iter().map(String::as_str).collect();
        parts.reverse();
        parts.join(" → ")
    }

    /// The node's own label: its `unique_id`'s last segment, which is what a
    /// human calls it.
    pub fn node_label(&self) -> &str {
        let uid = self.uid.as_str();
        uid.rsplit(['/', '\\', ':']).next().filter(|s| !s.is_empty()).unwrap_or(uid)
    }
}

/// A project grant (`widgets/grant_manager.py`'s first table).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrantRow {
    /// Its id, which the revoke names it by.
    pub id: GrantId,
    /// Who holds it: an agent id, or a group's.
    pub subject: String,
    /// What it allows, as the grant was written ("read+write", "exec").
    pub scope: String,
    /// The node it was granted on, when it is node-scoped.
    pub node: Option<NodeUid>,
    /// Who granted it ("human", an agent's id).
    pub granted_by: String,
    /// When it lapses, free text as the grant wrote it.
    pub expires: Option<String>,
}

impl GrantRow {
    /// A grant.
    pub fn new(id: impl Into<GrantId>, subject: impl Into<String>, scope: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            subject: subject.into(),
            scope: scope.into(),
            node: None,
            granted_by: "human".to_string(),
            expires: None,
        }
    }
}

/// A build pin: a pinned artifact's digest, which the dock shows and revokes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinRow {
    /// Its id, which the revoke names it by.
    pub id: PinId,
    /// What was pinned ("build/wasm/pkg.wasm").
    pub label: String,
    /// The SHA-256 the pin holds, lower-case hex.
    pub sha256: String,
    /// The node it was pinned for, when it is node-scoped.
    pub node: Option<NodeUid>,
    /// When it was pinned, free text.
    pub pinned_at: Option<String>,
}

impl PinRow {
    /// A pin.
    pub fn new(id: impl Into<PinId>, label: impl Into<String>, sha256: impl Into<String>) -> Self {
        Self { id: id.into(), label: label.into(), sha256: sha256.into(), node: None, pinned_at: None }
    }

    /// The digest as the dock shows it: the first eight hex digits, which is
    /// what a human compares, with the whole hash in the tooltip.
    pub fn short_hash(&self) -> String {
        self.sha256.chars().take(8).collect()
    }
}

/// A tool's floor, which the tree badges (a tool that only reads, one that
/// writes, one that runs a process, one that reaches the network).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Floor {
    /// Reads files and state.
    #[default]
    Read,
    /// Writes files and state.
    Write,
    /// Runs a process.
    Exec,
    /// Reaches the network.
    Net,
}

impl Floor {
    /// The badge's text.
    pub fn label(self) -> &'static str {
        match self {
            Floor::Read => "read",
            Floor::Write => "write",
            Floor::Exec => "exec",
            Floor::Net => "net",
        }
    }
}

/// One tool in the catalog, for `x-silk.tool_tree`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolEntry {
    /// Its name, which a check names it by.
    pub name: String,
    /// Its one-line description, for the row's tooltip.
    pub about: String,
    /// What it may do.
    pub floor: Floor,
    /// Whether the agent may call it now.
    pub enabled: bool,
}

impl ToolEntry {
    /// A tool.
    pub fn new(name: impl Into<String>, about: impl Into<String>, floor: Floor) -> Self {
        Self { name: name.into(), about: about.into(), floor, enabled: true }
    }
}

/// One tool group (`tool_groups`): a root in the tree.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolGroup {
    /// The group's name.
    pub name: String,
    /// Its tools, in the catalog's order.
    pub tools: Vec<ToolEntry>,
}

impl ToolGroup {
    /// A group.
    pub fn new(name: impl Into<String>, tools: Vec<ToolEntry>) -> Self {
        Self { name: name.into(), tools }
    }
}

/// An MCP server, drawn as a subtree of its own next to the tool groups.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McpServerView {
    /// The server's name.
    pub name: String,
    /// The tools it serves.
    pub tools: Vec<ToolEntry>,
}

impl McpServerView {
    /// A server.
    pub fn new(name: impl Into<String>, tools: Vec<ToolEntry>) -> Self {
        Self { name: name.into(), tools }
    }
}

/// The tool catalog of one agent, as `x-silk.tool_tree` draws it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolCatalogView {
    /// The built-in groups.
    pub groups: Vec<ToolGroup>,
    /// The MCP servers, each a subtree.
    pub servers: Vec<McpServerView>,
}

impl ToolCatalogView {
    /// Every tool's name, checked and unchecked alike.
    pub fn names(&self) -> Vec<&str> {
        self.groups
            .iter()
            .flat_map(|g| g.tools.iter())
            .chain(self.servers.iter().flat_map(|s| s.tools.iter()))
            .map(|t| t.name.as_str())
            .collect()
    }

    /// The names the agent may call now.
    pub fn enabled(&self) -> Vec<&str> {
        self.groups
            .iter()
            .flat_map(|g| g.tools.iter())
            .chain(self.servers.iter().flat_map(|s| s.tools.iter()))
            .filter(|t| t.enabled)
            .map(|t| t.name.as_str())
            .collect()
    }
}

/// One hook, with the JSON Schema its configuration form is generated from
/// (`widgets/hook_select.py`): `x-silk.hooks` draws the list and the form.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HookCatalogEntry {
    /// Its id, which the form's value names it by.
    pub id: String,
    /// Its name, as the list shows it.
    pub name: String,
    /// Its one-line description.
    pub about: String,
    /// A JSON Schema object: `properties` with `type`, `title`, `default`,
    /// `enum` and `description`, which the form reads.
    pub schema: J,
}

impl HookCatalogEntry {
    /// A hook.
    pub fn new(id: impl Into<String>, name: impl Into<String>, schema: J) -> Self {
        Self { id: id.into(), name: name.into(), about: String::new(), schema }
    }

    /// The form's fields, in the schema's own order: `(name, property
    /// schema)`.
    pub fn properties(&self) -> Vec<(String, J)> {
        self.schema
            .get("properties")
            .and_then(J::as_object)
            .map(|props| props.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default()
    }

    /// The title a field shows: its `title`, else its name.
    pub fn title_of(name: &str, property: &J) -> String {
        property.get("title").and_then(J::as_str).unwrap_or(name).to_string()
    }

    /// The value a field starts at: its `default`, else `false` for a
    /// boolean, `""` for a string and `0` for a number.
    pub fn default_of(property: &J) -> J {
        if let Some(default) = property.get("default") {
            return default.clone();
        }
        match property.get("type").and_then(J::as_str) {
            Some("boolean") => J::Bool(false),
            Some("number") | Some("integer") => J::from(0),
            Some("array") => J::Array(Vec::new()),
            Some("object") => J::Object(Default::default()),
            _ => J::String(String::new()),
        }
    }
}

/// A run's ending, in the shape the outcome banner shows (§16.2: the banner
/// `nodes/agent.py` draws, with `RoundsExhausted`'s *Continue*).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RunOutcome {
    /// It finished.
    Completed,
    /// A human stopped it.
    Stopped,
    /// It failed; the message is the run's own.
    Failed {
        /// What went wrong.
        message: String,
    },
    /// It used its whole round budget, and may be continued.
    RoundsExhausted {
        /// The rounds it used.
        rounds: u32,
    },
}

impl RunOutcome {
    /// The ending §6.6's `run.finished` carries as JSON, read into the
    /// banner's enum. An ending this crate does not know -- or a bare string,
    /// which an older host may send -- reads as [`RunOutcome::Failed`] with
    /// its own text, so nothing disappears silently.
    pub fn from_ending(ending: &J) -> Option<RunOutcome> {
        if ending.is_null() {
            return None;
        }
        if let Some(text) = ending.as_str() {
            return Some(match text {
                "completed" => RunOutcome::Completed,
                "stopped" | "cancelled" | "stopped_by_user" => RunOutcome::Stopped,
                "rounds_exhausted" => RunOutcome::RoundsExhausted { rounds: 0 },
                other => RunOutcome::Failed { message: other.to_string() },
            });
        }
        let kind = ending.get("kind").and_then(J::as_str).unwrap_or_default();
        Some(match kind {
            "completed" | "success" => RunOutcome::Completed,
            "stopped" | "cancelled" => RunOutcome::Stopped,
            "rounds_exhausted" => RunOutcome::RoundsExhausted {
                rounds: ending.get("rounds").and_then(J::as_u64).unwrap_or_default() as u32,
            },
            _ => RunOutcome::Failed {
                message: ending
                    .get("message")
                    .or_else(|| ending.get("error"))
                    .and_then(J::as_str)
                    .unwrap_or(kind)
                    .to_string(),
            },
        })
    }

    /// The banner's sentence.
    pub fn banner(&self) -> String {
        match self {
            RunOutcome::Completed => "Run finished.".to_string(),
            RunOutcome::Stopped => "Run stopped.".to_string(),
            RunOutcome::Failed { message } => format!("Run failed: {message}"),
            RunOutcome::RoundsExhausted { rounds } => {
                format!("Round budget used up ({rounds} rounds).")
            }
        }
    }

    /// Whether the banner offers *Continue*: only a run that ran out of
    /// rounds can be continued where it stopped.
    pub fn continuable(&self) -> bool {
        matches!(self, RunOutcome::RoundsExhausted { .. })
    }
}

/// What a view's write was refused with.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum UiError {
    /// The backend has no view of that node.
    #[error("no view of {0}")]
    UnknownNode(String),
    /// The thing written about is gone: another window answered it, or the
    /// run it belonged to ended.
    #[error("{kind} {id} is gone")]
    NotFound {
        /// What kind of thing it was.
        kind: &'static str,
        /// Its id.
        id: String,
    },
    /// The host refused: a grant it will not write, an action it does not
    /// allow for that node.
    #[error("{0}")]
    Refused(String),
}

impl UiError {
    /// A "gone" error for a decision, a grant or a pin.
    pub fn gone(kind: &'static str, id: impl fmt::Display) -> Self {
        UiError::NotFound { kind, id: id.to_string() }
    }
}

/// §16.1: everything Silk's views need from the process they are drawn in.
///
/// A host implements this once (`weave-silk` over `ExtensionHost::call_control`
/// in M-S9c, [`FakeBackend`] in these tests); every view in this crate is a
/// function of it. Reads take `&App` and writes `&mut App`, because a write
/// must be able to repaint the windows that show its effect.
pub trait SilkUiBackend: 'static {
    /// Send one run command to node *uid*.
    fn run_action(&self, uid: &str, action: RunAction, cx: &mut App) -> Result<(), UiError>;

    /// *uid*'s pending items, in order.
    fn queue(&self, uid: &str, cx: &App) -> Vec<PendingItem>;

    /// An orchestrator's workers, in the tree's order; empty for a node that
    /// runs no workers.
    fn workers(&self, uid: &str, cx: &App) -> Vec<WorkerItem>;

    /// Every open decision, across every graph (D59's inbox).
    fn decisions(&self, cx: &App) -> Vec<DecisionRequest>;

    /// Answer one decision.
    fn answer(&self, id: DecisionId, decision: Decision, cx: &mut App) -> Result<(), UiError>;

    /// Every project grant.
    fn grants(&self, cx: &App) -> Vec<GrantRow>;

    /// Revoke one grant.
    fn revoke(&self, id: GrantId, cx: &mut App);

    /// Every build pin.
    fn pins(&self, cx: &App) -> Vec<PinRow>;

    /// Revoke one build pin.
    fn revoke_pin(&self, id: PinId, cx: &mut App);

    /// Replace a node's kind with its native implementation: the grant
    /// manager's human-only action (D71).
    fn promote_node(&self, uid: &str, cx: &mut App) -> Result<(), UiError>;

    /// *uid*'s tool catalog, for `x-silk.tool_tree`.
    fn tool_catalog(&self, uid: &str, cx: &App) -> ToolCatalogView;

    /// Every hook, for `x-silk.hooks`.
    fn hook_catalog(&self, cx: &App) -> Vec<HookCatalogEntry>;

    /// Bring node *uid* into view: the inbox's click-to-focus.
    fn focus_node(&self, uid: &str, cx: &mut App);

    /// Stop every running agent: the inbox's header action.
    fn stop_all(&self, cx: &mut App) -> Result<(), UiError>;

    /// Call *f* whenever anything these views show has changed. The returned
    /// `Subscription` keeps the listener alive; dropping it stops the calls.
    fn subscribe(&self, cx: &mut App, f: Box<dyn Fn(&mut App)>) -> Subscription;
}

/// One view's subscription to its backend, and the refresh it runs when the
/// backend says something changed.
///
/// Five views — the two docks, the strip, the queue and the agent body — had the
/// same nine lines written out by hand: downgrade the entity, call
/// [`SilkUiBackend::subscribe`], update the view on each change, redraw it. Only
/// the refresh in the middle differed, so that is what a view passes and this
/// holds the rest. The listener lives exactly as long as the field does: a view
/// that drops its `BackendBound` stops refreshing, which is what makes it a
/// field rather than something a `new` returns.
pub struct BackendBound<T: 'static> {
    /// The listener itself. Named with an underscore because nothing reads it:
    /// it is here to be alive.
    _changed: Subscription,
    view: PhantomData<fn() -> T>,
}

impl<T: 'static> BackendBound<T> {
    /// Follow *backend*: every change calls *refresh* on the view that owns this
    /// field, then redraws it.
    pub fn bind(
        backend: &dyn SilkUiBackend,
        cx: &mut Context<T>,
        refresh: impl Fn(&mut T, &mut Context<T>) + 'static,
    ) -> Self {
        let this = cx.entity().downgrade();
        let changed = backend.subscribe(
            cx,
            Box::new(move |cx| {
                let _ = this.update(cx, |view, cx| {
                    refresh(view, cx);
                    cx.notify();
                });
            }),
        );
        Self { _changed: changed, view: PhantomData }
    }
}

/// The event [`FakeBackend`] emits, and the reason a test's view repaints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Changed;

/// One recorded call, in order, so a test can say what a view did rather than
/// read a view's field back.
#[derive(Clone, Debug, PartialEq)]
pub enum Call {
    /// `run_action(uid, action)`.
    RunAction {
        /// The node.
        uid: String,
        /// The command.
        action: RunAction,
    },
    /// `answer(id, decision)`.
    Answered {
        /// Which decision.
        id: DecisionId,
        /// How it was answered.
        decision: Decision,
    },
    /// `revoke(id)`.
    Revoked(GrantId),
    /// `revoke_pin(id)`.
    RevokedPin(PinId),
    /// `promote_node(uid)`.
    Promoted(String),
    /// `focus_node(uid)`.
    Focused(String),
    /// `stop_all()`.
    StopAll,
}

/// The mutable half of [`FakeBackend`], behind one `RefCell` so every trait
/// method can take `&self`, as the trait does.
#[derive(Default)]
struct FakeState {
    calls: Vec<Call>,
    queues: BTreeMap<String, Vec<PendingItem>>,
    workers: BTreeMap<String, Vec<WorkerItem>>,
    decisions: Vec<DecisionRequest>,
    grants: Vec<GrantRow>,
    pins: Vec<PinRow>,
    catalogs: BTreeMap<String, ToolCatalogView>,
    hooks: Vec<HookCatalogEntry>,
    /// A write will be refused with this, when set: a view's error path.
    refuse: Option<UiError>,
}

/// The emitter [`FakeBackend::subscribe`] listens to.
struct ChangedEvents;

impl EventEmitter<Changed> for ChangedEvents {}

/// The test double §16.1 asks for: every read answers from memory, every
/// write is recorded in [`Call`] order, and every mutation notifies the
/// subscribers, so a view's own `TestAppContext` test runs the same code path
/// a host does.
///
/// ```ignore
/// let backend = Rc::new(FakeBackend::new(cx).with_decision(decision));
/// let strip = cx.new(|cx| DecisionStrip::new(backend.clone(), cx));
/// strip.update(cx, |strip, cx| strip.answer(Decision::AllowOnce, cx)).unwrap();
/// assert_eq!(backend.calls(), vec![Call::Answered { .. }]);
/// ```
pub struct FakeBackend {
    state: Rc<RefCell<FakeState>>,
    events: Entity<ChangedEvents>,
}

impl FakeBackend {
    /// An empty backend. Its event emitter is created here, so `cx` must be a
    /// live `App` (a `TestAppContext`'s, in a test).
    pub fn new(cx: &mut App) -> Self {
        Self { state: Rc::new(RefCell::new(FakeState::default())), events: cx.new(|_| ChangedEvents) }
    }

    /// Give node *uid* a pending queue.
    pub fn with_queue(self, uid: impl Into<String>, items: Vec<PendingItem>) -> Self {
        self.state.borrow_mut().queues.insert(uid.into(), items);
        self
    }

    /// Give node *uid* a worker tree.
    pub fn with_workers(self, uid: impl Into<String>, workers: Vec<WorkerItem>) -> Self {
        self.state.borrow_mut().workers.insert(uid.into(), workers);
        self
    }

    /// Leave a decision open.
    pub fn with_decision(self, decision: DecisionRequest) -> Self {
        self.state.borrow_mut().decisions.push(decision);
        self
    }

    /// Leave a grant.
    pub fn with_grant(self, grant: GrantRow) -> Self {
        self.state.borrow_mut().grants.push(grant);
        self
    }

    /// Leave a build pin.
    pub fn with_pin(self, pin: PinRow) -> Self {
        self.state.borrow_mut().pins.push(pin);
        self
    }

    /// Give node *uid* a tool catalog.
    pub fn with_catalog(self, uid: impl Into<String>, catalog: ToolCatalogView) -> Self {
        self.state.borrow_mut().catalogs.insert(uid.into(), catalog);
        self
    }

    /// Leave the hook catalog.
    pub fn with_hooks(self, hooks: Vec<HookCatalogEntry>) -> Self {
        self.state.borrow_mut().hooks = hooks;
        self
    }

    /// Refuse every write from now on with *error*: a view's error path.
    pub fn refusing(self, error: UiError) -> Self {
        self.state.borrow_mut().refuse = Some(error);
        self
    }

    /// Every call, in order.
    pub fn calls(&self) -> Vec<Call> {
        self.state.borrow().calls.clone()
    }

    /// The last call made, if any.
    pub fn last_call(&self) -> Option<Call> {
        self.state.borrow().calls.last().cloned()
    }

    /// The commands sent to *uid*, in order.
    pub fn actions(&self, uid: &str) -> Vec<RunAction> {
        self.state
            .borrow()
            .calls
            .iter()
            .filter_map(|call| match call {
                Call::RunAction { uid: u, action } if u == uid => Some(action.clone()),
                _ => None,
            })
            .collect()
    }

    /// The decisions answered, in order, as `(id, answer)`.
    pub fn answers(&self) -> Vec<(DecisionId, Decision)> {
        self.state
            .borrow()
            .calls
            .iter()
            .filter_map(|call| match call {
                Call::Answered { id, decision } => Some((id.clone(), *decision)),
                _ => None,
            })
            .collect()
    }

    /// *uid*'s pending queue as it stands, for a view that removed or
    /// re-moded an item.
    pub fn queue_of(&self, uid: &str) -> Vec<PendingItem> {
        self.state.borrow().queues.get(uid).cloned().unwrap_or_default()
    }

    /// Set *uid*'s queue, for a view that changed it.
    pub fn set_queue(&self, uid: &str, items: Vec<PendingItem>) {
        self.state.borrow_mut().queues.insert(uid.to_string(), items);
    }

    /// The grants left, for a dock that revoked one.
    pub fn grants_now(&self) -> Vec<GrantRow> {
        self.state.borrow().grants.clone()
    }

    /// The pins left, for a dock that revoked one.
    pub fn pins_now(&self) -> Vec<PinRow> {
        self.state.borrow().pins.clone()
    }

    /// Change a catalog, as a host would when an agent's tools change.
    pub fn set_catalog(&self, uid: &str, catalog: ToolCatalogView) {
        self.state.borrow_mut().catalogs.insert(uid.to_string(), catalog);
    }

    /// Tell every subscriber something changed (a host does this when its
    /// run state moves).
    pub fn notify(&self, cx: &mut App) {
        self.events.update(cx, |_, cx| cx.emit(Changed));
    }

    /// The one write path: refuse when the test asked to, record otherwise,
    /// then notify.
    fn write(&self, cx: &mut App, call: Call) -> Result<(), UiError> {
        if let Some(error) = self.state.borrow().refuse.clone() {
            return Err(error);
        }
        self.state.borrow_mut().calls.push(call);
        self.notify(cx);
        Ok(())
    }
}

impl SilkUiBackend for FakeBackend {
    fn run_action(&self, uid: &str, action: RunAction, cx: &mut App) -> Result<(), UiError> {
        // The queue the backend serves follows the queue commands, the way a
        // host's own queue would; everything else is recorded alone.
        if self.state.borrow().refuse.is_none() {
            let mut state = self.state.borrow_mut();
            let items = state.queues.entry(uid.to_string()).or_default();
            match &action {
                RunAction::Queue { text } => items.push(PendingItem::new(
                    format!("q{}", items.len() + 1),
                    text.clone(),
                    QueueMode::Queue,
                )),
                RunAction::Steer { text } => items.push(PendingItem::new(
                    format!("q{}", items.len() + 1),
                    text.clone(),
                    QueueMode::Steer,
                )),
                RunAction::Interrupt { text } => items.push(PendingItem::new(
                    format!("q{}", items.len() + 1),
                    text.clone(),
                    QueueMode::Interrupt,
                )),
                RunAction::Clear => items.clear(),
                RunAction::SetMode { item, mode } => {
                    if let Some(entry) = items.iter_mut().find(|i| &i.id == item) {
                        entry.mode = *mode;
                    }
                }
                RunAction::Remove { item } => items.retain(|i| &i.id != item),
                _ => {}
            }
        }
        self.write(cx, Call::RunAction { uid: uid.to_string(), action })
    }

    fn queue(&self, uid: &str, _cx: &App) -> Vec<PendingItem> {
        self.state.borrow().queues.get(uid).cloned().unwrap_or_default()
    }

    fn workers(&self, uid: &str, _cx: &App) -> Vec<WorkerItem> {
        self.state.borrow().workers.get(uid).cloned().unwrap_or_default()
    }

    fn decisions(&self, _cx: &App) -> Vec<DecisionRequest> {
        self.state.borrow().decisions.clone()
    }

    fn answer(&self, id: DecisionId, decision: Decision, cx: &mut App) -> Result<(), UiError> {
        if !self.state.borrow().decisions.iter().any(|d| d.id == id) {
            return Err(UiError::gone("decision", &id));
        }
        self.write(cx, Call::Answered { id: id.clone(), decision })?;
        // Answered: the decision leaves every view, as a host's would.
        self.state.borrow_mut().decisions.retain(|d| d.id != id);
        Ok(())
    }

    fn grants(&self, _cx: &App) -> Vec<GrantRow> {
        self.state.borrow().grants.clone()
    }

    fn revoke(&self, id: GrantId, cx: &mut App) {
        if self.write(cx, Call::Revoked(id.clone())).is_ok() {
            self.state.borrow_mut().grants.retain(|g| g.id != id);
        }
    }

    fn pins(&self, _cx: &App) -> Vec<PinRow> {
        self.state.borrow().pins.clone()
    }

    fn revoke_pin(&self, id: PinId, cx: &mut App) {
        if self.write(cx, Call::RevokedPin(id.clone())).is_ok() {
            self.state.borrow_mut().pins.retain(|p| p.id != id);
        }
    }

    fn promote_node(&self, uid: &str, cx: &mut App) -> Result<(), UiError> {
        self.write(cx, Call::Promoted(uid.to_string()))
    }

    fn tool_catalog(&self, uid: &str, _cx: &App) -> ToolCatalogView {
        self.state.borrow().catalogs.get(uid).cloned().unwrap_or_default()
    }

    fn hook_catalog(&self, _cx: &App) -> Vec<HookCatalogEntry> {
        self.state.borrow().hooks.clone()
    }

    fn focus_node(&self, uid: &str, cx: &mut App) {
        let _ = self.write(cx, Call::Focused(uid.to_string()));
    }

    fn stop_all(&self, cx: &mut App) -> Result<(), UiError> {
        self.write(cx, Call::StopAll)
    }

    fn subscribe(&self, cx: &mut App, f: Box<dyn Fn(&mut App)>) -> Subscription {
        cx.subscribe(&self.events, move |_, _: &Changed, cx| f(cx))
    }
}
