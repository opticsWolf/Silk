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

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use silk_core::agent_loop::{AgentLoop, RunEvent, RunIds, RunInput, DEFAULT_MAX_ROUNDS};
use silk_core::control::{Mode, RunControl, StopLevel};
use silk_core::message::Message;
use silk_core::outcome::RunOutcome;
use silk_core::toolbox::{ApprovalPolicy, Tool, ToolBox, ToolSet};
use silk_core::{AgentEngine, Caps, RoleSpec, UsageLimits};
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

use crate::migrate::agent as migrate;

use super::model_wire;
use super::parse_declaration;
use super::prompt::{self, ACTION_CLEAR, ACTION_STOP, MODE_INTERRUPT, MODE_STEER};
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

/// A factory for the engine a run generates with.
///
/// The production path is the runtime's model registry, which is `async`; this
/// seam exists so a test can hand a `FakeEngine` over instead and prove the whole
/// lifecycle without a socket. `(model, session, system)` is exactly what
/// `ModelRegistry::engine` takes.
pub type EngineFactory =
    Arc<dyn Fn(&ModelHandle, &str, &str) -> Result<Box<dyn AgentEngine>, String> + Send + Sync>;

/// `silk.agent`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.agent",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["SilkAgentNode"],
    // Python's `migrate_state` popped the inference-settings port: a model's
    // sampling belongs to the model node, and an agent wired to one twice was
    // how a run sampled at values nobody chose.
    dropped_ports: &["inference_settings"],
    // V6's separate Stop and Clear exec *inputs* are one `run` inlet here: a
    // pulse's payload says which of them it is.
    renamed_ports: &[("stop", RUN_PORT), ("clear", RUN_PORT)],
};

/// A new `silk.agent` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(AgentKernel::new())
}

/// §18's V6 migration for this kind, in `migrate::agent`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// A fresh id for a conversation, a session or a run.
fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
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
}

/// The kernel: the conversation, the run in flight, and what waits behind it.
pub struct AgentKernel {
    conv_id: String,
    session_id: String,
    history: Vec<Value>,
    /// The run this node started, while it is live.
    active: Option<RunId>,
    /// A message that arrived while nothing was running: the next evaluation's
    /// prompt.
    pending_prompt: Option<String>,
    /// A bare pulse arrived during a run: the run after this one was asked for.
    run_queued: bool,
    /// Clear was pressed during a run: it happens when the run ends.
    clear_pending: bool,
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
            conv_id: format!("conv-{}", next_id()),
            session_id: format!("session-{}", next_id()),
            history: Vec::new(),
            active: None,
            pending_prompt: None,
            run_queued: false,
            clear_pending: false,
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
        f.debug_struct("AgentKernel")
            .field("conv_id", &self.conv_id)
            .field("session_id", &self.session_id)
            .field("history", &self.history.len())
            .field("active", &self.active)
            .field("pending", &self.pending_prompt.is_some())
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
    pub fn conv_id(&self) -> &str {
        &self.conv_id
    }

    /// The run session's id.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// The restored or completed history, as JSON turns.
    pub fn history(&self) -> &[Value] {
        &self.history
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
        self.clear_pending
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

    /// The state a run leaves behind: the conversation and its ids.
    pub fn state_value(&self) -> Value {
        json!({
            "conv_id": self.conv_id,
            "session_id": self.session_id,
            "history": self.history,
        })
    }

    /// The live run, as the registry has it — `None` when it has ended or this
    /// context has no runtime.
    fn active_handle(&mut self, cx: &SilkCx<'_>) -> Option<RunHandle> {
        let id = self.active.clone()?;
        let runtime = cx.runtime()?;
        match runtime.runs.get(&id) {
            Some(handle) => Some(handle),
            None => {
                // The run finished while nothing was looking: the node is idle
                // again, and a stale id would make Stop look broken.
                self.active = None;
                None
            }
        }
    }

    /// Whether a run is live right now.
    pub fn is_running(&mut self, cx: &SilkCx<'_>) -> bool {
        self.active_handle(cx).is_some()
    }

    /// Show *text* on the status control.
    pub fn show_status(&self, cx: &mut SilkCx<'_>, text: impl Into<String>) {
        cx.display(STATUS_CONTROL, json!(text.into()));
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
        let mut selection = toolbox::selection_of(&toolset);
        if selection.is_empty() {
            selection = toolbox::offered_of(&toolset);
        }
        selection.sort();
        selection.dedup();
        let roots = toolbox::sandbox_roots(&toolset);

        let wired = inputs.get("permissions").cloned().unwrap_or(Value::Null);
        ports::validate("file_permissions", &wired).map_err(|error| error.message)?;
        // D16/D18: the sandbox roots are the hard ceiling, and a grant outside
        // them is dropped rather than honoured. Narrowing is the only direction
        // a port may ever move a grant.
        let (permissions, _dropped) = super::toolset::inside_ceiling(&wired, &roots);

        Ok(Prepared { prompt, source, inbound, model, system, role, caps, selection, roots, permissions })
    }

    /// The `ToolBox` one run gets: the wired toolset's tools, narrowed to its
    /// ticks, plus whatever this kind mounts.
    ///
    /// No toolset and nothing mounted is an empty box — pure chat, which is what
    /// an unwired `toolset` has always meant. A sandbox that cannot be built (a
    /// root that is not a directory any more) leaves the mounts and says so on
    /// the status line rather than failing the run: a graph saved on one machine
    /// and opened on another should still answer, with no file tools.
    fn build_toolbox(&self, prepared: &Prepared, cx: &SilkCx<'_>) -> ToolBox {
        let mut boxed =
            toolbox_for(cx.runtime_arc(), &prepared.selection, &prepared.roots, &prepared.permissions);
        for tool in &self.mounts {
            boxed.add(tool.clone());
        }
        boxed
    }

    /// Register *spec* and spawn *loop* on the runtime, with the registry's
    /// control. The one place a run starts, so both paths agree.
    fn spawn(
        registration: silk_runtime::RunRegistration,
        engine: Box<dyn AgentEngine>,
        toolbox: ToolBox,
        prepared: &Prepared,
        context: &RunContext<'_>,
        shared: Option<Arc<UsageLimits>>,
    ) -> (silk_runtime::RunTask, tokio::sync::mpsc::UnboundedReceiver<RunEvent>) {
        let mut engine = engine;
        for message in restored(context.history) {
            engine.append(message);
        }
        let mut lp = AgentLoop::new(engine)
            .role(prepared.role.clone())
            .max_rounds(prepared.role.max_rounds.unwrap_or(DEFAULT_MAX_ROUNDS));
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

    /// Stop the live run: soft first, force on a second ask (Python's
    /// press-twice, reaching the same [`RunControl`] the registry holds).
    pub fn stop(&mut self, force: bool, cx: &mut SilkCx<'_>) -> ActionOutcome {
        match self.active_handle(cx) {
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
        if self.active_handle(cx).is_some() {
            self.clear_pending = true;
            self.show_status(cx, "Clear queued: this happens when the run ends.");
            return ActionOutcome::Continue;
        }
        self.history.clear();
        self.conv_id = format!("conv-{}", next_id());
        self.session_id = format!("session-{}", next_id());
        self.pending_prompt = None;
        self.run_queued = false;
        self.clear_pending = false;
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
        match self.active_handle(cx) {
            Some(handle) => {
                let (mode, line) = match mode {
                    MODE_STEER => (Mode::Steer, format!("Steering: {trimmed}")),
                    MODE_INTERRUPT => (Mode::Interrupt, format!("Interrupting with: {trimmed}")),
                    _ => (Mode::Queue, format!("Queued for the next run: {trimmed}")),
                };
                handle.control().post(trimmed, mode);
                self.show_status(cx, line);
                ActionOutcome::Continue
            }
            None => {
                // Nothing to steer: the message becomes the next run's prompt,
                // which is what a queued send means when the agent is idle.
                self.pending_prompt = Some(trimmed.to_string());
                ActionOutcome::Reevaluate
            }
        }
    }

    /// A pulse with no payload: start a run, or queue one behind the live run.
    pub fn bare_pulse(&mut self, cx: &mut SilkCx<'_>) -> ActionOutcome {
        if self.active_handle(cx).is_some() {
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
        let runtime = cx.runtime_arc().ok_or_else(|| detached_error("running an agent"))?.clone();
        let prepared = match self.prepare(inputs) {
            Ok(prepared) => prepared,
            Err(message) => {
                self.show_status(cx, format!("Cannot run: {message}"));
                return Err(NodeError::new(message));
            }
        };
        let toolbox = self.build_toolbox(&prepared, cx);
        let run_id = RunId::new(format!("agent-{}", next_id()));
        let spec = RunSpec::new(run_id.clone()).node(cx.node_uid().to_string()).agent(prepared.agent_name());
        // Refused (shutting down, or an id already live): a run that cannot be
        // registered cannot be stopped, so it must not be started either.
        let registration = match runtime.runs.start(spec) {
            Ok(registration) => registration,
            Err(error) => {
                let message = format!("this agent cannot start a run: {error}");
                self.show_status(cx, format!("Cannot run: {error}"));
                return Err(NodeError::new(message));
            }
        };
        self.show_status(cx, format!("Running ({})…", prepared.source.as_str()));
        let session = self.session_id.clone();
        let conv = self.conv_id.clone();
        let history = self.history.clone();
        let engines = self.engines.clone();
        let runtime_for_task = runtime.clone();
        let live_for_task = live.clone();
        let limits = self.shared_limits.clone();
        runtime.rt.spawn(async move {
            let engine = match resolve_engine(engines.as_ref(), &runtime_for_task, &prepared, &session).await
            {
                Ok(engine) => engine,
                Err(message) => {
                    // Never a stuck token: a run that could not even resolve a
                    // model says so, ends, and drops its registration — which is
                    // also what takes its entry out of the registry.
                    let failed = NodeError::new(message);
                    live_for_task.display(STATUS_CONTROL, json!(format!("Cannot run: {failed}")));
                    live_for_task.finish(DetachedOutcome::failed(&failed));
                    drop(registration);
                    return;
                }
            };
            let context = RunContext { conv: &conv, history: &history };
            let (task, mut events) = Self::spawn(registration, engine, toolbox, &prepared, &context, limits);
            let mut streamed = String::new();
            let mut tally = Tally::default();
            while let Some(event) = events.recv().await {
                forward(&live_for_task, &event, &mut streamed, &mut tally);
            }
            let ended = task.wait().await;
            let (outputs, state) = match ended {
                Ok((lp, outcome)) => {
                    let history = serde_json::to_value(lp.engine.history()).unwrap_or(Value::Null);
                    let state = json!({"conv_id": conv, "session_id": session, "history": history});
                    let text = answer(&outcome, &streamed);
                    let displays = vec![(STATUS_CONTROL.to_string(), json!(describe(&outcome)))];
                    (final_outputs(&prepared, &text, &outcome, &tally), (state, displays))
                }
                Err(error) => {
                    let failed = NodeError::new(format!("the run failed: {error}"));
                    live_for_task.display(STATUS_CONTROL, json!(format!("Cannot run: {failed}")));
                    live_for_task.finish(DetachedOutcome::failed(&failed));
                    return;
                }
            };
            let (state, displays) = state;
            live_for_task.finish(DetachedOutcome::Complete {
                outputs,
                pulses: vec![(DONE_PORT.to_string(), json!(true))],
                displays,
                state: Some(state),
            });
        });
        self.active = Some(run_id.clone());
        self.pending_prompt = None;
        Ok(ComputeOutcome::Detached { token: run_id.to_string() })
    }

    /// Run synchronously, through [`SilkCx::wait`], and answer with the outputs.
    pub fn run_sync(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let runtime = cx.runtime_arc().ok_or_else(|| detached_error("running an agent"))?.clone();
        let prepared = match self.prepare(inputs) {
            Ok(prepared) => prepared,
            Err(message) => {
                self.show_status(cx, format!("Cannot run: {message}"));
                return Err(NodeError::new(message));
            }
        };
        let toolbox = self.build_toolbox(&prepared, cx);
        let run_id = RunId::new(format!("agent-{}", next_id()));
        let node = cx.node_uid().to_string();
        let session = self.session_id.clone();
        let conv = self.conv_id.clone();
        let history = self.history.clone();
        let engines = self.engines.clone();
        let limits = self.shared_limits.clone();
        self.show_status(cx, format!("Running ({})…", prepared.source.as_str()));
        let runtime_for_task = runtime.clone();
        let prepared_for_task = prepared.clone();
        let ran = cx.wait("an agent run", RUN_WAIT, async move {
            let engine =
                resolve_engine(engines.as_ref(), &runtime_for_task, &prepared_for_task, &session).await?;
            let context = RunContext { conv: &conv, history: &history };
            let spec = RunSpec::new(run_id).node(node).agent(prepared_for_task.agent_name());
            let registration = runtime_for_task
                .runs
                .start(spec)
                .map_err(|error| format!("this agent cannot start a run: {error}"))?;
            let (task, mut events) =
                Self::spawn(registration, engine, toolbox, &prepared_for_task, &context, limits);
            let mut collected = Vec::new();
            while let Some(event) = events.recv().await {
                collected.push(event);
            }
            let (lp, outcome) = match task.wait().await {
                Ok(ended) => ended,
                Err(error) => return Err(format!("the run failed: {error}")),
            };
            let history = serde_json::to_value(lp.engine.history()).unwrap_or(Value::Null);
            Ok((collected, outcome, history))
        })?;
        let (events, outcome, history) = ran.map_err(|message| {
            self.show_status(cx, format!("Cannot run: {message}"));
            NodeError::new(message)
        })?;

        // Replayed in order, once: this path answered inside a blocking
        // `compute`, so its frames are handed over when it returns.
        let mut streamed = String::new();
        let mut tally = Tally::default();
        for event in &events {
            streamed.push_str(&delta_of(event).unwrap_or_default());
            tally.note(event);
        }
        for event in &events {
            match delta_of(event) {
                Some(delta) => cx.stream(RESPONSE_PORT, json!(delta)),
                None => cx.stream(EVENTS_PORT, wire_of(event)),
            }
        }
        let text = answer(&outcome, &streamed);
        let program: &[Value] = match &history {
            Value::Array(turns) => turns,
            _ => &[],
        };
        self.history = program.to_vec();
        self.active = None;
        self.pending_prompt = None;
        self.run_queued = false;
        self.last_outcome = Some(describe(&outcome));
        if self.clear_pending {
            // Clear was pressed during the run: it happens now, and the ids go
            // with the history it is clearing.
            self.clear_pending = false;
            self.history.clear();
            cx.stream(EVENTS_PORT, json!({"type": "context_cleared"}));
        }
        self.show_status(cx, describe(&outcome));
        let outputs = final_outputs(&prepared, &text, &outcome, &tally);
        cx.pulse(DONE_PORT, json!(true));
        Ok(outputs)
    }

    /// The port a `run` pulse arrives on, read the way `silk.prompt` writes it.
    fn pulse_action(payload: &Value) -> Option<&str> {
        match payload.get("action").and_then(Value::as_str) {
            Some(ACTION_STOP) => Some(ACTION_STOP),
            Some(ACTION_CLEAR) => Some(ACTION_CLEAR),
            _ => None,
        }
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
        match Self::pulse_action(payload) {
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

    fn set_state(&mut self, state: &Value) {
        if let Some(conv) = state.get("conv_id").and_then(Value::as_str) {
            self.conv_id = conv.to_string();
        }
        if let Some(session) = state.get("session_id").and_then(Value::as_str) {
            self.session_id = session.to_string();
        }
        let turns = match state.get("history") {
            Some(Value::Array(turns)) => turns.clone(),
            // V6's own blob: `state.silk_agent.history`.
            _ => migrate::migrate_history(state),
        };
        self.history = turns;
        // A restored node is idle: nothing is live and nothing waits.
        self.active = None;
        self.pending_prompt = None;
        self.run_queued = false;
        self.clear_pending = false;
    }

    fn migrate_state(from_version: u32, state: Value) -> Value
    where
        Self: Sized,
    {
        migrate_state(from_version, state)
    }
}

/// What one spawned run needs from the kernel while it builds its loop: the
/// conversation its events are stamped with, and the turns to restore.
struct RunContext<'a> {
    conv: &'a str,
    history: &'a [Value],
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
/// `allow_names` is the list, and `max_risk` is the toolset's to enforce (it is
/// `silk.toolset`'s field, and this loop has one gate: the names).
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
    let max_rounds = wire
        .get("max_rounds")
        .and_then(Value::as_i64)
        .filter(|rounds| *rounds > 0)
        .map(|rounds| rounds.min(u32::MAX as i64) as u32);
    let name = {
        let name = text("name");
        if name.trim().is_empty() {
            text("id")
        } else {
            name
        }
    };
    RoleSpec { name, instructions: text("instructions"), allow, deny: Vec::new(), max_rounds }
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

/// What a run produced, counted.
#[derive(Debug, Default)]
struct Tally {
    events: usize,
    rounds: u32,
    tools: usize,
    decisions: usize,
}

impl Tally {
    fn note(&mut self, event: &RunEvent) {
        self.events += 1;
        match &event.event {
            StreamEvent::ModelRequest { round } => self.rounds = self.rounds.max(*round),
            StreamEvent::ToolCall { .. } => self.tools += 1,
            StreamEvent::DecisionRequest { .. } => self.decisions += 1,
            _ => {}
        }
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
        StreamEvent::ModelRequest { round } => {
            live.progress((f64::from(*round) * 10.0).min(90.0), Some("generating"));
            live.stream(EVENTS_PORT, wire_of(event));
        }
        StreamEvent::DecisionRequest { decision_id, kind, prompt: question, tool_name, tool_args } => {
            live.display(
                DECISION_CONTROL,
                json!({
                    "id": decision_id,
                    "kind": kind,
                    "prompt": question,
                    "tool": tool_name,
                    "args": tool_args,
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
fn final_outputs(prepared: &Prepared, text: &str, outcome: &RunOutcome, tally: &Tally) -> Outputs {
    let ending = ending_of(outcome);
    Outputs::new()
        .with(RESPONSE_PORT, json!(text))
        .with(OUTBOX_PORT, outbox(prepared, text, &ending))
        .with(EVENTS_PORT, json!({"ending": ending, "summary": tally.kind()}))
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
        assert_eq!(wired.max_rounds, Some(4));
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
        kernel.history = vec![json!({"role": "user", "content": "hi"})];
        let before = (kernel.conv_id().to_string(), kernel.session_id().to_string());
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
    fn the_state_round_trips_and_reads_the_v6_blob() {
        let mut kernel = AgentKernel::new();
        kernel.history = vec![json!({"role": "user", "content": "hi"})];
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
        assert_eq!(declaration["meta"]["supersedes"][0], "SilkAgentNode");
        assert_eq!(declaration["state"]["api"], 3, "V6's node_state_api");
        let inputs: Vec<&str> = declaration["inputs"]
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
                "classifier"
            ],
            "V6's order, which a saved wire is read in"
        );
        assert_eq!(declaration["outputs"][2]["name"], "events");
        assert_eq!(declaration["outputs"][2]["datatype"], "events", "the v7 upgrade from V6's `dict`");
        for control in declaration["controls"].as_array().expect("controls") {
            assert!(control.get("widget_class").is_none(), "{control}");
        }
    }
}
