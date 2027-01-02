// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.sub_agent` (§20, M-S10): form **D** — a declaration and a kernel.
//!
//! One agent turn, on a model a person wired, in a conversation that outlives
//! the evaluation. The point of the node is the second half: a fan-out that
//! calls a sub-agent four times, a debate whose critic re-reads the proposal, a
//! router that hands one session between models — all of them need a *thread*
//! of turns, not four unrelated answers that happen to share a prompt.
//!
//! ## What a session is
//!
//! A session is the turns an engine's history holds, kept by id in
//! [`sessions`](session_turns) — process-wide, because a session is a
//! conversation and not a node's private field: two sub-agent nodes that name
//! the same id are one conversation, which is exactly how a graph continues a
//! sub-agent's work in a second branch.
//!
//! * **the id comes from the graph, and goes back to it.** `session` is an
//!   input with a persisted control behind it, and `session_id` is an output:
//!   what a person typed is continued, and what the node made (`session-N`) is
//!   what they wire into the next node. A wired `session` replaces the typed
//!   one, so one saved sub-agent can serve every branch of a fan-out with a
//!   different conversation.
//! * **resume is a restore, not a replay of the node.** Before the prompt is
//!   sent, the turns the session holds are appended to a *fresh* engine: a
//!   second evaluation reads the same prefix the first one ended with, which is
//!   what "resume cleanly" means (§6.1's `engine(session)` is per run, so a
//!   node that held the engine instead would go stale the moment the model's
//!   route changed).
//! * **`reset` is the only way to forget.** A cleared session keeps its id, so
//!   a graph that re-runs does not leak a conversation it cannot name.
//!
//! ## Tools, approvals and sessions
//!
//! A wired `toolset` is mounted with the shared helper in
//! [`super::mount`]: its tools, roots, permissions, hooks, workspace and wired
//! MCP servers become the turn's `ToolBox`, and the status line counts the
//! tools really mounted. A wired `role` narrows what the model may call,
//! expands `mcp:*` to the mounted MCP names, and its `max_rounds` wins over the
//! node control.
//!
//! Approvals go through the runtime's open decisions like `silk.agent`: with a
//! live sink the turn detaches and questions reach a person through
//! `runtime.decisions`; without a live sink it stays blocking, refuses clearly
//! that no one is there to answer, and never gives a tool a quiet pass. Time a
//! question is open does not count against the turn's work limit.
//!
//! Turns of one session are serialized by a per-session lock whether they block
//! or detach, so two turns of one conversation never overlap. The session store
//! is the only conversation state: a detached turn finishes with no
//! `logic_state`, and a cancelled turn is not stored.
//!
//! ## Why the model is resolved inside [`SilkCx::wait`]
//!
//! `runtime.models.engine(...)` is `async` and `compute` is not, so a blocking
//! turn — mount, restore, run, store — is one future on the runtime, waited for
//! with a bound. A detached turn runs on a runtime task of its own and finishes
//! through the live sink; both paths share preparation and the session store.
//! Neither the session store nor the model registry can be borrowed across that
//! boundary: what crosses it is a session id, a model handle and the text.
//!
//! ## The helpers the other §20 kinds use
//!
//! [`EngineFactory`], [`resolve_engine`], [`ask`] and [`respond`] live here
//! because this is the kind that owns a conversation, and the topology kinds
//! (`silk.map`, `silk.debate`, `silk.verify_gate`, `silk.contract_net`) are all
//! "one model request per turn" on top of it, with no toolset of their own. A
//! second copy of the resolution rules is how one of them ends up building its
//! own client (§5).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::{json, Value};
use silk_core::agent_loop::{AgentLoop, RunEvent, RunIds, RunInput};
use silk_core::message::Message;
use silk_core::outcome::RunOutcome;
use silk_core::toolbox::ToolBox;
use silk_core::{
    AgentEngine, Answerer, Decision, DecisionRequest, DecisionScope, HookChain, QuestionReply,
    QuestionRequest, RoleSpec, RunControl, StopLevel,
};
use silk_models::ModelHandle;
use silk_runtime::{RunSpec, SilkRuntime};
use silk_wire::RunId;

use crate::kernel::{
    detached_error, ComputeOutcome, DetachedLive, DetachedOutcome, NodeError, Outputs, PortValues, SilkCx,
    SilkKernel,
};
use crate::registry::KindEntry;

use super::agent;
use super::controls;
use super::hook_catalog;
use super::model_wire;
use super::mount::{self, Mounted, ToolMount};
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.sub_agent.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.sub_agent.json");

/// The prompt a turn is asked.
pub const PROMPT_PORT: &str = "prompt";
/// The model the turn generates with.
pub const MODEL_PORT: &str = "model_obj";
/// The role the turn runs under.
pub const ROLE_PORT: &str = "role";
/// The tools it may name.
pub const TOOLSET_PORT: &str = "toolset";
/// The session to continue: wired, or typed into the control behind the port.
pub const SESSION_PORT: &str = "session";

/// The answer.
pub const RESPONSE_PORT: &str = "response";
/// The session the conversation lives in.
pub const SESSION_ID_PORT: &str = "session_id";
/// Every turn the session holds.
pub const TRANSCRIPT_PORT: &str = "transcript";

/// What the typed session was called up to 0.7.1, when the control shared its
/// name with the `session_id` output: still read, so an older graph continues.
pub const LEGACY_SESSION_CONTROL: &str = "session_id";
/// Standing instructions.
pub const SYSTEM_CONTROL: &str = "system_prompt";
/// Model requests one turn may make.
pub const MAX_ROUNDS_CONTROL: &str = "max_rounds";
/// Forget this session before the turn.
pub const RESET_CONTROL: &str = "reset";
/// The one-line status display.
pub const STATUS_CONTROL: &str = "status";
/// The rendered transcript.
pub const TRANSCRIPT_CONTROL: &str = "display_transcript";

/// The harness's name in the log and in the run's envelope.
pub const SUB_AGENT_NAME: &str = "sub-agent";

/// Model requests a turn may make, as the declaration's own default says.
pub const DEFAULT_ROUNDS: i64 = 4;

/// The most a turn may be given: what a role may ask for.
pub const MOST_ROUNDS: i64 = super::role::MOST_ROUNDS;

/// How long one model request may take. It is a request, not a run.
pub const ASK_TIMEOUT: Duration = Duration::from_secs(120);

/// How long one sub-agent turn may take: several requests, one conversation.
/// Time spent waiting for a person to answer an approval does not count.
pub const TURN_TIMEOUT: Duration = Duration::from_secs(900);

/// How long mounting the sub-agent's tools may take before the node reports
/// that Silk's runtime did not answer.
const MOUNT_WAIT: Duration = Duration::from_secs(15);

/// What the wait names when it has to say what did not answer.
pub const ASKING: &str = "a sub-agent's model";
/// The same, for the whole turn.
pub const RUNNING: &str = "a sub-agent's turn";

/// The run tokens this process has handed out, for a detached turn.
static NEXT_RUN: AtomicU64 = AtomicU64::new(1);

/// The per-session turn locks: one turn at a time in a conversation, whether
/// that turn is blocking or detached.
static SESSION_LOCKS: OnceLock<Mutex<HashMap<String, Weak<tokio::sync::Mutex<()>>>>> = OnceLock::new();

fn session_locks() -> &'static Mutex<HashMap<String, Weak<tokio::sync::Mutex<()>>>> {
    SESSION_LOCKS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn session_lock(session: &str) -> Arc<tokio::sync::Mutex<()>> {
    let mut map = session_locks().lock().unwrap_or_else(|error| error.into_inner());
    if let Some(lock) = map.get(session).and_then(Weak::upgrade) {
        return lock;
    }
    map.retain(|_, weak| weak.strong_count() > 0);
    let lock = Arc::new(tokio::sync::Mutex::new(()));
    map.insert(session.to_string(), Arc::downgrade(&lock));
    lock
}

/// `silk.sub_agent`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.sub_agent", declaration: DECLARATION, make: new_kernel };

/// A new `silk.sub_agent` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(SubAgentKernel::new())
}

/// How a kind gets an engine: the injected one (tests), or the runtime's model
/// registry (production, §5).
///
/// It is a factory rather than an engine because one conversation is one engine
/// *per run*: `runtime.models.engine(&handle, session, system)` binds a session
/// to a route, and a node that reused the last engine would keep generating
/// against a model its wires no longer name.
pub type EngineFactory =
    Arc<dyn Fn(&ModelHandle, &str, &str) -> Result<Box<dyn AgentEngine>, String> + Send + Sync>;

/// Every conversation this process keeps, by session id.
///
/// Process-wide on purpose (§4.1: one place holds state): a session is a
/// conversation, and two nodes that name the same id mean the same one. Empty
/// until the first turn is stored, so a process that never runs a sub-agent
/// holds nothing.
static SESSIONS: OnceLock<Mutex<BTreeMap<String, Vec<Message>>>> = OnceLock::new();

/// The session ids this process has made, for the ones with no name of their
/// own.
static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);

fn sessions() -> &'static Mutex<BTreeMap<String, Vec<Message>>> {
    SESSIONS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// A fresh session id, for a node nobody gave one to.
pub fn new_session_id() -> String {
    format!("session-{}", NEXT_SESSION.fetch_add(1, Ordering::Relaxed))
}

/// The turns *session* holds, oldest first; empty for an id nobody has used.
pub fn session_turns(session: &str) -> Vec<Message> {
    sessions().lock().unwrap_or_else(|error| error.into_inner()).get(session).cloned().unwrap_or_default()
}

/// Keep *turns* as the conversation *session* names, replacing what was there.
///
/// The whole list, not an append: the engine that just ran reports its own
/// history, which already holds the prefix it was restored from, so an append
/// would write those turns twice.
pub fn store_session(session: &str, turns: Vec<Message>) {
    sessions().lock().unwrap_or_else(|error| error.into_inner()).insert(session.to_string(), turns);
}

/// Forget *session*'s conversation, answering whether there was one.
pub fn forget_session(session: &str) -> bool {
    sessions().lock().unwrap_or_else(|error| error.into_inner()).remove(session).is_some()
}

/// How many sessions this process is holding.
pub fn session_count() -> usize {
    sessions().lock().unwrap_or_else(|error| error.into_inner()).len()
}

/// The engine one turn generates with: the injected factory, or the runtime's
/// model registry — its own `ClientPool`, so no kind builds a socket (§5).
pub(crate) async fn resolve_engine(
    factory: Option<EngineFactory>,
    runtime: Arc<SilkRuntime>,
    handle: ModelHandle,
    session: String,
    system: String,
) -> Result<Box<dyn AgentEngine>, String> {
    if let Some(factory) = factory {
        return factory(&handle, &session, &system);
    }
    runtime
        .models
        .engine(&handle, &session, &system)
        .await
        .map(|engine| Box::new(engine) as Box<dyn AgentEngine>)
        .map_err(|message| format!("this model did not resolve: {message}"))
}

/// Run *prompt* through `AgentLoop` on *engine*, answering the text and the
/// history the loop ended with.
///
/// The history is the loop's own `engine.history()`, which is what a session
/// stores: the turns the engine was restored with plus the ones this turn
/// added, so a caller has nothing to stitch together.
pub(crate) async fn respond(
    engine: Box<dyn AgentEngine>,
    prompt: String,
    role: RoleSpec,
    max_rounds: u32,
) -> Result<(String, Vec<Message>), String> {
    let mut run = AgentLoop::new(engine).role(role).max_rounds(max_rounds.max(1));
    let mut events: Vec<RunEvent> = Vec::new();
    let outcome = run.run(RunInput::text(prompt), &mut events).await;
    let history = run.engine.history().to_vec();
    match &outcome {
        RunOutcome::Final { text } => Ok((text.clone(), history)),
        ended if !ended.text().is_empty() => Ok((ended.text().to_string(), history)),
        ended => Err(format!("the model did not answer: {}", describe(ended))),
    }
}

/// One model request, for the kinds that do not keep a conversation.
///
/// The whole turn — resolve, run — is one future on the runtime through
/// [`SilkCx::wait`], with a fresh session, because a map item's answer must not
/// be continued by the next item's prompt.
pub(crate) fn ask(
    cx: &mut SilkCx<'_>,
    factory: Option<&EngineFactory>,
    handle: &ModelHandle,
    system: &str,
    prompt: &str,
) -> Result<String, NodeError> {
    let runtime = cx.runtime_arc().ok_or_else(|| detached_error(ASKING))?.clone();
    let factory = factory.cloned();
    let handle = handle.clone();
    let system = system.to_string();
    let prompt = prompt.to_string();
    let session = new_session_id();
    cx.wait(ASKING, ASK_TIMEOUT, async move {
        let engine = resolve_engine(factory, runtime, handle, session, system).await?;
        respond(engine, prompt, RoleSpec::default(), 1).await.map(|(text, _)| text)
    })?
    .map_err(NodeError::new)
}

/// How a run ended, as one line for the message a failed turn reports.
fn describe(outcome: &RunOutcome) -> String {
    serde_json::to_string(outcome).unwrap_or_else(|_| "a run that produced no text".to_string())
}

/// The `silk.sub_agent` kernel.
///
/// It holds no conversation of its own: the turns live in the process-wide
/// store, keyed by the session id the node reads from its ports. That is what
/// makes a *reloaded* node — a `.weave` file opened tomorrow — continue the same
/// session.
#[derive(Default)]
pub struct SubAgentKernel {
    /// `None` in production: the runtime's model registry answers (§5).
    engines: Option<EngineFactory>,
}

/// Everything one sub-agent turn needs, read off its ports before mounting.
struct PreparedTurn {
    prompt: String,
    session: String,
    reset: bool,
    system: String,
    handle: ModelHandle,
    role: RoleSpec,
    rounds: u32,
    plan: ToolMount,
    hooks: HookChain,
    workspace: Option<crate::workspace::Workspace>,
    mcp_wired: bool,
}

/// One detached turn handed to its own task after registering its run.
struct DetachedTurn {
    runtime: Arc<SilkRuntime>,
    engines: Option<EngineFactory>,
    /// The node's display title, cleaned; the root of its relay chain.
    title: Option<String>,
    prompt: String,
    session: String,
    reset: bool,
    system: String,
    handle: ModelHandle,
    role: RoleSpec,
    rounds: u32,
    toolbox: ToolBox,
    hooks: HookChain,
    workspace: Option<crate::workspace::Workspace>,
    mounted_count: usize,
    mcp_wired: bool,
    mcp_count: usize,
    mcp_notes: Vec<String>,
}

impl SubAgentKernel {
    /// A kernel with no engine factory: the runtime's models.
    pub fn new() -> Self {
        Self::default()
    }

    /// This kernel, generating through *factory* instead of the runtime. A test
    /// injects a `FakeEngine` script here and needs no network at all.
    #[must_use]
    pub fn with_engine_factory(mut self, factory: EngineFactory) -> Self {
        self.engines = Some(factory);
        self
    }

    /// The session this turn belongs to: the `session` value (wired or typed),
    /// else the one an older graph saved, else a new id.
    fn session(&self, inputs: &PortValues) -> Result<String, NodeError> {
        let given = inputs.text(SESSION_PORT)?;
        let given = given.trim();
        if !given.is_empty() {
            return Ok(given.to_string());
        }
        let configured = controls::text(inputs, LEGACY_SESSION_CONTROL, "")?;
        let configured = configured.trim();
        if configured.is_empty() {
            Ok(new_session_id())
        } else {
            Ok(configured.to_string())
        }
    }

    /// Read the ports into what one turn runs with. Refusals are shown on the
    /// status control, because a person on the canvas needs the sentence.
    fn prepare(&self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<PreparedTurn, NodeError> {
        let prompt = inputs.text(PROMPT_PORT)?;
        if prompt.is_empty() {
            cx.display(STATUS_CONTROL, json!("Nothing to ask: wire a prompt into `prompt`."));
            return Err(NodeError::new("'prompt' is empty: a sub-agent needs something to say"));
        }
        let Some(handle) = inputs.get(MODEL_PORT).and_then(model_wire::from_value) else {
            cx.display(STATUS_CONTROL, json!("No model: wire one into `model_obj`."));
            return Err(NodeError::new("'model_obj' names no model to run a sub-agent on"));
        };

        let session = self.session(inputs)?;
        let reset = controls::flag(inputs, RESET_CONTROL, false)?;
        let system = controls::text(inputs, SYSTEM_CONTROL, "")?;
        let control_rounds =
            controls::int(inputs, MAX_ROUNDS_CONTROL, DEFAULT_ROUNDS)?.clamp(1, MOST_ROUNDS) as u32;
        let role_input = inputs.get(ROLE_PORT).filter(|value| !value.is_null());
        let mut role = agent::role_spec(role_input);
        if role.name.trim().is_empty() {
            role.name = SUB_AGENT_NAME.to_string();
        }
        let rounds = role.max_rounds.unwrap_or(control_rounds).clamp(1, MOST_ROUNDS as u32);
        role.max_rounds = Some(rounds);
        if !system.trim().is_empty() {
            if !role.instructions.is_empty() {
                role.instructions.push_str("\n\n");
            }
            role.instructions.push_str(system.trim());
        }

        let toolset = inputs.get(TOOLSET_PORT).cloned().unwrap_or(Value::Null);
        let plan = match ToolMount::from_toolset(&toolset).with_session(session.clone()).resolve(None) {
            Ok(plan) => plan,
            Err(message) => {
                cx.display(STATUS_CONTROL, json!(format!("Cannot run: {message}")));
                return Err(NodeError::new(message));
            }
        };
        let mcp_wired = plan.mcp.enabled().next().is_some();
        let workspace = plan.workspace.clone();
        let hooks = hook_catalog::chain(Some(&toolset), inputs.get(ROLE_PORT));
        Ok(PreparedTurn {
            prompt,
            session,
            reset,
            system,
            handle,
            role,
            rounds,
            plan,
            hooks,
            workspace,
            mcp_wired,
        })
    }

    /// Mount the toolset described by *plan* on a fresh box, with the runtime's
    /// MCP supervisor and only a short wait for a server that is starting.
    fn mount_tools(
        runtime: &Arc<SilkRuntime>,
        plan: &ToolMount,
        cx: &SilkCx<'_>,
    ) -> Result<Mounted, NodeError> {
        let runtime = runtime.clone();
        let plan = plan.clone();
        cx.wait("mounting the sub-agent's tools", MOUNT_WAIT, async move {
            mount::mount(Some(&runtime), &plan).await
        })
    }

    fn run_sync(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let prepared = self.prepare(inputs, cx)?;
        let runtime = cx.runtime_arc().ok_or_else(|| detached_error(RUNNING))?.clone();
        let mounted = Self::mount_tools(&runtime, &prepared.plan, cx)?;
        let PreparedTurn {
            prompt,
            session,
            reset,
            system,
            handle,
            mut role,
            rounds,
            plan: _,
            hooks,
            workspace,
            mcp_wired,
        } = prepared;
        mount::apply_mounted_role(&mut role, &mounted.mcp_tools);
        let mounted_count = mounted.toolbox.names().len();
        let mcp_count = mounted.mcp_tools.len();
        let mcp_notes = mounted.mcp_notes;
        let toolbox = mounted.toolbox;
        let agent_name = role.name.clone();

        let factory = self.engines.clone();
        let sid = session.clone();
        let label = cx.title().map(str::to_string).unwrap_or_else(|| SUB_AGENT_NAME.to_string());
        let turn = cx.wait(RUNNING, TURN_TIMEOUT, async move {
            let lock = session_lock(&sid);
            let _guard = lock.lock().await;
            if reset {
                forget_session(&sid);
            }
            let control = RunControl::new(SUB_AGENT_NAME);
            let _workspace_turn = match &workspace {
                Some(workspace) => Some(
                    crate::workspace::take_turn(
                        workspace,
                        &agent_name,
                        Some(&control),
                        None,
                        |_| {},
                        std::future::pending::<()>(),
                    )
                    .await
                    .map_err(|error| error.to_string())?,
                ),
                None => None,
            };
            let restored = session_turns(&sid);
            let mut engine = resolve_engine(factory, runtime, handle, sid.clone(), system).await?;
            for message in restored {
                engine.append(message);
            }
            let mut lp = AgentLoop::new(engine)
                .role(role)
                .decisions(DecisionScope::none().named(&label))
                .hooks(hooks)
                .max_rounds(rounds);
            if !toolbox.names().is_empty() {
                lp = lp.tools(Arc::new(toolbox));
            }
            let mut events: Vec<RunEvent> = Vec::new();
            let outcome = lp.run(RunInput::text(prompt), &mut events).await;
            let history = lp.engine.history().to_vec();
            match &outcome {
                RunOutcome::Final { text } => {
                    store_session(&sid, history.clone());
                    Ok::<_, String>((text.clone(), history))
                }
                ended if !ended.text().is_empty() => {
                    store_session(&sid, history.clone());
                    Ok((ended.text().to_string(), history))
                }
                ended => Err(format!("the model did not answer: {}", describe(ended))),
            }
        })?;
        let (response, turns) =
            turn.map_err(|message| NodeError::new(format!("the sub-agent's turn failed: {message}")))?;

        let status = turn_status(&session, &turns, mounted_count, mcp_wired, mcp_count, &mcp_notes);
        cx.display(STATUS_CONTROL, json!(status));
        cx.display(TRANSCRIPT_CONTROL, json!(rendered(&turns)));
        Ok(Outputs::new()
            .with(RESPONSE_PORT, json!(response))
            .with(SESSION_ID_PORT, json!(session))
            .with(TRANSCRIPT_PORT, transcript_of(&turns)))
    }

    fn run_detached(
        &mut self,
        inputs: &PortValues,
        cx: &mut SilkCx<'_>,
    ) -> Result<ComputeOutcome, NodeError> {
        let live =
            cx.detached_live().ok_or_else(|| NodeError::new("a detached sub-agent run needs a live sink"))?;
        let prepared = self.prepare(inputs, cx)?;
        let runtime = cx.runtime_arc().ok_or_else(|| detached_error(RUNNING))?.clone();
        let mounted = Self::mount_tools(&runtime, &prepared.plan, cx)?;
        let PreparedTurn {
            prompt,
            session,
            reset,
            system,
            handle,
            mut role,
            rounds,
            plan: _,
            hooks,
            workspace,
            mcp_wired,
        } = prepared;
        mount::apply_mounted_role(&mut role, &mounted.mcp_tools);
        let mounted_count = mounted.toolbox.names().len();
        let mcp_count = mounted.mcp_tools.len();
        let mcp_notes = mounted.mcp_notes;
        let toolbox = mounted.toolbox;
        let run_id = RunId::new(format!("sub-agent-{}", NEXT_RUN.fetch_add(1, Ordering::Relaxed)));
        let registration = match runtime.runs.start(
            RunSpec::new(run_id.clone()).node(cx.node_uid().to_string()).agent(SUB_AGENT_NAME.to_string()),
        ) {
            Ok(registration) => registration,
            Err(error) => {
                let message = format!("this sub-agent cannot start a run: {error}");
                cx.display(STATUS_CONTROL, json!(format!("Cannot run: {message}")));
                return Err(NodeError::new(message));
            }
        };
        cx.display(STATUS_CONTROL, json!("Running…"));
        let turn = DetachedTurn {
            runtime: runtime.clone(),
            engines: self.engines.clone(),
            title: cx.title().map(str::to_string),
            prompt,
            session,
            reset,
            system,
            handle,
            role,
            rounds,
            toolbox,
            hooks,
            workspace,
            mounted_count,
            mcp_wired,
            mcp_count,
            mcp_notes,
        };
        let token = run_id.to_string();
        let handle = runtime.handle().clone();
        handle.spawn(async move {
            run_detached_turn(turn, registration, live).await;
        });
        Ok(ComputeOutcome::Detached { token })
    }
}

impl SilkKernel for SubAgentKernel {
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

    fn cancel_detached(&mut self, token: &str, cx: &mut SilkCx<'_>) {
        let id = RunId::from(token);
        if let Some(runtime) = cx.runtime() {
            if let Some(handle) = runtime.runs.get(&id) {
                handle.request_stop(true);
                handle.abort();
                cx.display(STATUS_CONTROL, json!("Cancelled."));
            }
        }
    }
}

/// The status line after a turn: session, turns, really mounted tools, and the
/// MCP count and notes when any server was wired.
fn turn_status(
    session: &str,
    turns: &[Message],
    tools: usize,
    mcp_wired: bool,
    mcp_count: usize,
    mcp_notes: &[String],
) -> String {
    let line = status_line(session, turns, tools);
    mount::append_mcp_status(line, mcp_wired, mcp_count, mcp_notes)
}

/// A work clock that stops while a person is being asked a question: time a
/// decision is open does not count against the turn's work limit.
struct WorkClock {
    origin: Instant,
    state: Mutex<WaitState>,
}

#[derive(Default)]
struct WaitState {
    waiters: usize,
    since: Option<Instant>,
    paused: Duration,
}

impl WorkClock {
    fn start() -> Self {
        WorkClock { origin: Instant::now(), state: Mutex::new(WaitState::default()) }
    }

    fn elapsed(&self) -> Duration {
        let now = Instant::now();
        let state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        let current = state.since.map(|since| now.saturating_duration_since(since)).unwrap_or_default();
        now.saturating_duration_since(self.origin).saturating_sub(state.paused + current)
    }

    fn begin_wait(&self) {
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        if state.waiters == 0 {
            state.since = Some(Instant::now());
        }
        state.waiters += 1;
    }

    fn end_wait(&self) {
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        if state.waiters == 0 {
            return;
        }
        state.waiters -= 1;
        if state.waiters == 0 {
            if let Some(since) = state.since.take() {
                state.paused += Instant::now().saturating_duration_since(since);
            }
        }
    }
}

/// Answers approvals through the runtime's open decisions, pausing the work
/// clock for as long as the question is open.
struct PausingAnswerer {
    inner: silk_runtime::DecisionRegistry,
    clock: Arc<WorkClock>,
}

#[async_trait]
impl Answerer for PausingAnswerer {
    async fn answer(&self, request: &DecisionRequest) -> Decision {
        self.clock.begin_wait();
        let decision = <silk_runtime::DecisionRegistry as Answerer>::answer(&self.inner, request).await;
        self.clock.end_wait();
        decision
    }

    async fn answer_question(&self, request: &QuestionRequest) -> QuestionReply {
        self.clock.begin_wait();
        let reply = <silk_runtime::DecisionRegistry as Answerer>::answer_question(&self.inner, request).await;
        self.clock.end_wait();
        reply
    }

    fn actor(&self) -> String {
        self.inner.actor()
    }
}

/// Finish a detached turn without an answer, saying why where a person sees it.
fn finish_failed(live: &Arc<dyn DetachedLive>, message: &str) {
    live.display(STATUS_CONTROL, json!(format!("Cannot run: {message}")));
    live.finish(DetachedOutcome::Failed { message: message.to_string() });
}

fn finish_cancelled(live: &Arc<dyn DetachedLive>) {
    live.display(STATUS_CONTROL, json!("Cancelled."));
    live.finish(DetachedOutcome::Failed { message: "the sub-agent's turn was cancelled".to_string() });
}

/// Run one detached turn on the runtime's task: serialize its session, take a
/// workspace turn, run the loop with the mounted tools, store the session, and
/// finish the host exactly once.
async fn run_detached_turn(
    turn: DetachedTurn,
    registration: silk_runtime::RunRegistration,
    live: Arc<dyn DetachedLive>,
) {
    let runtime = turn.runtime.clone();
    let control = registration.control().clone();
    let lock = session_lock(&turn.session);
    let _session_guard = tokio::select! {
        guard = lock.lock() => guard,
        _ = control.stopped() => {
            finish_cancelled(&live);
            drop(registration);
            return;
        }
    };
    if control.stop_level() > StopLevel::None {
        finish_cancelled(&live);
        drop(registration);
        return;
    }
    if turn.reset {
        forget_session(&turn.session);
    }
    let _workspace_turn = match &turn.workspace {
        Some(workspace) => {
            let agent_name =
                if turn.role.name.trim().is_empty() { SUB_AGENT_NAME } else { turn.role.name.trim() };
            let live_display = live.clone();
            match crate::workspace::take_turn(
                workspace,
                agent_name,
                Some(&control),
                None,
                |line| {
                    live_display.display(STATUS_CONTROL, json!(line));
                },
                control.stopped(),
            )
            .await
            {
                Ok(turn) => Some(turn),
                Err(crate::workspace::TurnError::Stopped) => {
                    finish_cancelled(&live);
                    drop(registration);
                    return;
                }
                Err(error) => {
                    finish_failed(&live, &format!("the workspace turn failed: {error}"));
                    drop(registration);
                    return;
                }
            }
        }
        None => None,
    };

    let clock = Arc::new(WorkClock::start());
    let engine = tokio::select! {
        engine = resolve_engine(
            turn.engines.clone(),
            runtime.clone(),
            turn.handle.clone(),
            turn.session.clone(),
            turn.system.clone(),
        ) => engine,
        _ = control.stopped() => {
            finish_cancelled(&live);
            drop(registration);
            return;
        }
    };
    let mut engine = match engine {
        Ok(engine) => engine,
        Err(message) => {
            finish_failed(&live, &format!("the sub-agent's turn failed: {message}"));
            drop(registration);
            return;
        }
    };
    if control.stop_level() > StopLevel::None {
        finish_cancelled(&live);
        drop(registration);
        return;
    }
    for message in session_turns(&turn.session) {
        engine.append(message);
    }
    let label = turn.title.clone().unwrap_or_else(|| SUB_AGENT_NAME.to_string());
    let decisions = DecisionScope::new(Arc::new(PausingAnswerer {
        inner: runtime.decisions.clone(),
        clock: clock.clone(),
    }))
    .named(&label);
    let mut lp = AgentLoop::new(engine)
        .role(turn.role.clone())
        .decisions(decisions)
        .hooks(turn.hooks.clone())
        .max_rounds(turn.rounds)
        .ids(RunIds {
            run_id: registration.run_id().clone(),
            agent: SUB_AGENT_NAME.to_string(),
            agent_id: turn.session.clone(),
            worker: None,
        });
    let toolbox = turn.toolbox;
    if !toolbox.names().is_empty() {
        lp = lp.tools(Arc::new(toolbox));
    }
    let (task, mut events) = registration.spawn(lp, RunInput::text(turn.prompt.clone()));
    let mut timed_out = false;
    loop {
        let remaining = TURN_TIMEOUT.saturating_sub(clock.elapsed());
        if remaining.is_zero() {
            timed_out = true;
            break;
        }
        tokio::select! {
            event = events.recv() => {
                if event.is_none() {
                    break;
                }
            }
            _ = tokio::time::sleep(remaining) => {
                if clock.elapsed() >= TURN_TIMEOUT {
                    timed_out = true;
                    break;
                }
            }
        }
    }
    if timed_out {
        if let Some(handle) = runtime.runs.get(task.run_id()) {
            handle.request_stop(true);
            handle.abort();
        }
    }
    let waited = task.wait().await;
    if !timed_out && control.stop_level() > StopLevel::None {
        finish_cancelled(&live);
        return;
    }
    match waited {
        Ok((lp, outcome)) if !timed_out => {
            let history = lp.engine.history().to_vec();
            let answer = match &outcome {
                RunOutcome::Final { text } => Ok(text.clone()),
                ended if !ended.text().is_empty() => Ok(ended.text().to_string()),
                ended => Err(format!("the model did not answer: {}", describe(ended))),
            };
            match answer {
                Ok(response) => {
                    store_session(&turn.session, history.clone());
                    let status = turn_status(
                        &turn.session,
                        &history,
                        turn.mounted_count,
                        turn.mcp_wired,
                        turn.mcp_count,
                        &turn.mcp_notes,
                    );
                    let outputs = Outputs::new()
                        .with(RESPONSE_PORT, json!(response))
                        .with(SESSION_ID_PORT, json!(turn.session))
                        .with(TRANSCRIPT_PORT, transcript_of(&history));
                    live.finish(DetachedOutcome::Complete {
                        outputs,
                        pulses: Vec::new(),
                        displays: vec![
                            (STATUS_CONTROL.to_string(), json!(status)),
                            (TRANSCRIPT_CONTROL.to_string(), json!(rendered(&history))),
                        ],
                        state: None,
                    });
                }
                Err(message) => {
                    finish_failed(&live, &format!("the sub-agent's turn failed: {message}"));
                }
            }
        }
        Ok((_lp, _outcome)) => {
            finish_failed(
                &live,
                &format!("the sub-agent's turn took longer than {}s of work", TURN_TIMEOUT.as_secs()),
            );
        }
        Err(error) => {
            if timed_out {
                finish_failed(
                    &live,
                    &format!("the sub-agent's turn took longer than {}s of work", TURN_TIMEOUT.as_secs()),
                );
            } else {
                finish_failed(&live, &format!("the sub-agent's turn failed: the run failed: {error}"));
            }
        }
    }
}

/// The session's turns as a wire list, `{role, content}` each.
pub fn transcript_of(turns: &[Message]) -> Value {
    serde_json::to_value(turns).unwrap_or(Value::Null)
}

/// The turns as the text the display control shows.
pub fn rendered(turns: &[Message]) -> String {
    if turns.is_empty() {
        return "—".to_string();
    }
    turns
        .iter()
        .map(|turn| format!("{}: {}", turn.role.as_str(), turn.content.trim()))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The one-line status: which session, how many turns, how many tools.
pub fn status_line(session: &str, turns: &[Message], tools: usize) -> String {
    let count = turns.len();
    let plural = if count == 1 { "turn" } else { "turns" };
    let tools = match tools {
        0 => String::new(),
        1 => " · 1 tool".to_string(),
        many => format!(" · {many} tools"),
    };
    format!("{session} · {count} {plural}{tools}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_session_keeps_its_turns_and_forgets_them_on_ask() {
        let id = new_session_id();
        assert!(session_turns(&id).is_empty());
        store_session(&id, vec![Message::user("first"), Message::assistant("second")]);
        assert_eq!(session_turns(&id).len(), 2);
        assert_eq!(rendered(&session_turns(&id)), "user: first\nassistant: second");
        assert_eq!(status_line(&id, &session_turns(&id), 0), format!("{id} · 2 turns"));
        assert!(forget_session(&id));
        assert!(!forget_session(&id), "a session nobody kept is not forgotten twice");
        assert!(session_turns(&id).is_empty());
    }

    #[test]
    fn an_empty_conversation_renders_a_dash() {
        assert_eq!(rendered(&[]), "—");
        assert_eq!(status_line("session-0", &[], 0), "session-0 · 0 turns");
        assert_eq!(status_line("s", &[], 1), "s · 0 turns · 1 tool");
        assert_eq!(status_line("s", &[], 3), "s · 0 turns · 3 tools");
    }

    #[test]
    fn the_transcript_is_role_and_content_per_turn() {
        let turns = vec![Message::user(" hi "), Message::assistant(" ok ")];
        let value = transcript_of(&turns);
        assert_eq!(value[0]["role"], "user");
        assert_eq!(value[1]["role"], "assistant");
        assert_eq!(value[1]["content"], " ok ");
    }

    #[test]
    fn the_work_clock_pauses_while_a_question_is_open() {
        let clock = WorkClock::start();
        clock.begin_wait();
        std::thread::sleep(Duration::from_millis(120));
        assert!(clock.elapsed() < Duration::from_millis(80), "waiting for a person is not work");
        clock.end_wait();
        std::thread::sleep(Duration::from_millis(80));
        let working = clock.elapsed();
        assert!(working >= Duration::from_millis(50), "work still counts: {working:?}");
        assert!(working < Duration::from_millis(180), "the wait stayed excluded: {working:?}");
    }
}
