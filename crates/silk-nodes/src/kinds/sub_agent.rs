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
//! ## Why the model is resolved inside [`SilkCx::wait`]
//!
//! `runtime.models.engine(...)` is `async` and `compute` is not, so the whole
//! turn — resolve, restore, run, store — is one future on the runtime, waited
//! for with a bound. Neither the session store nor the model registry can be
//! borrowed across that boundary: what crosses it is a session id, a model
//! handle and the text.
//!
//! ## The three helpers the other §20 kinds use
//!
//! [`EngineFactory`], [`resolve_engine`] and [`ask`] live here because this is
//! the kind that owns a conversation, and the topology kinds (`silk.map`,
//! `silk.debate`, `silk.verify_gate`, `silk.contract_net`) are all "one model
//! request per turn" on top of it. A second copy of the resolution rules is how
//! one of them ends up building its own client (§5).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use serde_json::{json, Value};
use silk_core::agent_loop::{AgentLoop, RunEvent, RunInput};
use silk_core::message::Message;
use silk_core::outcome::RunOutcome;
use silk_core::toolbox::Risk;
use silk_core::{AgentEngine, RoleSpec};
use silk_models::ModelHandle;
use silk_runtime::SilkRuntime;

use crate::kernel::{detached_error, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::model_wire;
use super::parse_declaration;
use super::toolset;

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

/// How long one model request may take. It is a request, not a run.
pub const ASK_TIMEOUT: Duration = Duration::from_secs(120);

/// How long one sub-agent turn may take: several requests, one conversation.
pub const TURN_TIMEOUT: Duration = Duration::from_secs(900);

/// What the wait names when it has to say what did not answer.
pub const ASKING: &str = "a sub-agent's model";
/// The same, for the whole turn.
pub const RUNNING: &str = "a sub-agent's turn";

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
}

impl SilkKernel for SubAgentKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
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
        if controls::flag(inputs, RESET_CONTROL, false)? {
            forget_session(&session);
        }
        let system = controls::text(inputs, SYSTEM_CONTROL, "")?;
        let rounds = controls::int(inputs, MAX_ROUNDS_CONTROL, DEFAULT_ROUNDS)?.clamp(1, 64) as u32;
        let (role, rounds, tools) = role_spec(inputs, &system, rounds)?;

        let runtime = cx.runtime_arc().ok_or_else(|| detached_error(RUNNING))?.clone();
        let factory = self.engines.clone();
        let sid = session.clone();
        let turn = cx.wait(RUNNING, TURN_TIMEOUT, async move {
            let restored = session_turns(&sid);
            let mut engine = resolve_engine(factory, runtime, handle, sid.clone(), system).await?;
            for message in restored {
                engine.append(message);
            }
            let (response, history) = respond(engine, prompt, role, rounds).await?;
            store_session(&sid, history.clone());
            Ok::<_, String>((response, history))
        })?;
        let (response, turns) =
            turn.map_err(|message| NodeError::new(format!("the sub-agent's turn failed: {message}")))?;

        let transcript = transcript_of(&turns);
        cx.display(STATUS_CONTROL, json!(status_line(&session, &turns, tools)));
        cx.display(TRANSCRIPT_CONTROL, json!(rendered(&turns)));
        Ok(Outputs::new()
            .with(RESPONSE_PORT, json!(response))
            .with(SESSION_ID_PORT, json!(session))
            .with(TRANSCRIPT_PORT, transcript))
    }
}

/// The role a turn runs under, the rounds it may take, and how many tools it was
/// given: the wired `silk_role`'s instructions and limits, the wired
/// `silk_toolset`'s tool names, and the system prompt control.
///
/// A wired role's `max_rounds` wins over the control, because a role is the
/// statement about *this* agent and the control is its default.
///
/// The toolset narrows the role's `allow` list and mounts nothing: a `ToolBox` is
/// built from a sandbox root and its grants (§9.3, D16), which is `silk.agent`'s
/// preparation and not a second node's to repeat. What this kind honours is the
/// set a person wired, which is exactly what gates a registry a host mounts for
/// the graph.
fn role_spec(
    inputs: &PortValues,
    system: &str,
    control_rounds: u32,
) -> Result<(RoleSpec, u32, usize), NodeError> {
    let mut instructions = String::new();
    let mut allow: Option<Vec<String>> = None;
    let mut max_risk = None;
    let mut rounds = control_rounds;
    if let Some(role) = inputs.get(ROLE_PORT).filter(|value| !value.is_null()) {
        if let Some(text) = role.get("instructions").and_then(Value::as_str) {
            instructions.push_str(text.trim());
        }
        let names: Vec<String> = role
            .get("selector")
            .and_then(|selector| selector.get("allow_names"))
            .and_then(Value::as_array)
            .map(|names| names.iter().filter_map(Value::as_str).map(String::from).collect())
            .unwrap_or_default();
        if !names.is_empty() {
            allow = Some(names);
        }
        max_risk = match role.get("selector").and_then(|selector| selector.get("max_risk")) {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Risk::ceiling(text),
            // A saved ceiling that is not text is unknown, never no ceiling.
            Some(_) => Some(Risk::Low),
        };
        if let Some(own) = role.get("max_rounds").and_then(Value::as_i64).filter(|own| *own > 0) {
            rounds = own.min(64) as u32;
        }
    }
    let wired = tools_of(inputs);
    if !wired.is_empty() {
        allow = Some(match allow {
            Some(names) => names.into_iter().filter(|name| wired.contains(name)).collect(),
            None => wired.clone(),
        });
    }
    if !system.trim().is_empty() {
        if !instructions.is_empty() {
            instructions.push_str("\n\n");
        }
        instructions.push_str(system.trim());
    }
    let role = RoleSpec {
        name: SUB_AGENT_NAME.to_string(),
        instructions,
        allow,
        deny: Vec::new(),
        max_risk,
        max_rounds: Some(rounds),
    };
    Ok((role, rounds, wired.len()))
}

/// The tools a wired `silk_toolset` names; empty when none is wired.
fn tools_of(inputs: &PortValues) -> Vec<String> {
    inputs.get(TOOLSET_PORT).filter(|value| !value.is_null()).map(toolset::available).unwrap_or_default()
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
    fn a_wired_roles_risk_ceiling_is_kept_and_unknown_fails_closed() {
        let inputs = PortValues::new().with(
            ROLE_PORT,
            json!({"instructions": "be careful", "selector": {"allow_all": true, "max_risk": "medium"}}),
        );
        let (role, _, _) = role_spec(&inputs, "", 4).expect("a role");
        assert_eq!(role.max_risk, Some(Risk::Medium));
        let unknown = PortValues::new().with(ROLE_PORT, json!({"selector": {"max_risk": "sometimes"}}));
        let (role, _, _) = role_spec(&unknown, "", 4).expect("a role");
        assert_eq!(role.max_risk, Some(Risk::Low));
        let odd = PortValues::new().with(ROLE_PORT, json!({"selector": {"max_risk": 7}}));
        let (role, _, _) = role_spec(&odd, "", 4).expect("a role");
        assert_eq!(role.max_risk, Some(Risk::Low));
        let none = PortValues::new().with(ROLE_PORT, json!({"selector": {"max_risk": ""}}));
        let (role, _, _) = role_spec(&none, "", 4).expect("a role");
        assert_eq!(role.max_risk, None);
    }
}
