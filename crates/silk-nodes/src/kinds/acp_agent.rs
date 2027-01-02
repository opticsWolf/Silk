// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.acp_agent` (§14, §20 M-S10): form **D** — a declaration and a kernel.
//!
//! One node for one **external** agent. Where `silk.agent` runs Silk's own
//! `AgentLoop` over a model, this talks to another program that is an agent
//! itself — Claude Code, OpenCode, a second Silk, or any program that speaks the
//! Agent Client Protocol — through [`silk_acp::client::AcpClient`], which owns
//! the child process, the handshake and the notifications.
//!
//! To a person it is used like `silk.agent`: it starts when Run is pressed or a
//! message arrives on `run`, its words and its tool calls appear in the
//! Transcript while it works, its questions in Decisions, and messages sent
//! meanwhile are answered next. The run itself is in [`super::acp_run`], the
//! programs and their permission modes are in [`super::acp_presets`], and
//! [`super::acp_told`] says an ACP update in Silk's events.
//!
//! ## The permissions are the person's
//!
//! The `approval` choice sets the agent's own mode before every turn, so the
//! agent's private settings do not decide. What it asks then goes to
//! `runtime.decisions`, the one inbox every run uses. A mode that cannot be set
//! ends the run instead of letting the agent do more than was allowed.
//!
//! ## One connection, many branch sessions
//!
//! The child process stays open between runs. Each branch names the agent
//! session that continues it; switching branches changes the session in the same
//! connection. Clear opens a new session for the current branch only. The shared
//! [`Talk`] is the conversation the panel reads and the state saved with the graph.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use silk_core::{Mode, StopLevel, UsageLimits};
use silk_runtime::{RunHandle, RunRegistration, RunSpec, SilkRuntime};
use silk_wire::RunId;

use crate::kernel::{
    detached_error, ActionOutcome, ComputeOutcome, DetachedOutcome, NodeError, Outputs, PortValues, SilkCx,
    SilkKernel,
};
use crate::ports;
use crate::registry::KindEntry;
use crate::sinks::{Frame, RecordingDetachedLive};
use crate::workspace::{self, Workspace};

use super::acp_presets::{launch, Approval, Preset};
use super::acp_run::{lock, AcpJob, Order, SharedMemory, LAUNCH_WAIT};
use super::acp_session::Resume;
use super::acp_team::{self, TeamSpec};
use super::mount;
use super::prompt::{self, ACTION_CLEAR, ACTION_STOP, MODE_INTERRUPT, MODE_STEER};
use super::talk::{SharedTalk, Talk, TalkEdit};
use super::{controls, parse_declaration};

/// The kind's declaration (`declarations/silk.acp_agent.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.acp_agent.json");

/// A pulse here starts a run; a `silk.prompt`'s `chat` carries the message.
pub const RUN_PORT: &str = super::agent::RUN_PORT;
/// The turn's text, when no message came on `run`.
pub const PROMPT_PORT: &str = "prompt";
/// The session's directory, and the root the agent's file tools are granted.
pub const CWD_PORT: &str = "cwd";
/// Which program it is ([`Preset`]).
pub const AGENT_CONTROL: &str = "agent";
/// What it may do without asking ([`Approval`]).
pub const APPROVAL_CONTROL: &str = "approval";
/// The program a custom agent launches.
pub const COMMAND_CONTROL: &str = "command";
/// Its arguments.
pub const ARGS_CONTROL: &str = "args";
/// The environment variable names the child inherits.
pub const ENV_CONTROL: &str = "env_passthrough";
/// How long one turn may work, in seconds.
pub const TIMEOUT_CONTROL: &str = "timeout_s";
/// The worker chain written by an ACP node used as a team worker.
pub use super::acp_team::WORKERS_OUT_PORT;
/// What the agent said.
pub const RESPONSE_PORT: &str = "response";
/// The ACP session this node keeps with that agent.
pub const SESSION_PORT: &str = "session_id";
/// The run's events while it works, then its summary.
pub const EVENTS_PORT: &str = super::agent::EVENTS_PORT;
/// Pulses once, when the run ends.
pub const DONE_PORT: &str = super::agent::DONE_PORT;
/// The status line.
pub const STATUS_CONTROL: &str = super::agent::STATUS_CONTROL;

/// One turn's default ceiling, two hours: a long task is hours, and a wedged
/// agent still has to end.
pub const DEFAULT_TIMEOUT_S: i64 = 7200;

/// What [`SilkCx::wait`] names in its errors.
pub const ASKING: &str = "the external agent";

/// How much longer an evaluation in one call waits than the turn may work: a
/// person may take this long to answer its questions.
const ANSWER_WAIT: Duration = Duration::from_secs(1800);

/// What a run without a prompt says.
const NOTHING_TO_ASK: &str = "there is nothing to ask: write a message in the Prompt panel, or fill in Task";

/// `silk.acp_agent`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.acp_agent", declaration: DECLARATION, make: new_kernel };

/// A new `silk.acp_agent` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(AcpAgentKernel::default())
}

fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// The name of a conversation that starts now.
pub fn new_conversation() -> String {
    format!("acp-conv-{}", next_id())
}

/// A new conversation id that no branch in *talk* already has.
pub fn fresh_conversation(talk: &Talk) -> String {
    loop {
        let id = new_conversation();
        if talk.branches().iter().all(|branch| branch.id != id) {
            return id;
        }
    }
}

/// The `silk.acp_agent` kernel.
#[derive(Default)]
pub struct AcpAgentKernel {
    /// The connection and the conversation, shared with the run.
    memory: SharedMemory,
    /// The run this node started, while it is live.
    active: Option<RunId>,
    /// Run or a message asked for a run, as opposed to a graph evaluation.
    run_requested: bool,
    /// A test's engine seam for model workers this coding agent leads; `None`
    /// (the production default) resolves them through the runtime.
    worker_engines: Option<super::agent::EngineFactory>,
}

impl std::fmt::Debug for AcpAgentKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let memory = lock(&self.memory);
        let talk = lock(&memory.talk);
        f.debug_struct("AcpAgentKernel")
            .field("active", &self.active)
            .field("connected", &memory.connection.is_some())
            .field("turns", &talk.current().turns.len())
            .finish()
    }
}

impl SilkKernel for AcpAgentKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    /// The run in one call, for a host that cannot wait for a detached one: what
    /// it told while it worked is told again when it ends.
    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let as_worker = acp_team::as_worker(inputs)?;
        if as_worker && !self.run_requested {
            return acp_team::evaluate_as_worker(inputs, cx);
        }
        if as_worker {
            self.run_requested = false;
        }
        let (job, registration) = self.open(inputs, cx)?;
        let patience = LAUNCH_WAIT + job.order.limit + ANSWER_WAIT;
        let heard = RecordingDetachedLive::shared();
        let live = heard.clone();
        let waited = cx.wait(ASKING, patience, async move { job.run(registration, live).await });
        self.active = None;
        for frame in heard.frames() {
            match frame {
                Frame::Display { name, value } => cx.display(&name, value),
                Frame::Stream { port, value } => cx.stream(&port, value),
                Frame::Progress { percent, message } => cx.progress(percent, message.as_deref()),
                Frame::Pulse { port, value } => cx.pulse(&port, value),
            }
        }
        waited?;
        match heard.outcome() {
            Some(DetachedOutcome::Complete { outputs, pulses, displays, .. }) => {
                for (name, value) in displays {
                    cx.display(&name, value);
                }
                for (port, value) in pulses {
                    cx.pulse(&port, value);
                }
                Ok(outputs)
            }
            Some(DetachedOutcome::Failed { message }) => Err(NodeError::new(message)),
            None => Err(NodeError::new(format!("{ASKING} ended without an answer"))),
        }
    }

    fn compute_or_detach(
        &mut self,
        inputs: &PortValues,
        cx: &mut SilkCx<'_>,
    ) -> Result<ComputeOutcome, NodeError> {
        let as_worker = acp_team::as_worker(inputs)?;
        if as_worker && !self.run_requested {
            return acp_team::evaluate_as_worker(inputs, cx).map(ComputeOutcome::Done);
        }
        if as_worker {
            self.run_requested = false;
        }
        let Some(live) = cx.detached_live() else {
            return self.compute(inputs, cx).map(ComputeOutcome::Done);
        };
        let (job, registration) = self.open(inputs, cx)?;
        let token = job.run_id.to_string();
        job.runtime.clone().handle().spawn(job.run(registration, live));
        Ok(ComputeOutcome::Detached { token })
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
        match payload.get("action").and_then(Value::as_str) {
            Some(ACTION_STOP) => {
                self.stop(cx);
                return Ok(ActionOutcome::Continue);
            }
            Some(ACTION_CLEAR) => {
                self.clear(cx);
                return Ok(ActionOutcome::Continue);
            }
            _ => {}
        }
        match prompt::text_of(payload)? {
            Some(text) => {
                let outcome = self.message(&text, &prompt::mode_of(payload), cx);
                if outcome == ActionOutcome::Reevaluate {
                    self.run_requested = true;
                }
                Ok(outcome)
            }
            None if self.running(cx).is_some() => {
                show(cx, "It is still working.");
                Ok(ActionOutcome::Continue)
            }
            None => {
                self.run_requested = true;
                Ok(ActionOutcome::Reevaluate)
            }
        }
    }

    fn on_action(&mut self, action: &str, cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        match action {
            // Run on a live run is a stop, as on `silk.agent`.
            "btn_run" | "run" if self.running(cx).is_some() => self.stop(cx),
            "btn_run" | "run" => {
                self.run_requested = true;
                return Ok(ActionOutcome::Reevaluate);
            }
            "btn_clear" | "clear" => self.clear(cx),
            _ => {}
        }
        Ok(ActionOutcome::Continue)
    }

    fn cancel_detached(&mut self, token: &str, cx: &mut SilkCx<'_>) {
        let id = RunId::from(token);
        // The run ends by itself: it asks the agent to stop first, so that the
        // session stays usable, and closes the process when it does not listen.
        if let Some(handle) = cx.runtime().and_then(|runtime| runtime.runs.get(&id)) {
            handle.request_stop(true);
        }
        if self.active.as_ref() == Some(&id) {
            self.active = None;
            show(cx, "Cancelled.");
        }
    }

    fn get_state(&self) -> Value {
        lock(&self.memory).to_state()
    }

    fn talk(&self) -> Option<SharedTalk> {
        Some(lock(&self.memory).talk.clone())
    }

    fn restore_talk(&mut self, _cx: &mut SilkCx<'_>) -> Result<(), NodeError> {
        // ACP turns live in Talk; this kind has no separate transcript ledger.
        Ok(())
    }

    fn edit_talk(&mut self, edit: &TalkEdit, _cx: &mut SilkCx<'_>) -> Result<Option<String>, NodeError> {
        let memory = lock(&self.memory);
        let mut talk = lock(&memory.talk);
        let now = silk_ledger::now_timestamp();
        let error = |error: super::talk::TalkError| NodeError::new(error.message);
        match edit {
            TalkEdit::Fork { entry } => {
                let id = fresh_conversation(&talk);
                talk.fork(entry, id, &now).map_err(error)
            }
            TalkEdit::Rewind { entry } => talk.rewind(entry, &now).map_err(error),
            TalkEdit::Switch { branch } => {
                talk.switch(branch).map_err(error)?;
                Ok(None)
            }
            TalkEdit::Remove { branch } => {
                talk.remove(branch).map_err(error)?;
                Ok(None)
            }
        }
    }

    fn set_state(&mut self, state: &Value) {
        let mut normalized = state.clone();
        if let Some(resume) = Resume::from_value(&normalized["acp"]) {
            normalized["session"] = json!(resume.session);
            normalized["agent"] = json!(resume.agent);
            normalized["cwd"] = json!(resume.cwd);
        }
        if let Some(fields) = normalized.as_object_mut() {
            fields.remove("acp");
        }
        let pending =
            normalized["pending_prompt"].as_str().filter(|text| !text.is_empty()).map(str::to_string);
        if let Some(fields) = normalized.as_object_mut() {
            fields.remove("pending_prompt");
        }
        let conv = normalized["conv_id"].as_str().unwrap_or_default().to_string();
        let mut memory = lock(&self.memory);
        let same = lock(&memory.talk).current().id == conv;
        if !same {
            // Another current conversation: its open session belongs to the one before.
            memory.connection = None;
        }
        *lock(&memory.talk) = Talk::from_state(&normalized);
        memory.pending = pending;
        memory.run = None;
        memory.clear = false;
        memory.tools_report = None;
        self.active = None;
    }
}

impl AcpAgentKernel {
    /// This kernel with *factory* resolving the models of workers this coding
    /// agent leads; `None` (the production default) resolves them through the
    /// runtime.
    #[must_use]
    pub fn with_worker_engine_factory(mut self, factory: super::agent::EngineFactory) -> Self {
        self.worker_engines = Some(factory);
        self
    }

    /// Check everything the ports say, then register the run. Nothing is
    /// started yet, so every refusal is an error here and never a run that
    /// hangs.
    fn open(
        &mut self,
        inputs: &PortValues,
        cx: &mut SilkCx<'_>,
    ) -> Result<(AcpJob, RunRegistration), NodeError> {
        let opened = self.try_open(inputs, cx);
        if let Err(error) = &opened {
            show(cx, &format!("Cannot run: {error}"));
        }
        opened
    }

    fn try_open(
        &mut self,
        inputs: &PortValues,
        cx: &SilkCx<'_>,
    ) -> Result<(AcpJob, RunRegistration), NodeError> {
        let pending = lock(&self.memory).pending.clone();
        let order = order(inputs, pending, cx.title())?;
        let runtime: Arc<SilkRuntime> = cx.runtime_arc().cloned().ok_or_else(|| detached_error(ASKING))?;
        let run_id = RunId::new(format!("acp-{}", next_id()));
        let spec = RunSpec::new(run_id.clone()).node(cx.node_uid().to_string()).agent(order.preset.label());
        let registration = runtime
            .runs
            .start(spec)
            .map_err(|error| NodeError::new(format!("this agent cannot start a run: {error}")))?;
        let branch = {
            let mut memory = lock(&self.memory);
            memory.run = Some(run_id.clone());
            memory.pending = None;
            memory.clear = false;
            if !order.tools_wired {
                memory.tools_report = None;
            }
            let branch = lock(&memory.talk).current().clone();
            branch
        };
        self.active = Some(run_id.clone());
        Ok((
            AcpJob {
                runtime,
                order,
                memory: self.memory.clone(),
                run_id,
                branch,
                worker_engines: self.worker_engines.clone(),
            },
            registration,
        ))
    }

    /// The live run, when there is one.
    fn running(&mut self, cx: &SilkCx<'_>) -> Option<RunHandle> {
        let handle = self.active.as_ref().and_then(|id| cx.runtime()?.runs.get(id));
        if handle.is_none() {
            self.active = None;
        }
        handle
    }

    fn stop(&mut self, cx: &mut SilkCx<'_>) {
        match self.running(cx) {
            Some(handle) if handle.control().stop_level() == StopLevel::None => {
                handle.request_stop(false);
                show(cx, "Stopping…");
            }
            Some(handle) => handle.request_stop(true),
            None => show(cx, "Nothing is running."),
        }
    }

    /// Clear only the current branch, now or as soon as the run ends.
    fn clear(&mut self, cx: &mut SilkCx<'_>) {
        if self.running(cx).is_some() {
            lock(&self.memory).clear = true;
            show(cx, "Clear queued: this happens when the run ends.");
            return;
        }
        {
            let mut memory = lock(&self.memory);
            let mut talk = lock(&memory.talk);
            let conv = fresh_conversation(&talk);
            talk.clear(conv);
            drop(talk);
            memory.pending = None;
            memory.clear = false;
            // The old conversation's session and tool-server secret end here.
            memory.connection = None;
            memory.tools_report = None;
        }
        cx.stream(EVENTS_PORT, json!({"type": "context_cleared"}));
        show(cx, "Conversation cleared: the next run starts a new session.");
    }

    /// A message arrived: the next turn of the live run, or the next run.
    fn message(&mut self, text: &str, mode: &str, cx: &mut SilkCx<'_>) -> ActionOutcome {
        if let Some(handle) = self.running(cx) {
            let (mode, line) = match mode {
                MODE_INTERRUPT => (Mode::Interrupt, format!("Interrupting with: {text}")),
                // The protocol cannot add to a running turn, so steering waits
                // for the next one, and the line says so.
                MODE_STEER => (Mode::Steer, format!("Answered next: {text}")),
                _ => (Mode::Queue, format!("Answered next: {text}")),
            };
            if handle.control().post(text, mode).is_some() {
                show(cx, &line);
                return ActionOutcome::Continue;
            }
        }
        lock(&self.memory).wait_for_next(text);
        ActionOutcome::Reevaluate
    }
}

fn show(cx: &mut SilkCx<'_>, text: &str) {
    cx.display(STATUS_CONTROL, json!(text));
}

/// What the ports ask for; *pending* is a message that waited for this run and
/// goes before the `prompt` port. *title* is the node's display title, the
/// first relay-chain name when present.
fn order(inputs: &PortValues, pending: Option<String>, title: Option<&str>) -> Result<Order, NodeError> {
    let preset = choice(inputs, AGENT_CONTROL, Preset::ClaudeCode, Preset::parse)?;
    let label = title.and_then(crate::kernel::clean_title).unwrap_or_else(|| preset.label().to_string());
    let approval = choice(inputs, APPROVAL_CONTROL, Approval::Ask, Approval::parse)?;
    let prompt = match pending {
        Some(text) => text,
        None => inputs.text(PROMPT_PORT)?,
    };
    if prompt.trim().is_empty() {
        return Err(NodeError::new(NOTHING_TO_ASK));
    }
    let limit = controls::int(inputs, TIMEOUT_CONTROL, DEFAULT_TIMEOUT_S)?;
    if limit < 1 {
        return Err(NodeError::new(format!("'{TIMEOUT_CONTROL}' must be at least 1 second, got {limit}")));
    }
    let text = |name: &str| controls::text_trimmed(inputs, name, "");
    let spec = launch(preset, approval, &text(COMMAND_CONTROL)?, &text(ARGS_CONTROL)?, &text(ENV_CONTROL)?)
        .map_err(NodeError::new)?;
    let toolset = inputs.get("toolset").cloned().unwrap_or(Value::Null);
    if !toolset.is_null() {
        ports::validate("silk_toolset", &toolset).map_err(|error| NodeError::new(error.message))?;
    }
    let role_value = inputs.get("role").cloned().unwrap_or(Value::Null);
    let role = super::agent::role_spec(inputs.get("role"));
    let wired_permissions = inputs.get("permissions").cloned().unwrap_or(Value::Null);
    if !wired_permissions.is_null() {
        ports::validate("file_permissions", &wired_permissions)
            .map_err(|error| NodeError::new(error.message))?;
    }
    let as_worker = acp_team::as_worker(inputs)?;
    let workspace_value = inputs.get("workspace").cloned().unwrap_or(Value::Null);
    ports::validate("silk_workspace", &workspace_value).map_err(|error| NodeError::new(error.message))?;
    let own_workspace = Workspace::from_value(&workspace_value)
        .map_err(|message| NodeError::new(format!("'workspace' {message}")))?;
    let mut plan = mount::ToolMount::from_toolset(&toolset);
    if ports::truthy(&wired_permissions) {
        plan = plan.with_permissions(wired_permissions.clone());
    }
    let toolset_workspace = plan.workspace.clone();
    let workspace = acp_team::choose_workspace(own_workspace, toolset_workspace, None, "this node")
        .map_err(NodeError::new)?;
    plan.resolve(workspace.clone()).map_err(NodeError::new)?;
    let cwd = match &workspace {
        Some(workspace) => {
            let folder = PathBuf::from(&workspace.folder);
            if !folder.is_dir() {
                return Err(NodeError::new(format!(
                    "'workspace' folder '{}' is not a directory",
                    folder.display()
                )));
            }
            folder
        }
        None => {
            let cwd = directory(inputs)?;
            if let Some(shared) = workspace::shared_worktree_hint(&cwd) {
                return Err(NodeError::new(workspace::shared_worktree_message(&shared)));
            }
            cwd
        }
    };

    let team_value = inputs.get("team").cloned().unwrap_or(Value::Null);
    let team = if team_value.is_null() {
        None
    } else {
        let mut workers = super::orchestrator::workers_of_value(&team_value)?;
        let worker_name = controls::text_trimmed(inputs, acp_team::WORKER_NAME_CONTROL, "")?;
        if as_worker && !worker_name.is_empty() {
            workers.retain(|worker| worker.name != worker_name);
        }
        Some((workers, super::orchestrator::delegation_depth(inputs)))
    };
    let caps = super::worker::parse_budget(inputs.get("budget").cloned().unwrap_or(Value::Null))
        .map_err(NodeError::new)?;
    let has_budget = caps.is_some();
    let limits = Arc::new(match caps {
        Some(caps) => UsageLimits::new(caps),
        None => UsageLimits::unlimited(),
    });
    let has_team = team.is_some();
    let team = team.map(|(workers, depth)| TeamSpec {
        workers,
        depth,
        limits: limits.clone(),
        workspace: workspace.clone(),
    });
    let tools_wired = !toolset.is_null() || team.is_some();
    let workers_in = if as_worker {
        let chain = acp_team::chain_of(inputs)?;
        match acp_team::describe_worker(inputs, title) {
            Ok(descriptor) => {
                let name = descriptor.get("name").and_then(Value::as_str).unwrap_or_default();
                if chain.iter().any(|row| row.get("name").and_then(Value::as_str) == Some(name)) {
                    json!(chain)
                } else {
                    let mut grown = chain;
                    grown.push(descriptor);
                    json!(grown)
                }
            }
            Err(_) => json!(chain),
        }
    } else {
        inputs.get(acp_team::WORKERS_IN_PORT).cloned().unwrap_or(Value::Null)
    };
    Ok(Order {
        prompt,
        preset,
        approval,
        spec,
        cwd,
        limit: Duration::from_secs(limit as u64),
        workspace,
        toolset,
        role_value,
        role,
        permissions: wired_permissions,
        tools_wired,
        workers_in,
        decision_chain: vec![label],
        team,
        usage_limits: if has_budget || has_team { Some(limits) } else { None },
    })
}

/// The choice on *name*, or *default* when nothing is set. A word nobody knows
/// is an error: guessing could start another program or allow too much.
fn choice<T>(
    inputs: &PortValues,
    name: &str,
    default: T,
    parse: fn(&str) -> Option<T>,
) -> Result<T, NodeError> {
    let text = controls::text_trimmed(inputs, name, "")?;
    if text.is_empty() {
        return Ok(default);
    }
    parse(&text).ok_or_else(|| NodeError::new(format!("'{name}' has no choice '{text}'")))
}

/// The directory the session is opened in: the `cwd` control, or this process's.
fn directory(inputs: &PortValues) -> Result<PathBuf, NodeError> {
    let named = controls::text_trimmed(inputs, CWD_PORT, "")?;
    let cwd = if named.is_empty() {
        std::env::current_dir()
            .map_err(|error| NodeError::new(format!("this process has no directory: {error}")))?
    } else {
        PathBuf::from(&named)
    };
    if !cwd.is_dir() {
        return Err(NodeError::new(format!("'{CWD_PORT}' is '{}', which is not a directory", cwd.display())));
    }
    Ok(cwd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn compute(inputs: PortValues) -> NodeError {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-1", &mut sink);
        let error = AcpAgentKernel::default().compute(&inputs, &mut cx).unwrap_err();
        let shown = sink.last_display(STATUS_CONTROL).and_then(Value::as_str).unwrap_or_default();
        assert!(shown.contains(&error.message), "the node says why: {shown}");
        error
    }

    #[test]
    fn the_declaration_is_the_kinds_own() {
        let declaration = parse_declaration(DECLARATION);
        assert_eq!(declaration["kind"], "silk.acp_agent");
        assert_eq!(declaration["ports"]["outputs"][0]["name"], "response");
        assert_eq!(declaration["ports"]["outputs"][1]["name"], "session_id");
        assert_eq!(declaration["ports"]["outputs"][2]["type"], "events", "the turn's stream events");
        assert_eq!(declaration["ports"]["outputs"][3]["name"], "done");
        assert_eq!(declaration["ports"]["outputs"][3]["type"], "exec", "the pulse when the turn ends");
        let inputs: Vec<&str> = declaration["ports"]["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|port| port["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            inputs,
            [
                "prompt",
                "cwd",
                "run",
                "agent",
                "approval",
                "command",
                "args",
                "env_passthrough",
                "timeout_s",
                "workspace",
                "toolset",
                "role",
                "permissions",
                "workers_in",
                "team",
                "max_depth",
                "budget"
            ]
        );
    }

    #[test]
    fn an_untouched_node_asks_claude_code_and_asks_first() {
        let order = order(&PortValues::new().with(PROMPT_PORT, "hi"), None, None).unwrap();
        assert_eq!((order.preset, order.approval), (Preset::ClaudeCode, Approval::Ask));
        assert_eq!(order.limit, Duration::from_secs(7200));
        assert_eq!(order.cwd, std::env::current_dir().unwrap());
    }

    #[test]
    fn a_workspace_sets_the_cwd_and_a_shared_folder_alone_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let folder = tmp.path().join("worktree");
        std::fs::create_dir_all(&folder).unwrap();
        let workspace = Workspace {
            project: tmp.path().join("project").display().to_string(),
            folder: folder.display().to_string(),
            branch: "feature/one".to_string(),
            shared: true,
        };
        let inputs = PortValues::new()
            .with(PROMPT_PORT, "hi")
            .with(CWD_PORT, tmp.path().display().to_string())
            .with("workspace", workspace.to_value());
        let ordered = order(&inputs, None, None).expect("a workspace orders the run");
        assert_eq!(ordered.cwd, folder, "the worktree folder is the session's cwd");
        assert_eq!(ordered.workspace, Some(workspace));

        let bad = order(
            &PortValues::new()
                .with(PROMPT_PORT, "hi")
                .with("workspace", json!({"project": "p", "folder": "f", "branch": "b"})),
            None,
            None,
        )
        .unwrap_err();
        assert!(bad.message.contains("needs \"shared\""), "{bad}");

        let container = tmp.path().join("container");
        let shared = container.join(crate::workspace::git::SHARED_FOLDER);
        std::fs::create_dir_all(&shared).unwrap();
        crate::workspace::meta::put(
            &container,
            &shared,
            crate::workspace::meta::WorktreeRecord {
                project: tmp.path().join("project").display().to_string(),
                folder: shared.display().to_string(),
                base: "main".to_string(),
                base_commit: "0123456789abcdef".to_string(),
                shared: true,
                branch: "feature/one".to_string(),
            },
        )
        .unwrap();
        let error = order(
            &PortValues::new().with(PROMPT_PORT, "hi").with(CWD_PORT, shared.display().to_string()),
            None,
            None,
        )
        .unwrap_err();
        assert!(error.message.contains("shared worktree"), "{error}");
    }

    #[test]
    fn a_waiting_message_goes_before_the_task() {
        let inputs = PortValues::new().with(PROMPT_PORT, "the task");
        assert_eq!(order(&inputs, Some("the message".into()), None).unwrap().prompt, "the message");
        assert_eq!(order(&inputs, None, None).unwrap().prompt, "the task");
    }

    #[test]
    fn what_cannot_run_is_refused_before_anything_starts() {
        let asks = || PortValues::new().with(PROMPT_PORT, "hello");
        assert!(compute(PortValues::new()).message.contains("nothing to ask"));
        assert!(compute(asks().with(TIMEOUT_CONTROL, 0)).message.contains("at least 1 second"));
        assert!(compute(asks().with(AGENT_CONTROL, "codex")).message.contains("no choice 'codex'"));
        assert!(compute(asks().with(APPROVAL_CONTROL, "all")).message.contains("no choice 'all'"));
        let blank = compute(asks().with(AGENT_CONTROL, "custom"));
        assert!(blank.message.contains("Choose the program"), "{blank}");
        let missing = std::env::temp_dir().join("silk-acp-agent-no-such-directory");
        let error = compute(asks().with(CWD_PORT, missing.to_string_lossy().to_string()));
        assert!(error.message.contains("is not a directory"), "{error}");
        assert!(compute(asks()).message.contains("needs Silk's runtime"));
    }

    #[test]
    fn a_message_with_no_run_waits_for_the_next_one() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-1", &mut sink);
        let mut kernel = AcpAgentKernel::default();
        for text in ["one", "two"] {
            let asked = kernel.on_pulse(RUN_PORT, &json!({"text": text}), &mut cx).unwrap();
            assert_eq!(asked, ActionOutcome::Reevaluate);
        }
        let state = kernel.get_state();
        assert_eq!(state["pending_prompt"], "one\n\ntwo");
        let mut again = AcpAgentKernel::default();
        again.set_state(&state);
        assert_eq!(again.get_state(), state, "a saved node has the same message and conversation");
    }

    #[test]
    fn clear_starts_another_conversation() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-1", &mut sink);
        let mut kernel = AcpAgentKernel::default();
        kernel.set_state(&json!({
            "conv_id": "c1",
            "history": [{"role": "user", "content": "hi"}],
            "acp": {"session": "s1", "agent": "opencode x", "cwd": "/w"},
        }));
        assert_eq!(kernel.get_state()["session"], "s1");
        assert!(kernel.get_state().get("acp").is_none(), "the released key is not written");
        kernel.on_action("btn_clear", &mut cx).unwrap();
        let state = kernel.get_state();
        assert_ne!(state["conv_id"], "c1");
        assert_eq!((&state["history"], &state["session"]), (&json!([]), &Value::Null));
    }

    #[test]
    fn stop_without_a_run_says_so() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-1", &mut sink);
        AcpAgentKernel::default().on_pulse(RUN_PORT, &json!({"action": "stop"}), &mut cx).unwrap();
        assert_eq!(sink.last_display(STATUS_CONTROL), Some(&json!("Nothing is running.")));
    }
}
