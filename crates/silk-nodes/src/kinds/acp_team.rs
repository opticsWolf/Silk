// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Coding agents in a team: an ACP agent described as a worker, and an ACP
//! agent that delegates to a roster of workers.
//!
//! The descriptor this module builds is plain JSON: the same worker chain
//! `silk.worker` appends to, with `kind: "acp"` marking an external coding
//! agent instead of a model. It carries only names and settings — never a
//! secret, never a tool-server port, and only the names of environment
//! variables.
//!
//! A delegated ACP worker always gets a fresh session and its own process,
//! closed when the delegation ends. Its run id is
//! `delegate-<parent run id>-<worker>`, unique per team while keeping one team
//! from running the same worker twice at once.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use serde_json::{json, Value};
use silk_acp::client::AgentSpec;
use silk_core::toolbox::ToolCtx;
use silk_core::{RoleSpec, UsageLimits};
use silk_runtime::SilkRuntime;
use silk_wire::RunId;

use crate::kernel::{DetachedLive, DetachedOutcome, NodeError, Outputs, PortValues, SilkCx};
use crate::ports;
use crate::workspace::{self, Workspace};

use super::acp_agent::{DEFAULT_TIMEOUT_S, EVENTS_PORT, RESPONSE_PORT, STATUS_CONTROL};
use super::acp_presets::{launch, Approval, Preset};
use super::acp_run::{close_memory, lock as lock_memory, AcpJob, Memory, Order, SharedMemory};
use super::agent;
use super::controls;
use super::mount::ToolMount;
use super::orchestrator::WorkerSpec;

/// The bool switch that makes an ACP node describe itself as a team worker.
pub const AS_WORKER_CONTROL: &str = "as_worker";
/// The name the team addresses this worker by.
pub const WORKER_NAME_CONTROL: &str = "worker_name";
/// Its speciality, shown in the team roster.
pub const DESCRIPTION_CONTROL: &str = "description";
/// The worker chain arriving at this node.
pub const WORKERS_IN_PORT: &str = "workers_in";
/// The worker chain leaving this node.
pub const WORKERS_OUT_PORT: &str = "workers";
/// The roster a coding agent may delegate to.
pub const TEAM_PORT: &str = "team";
/// How deep a coding agent lead may delegate.
pub const MAX_DEPTH_PORT: &str = "max_depth";
/// The team's shared budget.
pub const BUDGET_PORT: &str = "budget";
/// The descriptor's marker for a coding-agent worker.
pub const ACP_KIND: &str = "acp";

/// The roster and shared ceiling a coding agent leads with.
#[derive(Clone, Debug)]
pub struct TeamSpec {
    pub workers: Vec<WorkerSpec>,
    pub depth: usize,
    pub limits: Arc<UsageLimits>,
    pub workspace: Option<Workspace>,
}

/// The one place a delegated worker's run id is formed, for model workers and
/// coding-agent workers alike.
///
/// The parent run id makes the id unique to its team; the runtime refuses a
/// second live run with the same id, which keeps one worker from running twice
/// at once on that team while another team may run the same worker name.
pub fn delegation_run_id(parent_run_id: &str, worker_name: &str) -> RunId {
    RunId::new(format!("delegate-{parent_run_id}-{worker_name}"))
}

/// The one message when a delegated worker's run cannot start, by its relay
/// label (node title, else name), for model workers and coding agents alike.
pub fn worker_start_error(label: &str, error: silk_runtime::RunError) -> String {
    match error {
        silk_runtime::RunError::AlreadyRunning => format!(
            "'{label}' is already running on this team; wait for it to finish or delegate to another worker"
        ),
        other => format!("'{label}' could not start: {other}"),
    }
}

/// Whether an ACP node is switched on as a team worker.
pub fn as_worker(inputs: &PortValues) -> Result<bool, NodeError> {
    controls::flag(inputs, AS_WORKER_CONTROL, false)
}

/// The chain arriving on `workers_in`: a list of worker specs.
pub fn chain_of(inputs: &PortValues) -> Result<Vec<Value>, NodeError> {
    match inputs.get(WORKERS_IN_PORT) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => Ok(items.clone()),
        Some(other) => Err(NodeError::new(format!(
            "'{WORKERS_IN_PORT}' needs a list of worker specs, got {}; chain Worker nodes into it",
            crate::kernel::kind_of(other)
        ))),
    }
}

/// Build the worker descriptor from an ACP node's inputs, controls and display
/// title.
pub fn describe_worker(inputs: &PortValues, title: Option<&str>) -> Result<Value, String> {
    let name = controls::text_trimmed(inputs, WORKER_NAME_CONTROL, "").map_err(|error| error.message)?;
    if name.is_empty() {
        return Err("it has no worker name; fill in worker_name so a team can address it".to_string());
    }
    let description = controls::text(inputs, DESCRIPTION_CONTROL, "").map_err(|error| error.message)?;
    let description = description.trim().to_string();
    let preset = parse_choice(inputs, super::acp_agent::AGENT_CONTROL, Preset::ClaudeCode, Preset::parse)?;
    let approval = parse_choice(inputs, super::acp_agent::APPROVAL_CONTROL, Approval::Ask, Approval::parse)?;
    let limit = controls::int(inputs, super::acp_agent::TIMEOUT_CONTROL, DEFAULT_TIMEOUT_S)
        .map_err(|error| error.message)?;
    if limit < 1 {
        return Err(format!(
            "'{}' must be at least 1 second, got {limit}",
            super::acp_agent::TIMEOUT_CONTROL
        ));
    }
    let command = controls::text_trimmed(inputs, super::acp_agent::COMMAND_CONTROL, "")
        .map_err(|error| error.message)?;
    let args =
        controls::text_trimmed(inputs, super::acp_agent::ARGS_CONTROL, "").map_err(|error| error.message)?;
    let env =
        controls::text_trimmed(inputs, super::acp_agent::ENV_CONTROL, "").map_err(|error| error.message)?;
    let names = AgentSpec::names(&env);
    let env_text = names.join(", ");
    launch(preset, approval, &command, &args, &env_text)?;

    let toolset = inputs.get("toolset").cloned().unwrap_or(Value::Null);
    if !toolset.is_null() {
        ports::validate("silk_toolset", &toolset).map_err(|error| error.message)?;
    }
    let role = inputs.get("role").cloned().unwrap_or(Value::Null);
    let permissions = inputs.get("permissions").cloned().unwrap_or(Value::Null);
    if !permissions.is_null() {
        ports::validate("file_permissions", &permissions).map_err(|error| error.message)?;
    }
    let workspace_value = inputs.get("workspace").cloned().unwrap_or(Value::Null);
    ports::validate("silk_workspace", &workspace_value).map_err(|error| error.message)?;
    let own_workspace =
        Workspace::from_value(&workspace_value).map_err(|message| format!("'workspace' {message}"))?;
    let toolset_workspace = ToolMount::from_toolset(&toolset).workspace;
    let effective = choose_workspace(own_workspace, toolset_workspace, None, "this agent")?;
    if let Some(workspace) = &effective {
        let folder = PathBuf::from(&workspace.folder);
        if !folder.is_dir() {
            return Err(format!("'workspace' folder '{}' is not a directory", folder.display()));
        }
    }
    let cwd = resolve_cwd(inputs)?;

    // The descriptor is shared and saved: env_passthrough holds names only,
    // and no session, secret or bridge port exists in it.
    let mut descriptor = json!({
        "kind": ACP_KIND,
        "name": name,
        "description": description,
        "role": role,
        "toolset": toolset,
        "permissions": permissions,
        "agent": preset.id(),
        "approval": approval.id(),
        "command": command,
        "args": args,
        "env_passthrough": names,
        "timeout_s": limit,
        "cwd": cwd.to_string_lossy(),
        "workspace": workspace_value,
    });
    if let Some(title) = title.and_then(crate::kernel::clean_title) {
        if let Some(fields) = descriptor.as_object_mut() {
            fields.insert("title".to_string(), json!(title));
        }
    }
    Ok(descriptor)
}

fn parse_choice<T>(
    inputs: &PortValues,
    name: &str,
    default: T,
    parse: fn(&str) -> Option<T>,
) -> Result<T, String> {
    let text = controls::text_trimmed(inputs, name, "").map_err(|error| error.message)?;
    if text.is_empty() {
        return Ok(default);
    }
    parse(&text).ok_or_else(|| format!("'{name}' has no choice '{text}'"))
}

/// The directory a run opens in when it has no workspace at all.
pub fn resolve_cwd(inputs: &PortValues) -> Result<PathBuf, String> {
    let named =
        controls::text_trimmed(inputs, super::acp_agent::CWD_PORT, "").map_err(|error| error.message)?;
    let cwd = if named.is_empty() {
        std::env::current_dir().map_err(|error| format!("this process has no directory: {error}"))?
    } else {
        PathBuf::from(&named)
    };
    if !cwd.is_dir() {
        return Err(format!("'cwd' is '{}', which is not a directory", cwd.display()));
    }
    Ok(cwd)
}

/// Pick the folder for a run, in the agreed order: the node's own workspace,
/// the workspace of its toolset, the lead's workspace, then its own cwd.
///
/// A node with two different workspaces is refused rather than guessing which
/// folder a worker would edit.
pub fn choose_workspace(
    own: Option<Workspace>,
    toolset: Option<Workspace>,
    lead: Option<Workspace>,
    who: &str,
) -> Result<Option<Workspace>, String> {
    if let (Some(own), Some(toolset)) = (&own, &toolset) {
        if workspace::path_key(Path::new(&own.folder)) != workspace::path_key(Path::new(&toolset.folder))
            || own.branch != toolset.branch
            || own.project != toolset.project
            || own.shared != toolset.shared
        {
            return Err(format!(
                "{who} has workspace '{}' on its own port and a different workspace '{}' on its toolset; \
                 wire one or make them the same",
                own.folder, toolset.folder
            ));
        }
    }
    Ok(own.or(toolset).or(lead))
}

/// The workspace an ACP node itself uses: its own port or its toolset's, with
/// *lead* as the fallback for a delegated worker.
pub fn effective_workspace_from_inputs(
    inputs: &PortValues,
    lead: Option<Workspace>,
) -> Result<Option<Workspace>, String> {
    let workspace_value = inputs.get("workspace").cloned().unwrap_or(Value::Null);
    ports::validate("silk_workspace", &workspace_value).map_err(|error| error.message)?;
    let own = Workspace::from_value(&workspace_value).map_err(|message| format!("'workspace' {message}"))?;
    let toolset = inputs.get("toolset").cloned().unwrap_or(Value::Null);
    if !toolset.is_null() {
        ports::validate("silk_toolset", &toolset).map_err(|error| error.message)?;
    }
    let toolset_workspace = ToolMount::from_toolset(&toolset).workspace;
    choose_workspace(own, toolset_workspace, lead, "this node")
}

/// The effective folder of a descriptor, for a status line.
fn descriptor_folder(descriptor: &Value) -> String {
    let own = descriptor.get("workspace").and_then(|value| Workspace::from_value(value).ok().flatten());
    let toolset =
        descriptor.get("toolset").map(|toolset| ToolMount::from_toolset(toolset).workspace).unwrap_or(None);
    if let Some(workspace) = own.or(toolset) {
        return workspace.folder;
    }
    descriptor.get("cwd").and_then(Value::as_str).unwrap_or_default().to_string()
}

/// Evaluate an ACP node in worker mode: append its descriptor to the chain,
/// or show why it cannot be a worker and pass the chain on unchanged. It never
/// starts a program or opens a tool-server port.
pub fn evaluate_as_worker(inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
    let chain = chain_of(inputs)?;
    match describe_worker(inputs, cx.title()) {
        Ok(descriptor) => {
            let name = descriptor.get("name").and_then(Value::as_str).unwrap_or_default().to_string();
            if chain.iter().any(|row| row.get("name").and_then(Value::as_str) == Some(name.as_str())) {
                let line = format!("Worker '{name}' is already in chain — this agent is not added.");
                cx.display(STATUS_CONTROL, json!(line));
                return Ok(Outputs::new().with(WORKERS_OUT_PORT, json!(chain)));
            }
            let folder = descriptor_folder(&descriptor);
            let label = descriptor
                .get("agent")
                .and_then(Value::as_str)
                .and_then(Preset::parse)
                .map(Preset::label)
                .unwrap_or("Custom");
            let mut grown = chain;
            let count = grown.len() + 1;
            grown.push(descriptor);
            cx.display(
                STATUS_CONTROL,
                json!(format!("Worker '{name}' ready (ACP: {label}, in {folder}). {count} in chain.")),
            );
            Ok(Outputs::new().with(WORKERS_OUT_PORT, json!(grown)))
        }
        Err(message) => {
            cx.display(STATUS_CONTROL, json!(format!("{message} — this agent is not added.")));
            Ok(Outputs::new().with(WORKERS_OUT_PORT, json!(chain)))
        }
    }
}

/// A coding agent's descriptor, parsed back into what a delegation needs.
#[derive(Clone, Debug, PartialEq)]
pub struct AcpWorker {
    pub name: String,
    /// The node's display title, cleaned; relay labels prefer it and fall back
    /// to `name`. Display only, never an address.
    pub title: Option<String>,
    pub description: String,
    pub role: Value,
    pub toolset: Value,
    pub permissions: Value,
    pub preset: Preset,
    pub approval: Approval,
    pub command: String,
    pub args: String,
    pub env_passthrough: Vec<String>,
    pub timeout_s: i64,
    pub cwd: PathBuf,
    pub workspace: Value,
}

impl AcpWorker {
    /// Parse one `kind: "acp"` row from a worker chain.
    pub fn from_value(row: &Value) -> Result<Self, String> {
        let text = |key: &str| -> Result<String, String> {
            row.get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .map(str::to_string)
                .ok_or_else(|| format!("needs \"{key}\""))
        };
        let name = text("name")?;
        let description =
            row.get("description").and_then(Value::as_str).unwrap_or_default().trim().to_string();
        let agent = text("agent")?;
        let preset = Preset::parse(&agent).ok_or_else(|| format!("unknown agent '{agent}'"))?;
        let approval_text = row.get("approval").and_then(Value::as_str).unwrap_or("ask");
        let approval =
            Approval::parse(approval_text).ok_or_else(|| format!("unknown approval '{approval_text}'"))?;
        let timeout_s = match row.get("timeout_s") {
            Some(Value::Number(number)) => {
                number.as_i64().ok_or_else(|| "timeout_s must be a whole number".to_string())?
            }
            None | Some(Value::Null) => DEFAULT_TIMEOUT_S,
            Some(other) => return Err(format!("timeout_s must be a number, got {other}")),
        };
        if timeout_s < 1 {
            return Err(format!("timeout_s must be at least 1 second, got {timeout_s}"));
        }
        let command = row.get("command").and_then(Value::as_str).unwrap_or_default().trim().to_string();
        let args = row.get("args").and_then(Value::as_str).unwrap_or_default().trim().to_string();
        let env_passthrough = match row.get("env_passthrough") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => {
                let mut names = Vec::with_capacity(items.len());
                for item in items {
                    let name = item
                        .as_str()
                        .ok_or_else(|| "env_passthrough must hold environment variable names".to_string())?;
                    names.push(name.to_string());
                }
                names
            }
            Some(Value::String(text)) => AgentSpec::names(text),
            Some(other) => {
                return Err(format!("env_passthrough must hold names, got {other}"));
            }
        };
        let env_text = env_passthrough.join(", ");
        launch(preset, approval, &command, &args, &env_text)?;
        let toolset = row.get("toolset").cloned().unwrap_or(Value::Null);
        if !toolset.is_null() {
            ports::validate("silk_toolset", &toolset).map_err(|error| error.message)?;
        }
        let permissions = row.get("permissions").cloned().unwrap_or(Value::Null);
        if !permissions.is_null() {
            ports::validate("file_permissions", &permissions).map_err(|error| error.message)?;
        }
        let workspace = row.get("workspace").cloned().unwrap_or(Value::Null);
        ports::validate("silk_workspace", &workspace).map_err(|error| error.message)?;
        let cwd_text = text("cwd")?;
        let cwd = PathBuf::from(cwd_text);
        Ok(AcpWorker {
            name,
            title: row.get("title").and_then(Value::as_str).and_then(crate::kernel::clean_title),
            description,
            role: row.get("role").cloned().unwrap_or(Value::Null),
            toolset,
            permissions,
            preset,
            approval,
            command,
            args,
            env_passthrough,
            timeout_s,
            cwd,
            workspace,
        })
    }

    /// The label a relay chain uses: its node title when the host gave one,
    /// else the worker's name.
    pub fn relay_label(&self) -> String {
        self.title.clone().filter(|title| !title.is_empty()).unwrap_or_else(|| self.name.clone())
    }

    /// `coder — writes code (ACP: Claude Code)`.
    pub fn describe(&self) -> String {
        let label = format!("ACP: {}", self.preset.label());
        let speciality = self.description.trim();
        if speciality.is_empty() {
            format!("{} ({label})", self.name)
        } else {
            format!("{} — {speciality} ({label})", self.name)
        }
    }

    /// The role its Silk tools run under; a missing role name becomes the
    /// worker's own name.
    pub fn role_spec(&self) -> RoleSpec {
        let mut role = agent::role_spec(Some(&self.role));
        if role.name.trim().is_empty() {
            role.name = self.name.clone();
        }
        role
    }
}

/// Run one delegated coding-agent worker to completion and return its answer.
///
/// The worker gets a fresh process and session, its run registered under the
/// one team run id, and its folder chosen by the agreed precedence. Its
/// program and tool-server port end before this returns.
#[allow(clippy::too_many_arguments)]
pub async fn run_delegated(
    runtime: &Arc<SilkRuntime>,
    worker: &AcpWorker,
    worker_name: &str,
    task: &str,
    ctx: &ToolCtx,
    lead_workspace: Option<Workspace>,
    live: Option<Arc<dyn DetachedLive>>,
    limits: Arc<UsageLimits>,
) -> Result<String, String> {
    let worker_label =
        worker.title.clone().filter(|title| !title.is_empty()).unwrap_or_else(|| worker_name.to_string());
    let role = worker.role_spec();
    let spec = launch(
        worker.preset,
        worker.approval,
        &worker.command,
        &worker.args,
        &worker.env_passthrough.join(", "),
    )?;
    if ports::truthy(&worker.permissions) {
        // validates at descriptor time too; kept here for shared hand-written values
        ports::validate("file_permissions", &worker.permissions).map_err(|error| error.message)?;
    }
    let own = Workspace::from_value(&worker.workspace)
        .map_err(|message| format!("'{worker_label}'s workspace {message}"))?;
    let toolset_workspace = ToolMount::from_toolset(&worker.toolset).workspace;
    let workspace =
        choose_workspace(own, toolset_workspace, lead_workspace, &format!("worker '{worker_label}'"))?;
    let cwd = match &workspace {
        Some(workspace) => {
            let folder = PathBuf::from(&workspace.folder);
            if !folder.is_dir() {
                return Err(format!(
                    "'{worker_label}'s workspace folder '{}' is not a directory",
                    folder.display()
                ));
            }
            folder
        }
        None => {
            if !worker.cwd.is_dir() {
                return Err(format!(
                    "'{worker_label}'s folder '{}' is not a directory",
                    worker.cwd.display()
                ));
            }
            worker.cwd.clone()
        }
    };
    let mut plan = ToolMount::from_toolset(&worker.toolset);
    if ports::truthy(&worker.permissions) {
        plan = plan.with_permissions(worker.permissions.clone());
    }
    plan.resolve(workspace.clone()).map_err(|message| format!("'{worker_label}': {message}"))?;

    let cwd_text = cwd.display().to_string();
    let decision_chain = ctx.decisions.child(&worker_label).chain().to_vec();
    let order = Order {
        prompt: task.to_string(),
        preset: worker.preset,
        approval: worker.approval,
        spec,
        cwd,
        limit: Duration::from_secs(worker.timeout_s as u64),
        workspace,
        toolset: worker.toolset.clone(),
        role_value: worker.role.clone(),
        role,
        permissions: worker.permissions.clone(),
        tools_wired: !worker.toolset.is_null(),
        workers_in: Value::Null,
        decision_chain,
        team: None,
        usage_limits: Some(limits.clone()),
    };
    let run_id = delegation_run_id(&ctx.run_id, worker_name);
    let registration = runtime
        .runs
        .start(
            silk_runtime::RunSpec::new(run_id.clone())
                .agent(worker_name.to_string())
                .child_of(ctx.control.clone(), worker_label.clone()),
        )
        .map_err(|error| worker_start_error(&worker_label, error))?;
    let run_control = registration.control().clone();
    let memory: SharedMemory = Arc::new(Mutex::new(Memory::default()));
    let branch = {
        let mut held = lock_memory(&memory);
        held.run = Some(run_id.clone());
        let branch = lock_memory(&held.talk).current().clone();
        branch
    };
    let sink = Arc::new(WorkerLive::new(worker_name.to_string(), live));
    sink.emit("status", format!("Working in {cwd_text}"));
    let job = AcpJob {
        runtime: runtime.clone(),
        order,
        memory: memory.clone(),
        run_id,
        branch,
        worker_engines: None,
    };
    let sink_dyn: Arc<dyn DetachedLive> = sink.clone();
    // Declared before the pinned run so that if this future is dropped
    // (cancelled, timed out or its bridge closed), the run is cut and any
    // connection it left in memory is closed after the run future drops.
    let mut cleanup = CloseOnDrop { memory: memory.clone(), run_control: run_control.clone(), armed: true };
    let mut running = std::pin::pin!(job.run(registration, sink_dyn));
    // The run control is a child of the delegating run's: a stop or interrupt
    // above reaches this run through the registry, so no separate watch of the
    // parent's stop is needed here.
    running.as_mut().await;
    // The fresh session's process, connection and tool-server port end here.
    cleanup.armed = false;
    close_memory(&memory).await;
    drop(memory);

    let Some(outcome) = sink.outcome() else {
        return Err(format!("'{worker_label}' ended without a result"));
    };
    match outcome {
        DetachedOutcome::Complete { outputs, displays, .. } => {
            let text = outputs.get(RESPONSE_PORT).and_then(Value::as_str).unwrap_or_default().to_string();
            if text.trim().is_empty() {
                let line = displays
                    .iter()
                    .rev()
                    .find(|(name, _)| name == STATUS_CONTROL)
                    .and_then(|(_, value)| value.as_str())
                    .unwrap_or("nothing was said");
                Ok(format!("'{worker_label}' answered nothing: {line}"))
            } else {
                Ok(text)
            }
        }
        DetachedOutcome::Failed { message } => Err(format!("'{worker_label}' failed: {message}")),
    }
}

/// Cuts a delegated ACP run and closes its connection when a cancelled
/// delegation future is dropped. A spawned cleanup task waits for the child's
/// shutdown; the run future itself is dropped first (it is declared after this
/// guard), so a connection left in memory is seen and closed here.
struct CloseOnDrop {
    memory: SharedMemory,
    run_control: silk_core::RunControl,
    armed: bool,
}

impl Drop for CloseOnDrop {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.run_control.request_stop(true);
        let memory = self.memory.clone();
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            let connection = lock_memory(&memory).connection.take();
            drop(connection);
            return;
        };
        handle.spawn(async move {
            close_memory(&memory).await;
        });
    }
}

/// The host-visible stream of one delegated ACP worker: events are folded into
/// `worker.event` records on the lead's stream, and the run's ending is kept
/// for the delegation caller.
struct WorkerLive {
    worker: String,
    lead: Option<Arc<dyn DetachedLive>>,
    outcome: Mutex<Option<DetachedOutcome>>,
}

impl WorkerLive {
    fn new(worker: String, lead: Option<Arc<dyn DetachedLive>>) -> Self {
        WorkerLive { worker, lead, outcome: Mutex::new(None) }
    }

    fn emit(&self, event_type: &str, digest: String) {
        if let Some(lead) = &self.lead {
            lead.stream(
                EVENTS_PORT,
                json!({
                    "type": "worker.event",
                    "worker": self.worker,
                    "event_type": event_type,
                    "digest": digest,
                }),
            );
        }
    }

    fn outcome(&self) -> Option<DetachedOutcome> {
        lock(&self.outcome).clone()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

fn digest_of_event(event: &Value) -> String {
    let kind = event.get("type").and_then(Value::as_str).unwrap_or("event");
    let body = event.get("body").cloned().unwrap_or(Value::Null);
    match kind {
        "tool.call" | "tool.result" | "tool.denied" => {
            body.get("tool_name").and_then(Value::as_str).unwrap_or(kind).to_string()
        }
        "delta" | "text" => {
            let chars = body
                .get("delta")
                .or_else(|| body.get("text"))
                .and_then(Value::as_str)
                .map(|text| text.chars().count())
                .unwrap_or(0);
            format!("{chars} chars")
        }
        other => other.to_string(),
    }
}

impl DetachedLive for WorkerLive {
    fn display(&self, name: &str, value: Value) -> bool {
        if name == STATUS_CONTROL {
            if let Some(text) = value.as_str() {
                self.emit("status", text.to_string());
            }
        }
        true
    }

    fn stream(&self, port: &str, value: Value) -> bool {
        if port == EVENTS_PORT {
            let kind = value.get("type").and_then(Value::as_str).unwrap_or("event").to_string();
            self.emit(&kind, digest_of_event(&value));
        }
        true
    }

    fn progress(&self, _percent: f64, _message: Option<&str>) -> bool {
        true
    }

    fn pulse(&self, _port: &str, _value: Value) -> bool {
        true
    }

    fn finish(&self, outcome: DetachedOutcome) -> bool {
        let mut held = lock(&self.outcome);
        if held.is_some() {
            return false;
        }
        if let DetachedOutcome::Complete { displays, .. } = &outcome {
            for (name, value) in displays {
                if name == STATUS_CONTROL {
                    if let Some(text) = value.as_str() {
                        self.emit("status", text.to_string());
                    }
                }
            }
        }
        *held = Some(outcome);
        true
    }
}
