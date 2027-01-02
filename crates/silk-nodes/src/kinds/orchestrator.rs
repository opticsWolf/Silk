// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.orchestrator` (§15.1 row 2): `SilkOrchestratorNode`, form **R**.
//!
//! An orchestrator *is* a [`silk.agent`](super::agent): same model, toolset, role
//! and exec chaining, and the same loop. The only addition is a `workers` input (a
//! chain of Silk Worker nodes) whose specs become three tools mounted on the
//! agent's box right before a run:
//!
//! | tool | what it does |
//! |---|---|
//! | `list_workers` | the roster, as the model reads it: name, speciality, model |
//! | `delegate` | one sub-task to the named worker; its answer comes back as the result text |
//! | `delegate_parallel` | several, at once, each its own registered run |
//!
//! From then on the ordinary loop drives everything: the model plans, and calls
//! `delegate` when a sub-task belongs to a specialist.
//!
//! ## Why the tools go on the toolset
//!
//! Because that is where the hooks, the approval floor and the role gate already
//! are. A delegation inherits the toolset's `wrap_tool_execute`, shows on its
//! `tool_events`, and a role that does not permit `delegate` blocks delegation by
//! design rather than by a second check. The floor is
//! [`Floor::Mutating`](silk_core::toolbox::Floor), because a delegation starts
//! work, and the risk is low, so by default one confirmation per project lets it
//! run without a question; each tool the worker uses passes its own gate.
//!
//! ## The three guards (D54, D55, D26)
//!
//! * **Depth.** `max_depth` is the seed (2, so an orchestrator's worker may itself
//!   delegate once), clamped to 1..=8. A child run's own delegation tools are
//!   mounted at `depth - 1`, and 1 is the floor: a depth of zero would disable
//!   delegation on the one node whose purpose is delegating.
//! * **Cycles.** A child never receives a roster entry for itself, and a run whose
//!   control label is the worker it is about to delegate to refuses: a true cycle
//!   is refused at any depth.
//! * **One budget.** The orchestrator's caps are the fan-out's ceiling: children
//!   nest inside it (`UsageLimits::nested`), so a cap the orchestrator counted into
//!   separately would not be a cap on the fan-out at all.
//!
//! ## A fan-out you can watch, and stop
//!
//! Two things D54 says a fan-out must not lose. **Stopping:** a child runs under
//! `RunControl::child` of the delegating run, so the orchestrator's Stop reaches
//! every worker below it, softly or by force, and `@worker message` steers one.
//! **Watching:** each worker event is re-emitted as a `worker` event on the
//! orchestrator's own `events` port, tagged with the worker's name — the stream is
//! previews, never truth (R1), so a worker's deltas are summarised to a digest
//! rather than replayed.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{json, Value};
use silk_core::toolbox::{Floor, FnTool, Risk, Tool};
use silk_core::{AgentEngine, DecisionScope, RoleSpec, UsageLimits};
use silk_runtime::{RunSpec, SilkRuntime};
use silk_wire::StreamEvent;

use crate::kernel::{
    clean_title, ActionOutcome, ComputeOutcome, DetachedLive, NodeError, Outputs, PortValues, SilkCx,
    SilkKernel,
};
use crate::ports;
use crate::registry::KindEntry;
use crate::workspace;

use super::acp_team::{self, AcpWorker};
use super::acp_tools::RunLender;
use super::agent::{self, AgentKernel};
use super::hook_catalog;
use super::model_wire;
use super::mount::{self, Mounted};
use super::parse_declaration;
use crate::workspace::Workspace;

/// The kind's declaration (`declarations/silk.orchestrator.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.orchestrator.json");

/// How deep delegation may nest when nothing is wired (Python's
/// `DEFAULT_MAX_DEPTH`), and the declaration's own default.
pub const DEFAULT_MAX_DEPTH: i64 = 2;
/// The narrowest depth a run may have: delegate, do not be a passthrough.
pub const MIN_DEPTH: i64 = 1;
/// The widest depth the control offers.
pub const MAX_DEPTH: i64 = 8;

/// The roster, as the model reads it.
pub const LIST_WORKERS: &str = "list_workers";
/// One sub-task, to one named worker.
pub const DELEGATE: &str = "delegate";
/// Several sub-tasks, at once.
pub const DELEGATE_PARALLEL: &str = "delegate_parallel";

/// Every tool this kind mounts.
pub const DELEGATION_TOOLS: &[&str] = &[LIST_WORKERS, DELEGATE, DELEGATE_PARALLEL];

/// What the model is told about delegation, composed into its system prompt.
pub const DELEGATION_NOTE: &str = "You can delegate self-contained sub-tasks to the workers on your \
roster. Call `list_workers` to see them, `delegate` with a worker's name and a task to hand one over, \
and `delegate_parallel` for several at once. A delegated task must stand on its own: the worker does \
not see this conversation, only what you write in the task.";

/// `silk.orchestrator`'s registry entry.
pub const ENTRY: KindEntry =
    KindEntry { id: "silk.orchestrator", declaration: DECLARATION, make: new_kernel };

/// A new `silk.orchestrator` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(OrchestratorKernel::new())
}

/// How long one delegation may take. A worker's own rounds and tool limits end
/// it, and so does Stop; this only replaces the general tool limit of five
/// minutes, which cut a worker that was still working or waiting for an answer.
pub const DELEGATE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(24 * 3600);

/// One roster entry, as `silk.worker` writes it on `silk_workers`.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkerSpec {
    /// What the model addresses it by.
    pub name: String,
    /// The Worker node's display title, cleaned; relay labels prefer it and
    /// fall back to `name`.
    pub title: Option<String>,
    /// Its speciality, advertised through `list_workers`.
    pub description: String,
    /// A `silk_role` value.
    pub role: Value,
    /// A `model_handle` value.
    pub model: Value,
    /// A `silk_toolset` value; `None` is pure chat.
    pub toolset: Option<Value>,
    /// Set when this roster entry is a coding agent, not a model.
    pub acp: Option<AcpWorker>,
}

impl WorkerSpec {
    /// The label a relay chain uses for this worker: its title when the host
    /// gave one, else its name. Display only, never used to find the worker.
    pub fn relay_label(&self) -> String {
        self.title.clone().filter(|title| !title.is_empty()).unwrap_or_else(|| self.name.clone())
    }

    /// The model a worker generates with, when its handle names one.
    pub fn handle(&self) -> Option<silk_models::ModelHandle> {
        if self.acp.is_some() {
            return None;
        }
        model_wire::from_value(&self.model)
    }

    /// `researcher — researches the web (gguf:qwen3-8b)`.
    pub fn describe(&self) -> String {
        if let Some(acp) = &self.acp {
            return acp.describe();
        }
        let model = self.handle().map(|handle| handle.label()).unwrap_or_else(|| "no model".to_string());
        let speciality = self.description.trim();
        if speciality.is_empty() {
            format!("{} ({model})", self.name)
        } else {
            format!("{} — {speciality} ({model})", self.name)
        }
    }

    /// The `RoleSpec` this worker runs under.
    pub fn role_spec(&self) -> RoleSpec {
        if let Some(acp) = &self.acp {
            let mut role = acp.role_spec();
            if role.name.trim().is_empty() {
                role.name = self.name.clone();
            }
            return role;
        }
        let mut role = agent::role_spec(Some(&self.role));
        if role.name.trim().is_empty() {
            role.name = self.name.clone();
        }
        role
    }
}

/// The delegation depth this run may nest to: the port, else the control's
/// default, clamped to [`MIN_DEPTH`]..=[`MAX_DEPTH`].
///
/// Clamped rather than refused, as Python did: a depth of zero would disable
/// delegation on a node whose whole purpose is delegating, which is a confusing
/// way to answer a typo upstream.
pub fn delegation_depth(inputs: &PortValues) -> usize {
    match inputs.get("max_depth") {
        None | Some(Value::Null) => DEFAULT_MAX_DEPTH as usize,
        Some(value) => {
            let raw = match value {
                Value::Number(number) => number.as_i64().or_else(|| number.as_f64().map(|n| n as i64)),
                Value::String(text) => text.trim().parse::<i64>().ok(),
                Value::Bool(flag) => Some(i64::from(*flag)),
                _ => None,
            };
            // A value that is not a number is the default, not zero: a typo
            // upstream must not silently turn delegation off.
            raw.unwrap_or(DEFAULT_MAX_DEPTH).clamp(MIN_DEPTH, MAX_DEPTH) as usize
        }
    }
}

/// The roster on `workers`, validated.
///
/// A worker with no name or no usable model is refused here, by name, rather
/// than mounted as a tool that fails when the model finally calls it: the
/// person wiring the graph is the one who can fix it.
pub fn workers_of(inputs: &PortValues) -> Result<Vec<WorkerSpec>, NodeError> {
    workers_of_value(&inputs.get("workers").cloned().unwrap_or(Value::Null))
}

/// The roster on *value*, validated. Accepts model workers and coding-agent
/// workers (`kind: "acp"`).
pub fn workers_of_value(value: &Value) -> Result<Vec<WorkerSpec>, NodeError> {
    ports::validate("silk_workers", value)?;
    if value.is_null() {
        return Ok(Vec::new());
    }
    let rows = value.as_array().cloned().unwrap_or_default();
    let mut out: Vec<WorkerSpec> = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let name = row.get("name").and_then(Value::as_str).unwrap_or_default().trim().to_string();
        if name.is_empty() {
            return Err(NodeError::new(format!(
                "the worker at [{index}] on `workers` has no name; give it one on its Silk Worker node, \
                 so this orchestrator's model can address it"
            )));
        }
        if row.get("kind").and_then(Value::as_str) == Some(super::acp_worker::ACP_KIND) {
            let acp = AcpWorker::from_value(row).map_err(|message| {
                NodeError::new(format!(
                    "'{name}' on `workers` is not a usable coding-agent worker: {message}"
                ))
            })?;
            out.push(WorkerSpec {
                name,
                title: acp.title.clone(),
                description: acp.description.clone(),
                role: acp.role.clone(),
                model: Value::Null,
                toolset: if acp.toolset.is_null() { None } else { Some(acp.toolset.clone()) },
                acp: Some(acp),
            });
            continue;
        }
        let model = row.get("model").cloned().unwrap_or(Value::Null);
        if model_wire::from_value(&model).is_none() {
            return Err(NodeError::new(format!(
                "'{name}' on `workers` has no model this run could generate with; wire a GGUF Loader or a \
                 Model node into that Silk Worker"
            )));
        }
        out.push(WorkerSpec {
            name,
            title: row.get("title").and_then(Value::as_str).and_then(clean_title),
            description: row.get("description").and_then(Value::as_str).unwrap_or_default().to_string(),
            role: row.get("role").cloned().unwrap_or(Value::Null),
            model,
            toolset: row.get("toolset").filter(|value| !value.is_null()).cloned(),
            acp: None,
        });
    }
    Ok(out)
}

/// The kernel: an agent, plus the roster it may delegate to.
#[derive(Default)]
pub struct OrchestratorKernel {
    agent: AgentKernel,
    /// A test's engine seam for workers; `None` is the runtime's model registry.
    worker_engines: Option<agent::EngineFactory>,
}

impl std::fmt::Debug for OrchestratorKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OrchestratorKernel").field("agent", &self.agent).finish_non_exhaustive()
    }
}

impl OrchestratorKernel {
    /// A kernel with a fresh conversation and no roster.
    pub fn new() -> Self {
        Self { agent: AgentKernel::new(), worker_engines: None }
    }

    /// This kernel with *factory* where the runtime's model registry would be:
    /// the seam a test drives the whole loop through (§15.3's proof).
    #[must_use]
    pub fn with_engine_factory(mut self, factory: agent::EngineFactory) -> Self {
        self.agent = self.agent.with_engine_factory(factory);
        self
    }

    /// This kernel with *factory* resolving the workers' models too; `None`
    /// (the production default) resolves them through the runtime.
    #[must_use]
    pub fn with_worker_engine_factory(mut self, factory: agent::EngineFactory) -> Self {
        self.worker_engines = Some(factory);
        self
    }

    /// The agent half, for a test that wants to check it.
    pub fn agent(&self) -> &AgentKernel {
        &self.agent
    }

    /// The agent half, mutably: the engine seam a test injects lives there.
    pub fn agent_mut(&mut self) -> &mut AgentKernel {
        &mut self.agent
    }

    /// Mount the delegation tools for *inputs* before the run starts.
    ///
    /// Mounting is idempotent — the tools are replaced, never appended twice — so
    /// a second evaluation with a new roster refreshes what the model sees.
    fn mount(&mut self, inputs: &PortValues, cx: &SilkCx<'_>) -> Result<(), NodeError> {
        let workers = workers_of(inputs)?;
        let depth = delegation_depth(inputs);
        self.agent.set_mounts(Vec::new());
        if workers.is_empty() {
            // Python warned and ran as a plain agent: workers are opt-in.
            self.agent.set_extra_instruction("");
            self.agent.clear_shared_limits();
            return Ok(());
        }
        let caps = {
            // The same refusal the agent's own `prepare` makes, but here it only
            // decides the shared ceiling: an unreadable budget is the agent's to
            // report in one sentence, and it will.
            super::worker::parse_budget(inputs.get("budget").cloned().unwrap_or(Value::Null)).ok().flatten()
        };
        let limits = Arc::new(match &caps {
            Some(caps) => UsageLimits::new(caps.clone()),
            None => UsageLimits::unlimited(),
        });
        let lead_workspace =
            acp_team::effective_workspace_from_inputs(inputs, None).map_err(NodeError::new)?;
        self.agent.set_shared_limits(limits.clone());
        self.agent.set_extra_instruction(DELEGATION_NOTE);
        self.agent.set_mounts(delegation_tools_with_engines(
            cx.runtime_arc().cloned(),
            workers,
            depth,
            limits,
            cx.detached_live(),
            self.worker_engines.clone(),
            lead_workspace,
            None,
        ));
        Ok(())
    }
}

impl SilkKernel for OrchestratorKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        self.mount(inputs, cx)?;
        self.agent.run_sync(inputs, cx)
    }

    fn compute_or_detach(
        &mut self,
        inputs: &PortValues,
        cx: &mut SilkCx<'_>,
    ) -> Result<ComputeOutcome, NodeError> {
        self.mount(inputs, cx)?;
        if cx.detached_live().is_some() {
            self.agent.run_detached(inputs, cx)
        } else {
            self.agent.run_sync(inputs, cx).map(ComputeOutcome::Done)
        }
    }

    fn on_pulse(
        &mut self,
        port: &str,
        payload: &Value,
        cx: &mut SilkCx<'_>,
    ) -> Result<ActionOutcome, NodeError> {
        self.agent.on_pulse(port, payload, cx)
    }

    fn on_action(&mut self, action: &str, cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        self.agent.on_action(action, cx)
    }

    fn cancel_detached(&mut self, token: &str, cx: &mut SilkCx<'_>) {
        self.agent.cancel_detached(token, cx);
    }

    fn get_state(&self) -> Value {
        self.agent.get_state()
    }

    fn set_state(&mut self, state: &Value) {
        self.agent.set_state(state);
    }
}

/// The three tools this kind mounts, over *workers* at *depth*.
///
/// *runtime* is `None` under `silk-cli` with no runtime and in a unit test: the
/// tools are still mounted — the roster is visible, the schema is what the model
/// sees — and a `delegate` call answers with the sentence that says what a fan-out
/// needs, rather than vanishing from the schema and leaving the model to guess.
pub fn delegation_tools(
    runtime: Option<Arc<SilkRuntime>>,
    workers: Vec<WorkerSpec>,
    depth: usize,
    limits: Arc<UsageLimits>,
    live: Option<Arc<dyn DetachedLive>>,
) -> Vec<Arc<dyn Tool>> {
    delegation_tools_with_engines(runtime, workers, depth, limits, live, None, None, None)
}

/// The delegation tools a coding-agent lead mounts on its MCP toolbox. They
/// read the current run's live stream and usage ceiling from *lead_run* on every
/// call, so a kept session serves each run with that run's own budget and stream.
#[allow(clippy::too_many_arguments)]
pub(crate) fn delegation_tools_for_lead(
    runtime: Option<Arc<SilkRuntime>>,
    workers: Vec<WorkerSpec>,
    depth: usize,
    limits: Arc<UsageLimits>,
    live: Option<Arc<dyn DetachedLive>>,
    engines: Option<agent::EngineFactory>,
    workspace: Option<Workspace>,
    lead_run: RunLender,
) -> Vec<Arc<dyn Tool>> {
    delegation_tools_with_engines(runtime, workers, depth, limits, live, engines, workspace, Some(lead_run))
}

#[allow(clippy::too_many_arguments)]
fn delegation_tools_with_engines(
    runtime: Option<Arc<SilkRuntime>>,
    workers: Vec<WorkerSpec>,
    depth: usize,
    limits: Arc<UsageLimits>,
    live: Option<Arc<dyn DetachedLive>>,
    engines: Option<agent::EngineFactory>,
    workspace: Option<Workspace>,
    lead_run: Option<RunLender>,
) -> Vec<Arc<dyn Tool>> {
    let roster = Arc::new(workers);
    let mut tools: Vec<Arc<dyn Tool>> = Vec::with_capacity(DELEGATION_TOOLS.len());

    let listed = Arc::clone(&roster);
    tools.push(
        FnTool::new(
            LIST_WORKERS,
            "List the worker agents this orchestrator can delegate to: their names, what they are good \
             at, and the model each runs.",
            json!({"type": "object", "properties": {}, "additionalProperties": false}),
            move |_args, _ctx| {
                let listed = Arc::clone(&listed);
                async move { Ok(list_roster(&listed)) }
            },
        )
        .arc(),
    );

    let one = Arc::clone(&roster);
    let one_runtime = runtime.clone();
    let one_limits = Arc::clone(&limits);
    let one_live = live.clone();
    let one_engines = engines.clone();
    let one_workspace = workspace.clone();
    let one_lender = lead_run.clone();
    tools.push(
        FnTool::new(
            DELEGATE,
            "Hand one self-contained sub-task to a worker agent and return its answer. The worker does \
             not see this conversation: write everything it needs into the task.",
            json!({
                "type": "object",
                "properties": {
                    "worker": {"type": "string", "description": "The worker's name, from `list_workers`."},
                    "task": {"type": "string", "description": "The whole sub-task, standing on its own."},
                },
                "required": ["worker", "task"],
                "additionalProperties": false,
            }),
            move |args, ctx| {
                let workers = Arc::clone(&one);
                let runtime = one_runtime.clone();
                let base_limits = Arc::clone(&one_limits);
                let base_live = one_live.clone();
                let engines = one_engines.clone();
                let workspace = one_workspace.clone();
                let lender = one_lender.clone();
                async move {
                    let (worker, task) = one_task(&workers, &Value::Object(args))?;
                    let limits = lender
                        .as_ref()
                        .and_then(RunLender::limits)
                        .unwrap_or_else(|| Arc::clone(&base_limits));
                    let live = lender.as_ref().and_then(RunLender::live).or_else(|| base_live.clone());
                    match runtime {
                        Some(runtime) => {
                            let scope = ChildScope {
                                runtime: &runtime,
                                workers: &workers,
                                depth,
                                limits,
                                live,
                                engines,
                                workspace,
                            };
                            run_child(scope, &ctx, &worker, &task).await
                        }
                        None => Ok(no_runtime(&worker)),
                    }
                }
            },
        )
        .floor(Floor::Mutating)
        .risk(Risk::Low)
        .sequential()
        .timeout(DELEGATE_TIMEOUT)
        .arc(),
    );

    let many = Arc::clone(&roster);
    let many_runtime = runtime;
    let many_limits = Arc::clone(&limits);
    let many_live = live;
    let many_engines = engines;
    let many_workspace = workspace;
    let many_lender = lead_run;
    tools.push(
        FnTool::new(
            DELEGATE_PARALLEL,
            "Hand several self-contained sub-tasks to worker agents at once and return every answer, in \
             the order asked. Use it when the sub-tasks do not depend on each other.",
            json!({
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "description": "One entry per sub-task.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "worker": {"type": "string", "description": "The worker's name."},
                                "task": {"type": "string", "description": "That worker's whole sub-task."},
                            },
                            "required": ["worker", "task"],
                            "additionalProperties": false,
                        },
                    },
                },
                "required": ["tasks"],
                "additionalProperties": false,
            }),
            move |args, ctx| {
                let workers = Arc::clone(&many);
                let runtime = many_runtime.clone();
                let base_limits = Arc::clone(&many_limits);
                let base_live = many_live.clone();
                let engines = many_engines.clone();
                let workspace = many_workspace.clone();
                let lender = many_lender.clone();
                async move {
                    let Some(rows) = args.get("tasks").and_then(Value::as_array) else {
                        return Err(
                            "`delegate_parallel` needs a `tasks` list of {worker, task} entries".into()
                        );
                    };
                    let mut asked: Vec<(String, String)> = Vec::with_capacity(rows.len());
                    for row in rows {
                        let (worker, task) = one_task(&workers, row)?;
                        asked.push((worker, task));
                    }
                    if asked.is_empty() {
                        return Err("`delegate_parallel` was asked for no sub-tasks".into());
                    }
                    let Some(runtime) = runtime else {
                        let names: Vec<String> = asked.iter().map(|(worker, _)| worker.clone()).collect();
                        return Ok(format!(
                            "Delegation needs Silk's runtime: {names:?} were not run. Start Silk with its \
                             runtime, or answer the sub-tasks here."
                        ));
                    };
                    let limits = lender
                        .as_ref()
                        .and_then(RunLender::limits)
                        .unwrap_or_else(|| Arc::clone(&base_limits));
                    let live = lender.as_ref().and_then(RunLender::live).or_else(|| base_live.clone());
                    // Each child is its own registered run, spawned together so
                    // they overlap: a fan-out is not a queue. A JoinSet aborts
                    // every child still running when this call is dropped
                    // (cancelled, timed out or its bridge closed).
                    let mut tasks = tokio::task::JoinSet::new();
                    let mut task_indexes: HashMap<tokio::task::Id, usize> = HashMap::new();
                    for (index, (worker, task)) in asked.iter().enumerate() {
                        let runtime = runtime.clone();
                        let workers = Arc::clone(&workers);
                        let limits = Arc::clone(&limits);
                        let live = live.clone();
                        let engines = engines.clone();
                        let workspace = workspace.clone();
                        let decisions = ctx.decisions.clone();
                        let control = ctx.control.clone();
                        let run_id = ctx.run_id.clone();
                        let (worker, task) = (worker.clone(), task.clone());
                        let handle = tasks.spawn(async move {
                            let ctx = silk_core::toolbox::ToolCtx {
                                call_id: String::new(),
                                run_id,
                                control,
                                signals: Default::default(),
                                decisions,
                            };
                            let scope = ChildScope {
                                runtime: &runtime,
                                workers: &workers,
                                depth,
                                limits,
                                live,
                                engines,
                                workspace,
                            };
                            (index, run_child(scope, &ctx, &worker, &task).await)
                        });
                        task_indexes.insert(handle.id(), index);
                    }
                    let mut answers: Vec<Option<String>> = vec![None; asked.len()];
                    while let Some(joined) = tasks.join_next_with_id().await {
                        match joined {
                            Ok((id, (index, answer))) => {
                                task_indexes.remove(&id);
                                answers[index] = Some(match answer {
                                    Ok(answer) => format!("{}:\n{answer}", asked[index].0),
                                    Err(message) => {
                                        format!("{}:\n{} failed: {message}", asked[index].0, asked[index].0)
                                    }
                                });
                            }
                            Err(error) => {
                                // One worker that panicked or was cut is only its
                                // own failed answer; the others finish and keep
                                // theirs, in the order asked.
                                let index = task_indexes.remove(&error.id());
                                let Some(index) = index else {
                                    return Err(format!("a delegated worker was cut: {error}"));
                                };
                                let worker = &asked[index].0;
                                answers[index] = Some(format!("{worker}:\n{worker} was cut: {error}"));
                            }
                        }
                    }
                    let answers: Vec<String> =
                        answers.into_iter().map(|answer| answer.unwrap_or_default()).collect();
                    Ok(answers.join("\n\n"))
                }
            },
        )
        .floor(Floor::Mutating)
        .risk(Risk::Low)
        .sequential()
        .timeout(DELEGATE_TIMEOUT)
        .arc(),
    );

    tools
}

/// The roster as the model reads it.
fn list_roster(workers: &[WorkerSpec]) -> String {
    if workers.is_empty() {
        return "No workers are on this orchestrator's roster.".to_string();
    }
    let mut out = String::from("Workers you can delegate to:\n");
    for worker in workers {
        out.push_str(&format!("- {}\n", worker.describe()));
    }
    out
}

/// One `{worker, task}` entry, validated against the roster.
fn one_task(workers: &[WorkerSpec], args: &Value) -> Result<(String, String), String> {
    let worker = args.get("worker").and_then(Value::as_str).unwrap_or_default().trim().to_string();
    let task = args.get("task").and_then(Value::as_str).unwrap_or_default().trim().to_string();
    if worker.is_empty() || task.is_empty() {
        return Err("a delegation needs a `worker` and a `task`".to_string());
    }
    if !workers.iter().any(|spec| spec.name == worker) {
        let names: Vec<&str> = workers.iter().map(|spec| spec.name.as_str()).collect();
        return Err(format!(
            "no worker named '{worker}' is on this roster; the roster is {names:?}. Call `list_workers` to \
             see what each one is for."
        ));
    }
    Ok((worker, task))
}

/// What a `delegate` answers when the process has no runtime to start a run on.
fn no_runtime(worker: &str) -> String {
    format!(
        "Delegation needs Silk's runtime: '{worker}' was not run. Start Silk with its runtime, or answer the \
         sub-task here."
    )
}

/// What a delegating run hands every child it starts: the runtime to start it
/// on, the roster it delegates from, its remaining depth, the usage limits it
/// nests under and the live stream its events go to.
struct ChildScope<'a> {
    runtime: &'a Arc<SilkRuntime>,
    workers: &'a Arc<Vec<WorkerSpec>>,
    depth: usize,
    limits: Arc<UsageLimits>,
    live: Option<Arc<dyn DetachedLive>>,
    engines: Option<agent::EngineFactory>,
    workspace: Option<Workspace>,
}

/// Run one child agent to completion and hand its answer back.
///
/// The child is a **registered run** of its own — so it shows in the status panel,
/// a teardown force-stops it, and its events are attributable — under a
/// [`RunControl::child`] of the delegating run, so a stop reaches it and
/// `@worker message` steers it alone.
async fn run_child(
    scope: ChildScope<'_>,
    ctx: &silk_core::toolbox::ToolCtx,
    worker_name: &str,
    task: &str,
) -> Result<String, String> {
    let ChildScope { runtime, workers, depth, limits, live, engines, workspace } = scope;
    if depth <= MIN_DEPTH as usize {
        return Err(format!(
            "'{worker_name}' may not delegate further: this run is at the bottom of its {DEFAULT_MAX_DEPTH}-\
             step budget. Raise the Orchestrator's `max_depth`, or answer the sub-task here."
        ));
    }
    if ctx.control.label() == worker_name {
        return Err(format!(
            "'{worker_name}' cannot delegate to itself: a worker's roster never contains the worker, so this \
             would be a cycle."
        ));
    }
    let spec = workers
        .iter()
        .find(|spec| spec.name == worker_name)
        .ok_or_else(|| format!("no worker named '{worker_name}' is on this roster"))?;
    let worker_label = spec.relay_label();
    if let Some(acp) = &spec.acp {
        return acp_team::run_delegated(runtime, acp, worker_name, task, ctx, workspace, live, limits).await;
    }
    let mut role = spec.role_spec();
    let handle = spec.handle().ok_or_else(|| format!("'{worker_name}' has no model to generate with"))?;
    let toolset = spec.toolset.clone().unwrap_or(Value::Null);
    if !toolset.is_null() {
        ports::validate("silk_toolset", &toolset).map_err(|error| error.message)?;
    }
    let mut plan = mount::ToolMount::from_toolset(&toolset);
    plan = plan.resolve(None)?;
    // A child's code mutations name its own run (`ctx.run_id`) as their session.
    plan = plan.with_session(ctx.run_id.to_string());
    // The cycle guard, in the roster: a child never receives itself, and a child
    // at depth-1 mounts no delegation tools at all. They go on before MCP so an
    // MCP name cannot replace one of them.
    let below: Vec<WorkerSpec> = workers.iter().filter(|spec| spec.name != worker_name).cloned().collect();
    if depth > MIN_DEPTH as usize + 1 && !below.is_empty() {
        let nested_limits = Arc::new(UsageLimits::nested(Arc::clone(&limits), Default::default()));
        for tool in delegation_tools_with_engines(
            Some(runtime.clone()),
            below,
            depth - 1,
            nested_limits,
            live.clone(),
            engines.clone(),
            plan.workspace.clone(),
            None,
        ) {
            plan = plan.with_extra(tool);
        }
    }
    let Mounted { toolbox: boxed, mcp_tools, mcp_notes } = mount::mount(Some(runtime), &plan).await;
    mount::apply_mounted_role(&mut role, &mcp_tools);
    let mcp_wired = plan.mcp.enabled().next().is_some();
    let workspace = plan.workspace.clone();
    if let Some(live) = &live {
        if mcp_wired {
            let note = mount::mcp_count_note(mcp_tools.len());
            live.stream(
                agent::EVENTS_PORT,
                json!({
                    "type": "worker.event",
                    "worker": worker_name,
                    "event_type": "status",
                    "digest": note,
                }),
            );
            for note in &mcp_notes {
                live.stream(
                    agent::EVENTS_PORT,
                    json!({
                        "type": "worker.event",
                        "worker": worker_name,
                        "event_type": "status",
                        "digest": note,
                    }),
                );
            }
        }
    }
    let session = format!("{}-child", ctx.run_id);
    let engine: Box<dyn AgentEngine> = match engines {
        Some(factory) => factory(&handle, &session, &role.instructions)
            .map_err(|message| format!("'{worker_name}'s model did not resolve: {message}"))?,
        None => match runtime.models.engine(&handle, &session, &role.instructions).await {
            Ok(engine) => Box::new(engine),
            Err(message) => return Err(format!("'{worker_name}'s model did not resolve: {message}")),
        },
    };
    let mut lp = silk_core::AgentLoop::new(engine)
        .role(role.clone())
        .limits(Arc::new(UsageLimits::nested(Arc::clone(&limits), Default::default())));
    if role.max_rounds.is_some() {
        lp = lp.max_rounds(role.max_rounds.unwrap_or(silk_core::DEFAULT_MAX_ROUNDS));
    }
    if !boxed.names().is_empty() {
        lp = lp.tools(Arc::new(boxed));
    }
    lp = lp.hooks(hook_catalog::chain(spec.toolset.as_ref(), Some(&spec.role)));
    // The relay chain carries the delegating run's names and adds this worker's
    // display label (its Worker node title, else its name).
    lp =
        lp.decisions(if live.is_some() { ctx.decisions.child(&worker_label) } else { DecisionScope::none() });
    // A worker's run id is unique to its team: two orchestrators delegating to
    // the same worker run side by side, while a second concurrent delegation
    // to the same worker on one team is refused as still running.
    let run_id = acp_team::delegation_run_id(&ctx.run_id, worker_name);
    let registration = runtime
        .runs
        .start(
            RunSpec::new(run_id.clone())
                .agent(worker_name.to_string())
                .child_of(ctx.control.clone(), worker_label.clone()),
        )
        .map_err(|error| acp_team::worker_start_error(&worker_label, error))?;
    let run_control = registration.control().clone();
    lp = lp.ids(silk_core::agent_loop::RunIds {
        run_id: run_id.clone(),
        agent: worker_name.to_string(),
        agent_id: session.clone(),
        worker: Some(worker_name.to_string()),
    });
    let turn = match &workspace {
        Some(workspace) => {
            let waiting_live = live.clone();
            let stop_wait = {
                let run_control = run_control.clone();
                async move {
                    run_control.stopped().await;
                }
            };
            match workspace::take_turn(
                workspace,
                worker_name,
                Some(&run_control),
                Some(&ctx.control),
                |line| {
                    if let Some(live) = &waiting_live {
                        live.display(agent::STATUS_CONTROL, json!(line));
                    }
                },
                stop_wait,
            )
            .await
            {
                Ok(turn) => Some(turn),
                Err(error) => {
                    drop(registration);
                    return Err(error.to_string());
                }
            }
        }
        None => None,
    };
    // The turn lives inside the child's own task, so it is released only when
    // the child has really ended — including when this waiting future is
    // dropped and the task is aborted.
    let hold: Box<dyn Send> = match turn {
        Some(turn) => Box::new(turn),
        None => Box::new(()),
    };
    let (task_handle, mut events) = registration.spawn_holding(lp, silk_core::RunInput::text(task), hold);
    while let Some(event) = events.recv().await {
        // D54: a worker's event is attributable — the `worker` half of the
        // identity pair whose top-level half is the orchestrator's own.
        if let Some(live) = &live {
            live.stream(
                agent::EVENTS_PORT,
                json!({
                    "type": "worker.event",
                    "worker": worker_name,
                    "event_type": event.kind(),
                    "digest": digest_of(&event.event),
                }),
            );
        }
    }
    match task_handle.wait().await {
        Ok((_lp, outcome)) => {
            let text = outcome.text();
            if text.is_empty() {
                Ok(format!("'{worker_name}' answered nothing: {}", agent::describe(&outcome)))
            } else {
                Ok(text.to_string())
            }
        }
        Err(error) => Err(format!("'{worker_name}' failed: {error}")),
    }
}

/// A short, content-light description of one worker event (Python's
/// `_event_digest`): the stream is previews, never truth (R1), and a worker's full
/// deltas would drown the orchestrator's own trace.
pub fn digest_of(event: &StreamEvent) -> String {
    match event {
        StreamEvent::ToolCall { tool_name, .. } => tool_name.clone(),
        StreamEvent::ToolResult { tool_name, .. } => tool_name.clone(),
        StreamEvent::ToolDenied { tool_name, .. } => tool_name.clone(),
        StreamEvent::Delta { delta, .. } => format!("{} chars", delta.chars().count()),
        StreamEvent::HookNote { hook, text } => format!("{hook}: {text}"),
        StreamEvent::Error { error, .. } => error.chars().take(200).collect(),
        other => other.kind().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn worker(name: &str) -> Value {
        let model =
            crate::kinds::model_wire::to_value(&crate::kinds::model_wire::pool("gguf:qwen3-8b", None));
        json!({
            "name": name,
            "description": " researches things ",
            "role": {"name": name, "instructions": "look it up"},
            "model": model,
            "toolset": null,
            "usage_limits": null,
        })
    }

    fn roster(names: &[&str]) -> Vec<Value> {
        names.iter().map(|name| worker(name)).collect()
    }

    #[test]
    fn the_depth_is_the_port_clamped_and_the_default_when_unreadable() {
        assert_eq!(delegation_depth(&PortValues::new()), DEFAULT_MAX_DEPTH as usize);
        assert_eq!(delegation_depth(&PortValues::new().with("max_depth", Value::Null)), 2);
        assert_eq!(delegation_depth(&PortValues::new().with("max_depth", 4)), 4);
        assert_eq!(delegation_depth(&PortValues::new().with("max_depth", 0)), 1, "zero would disable it");
        assert_eq!(delegation_depth(&PortValues::new().with("max_depth", 99)), 8);
        assert_eq!(delegation_depth(&PortValues::new().with("max_depth", json!(3.7))), 3);
        assert_eq!(delegation_depth(&PortValues::new().with("max_depth", "5")), 5);
        assert_eq!(
            delegation_depth(&PortValues::new().with("max_depth", "lots")),
            2,
            "a typo is the default"
        );
        assert_eq!(delegation_depth(&PortValues::new().with("max_depth", json!([1]))), 2);
    }

    #[test]
    fn the_roster_is_read_and_described() {
        let inputs = PortValues::new().with("workers", json!(roster(&["researcher", "writer"])));
        let workers = workers_of(&inputs).unwrap();
        assert_eq!(workers.len(), 2);
        assert_eq!(workers[0].name, "researcher");
        let described = workers[0].describe();
        assert!(described.starts_with("researcher — researches things ("), "{described}");
        assert!(described.contains("gguf"), "the model's own label: {described}");
        assert!(workers[0].handle().is_some());
        assert_eq!(workers[0].role_spec().name, "researcher");
        // No roster at all is an empty one, not an error.
        assert!(workers_of(&PortValues::new()).unwrap().is_empty());
    }

    #[test]
    fn a_worker_with_no_name_or_no_model_is_refused_by_name() {
        let inputs = PortValues::new().with("workers", json!([{"model": worker("x")["model"].clone()}]));
        let error = workers_of(&inputs).unwrap_err();
        assert!(error.message.contains("has no name"), "{error}");
        let mut nameless = worker("x");
        nameless["model"] = json!({"backend": "gguf", "model": "y"});
        let inputs = PortValues::new().with("workers", json!([nameless]));
        let error = workers_of(&inputs).unwrap_err();
        assert!(error.message.contains("has no model this run could generate with"), "{error}");
    }

    #[test]
    fn the_three_tools_are_mounted_with_their_schemas() {
        let inputs = PortValues::new().with("workers", json!(roster(&["researcher"])));
        let mut kernel = OrchestratorKernel::new();
        let mut sink = RecordingSink::new();
        {
            let cx = SilkCx::detached("uid-orch", &mut sink);
            kernel.mount(&inputs, &cx).expect("a roster mounts");
        }
        // No engine factory was injected: this test only mounts.
        assert!(kernel.agent().engine_factory().is_none());
        let limits = kernel.agent().shared_limits().cloned().expect("a shared ceiling");
        let tools = delegation_tools(None, workers_of(&inputs).unwrap(), 2, limits, None);
        let names: Vec<&str> = tools.iter().map(|tool| tool.name()).collect();
        assert_eq!(names, DELEGATION_TOOLS);
        for tool in &tools {
            assert_eq!(tool.parameters()["type"], "object");
            assert!(!tool.description().is_empty());
        }
        assert_eq!(tools[1].floor(), Floor::Mutating);
        assert_eq!(tools[0].risk(), Risk::Low, "list_workers only reports");
        assert_eq!(tools[1].risk(), Risk::Low, "delegate hands the work to a worker's own Role");
        assert_eq!(tools[2].risk(), Risk::Low, "delegate_parallel is the same");
        for tool in &tools[1..] {
            assert_eq!(tool.timeout(), Some(DELEGATE_TIMEOUT), "not the general limit of five minutes");
        }
    }

    #[tokio::test]
    async fn the_roster_tool_lists_every_worker() {
        let workers = workers_of(&PortValues::new().with("workers", json!(roster(&["a", "b"])))).unwrap();
        let tools = delegation_tools(None, workers, 2, Arc::new(UsageLimits::unlimited()), None);
        let ctx = silk_core::toolbox::ToolCtx {
            call_id: String::new(),
            run_id: "r".into(),
            control: silk_core::RunControl::new(""),
            signals: Default::default(),
            decisions: Default::default(),
        };
        let listed = tools[0].call(serde_json::Map::new(), &ctx).await.unwrap();
        assert!(listed.contains("a — researches things"), "{listed}");
        assert!(listed.contains("b — researches things"), "{listed}");
        assert!(list_roster(&[]).contains("No workers"));
    }

    #[tokio::test]
    async fn a_delegation_without_a_runtime_says_what_a_fan_out_needs() {
        let workers = workers_of(&PortValues::new().with("workers", json!(roster(&["researcher"])))).unwrap();
        let tools = delegation_tools(None, workers, 2, Arc::new(UsageLimits::unlimited()), None);
        let ctx = silk_core::toolbox::ToolCtx {
            call_id: String::new(),
            run_id: "r".into(),
            control: silk_core::RunControl::new(""),
            signals: Default::default(),
            decisions: Default::default(),
        };
        let mut args = serde_json::Map::new();
        args.insert("worker".into(), json!("researcher"));
        args.insert("task".into(), json!("find it"));
        let answer = tools[1].call(args.clone(), &ctx).await.unwrap();
        assert!(answer.contains("needs Silk's runtime"), "{answer}");
        // An unknown worker names the roster instead of starting anything.
        let mut wrong = args.clone();
        wrong.insert("worker".into(), json!("nobody"));
        let error = tools[1].call(wrong, &ctx).await.unwrap_err();
        assert!(error.contains("no worker named 'nobody'"), "{error}");
        // And a roster with no `tasks` list is refused.
        let answer = tools[2].call(serde_json::Map::new(), &ctx).await.unwrap_err();
        assert!(answer.contains("needs a `tasks` list"), "{answer}");
    }

    #[test]
    fn the_digest_is_the_shape_of_what_happened_not_the_text_of_it() {
        let call = StreamEvent::ToolCall {
            tool_name: "read_file".into(),
            tool_args: serde_json::Map::new(),
            call_id: "c".into(),
        };
        assert_eq!(digest_of(&call), "read_file");
        let delta = StreamEvent::Delta {
            delta: "hello".into(),
            total_tokens: 1,
            cumulative_text: "hello".into(),
            tps: 1.0,
        };
        assert_eq!(digest_of(&delta), "5 chars");
        let error = StreamEvent::Error {
            error: "boom".into(),
            context: "x".into(),
            recoverable: false,
            kind: "terminal".into(),
        };
        assert_eq!(digest_of(&error), "boom");
    }

    #[test]
    fn a_bare_kernel_delegates_everything_to_its_agent_half() {
        let declaration = OrchestratorKernel::declaration();
        assert_eq!(declaration["kind"], "silk.orchestrator");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "SilkOrchestratorNode: a v7 declaration aliases no V6 class"
        );
        assert_eq!(declaration["state"]["api"], 4);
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
                "workers",
                "max_depth",
                "workspace"
            ],
            "V6's order, which a saved wire is read in"
        );
        assert_eq!(declaration["ports"]["outputs"][2]["type"], "events", "the v7 upgrade from V6's `dict`");
        let depth = declaration["controls"]
            .as_array()
            .expect("controls")
            .iter()
            .find(|control| control["name"] == "max_depth")
            .cloned()
            .expect("the depth control");
        assert_eq!(depth["kind"], "int");
        assert_eq!(depth["default"], 2);
        assert_eq!(depth["minimum"], 1);
        assert_eq!(depth["maximum"], 8);
        for control in declaration["controls"].as_array().expect("controls") {
            assert!(control.get("widget_class").is_none(), "{control}");
        }
        // An unwired roster mounts nothing at all.
        let mut kernel = OrchestratorKernel::new();
        let mut sink = RecordingSink::new();
        let cx = SilkCx::detached("uid-orch", &mut sink);
        kernel.mount(&PortValues::new(), &cx).expect("an empty roster is fine");
        assert!(kernel.agent().shared_limits().is_none());
    }

    #[test]
    fn the_mounts_are_the_three_tools_and_a_stop_reaches_a_child() {
        // The child's control is a `child` of the delegating run's, so a stop on
        // the orchestrator is a stop on every worker below it (D54).
        let parent = silk_core::RunControl::new("orchestrator");
        let child = agent::child_control(&parent, "researcher");
        assert_eq!(child.label(), "researcher");
        parent.request_stop(true);
        assert_eq!(child.stop_level(), silk_core::StopLevel::Force);
        // And `@worker message` steers the one child, not its siblings.
        let sibling = parent.child("writer");
        assert!(child.post("go on", silk_core::Mode::Steer).is_some());
        assert_eq!(child.pending().len(), 1);
        assert!(sibling.pending().is_empty());
        // The word `silk.prompt` puts on the wire is the mode `silk-core` posts.
        assert!(matches!(agent::mode_of(super::super::prompt::MODE_STEER), silk_core::Mode::Steer));
        assert!(matches!(agent::mode_of("queue"), silk_core::Mode::Queue));
    }
}
