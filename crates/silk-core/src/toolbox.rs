// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The production registry (SILK_RUST_PLAN §6.5, §6.8, Python
//! `tool_box.py`, `toolset.py`, `capabilities.py`).
//!
//! `execute_batch` takes each call through the same order:
//!
//! 1. unknown name → `unknown_tool`, with the roster;
//! 2. role gate → `role_denied` (final, I4) and the `tool_denied` hook;
//! 3. validation (`wrap_tool_validate`, then the JSON Schema) →
//!    `validation_error` with `correct_schema`;
//! 4. approval floor → ask through the run's `DecisionScope` unless a grant
//!    covers the call; no answer is a deny (D36);
//! 5. stop check → every call not yet started after a stop or an interrupt
//!    is `cancelled` (G8);
//! 6. execute (`before_tool_execute`, the tool with its timeout, panics
//!    caught, `after_tool_execute`), parallel unless the tool is
//!    `sequential`;
//! 7. spill: a result over the budget is stored and the model sees a
//!    preview and a handle.
//!
//! Every branch builds a result; nothing returns `Err` (I1).

use std::collections::{BTreeMap, BTreeSet};
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use futures::future::BoxFuture;
use futures::FutureExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value as J};
use silk_wire::{StreamEvent, ToolCall, ToolResult};

use crate::control::RunControl;
use crate::decision::{Decision, DecisionRequest, DecisionScope};
use crate::hooks::{HookChain, HookEvent};
use crate::kw;
use crate::role::RoleGate;
use crate::tools::{BatchCtx, SignalBox, ToolRegistry, ToolSchema};
use crate::validate;

/// What a call can do to the world, for the approval floor (D77).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Floor {
    ReadOnly,
    Mutating,
    External,
    Process,
    /// Loads code into the host: always asked about, whatever the policy,
    /// and no grant covers it or is remembered from it ("the floor nobody
    /// may lower", D77).
    Load,
}

/// What a tool sees of its run.
#[derive(Clone)]
pub struct ToolCtx {
    pub call_id: String,
    pub run_id: String,
    pub control: RunControl,
    pub signals: SignalBox,
}

#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    /// A JSON Schema for the arguments.
    fn parameters(&self) -> J;
    fn floor(&self) -> Floor {
        Floor::ReadOnly
    }
    /// Runs alone, in call order, never beside another call of the batch.
    fn sequential(&self) -> bool {
        false
    }
    fn timeout(&self) -> Option<Duration> {
        None
    }
    /// The result text, or an error message the model reads.
    async fn call(&self, args: Map<String, J>, ctx: &ToolCtx) -> Result<String, String>;

    fn schema(&self) -> ToolSchema {
        ToolSchema {
            name: self.name().to_string(),
            description: self.description().to_string(),
            parameters: self.parameters(),
        }
    }
}

type Handler =
    Arc<dyn Fn(Map<String, J>, ToolCtx) -> BoxFuture<'static, Result<String, String>> + Send + Sync>;

/// A tool from a closure.
#[derive(Clone)]
pub struct FnTool {
    name: String,
    description: String,
    parameters: J,
    floor: Floor,
    sequential: bool,
    timeout: Option<Duration>,
    handler: Handler,
}

impl FnTool {
    pub fn new<F, Fut>(name: &str, description: &str, parameters: J, f: F) -> Self
    where
        F: Fn(Map<String, J>, ToolCtx) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<String, String>> + Send + 'static,
    {
        FnTool {
            name: name.into(),
            description: description.into(),
            parameters,
            floor: Floor::ReadOnly,
            sequential: false,
            timeout: None,
            handler: Arc::new(move |a, c| f(a, c).boxed()),
        }
    }

    pub fn floor(mut self, floor: Floor) -> Self {
        self.floor = floor;
        self
    }

    pub fn sequential(mut self) -> Self {
        self.sequential = true;
        self
    }

    pub fn timeout(mut self, t: Duration) -> Self {
        self.timeout = Some(t);
        self
    }

    pub fn arc(self) -> Arc<dyn Tool> {
        Arc::new(self)
    }
}

#[async_trait]
impl Tool for FnTool {
    fn name(&self) -> &str {
        &self.name
    }
    fn description(&self) -> &str {
        &self.description
    }
    fn parameters(&self) -> J {
        self.parameters.clone()
    }
    fn floor(&self) -> Floor {
        self.floor
    }
    fn sequential(&self) -> bool {
        self.sequential
    }
    fn timeout(&self) -> Option<Duration> {
        self.timeout
    }
    async fn call(&self, args: Map<String, J>, ctx: &ToolCtx) -> Result<String, String> {
        (self.handler)(args, ctx.clone()).await
    }
}

/// Where big results go (`.silk/spill` or the transcript ledger).
pub trait SpillStore: Send + Sync {
    /// Store `content`; the handle `view_file` pages it by.
    fn store(&self, call: &ToolCall, content: &str) -> Result<String, String>;
}

/// Which floors are asked about. Read-only calls never are.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ApprovalPolicy {
    pub ask: BTreeSet<Floor>,
}

impl ApprovalPolicy {
    /// Nothing is asked (a headless run with its own sandbox).
    pub fn none() -> Self {
        Self::default()
    }

    /// Every call that is not read-only is asked about.
    pub fn standard() -> Self {
        ApprovalPolicy { ask: [Floor::Mutating, Floor::External, Floor::Process].into_iter().collect() }
    }
}

/// Grants: per run (`AllowRun`) and standing (`AllowAlways`, D35).
#[derive(Debug, Default)]
pub struct GrantStore {
    always: Mutex<BTreeSet<String>>,
    runs: Mutex<BTreeMap<String, BTreeSet<String>>>,
}

impl GrantStore {
    pub fn covers(&self, run_id: &str, tool: &str) -> bool {
        let lock = |m: &Mutex<BTreeSet<String>>| m.lock().unwrap_or_else(|e| e.into_inner()).contains(tool);
        lock(&self.always)
            || self
                .runs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(run_id)
                .is_some_and(|s| s.contains(tool))
    }

    pub fn grant(&self, run_id: &str, tool: &str, decision: &Decision) {
        match decision {
            Decision::AllowRun => {
                self.runs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .entry(run_id.to_string())
                    .or_default()
                    .insert(tool.to_string());
            }
            Decision::AllowAlways => {
                self.always.lock().unwrap_or_else(|e| e.into_inner()).insert(tool.to_string());
            }
            _ => {}
        }
    }

    pub fn revoke(&self, tool: &str) -> bool {
        self.always.lock().unwrap_or_else(|e| e.into_inner()).remove(tool)
    }

    /// The standing grants (`AllowAlways`, D35), sorted: what the
    /// `GrantManagerDock` lists so a person can revoke one, and what
    /// `silk.runtime.status` reports.
    pub fn standing(&self) -> Vec<String> {
        self.always.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect()
    }
}

/// The default call timeout.
pub const DEFAULT_TOOL_TIMEOUT: Duration = Duration::from_secs(300);

/// A structured error body, as Python's `ToolBox._error` writes it.
pub fn error_body(
    error: &str,
    error_type: Option<&str>,
    suggestion: Option<&str>,
    schema: Option<&J>,
) -> String {
    let mut p = Map::new();
    p.insert("error".into(), J::String(error.into()));
    if let Some(t) = error_type {
        p.insert("error_type".into(), J::String(t.into()));
    }
    if let Some(s) = suggestion {
        p.insert("suggestion".into(), J::String(s.into()));
    }
    if let Some(s) = schema {
        p.insert("correct_schema".into(), s.clone());
    }
    J::Object(p).to_string()
}

fn failed(call: &ToolCall, error: &str, error_type: Option<&str>, suggestion: Option<&str>) -> ToolResult {
    let mut r = ToolResult::failed(call, error_body(error, error_type, suggestion, None));
    r.error_message = Some(error.to_string());
    r
}

#[derive(Clone)]
pub struct ToolBox {
    tools: BTreeMap<String, Arc<dyn Tool>>,
    order: Vec<String>,
    pub approval: ApprovalPolicy,
    pub grants: Arc<GrantStore>,
    pub spill: Option<(usize, Arc<dyn SpillStore>)>,
    pub default_timeout: Duration,
}

impl Default for ToolBox {
    fn default() -> Self {
        ToolBox {
            tools: BTreeMap::new(),
            order: Vec::new(),
            approval: ApprovalPolicy::none(),
            grants: Arc::default(),
            spill: None,
            default_timeout: DEFAULT_TOOL_TIMEOUT,
        }
    }
}

impl std::fmt::Debug for ToolBox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolBox").field("tools", &self.order).field("approval", &self.approval).finish()
    }
}

enum Prepared {
    Done(ToolResult),
    Run(Arc<dyn Tool>, ToolCall),
}

impl ToolBox {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with(mut self, tool: Arc<dyn Tool>) -> Self {
        self.add(tool);
        self
    }

    /// Add or replace a tool; registration order is the roster's order.
    pub fn add(&mut self, tool: Arc<dyn Tool>) {
        let name = tool.name().to_string();
        if self.tools.insert(name.clone(), tool).is_none() {
            self.order.push(name);
        }
    }

    pub fn remove(&mut self, name: &str) -> bool {
        self.order.retain(|n| n != name);
        self.tools.remove(name).is_some()
    }

    pub fn names(&self) -> &[String] {
        &self.order
    }

    pub fn get(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.tools.get(name)
    }

    /// Only the tools in `set` (a ToolSet selection over this box).
    pub fn restricted(&self, set: &ToolSet) -> ToolBox {
        let mut out = ToolBox { tools: BTreeMap::new(), order: Vec::new(), ..self.clone() };
        for name in &self.order {
            if set.names.contains(name) {
                out.add(self.tools[name].clone());
            }
        }
        out
    }

    fn roster(&self, role: &RoleGate) -> String {
        self.order.iter().filter(|n| role.permits(n)).cloned().collect::<Vec<_>>().join(", ")
    }

    async fn prepare(&self, call: ToolCall, ctx: &BatchCtx) -> Prepared {
        let name = call.tool_name.clone();
        let Some(tool) = self.tools.get(&name).cloned() else {
            let roster = self.roster(&ctx.role);
            return Prepared::Done(failed(
                &call,
                &format!("Tool '{name}' is not registered."),
                Some("unknown_tool"),
                Some(&format!("Available tools: {roster}")),
            ));
        };
        if !ctx.role.permits(&name) {
            ctx.hooks.emit(HookEvent::ToolDenied, kw! {"tool_name" => name});
            return Prepared::Done(failed(
                &call,
                &format!("Tool '{name}' is not available to the active role."),
                Some("role_denied"),
                Some("Use one of the tools listed in your instructions."),
            ));
        }
        let args = J::Object(call.tool_args.clone());
        let hooked = ctx.hooks.emit(HookEvent::WrapToolValidate, kw! {"tool_name" => name, "args" => args});
        let mut errors = validate::check(&tool.parameters(), &args);
        if let Some(reason) = hooked.denied {
            errors.push(reason);
        }
        if !errors.is_empty() {
            ctx.hooks.emit(
                HookEvent::OnToolValidateError,
                kw! {"tool_name" => name, "error" => errors.join("; "), "details" => errors},
            );
            let body = json!({
                "error": format!("Invalid arguments for '{name}'."),
                "error_type": "validation_error",
                "details": errors,
                "correct_schema": tool.parameters(),
            })
            .to_string();
            let mut r = ToolResult::failed(&call, body);
            r.error_message = Some(format!("Invalid arguments for '{name}'."));
            return Prepared::Done(r);
        }
        let floor = tool.floor();
        let load = floor == Floor::Load;
        if load || (self.approval.ask.contains(&floor) && !self.grants.covers(&ctx.run_id, &name)) {
            let decision = self.ask(&call, floor, ctx).await;
            if !decision.approved() {
                let why = decision.reason();
                return Prepared::Done(failed(
                    &call,
                    &format!(
                        "The call to '{name}' was not approved{}.",
                        if why.is_empty() { String::new() } else { format!(": {why}") }
                    ),
                    Some("approval_denied"),
                    Some("Do the work another way, or ask the user why."),
                ));
            }
            if !load {
                self.grants.grant(&ctx.run_id, &name, &decision);
            }
        }
        Prepared::Run(tool, call)
    }

    async fn ask(&self, call: &ToolCall, floor: Floor, ctx: &BatchCtx) -> Decision {
        let preview = match floor {
            Floor::ReadOnly | Floor::External => J::Object(call.tool_args.clone()).to_string(),
            // A write's arguments carry the bytes; the asker needs the keys.
            _ => format!("{{{}}}", call.tool_args.keys().cloned().collect::<Vec<_>>().join(", ")),
        };
        let request = DecisionRequest {
            id: DecisionScope::next_id(),
            run_id: ctx.run_id.clone(),
            chain: ctx.decisions.chain().to_vec(),
            tool: call.tool_name.clone(),
            call_id: call.call_id.clone(),
            args_preview: preview,
            floor,
            reason: String::new(),
        };
        ctx.emit(StreamEvent::DecisionRequest {
            decision_id: request.id.clone(),
            kind: "approval".into(),
            prompt: format!("Allow '{}'?", call.tool_name),
            tool_name: call.tool_name.clone(),
            tool_args: Map::new(),
        });
        let decision = ctx.decisions.ask(&request, &ctx.control).await;
        ctx.emit(StreamEvent::DecisionResponse {
            decision_id: request.id,
            kind: "approval".into(),
            approved: decision.approved(),
            reason: decision.reason(),
            actor: if decision.approved() { ctx.decisions.actor() } else { String::new() },
        });
        decision
    }

    async fn run_one(&self, tool: Arc<dyn Tool>, call: ToolCall, ctx: &BatchCtx) -> ToolResult {
        if ctx.control.should_halt_tools() {
            return failed(
                &call,
                "Cancelled: the run was stopped before this call started.",
                Some("cancelled"),
                None,
            );
        }
        let name = call.tool_name.clone();
        let before = ctx.hooks.emit(
            HookEvent::BeforeToolExecute,
            kw! {"tool_name" => name, "args" => J::Object(call.tool_args.clone())},
        );
        let wrapped = ctx.hooks.emit(HookEvent::WrapToolExecute, kw! {"tool_name" => name});
        if let Some(reason) = before.denied.or(wrapped.denied) {
            return failed(&call, &format!("Refused by a hook: {reason}"), Some("hook_denied"), None);
        }
        let tctx = ToolCtx {
            call_id: call.call_id.clone(),
            run_id: ctx.run_id.clone(),
            control: ctx.control.clone(),
            signals: ctx.signals.clone(),
        };
        let limit = tool.timeout().unwrap_or(self.default_timeout);
        let fut = AssertUnwindSafe(tool.call(call.tool_args.clone(), &tctx)).catch_unwind();
        let outcome = match tokio::time::timeout(limit, fut).await {
            Err(_) => Err(format!("Timed out after {:.0?}.", limit)),
            Ok(Err(_)) => Err("The tool panicked.".to_string()),
            Ok(Ok(r)) => r,
        };
        match outcome {
            Ok(text) => {
                let after =
                    ctx.hooks.emit(HookEvent::AfterToolExecute, kw! {"tool_name" => name, "result" => text});
                let text = match after.replaced {
                    Some(J::String(s)) => s,
                    Some(other) => other.to_string(),
                    None => text,
                };
                self.spilled(&call, text)
            }
            Err(e) => {
                ctx.hooks.emit(HookEvent::OnToolExecuteError, kw! {"tool_name" => name, "error" => e});
                failed(
                    &call,
                    &format!("Execution failed: {e}"),
                    Some("execution_error"),
                    Some("Check your arguments and try again."),
                )
            }
        }
    }

    fn spilled(&self, call: &ToolCall, text: String) -> ToolResult {
        let Some((budget, store)) = &self.spill else { return ToolResult::ok(call, text) };
        if text.chars().count() <= *budget {
            return ToolResult::ok(call, text);
        }
        match store.store(call, &text) {
            Ok(handle) => {
                let preview: String = text.chars().take(*budget).collect();
                ToolResult::ok(
                    call,
                    format!("{preview}\n[... the rest was spilled: spill:{handle} - page it with view_file]"),
                )
            }
            Err(_) => ToolResult::ok(call, text),
        }
    }
}

#[async_trait]
impl ToolRegistry for ToolBox {
    fn schemas(&self, role: &RoleGate) -> Vec<ToolSchema> {
        self.order.iter().filter(|n| role.permits(n)).map(|n| self.tools[n].schema()).collect()
    }

    async fn execute_batch(&self, calls: Vec<ToolCall>, ctx: &BatchCtx) -> Vec<ToolResult> {
        // Checks and asks run in call order, one at a time: two approval
        // prompts never race for the person's attention.
        let mut prepared = Vec::with_capacity(calls.len());
        for call in calls {
            prepared.push(self.prepare(call, ctx).await);
        }
        let mut results: Vec<Option<ToolResult>> = vec![None; prepared.len()];
        let mut parallel: Vec<(usize, Arc<dyn Tool>, ToolCall)> = Vec::new();
        for (i, p) in prepared.into_iter().enumerate() {
            match p {
                Prepared::Done(r) => results[i] = Some(r),
                Prepared::Run(tool, call) if tool.sequential() => {
                    // Everything before a sequential call finishes first.
                    for (j, r) in self.run_all(std::mem::take(&mut parallel), ctx).await {
                        results[j] = Some(r);
                    }
                    results[i] = Some(self.run_one(tool, call, ctx).await);
                }
                Prepared::Run(tool, call) => parallel.push((i, tool, call)),
            }
        }
        for (j, r) in self.run_all(parallel, ctx).await {
            results[j] = Some(r);
        }
        results.into_iter().map(|r| r.expect("every call has a result")).collect()
    }
}

impl ToolBox {
    async fn run_all(
        &self,
        batch: Vec<(usize, Arc<dyn Tool>, ToolCall)>,
        ctx: &BatchCtx,
    ) -> Vec<(usize, ToolResult)> {
        let futs =
            batch.into_iter().map(|(i, tool, call)| async move { (i, self.run_one(tool, call, ctx).await) });
        futures::future::join_all(futs).await
    }
}

/// A selection of tool names (the ToolSet node's ticks).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolSet {
    pub names: BTreeSet<String>,
}

impl ToolSet {
    pub fn of<I: IntoIterator<Item = S>, S: Into<String>>(names: I) -> Self {
        ToolSet { names: names.into_iter().map(Into::into).collect() }
    }
}

/// Tools, instructions and hooks that belong together (§6.8).
#[derive(Clone, Default)]
pub struct Capability {
    pub name: String,
    pub instructions: String,
    pub tools: Vec<Arc<dyn Tool>>,
    pub hooks: HookChain,
}

/// Makes a capability from its config.
pub type CapabilityFactory = Arc<dyn Fn(&J) -> Result<Capability, String> + Send + Sync>;

/// The capabilities a ToolBox node knows how to attach.
#[derive(Clone, Default)]
pub struct CapabilityRegistry {
    factories: BTreeMap<String, CapabilityFactory>,
}

impl CapabilityRegistry {
    pub fn register(&mut self, name: &str, factory: CapabilityFactory) {
        self.factories.insert(name.to_string(), factory);
    }

    pub fn names(&self) -> Vec<String> {
        self.factories.keys().cloned().collect()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Attachment {
    pub capability: String,
    #[serde(default)]
    pub config: J,
}

/// A ToolSet is built by re-running its recipe, never by sharing a box:
/// every agent gets an independent `ToolBox` (G18).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BuildRecipe {
    pub attachments: Vec<Attachment>,
}

pub struct Built {
    pub toolbox: ToolBox,
    /// The capabilities' instructions, in attachment order.
    pub instructions: Vec<String>,
    pub hooks: HookChain,
}

impl BuildRecipe {
    pub fn build(&self, registry: &CapabilityRegistry, selection: Option<&ToolSet>) -> Result<Built, String> {
        let mut toolbox = ToolBox::new();
        let mut instructions = Vec::new();
        let mut hooks = HookChain::new();
        for a in &self.attachments {
            let factory = registry
                .factories
                .get(&a.capability)
                .ok_or_else(|| format!("unknown capability '{}'", a.capability))?;
            let cap = factory(&a.config)?;
            for t in cap.tools {
                toolbox.add(t);
            }
            if !cap.instructions.trim().is_empty() {
                instructions.push(cap.instructions);
            }
            hooks.extend(&cap.hooks);
        }
        if let Some(set) = selection {
            toolbox = toolbox.restricted(set);
        }
        Ok(Built { toolbox, instructions, hooks })
    }
}
