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
//!    covers the call, or its risk is within the [`AutoPass`] level the toolbox
//!    or the role sets and a person confirmed that level for the project; a
//!    `Floor::Load` or [`Tool::always_ask`] call always
//!    asks and stores no grant; no answer is a deny (D36);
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

/// How much harm a tool can do, for a role's "Highest risk" ceiling.
///
/// Ordered from safest to riskiest. A tool's default follows its
/// [`Floor`]: read-only is low, mutating and external are medium, and process
/// and load are high. A tool where that is wrong says its own level next to
/// its definition. An [`AutoPass`] level says up to which risk a call may run
/// without a question. Risk never opens a [`Floor::Load`] or
/// [`Tool::always_ask`] tool and never changes a tool's own `check`, the role
/// gate, file permissions or hooks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Risk {
    #[default]
    Low,
    Medium,
    High,
}

impl Risk {
    /// The snake-case name saved in graphs and shown beside a tool.
    pub fn as_str(self) -> &'static str {
        match self {
            Risk::Low => "low",
            Risk::Medium => "medium",
            Risk::High => "high",
        }
    }

    /// The default risk for a tool with *floor*.
    pub fn from_floor(floor: Floor) -> Risk {
        match floor {
            Floor::ReadOnly => Risk::Low,
            Floor::Mutating | Floor::External => Risk::Medium,
            Floor::Process | Floor::Load => Risk::High,
        }
    }

    /// One of the three named levels, or nothing.
    pub fn parse(text: &str) -> Option<Risk> {
        match text.trim() {
            "low" => Some(Risk::Low),
            "medium" => Some(Risk::Medium),
            "high" => Some(Risk::High),
            _ => None,
        }
    }

    /// Read a role's saved `max_risk`: empty and `no_ceiling` mean no ceiling,
    /// the three named levels cap at themselves, and any other non-empty value
    /// fails closed to low so an unknown saved value never widens a role.
    pub fn ceiling(text: &str) -> Option<Risk> {
        let text = text.trim();
        if text.is_empty() || text == "no_ceiling" {
            return None;
        }
        Some(Risk::parse(text).unwrap_or(Risk::Low))
    }
}

/// Up to which risk a call runs without a question.
///
/// A toolbox sets it and a role may set its own. It is a wish until a person
/// confirmed it for the project ([`AutoPass::grant_name`]): a graph is a file
/// that someone else may have written, so a graph alone never takes the
/// questions away.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoPass {
    #[default]
    Nothing,
    Low,
    /// Medium risk, and low with it. There is no level for high risk.
    Medium,
}

impl AutoPass {
    /// The saved name.
    pub fn as_str(self) -> &'static str {
        match self {
            AutoPass::Nothing => "nothing",
            AutoPass::Low => "low",
            AutoPass::Medium => "medium",
        }
    }

    /// Read a saved level; a word nobody knows is [`AutoPass::Nothing`].
    pub fn parse(text: &str) -> AutoPass {
        match text.trim() {
            "low" => AutoPass::Low,
            "medium" => AutoPass::Medium,
            _ => AutoPass::Nothing,
        }
    }

    /// Whether a call of *risk* is within this level.
    pub fn covers(self, risk: Risk) -> bool {
        match self {
            AutoPass::Nothing => false,
            AutoPass::Low => risk == Risk::Low,
            AutoPass::Medium => risk <= Risk::Medium,
        }
    }

    /// What a person confirms, and the name the confirmation is stored and
    /// listed under. The blanks keep it apart from every tool name.
    pub fn grant_name(self) -> &'static str {
        match self {
            AutoPass::Nothing => "",
            AutoPass::Low => "all low-risk tools",
            AutoPass::Medium => "all low and medium-risk tools",
        }
    }
}

impl std::fmt::Display for Risk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What a tool sees of its run.
#[derive(Clone)]
pub struct ToolCtx {
    pub call_id: String,
    pub run_id: String,
    pub control: RunControl,
    pub signals: SignalBox,
    /// Who answers the run's decisions and questions; `none()` when nobody.
    pub decisions: DecisionScope,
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
    /// The tool's risk level for a role's ceiling. By default it follows the
    /// approval floor; a tool whose consequence differs says so here.
    fn risk(&self) -> Risk {
        Risk::from_floor(self.floor())
    }
    /// Every call is asked about, whatever the policy or grants say, and no
    /// answer (`AllowRun`, `AllowAlways`) is remembered. For actions that can
    /// reach outside the machine, such as pushing a branch.
    fn always_ask(&self) -> bool {
        false
    }
    /// Whether the tool's own rules allow a call with *args*. Asked after the
    /// schema and before a person is: nobody should approve a call that is
    /// refused anyway.
    fn check(&self, _args: &Map<String, J>) -> Result<(), String> {
        Ok(())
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

type Check = Arc<dyn Fn(&Map<String, J>) -> Result<(), String> + Send + Sync>;

/// A tool from a closure.
#[derive(Clone)]
pub struct FnTool {
    name: String,
    description: String,
    parameters: J,
    floor: Floor,
    risk: Option<Risk>,
    always_ask: bool,
    check: Option<Check>,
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
            risk: None,
            always_ask: false,
            check: None,
            sequential: false,
            timeout: None,
            handler: Arc::new(move |a, c| f(a, c).boxed()),
        }
    }

    pub fn floor(mut self, floor: Floor) -> Self {
        self.floor = floor;
        self
    }

    /// This tool's own risk level, overriding the one its floor implies.
    pub fn risk(mut self, risk: Risk) -> Self {
        self.risk = Some(risk);
        self
    }

    pub fn always_ask(mut self) -> Self {
        self.always_ask = true;
        self
    }

    /// The rules [`Tool::check`] asks.
    pub fn check<F>(mut self, f: F) -> Self
    where
        F: Fn(&Map<String, J>) -> Result<(), String> + Send + Sync + 'static,
    {
        self.check = Some(Arc::new(f));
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
    fn risk(&self) -> Risk {
        self.risk.unwrap_or_else(|| Risk::from_floor(self.floor))
    }
    fn always_ask(&self) -> bool {
        self.always_ask
    }
    fn check(&self, args: &Map<String, J>) -> Result<(), String> {
        self.check.as_ref().map_or(Ok(()), |check| check(args))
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

/// The most characters of a program's arguments an approval shows.
const PROCESS_PREVIEW: usize = 4000;

/// A program's arguments for the person who is asked: one `name: value` each,
/// text as it is, with its own line breaks.
fn process_preview(args: &Map<String, J>) -> String {
    let text = args
        .iter()
        .map(|(name, value)| match value {
            J::String(text) if text.contains('\n') => format!("{name}:\n{text}"),
            J::String(text) => format!("{name}: {text}"),
            other => format!("{name}: {other}"),
        })
        .collect::<Vec<_>>()
        .join("\n");
    match text.char_indices().nth(PROCESS_PREVIEW) {
        Some((end, _)) => {
            let left = text[end..].chars().count();
            format!("{}\n… and {left} more characters that are not shown", &text[..end])
        }
        None => text,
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
    /// Up to which risk a call passes all the same; a role may say otherwise.
    pub auto_pass: AutoPass,
}

impl ApprovalPolicy {
    /// Nothing is asked (a headless run with its own sandbox).
    pub fn none() -> Self {
        Self::default()
    }

    /// Every call that is not read-only is asked about.
    pub fn standard() -> Self {
        ApprovalPolicy {
            ask: [Floor::Mutating, Floor::External, Floor::Process].into_iter().collect(),
            auto_pass: AutoPass::Nothing,
        }
    }

    /// This policy with *level* passing once a person confirmed it.
    #[must_use]
    pub fn passing(mut self, level: AutoPass) -> Self {
        self.auto_pass = level;
        self
    }
}

/// One durable allowance: this tool, in this project, from this moment
/// (`grants.py`'s `Grant`, D35). The field names and their order are
/// Python's, so either side reads the other's `grants.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Grant {
    pub tool_name: String,
    pub project: String,
    #[serde(default)]
    pub granted_at: f64,
    #[serde(default)]
    pub granted_by: String,
    #[serde(default)]
    pub note: String,
}

/// Where standing grants are kept (D35).
///
/// `silk-core` has no OS dependencies, so the file itself
/// (`silk_sandbox::grant_store::FileGrantStore`) lives one crate up;
/// [`MemoryGrantBackend`] is what [`GrantStore::default`] uses and where
/// every test that does not care about the disk lands.
///
/// The reads are total: a backend that cannot answer answers *nothing is
/// granted*, which asks the person again. Every failure path leads to more
/// prompting, never less (allow-only, `grants.py`).
pub trait StandingGrantBackend: Send + Sync {
    /// Whether *tool_name* is durably granted in *project*. Empty tool
    /// names are never granted.
    fn allows(&self, project: &str, tool_name: &str) -> bool;
    /// Record a grant, returning it as stored. Preconditions are not
    /// checked here: `GrantStore` owns the rules about *what* may be
    /// granted (`Floor::Load` never is).
    fn grant(&self, grant: Grant) -> Result<Grant, String>;
    /// Delete one grant; whether there was one.
    fn revoke(&self, project: &str, tool_name: &str) -> Result<bool, String>;
    /// Delete every grant of one project; how many.
    fn revoke_project(&self, project: &str) -> Result<usize, String>;
    /// One project's grants, sorted by tool name.
    fn for_project(&self, project: &str) -> Vec<Grant>;
    /// Every project that holds a grant, sorted; `""` is "no project root".
    fn projects(&self) -> Vec<String>;
    /// Every grant, newest `granted_at` first (see [`newest_first`]).
    fn all(&self) -> Vec<Grant>;
}

/// Seconds since the Unix epoch, the shape `grants.py` writes in
/// `granted_at`.
pub fn now_seconds() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// Newest `granted_at` first, then project, then tool name: the order
/// Python's `GrantStore.all()` uses, so a person withdrawing authority
/// starts from *what did I allow* rather than from a project name they
/// would have to remember.
pub fn newest_first(mut grants: Vec<Grant>) -> Vec<Grant> {
    grants.sort_by(|a, b| {
        b.granted_at
            .total_cmp(&a.granted_at)
            .then_with(|| a.project.cmp(&b.project))
            .then_with(|| a.tool_name.cmp(&b.tool_name))
    });
    grants
}

/// Standing grants in memory: `GrantStore::default()`'s backend, and what
/// a run that must not touch the disk gets.
#[derive(Debug, Default)]
pub struct MemoryGrantBackend {
    grants: Mutex<BTreeMap<(String, String), Grant>>,
}

impl MemoryGrantBackend {
    fn map(&self) -> std::sync::MutexGuard<'_, BTreeMap<(String, String), Grant>> {
        self.grants.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl StandingGrantBackend for MemoryGrantBackend {
    fn allows(&self, project: &str, tool_name: &str) -> bool {
        !tool_name.is_empty() && self.map().contains_key(&(project.to_string(), tool_name.to_string()))
    }

    fn grant(&self, mut grant: Grant) -> Result<Grant, String> {
        if grant.granted_at <= 0.0 {
            grant.granted_at = now_seconds();
        }
        self.map().insert((grant.project.clone(), grant.tool_name.clone()), grant.clone());
        Ok(grant)
    }

    fn revoke(&self, project: &str, tool_name: &str) -> Result<bool, String> {
        Ok(self.map().remove(&(project.to_string(), tool_name.to_string())).is_some())
    }

    fn revoke_project(&self, project: &str) -> Result<usize, String> {
        let mut grants = self.map();
        let doomed: Vec<(String, String)> = grants.keys().filter(|(p, _)| p == project).cloned().collect();
        for key in &doomed {
            grants.remove(key);
        }
        Ok(doomed.len())
    }

    fn for_project(&self, project: &str) -> Vec<Grant> {
        self.map().iter().filter(|((p, _), _)| p == project).map(|(_, g)| g.clone()).collect()
    }

    fn projects(&self) -> Vec<String> {
        self.map().keys().map(|(p, _)| p.clone()).collect::<BTreeSet<String>>().into_iter().collect()
    }

    fn all(&self) -> Vec<Grant> {
        newest_first(self.map().values().cloned().collect())
    }
}

/// Grants: per run (`AllowRun`) and standing (`AllowAlways`, D35), scoped
/// to a resolved project root (D10, D34).
///
/// A standing grant is stored *outside* the project it covers, keyed by the
/// resolved project root, because a record the agent could author is not a
/// gate (`grants.py`). Granting is allow-only: revoking deletes, so a
/// missing or unreadable store means "ask every time" and never resurrects
/// an authority someone withdrew.
///
/// Two kinds of tool are never grantable at all: [`Floor::Load`] loads code
/// into the host, so a `Load` call is asked about whatever the policy says
/// and whatever a hand-edited `grants.json` claims (D77); and a tool marked
/// [`Tool::always_ask`] is asked about on every call and stores nothing from
/// `AllowRun` or `AllowAlways`.
pub struct GrantStore {
    backend: Arc<dyn StandingGrantBackend>,
    runs: Mutex<BTreeMap<String, BTreeSet<String>>>,
    /// Tools that can never be covered by a grant: a `Floor::Load` tool as a
    /// second belt over the floor check, and every [`Tool::always_ask`] tool.
    never_grant: Mutex<BTreeSet<String>>,
}

impl Default for GrantStore {
    fn default() -> Self {
        GrantStore::with_backend(Arc::new(MemoryGrantBackend::default()))
    }
}

impl std::fmt::Debug for GrantStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrantStore")
            .field("runs", &self.active_run_count())
            .field("never_grant", &self.never_grant())
            .field("standing", &self.standing())
            .finish()
    }
}

impl GrantStore {
    /// A store over *backend*; `GrantStore::default()` is the in-memory
    /// one, which does no disk IO at all.
    pub fn with_backend(backend: Arc<dyn StandingGrantBackend>) -> Self {
        GrantStore { backend, runs: Mutex::new(BTreeMap::new()), never_grant: Mutex::new(BTreeSet::new()) }
    }

    pub fn backend(&self) -> &Arc<dyn StandingGrantBackend> {
        &self.backend
    }

    fn runs(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, BTreeSet<String>>> {
        self.runs.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn never_grant(&self) -> BTreeSet<String> {
        self.never_grant.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Whether a *tool* is barred from ever being granted, however the
    /// floor is passed in.
    fn barred(&self, tool: &str) -> bool {
        self.never_grant.lock().unwrap_or_else(|e| e.into_inner()).contains(tool)
    }

    /// Pin *tool* as never grantable: no run grant or standing grant may
    /// cover it, and nothing answered about it is stored.
    fn bar(&self, tool: &str) {
        if !tool.is_empty() {
            self.never_grant.lock().unwrap_or_else(|e| e.into_inner()).insert(tool.to_string());
        }
    }

    /// Whether *tool* may run in *project* for *run_id* without asking.
    ///
    /// [`Floor::Load`] and an [`Tool::always_ask`] tool are never covered,
    /// whatever the store holds: D77's floor nobody may lower, and an
    /// always-ask tool's own rule, are enforced here and not only at the ask,
    /// so a grant somebody typed into `grants.json` by hand still asks.
    pub fn covers_scoped(&self, project: &str, run_id: &str, tool: &str, floor: Floor) -> bool {
        if tool.is_empty() || floor == Floor::Load || self.barred(tool) {
            return false;
        }
        let granted_run = self.runs().get(run_id).is_some_and(|tools| tools.contains(tool));
        granted_run || self.backend.allows(project, tool)
    }

    /// Record what a person answered (D10). `Ok(None)` means the answer
    /// granted nothing to remember (`AllowOnce`, a deny), `Ok(Some(_))` the
    /// standing grant as stored.
    ///
    /// A [`Floor::Load`] tool is refused outright and pinned into
    /// `never_grant`: nothing is written to either the run's set or the
    /// backend. A barred tool (an [`Tool::always_ask`] tool, or one loading
    /// code) answers `Ok(None)`: the approved call still runs, and nothing is
    /// stored.
    // The seven arguments are the gate's own vocabulary (who, where, what,
    // how far, what was answered, by whom, and why): folding them into a
    // struct would only move the same list to every call site.
    #[allow(clippy::too_many_arguments)]
    pub fn grant_scoped(
        &self,
        project: &str,
        run_id: &str,
        tool: &str,
        floor: Floor,
        decision: &Decision,
        granted_by: &str,
        note: &str,
    ) -> Result<Option<Grant>, String> {
        if floor == Floor::Load {
            self.bar(tool);
            return Err(format!("'{tool}' loads code into the host (Floor::Load); it is never granted."));
        }
        if tool.is_empty() || self.barred(tool) {
            return Ok(None);
        }
        match decision {
            Decision::AllowRun => {
                self.runs().entry(run_id.to_string()).or_default().insert(tool.to_string());
                Ok(None)
            }
            Decision::AllowAlways => {
                let grant = Grant {
                    tool_name: tool.to_string(),
                    project: project.to_string(),
                    granted_at: now_seconds(),
                    granted_by: granted_by.to_string(),
                    note: note.to_string(),
                };
                self.backend.grant(grant).map(Some)
            }
            _ => Ok(None),
        }
    }

    /// Remember that *level* was refused, for the rest of *run_id*: the run
    /// asks about each call instead of asking for the level again.
    fn decline(&self, run_id: &str, level: AutoPass) {
        self.runs().entry(run_id.to_string()).or_default().insert(format!("not {}", level.grant_name()));
    }

    fn declined(&self, run_id: &str, level: AutoPass) -> bool {
        self.runs().get(run_id).is_some_and(|names| names.contains(&format!("not {}", level.grant_name())))
    }

    /// Forget a run's `AllowRun` grants (it ended, or was cancelled).
    pub fn clear_run(&self, run_id: &str) {
        self.runs().remove(run_id);
    }

    /// Runs currently holding a run-scoped grant (for tests and status).
    pub fn active_run_count(&self) -> usize {
        self.runs().len()
    }

    /// A guard that forgets *run_id*'s run grants when dropped -- on the
    /// normal path, on a cancel, and while a panic unwinds.
    pub fn run_guard(self: &Arc<Self>, run_id: impl Into<String>) -> RunGrantGuard {
        let run_id = run_id.into();
        self.runs().entry(run_id.clone()).or_default();
        RunGrantGuard { store: Arc::clone(self), run_id, armed: true }
    }

    /// Every standing grant, newest first.
    pub fn all_grants(&self) -> Vec<Grant> {
        self.backend.all()
    }

    /// One project's standing grants, sorted by tool name.
    pub fn for_project(&self, project: &str) -> Vec<Grant> {
        self.backend.for_project(project)
    }

    /// Every project holding a grant, sorted.
    pub fn projects(&self) -> Vec<String> {
        self.backend.projects()
    }

    /// Revoke one grant in one project. Revocation is deletion.
    pub fn revoke_in(&self, project: &str, tool: &str) -> Result<bool, String> {
        self.backend.revoke(project, tool)
    }

    /// Revoke every grant of one project; how many went.
    pub fn revoke_project(&self, project: &str) -> Result<usize, String> {
        self.backend.revoke_project(project)
    }

    // -- the `project == ""` shims silk-runtime still calls --------------

    /// [`covers_scoped`](Self::covers_scoped) for the unnamed project.
    pub fn covers(&self, run_id: &str, tool: &str) -> bool {
        self.covers_scoped("", run_id, tool, Floor::ReadOnly)
    }

    /// [`grant_scoped`](Self::grant_scoped) for the unnamed project.
    pub fn grant(&self, run_id: &str, tool: &str, decision: &Decision) {
        let _ = self.grant_scoped("", run_id, tool, Floor::ReadOnly, decision, "", "");
    }

    /// [`revoke_in`](Self::revoke_in) for the unnamed project.
    pub fn revoke(&self, tool: &str) -> bool {
        self.backend.revoke("", tool).unwrap_or(false)
    }

    /// The standing grants (`AllowAlways`, D35), unique and sorted: what the
    /// `GrantManagerDock` lists so a person can revoke one, and what
    /// `silk.runtime.status` reports.
    pub fn standing(&self) -> Vec<String> {
        self.all_grants().into_iter().map(|g| g.tool_name).collect::<BTreeSet<String>>().into_iter().collect()
    }
}

/// Forgets one run's grants when dropped, so a finished, cancelled or
/// panicking run leaves no run-scoped authority behind (D35's `AllowRun`
/// dies with the run).
///
/// A guard speaks for one run *instance*, not for whatever the id names by
/// the time it drops: two runs may share an id over a process's life (the
/// first ends, the second starts), and only the registry can tell them
/// apart — it holds the entry the id was registered with. So a caller that
/// has learned its entry is already gone [disarms](Self::disarm) the guard
/// rather than letting it withdraw the successor's authority.
pub struct RunGrantGuard {
    store: Arc<GrantStore>,
    run_id: String,
    armed: bool,
}

impl RunGrantGuard {
    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    /// Give up the right to clear this run's grants: the run's registry
    /// entry is already gone, so the id belongs to a successor (or to
    /// nobody) and clearing it now would withdraw a grant the person gave
    /// to a run that is still going.
    pub fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for RunGrantGuard {
    fn drop(&mut self) {
        if self.armed {
            self.store.clear_run(&self.run_id);
        }
    }
}

impl std::fmt::Debug for RunGrantGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunGrantGuard").field("run_id", &self.run_id).field("armed", &self.armed).finish()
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
    /// The resolved project root the standing grants are keyed by (D10):
    /// a grant made in a scratch project never applies to a sensitive one.
    /// Empty is "no project root", a key of its own that applies nowhere
    /// else.
    pub project: String,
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
            project: String::new(),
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

    /// The project root standing grants are keyed by (a canonical path, as
    /// `silk_sandbox::grant_store::project_key` spells it).
    pub fn with_project(mut self, project: impl Into<String>) -> Self {
        self.project = project.into();
        self
    }

    /// Add or replace a tool; registration order is the roster's order.
    pub fn add(&mut self, tool: Arc<dyn Tool>) {
        let name = tool.name().to_string();
        if tool.always_ask() {
            self.grants.bar(&name);
        }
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

    fn permitted(&self, name: &str, role: &RoleGate) -> bool {
        role.permits(name) && self.tools.get(name).is_some_and(|tool| role.permits_risk(tool.risk()))
    }

    fn roster(&self, role: &RoleGate) -> String {
        self.order.iter().filter(|n| self.permitted(n, role)).cloned().collect::<Vec<_>>().join(", ")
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
            ctx.hook(
                HookEvent::ToolDenied,
                kw! {"tool_name" => name, "call_id" => call.call_id, "reason" => "not available to this role"},
            );
            return Prepared::Done(failed(
                &call,
                &format!("Tool '{name}' is not available to the active role."),
                Some("role_denied"),
                Some("Use one of the tools listed in your instructions."),
            ));
        }
        let risk = tool.risk();
        if !ctx.role.permits_risk(risk) {
            let ceiling = ctx.role.max_risk.map(Risk::as_str).unwrap_or("none");
            let why = format!("Tool '{name}' has risk {risk}, above the active role's ceiling of {ceiling}.");
            ctx.hook(
                HookEvent::ToolDenied,
                kw! {"tool_name" => name, "call_id" => call.call_id, "reason" => why.clone()},
            );
            return Prepared::Done(failed(
                &call,
                &why,
                Some("role_denied"),
                Some("Use a tool at or below the role's risk ceiling."),
            ));
        }
        let args = J::Object(call.tool_args.clone());
        let hooked = ctx.hook(
            HookEvent::WrapToolValidate,
            kw! {"tool_name" => name, "call_id" => call.call_id, "args" => args},
        );
        let mut errors = validate::check(&tool.parameters(), &args);
        if let Some(reason) = hooked.denied {
            errors.push(reason);
        }
        if !errors.is_empty() {
            ctx.hook(
                HookEvent::OnToolValidateError,
                kw! {"tool_name" => name, "call_id" => call.call_id, "error" => errors.join("; "), "details" => errors},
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
        if let Err(reason) = tool.check(&call.tool_args) {
            ctx.hook(
                HookEvent::ToolDenied,
                kw! {"tool_name" => name, "call_id" => call.call_id, "reason" => reason},
            );
            return Prepared::Done(failed(
                &call,
                &format!("The call to '{name}' is not allowed: {reason}."),
                Some("not_allowed"),
                Some("The tool's description states its limits."),
            ));
        }
        let floor = tool.floor();
        let load = floor == Floor::Load;
        let always_ask = tool.always_ask();
        if always_ask || [AutoPass::Low, AutoPass::Medium].iter().any(|level| level.grant_name() == name) {
            self.grants.bar(&name);
        }
        let asked_about = self.approval.ask.contains(&floor)
            && !self.grants.covers_scoped(&self.project, &ctx.run_id, &name, floor);
        if load || always_ask || (asked_about && !self.passes_unasked(&call, risk, ctx).await) {
            let decision = self.ask(&call, floor, risk, ctx).await;
            if !decision.approved() {
                let why = decision.reason();
                ctx.hook(
                    HookEvent::ToolDenied,
                    kw! {"tool_name" => name, "call_id" => call.call_id, "reason" => "not approved"},
                );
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
            // A grant that could not be written is a grant that does not
            // exist: the person is asked again next run, which is the whole
            // failure mode, and the approved call still runs (`grants.py`).
            let _ = self.grants.grant_scoped(
                &self.project,
                &ctx.run_id,
                &name,
                floor,
                &decision,
                &ctx.decisions.actor(),
                "",
            );
        }
        Prepared::Run(tool, call)
    }

    /// Whether a call of *risk* runs without its own question: the role's
    /// level (else the toolbox's) covers it, and a person confirmed the level
    /// for this project or this run. The first such call asks for that.
    async fn passes_unasked(&self, call: &ToolCall, risk: Risk, ctx: &BatchCtx) -> bool {
        let level = ctx.role.auto_pass.unwrap_or(self.approval.auto_pass);
        if !level.covers(risk) {
            return false;
        }
        // A confirmation of the higher level holds for the lower one too.
        let confirmed = [AutoPass::Low, AutoPass::Medium].into_iter().any(|given| {
            given.covers(risk)
                && self.grants.covers_scoped(&self.project, &ctx.run_id, given.grant_name(), Floor::Mutating)
        });
        if confirmed {
            return true;
        }
        if self.grants.declined(&ctx.run_id, level) {
            return false;
        }
        let name = level.grant_name();
        let decision = self
            .put(
                DecisionRequest {
                    id: DecisionScope::next_id(),
                    run_id: ctx.run_id.clone(),
                    chain: ctx.decisions.chain().to_vec(),
                    tool: name.to_string(),
                    call_id: call.call_id.clone(),
                    args_preview: format!(
                        "May {name} run without asking in this project? This call: {}. \
                         After a no, every call is asked about on its own.",
                        call.tool_name
                    ),
                    floor: Floor::Mutating,
                    risk: if level == AutoPass::Low { Risk::Low } else { Risk::Medium },
                    reason: String::new(),
                },
                format!("Let {name} run without asking in this project?"),
                ctx,
            )
            .await;
        if !decision.approved() {
            self.grants.decline(&ctx.run_id, level);
            return false;
        }
        let actor = ctx.decisions.actor();
        let note = "runs without asking";
        let _ = self.grants.grant_scoped(
            &self.project,
            &ctx.run_id,
            name,
            Floor::Mutating,
            &decision,
            &actor,
            note,
        );
        true
    }

    async fn ask(&self, call: &ToolCall, floor: Floor, risk: Risk, ctx: &BatchCtx) -> Decision {
        let preview = match floor {
            Floor::ReadOnly | Floor::External => J::Object(call.tool_args.clone()).to_string(),
            // What a program is started with is the whole question: a snippet
            // of Python has to be read before it is allowed.
            Floor::Process => process_preview(&call.tool_args),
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
            risk,
            reason: String::new(),
        };
        self.put(request, format!("Allow '{}'?", call.tool_name), ctx).await
    }

    /// Put *request* to whoever answers this run, and tell the run's stream.
    async fn put(&self, request: DecisionRequest, prompt: String, ctx: &BatchCtx) -> Decision {
        ctx.emit(StreamEvent::DecisionRequest {
            decision_id: request.id.clone(),
            kind: "approval".into(),
            prompt,
            tool_name: request.tool.clone(),
            tool_args: Map::new(),
            risk: request.risk.as_str().into(),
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
        let id = call.call_id.clone();
        let before = ctx.hook(
            HookEvent::BeforeToolExecute,
            kw! {"tool_name" => name, "call_id" => id, "args" => J::Object(call.tool_args.clone())},
        );
        let wrapped = ctx.hook(HookEvent::WrapToolExecute, kw! {"tool_name" => name, "call_id" => id});
        if let Some(reason) = before.denied.or(wrapped.denied) {
            ctx.hook(HookEvent::ToolDenied, kw! {"tool_name" => name, "call_id" => id, "reason" => reason});
            return failed(&call, &format!("Refused by a hook: {reason}"), Some("hook_denied"), None);
        }
        let tctx = ToolCtx {
            call_id: call.call_id.clone(),
            run_id: ctx.run_id.clone(),
            control: ctx.control.clone(),
            signals: ctx.signals.clone(),
            decisions: ctx.decisions.clone(),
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
                let after = ctx.hook(
                    HookEvent::AfterToolExecute,
                    kw! {"tool_name" => name, "call_id" => id, "result" => text},
                );
                self.spilled(&call, replaced_or(after.replaced, text))
            }
            Err(e) => {
                let after = ctx.hook(
                    HookEvent::OnToolExecuteError,
                    kw! {"tool_name" => name, "call_id" => id, "error" => e},
                );
                let e = replaced_or(after.replaced, e);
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

/// A hook's replacement as text, or what there was.
fn replaced_or(replaced: Option<J>, text: String) -> String {
    match replaced {
        Some(J::String(s)) => s,
        Some(other) => other.to_string(),
        None => text,
    }
}

#[async_trait]
impl ToolRegistry for ToolBox {
    fn schemas(&self, role: &RoleGate) -> Vec<ToolSchema> {
        self.order.iter().filter(|n| self.permitted(n, role)).map(|n| self.tools[n].schema()).collect()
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

#[cfg(test)]
mod preview_tests {
    use super::*;

    #[test]
    fn a_programs_arguments_are_readable_and_bounded() {
        let args = |value: J| value.as_object().cloned().unwrap();
        let code = args(json!({"code": "import os\nprint(1)", "timeout": 5}));
        assert_eq!(process_preview(&code), "code:\nimport os\nprint(1)\ntimeout: 5");
        let long = process_preview(&args(json!({"code": "ä".repeat(PROCESS_PREVIEW)})));
        assert!(long.ends_with("… and 6 more characters that are not shown"), "{}", &long[long.len() - 60..]);
    }
}
