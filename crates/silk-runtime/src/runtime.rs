// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `SilkRuntime`: one per process, shared as `Arc<SilkRuntime>`
//! (SILK_RUST_PLAN §4.1).
//!
//! Every live OS resource Silk owns is behind this one object: the model
//! registry (`ClientPool` and `llama-server` pools), the `okf serve` owners,
//! the MCP sessions, the ledgers, the tools, the live runs, the open
//! decisions, the grants and the pins. A port value never *holds* one of
//! those; it names one (§5), and the run looks it up here.
//!
//! ```text
//! SilkRuntime::builder()            ── the only place anything is built
//!     .config(RuntimeConfig::at(dir))     §4.1 dirs, §4.3 threads
//!     .handle(weave_handle)               Weave's tokio, when it has one
//!     .build() -> Result<Arc<SilkRuntime>>
//!         │
//!         ├── shutdown() -> ShutdownReport     §4.1, bounded and in order
//!         └── status()   -> RuntimeStatus      §17.3 silk.runtime.status
//! ```
//!
//! **Why a crate of its own** (§3.1): if this lived in `silk-core`, the core
//! would depend on models, MCP, OKF and the ledger, and could no longer be
//! tested with a fake engine alone. Nothing else in the workspace constructs a
//! manager; `silk-acp` and `silk-cli` take the `Arc` and use it, which is what
//! this crate exists to make possible.
//!
//! **What it deliberately does not do.** It does not own the ACP server (see
//! `silk-acp`), it does not run an agent loop, and it does not re-implement one
//! thing another crate already does well: the pools, the daemon manager, the
//! supervisor, the ledger registry and the tool loader are theirs, and the
//! fields below are those types.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::Serialize;
use silk_core::secrets::SecretResolver;
use silk_core::toolbox::{ApprovalPolicy, GrantStore, Tool, ToolBox};
use silk_ledger::events::RunSink;
use silk_ledger::registry::LedgerRegistry;
use silk_mcp::supervisor::{McpSupervisor, ServerStatus, SupervisorConfig};
use silk_models::llama_pool::{LlamaPoolManager, PoolStatus};
use silk_models::registry::ModelRegistry;
use silk_okf::brocart::{Brocart, BrocartConfig};
use silk_okf::daemon::{DaemonStatus, OkfDaemonManager, Stop};
use silk_sandbox::pins::PinStore;
use silk_sandbox::Sandbox;
use silk_tools::weave::WeaveControlClient;
use silk_tools::{CodeEnv, CraieClient};
use tokio::runtime::{Handle, Runtime as TokioRuntime, RuntimeFlavor};
use tokio::sync::{watch, Mutex as AsyncMutex};

use crate::config::{Limits, RuntimeConfig};
use crate::decisions::DecisionRegistry;
use crate::onnx::{OnnxConfig, OnnxSidecarManager, OnnxSidecarStatus, PluginKind};
use crate::runs::{RunError, RunRegistry};
use crate::status::{
    BoundsRow, GrantsRow, McpRow, OkfRow, OnnxRow, PoolRow, RuntimeStatus, ThreadsRow, ToolsRow, WeaveRow,
};
use crate::tools::{ToolCatalog, ToolFactory};
use crate::vram::{
    VramActionRow, VramBudgetReport, VramEstimateEntry, VramPolicy, VramPolicyEntry, VramRegistry, VramTarget,
};
use crate::vram_ops;

/// The version a status line carries: the crate that built the runtime.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// What can go wrong building the runtime: a directory it cannot create, or a
/// tokio runtime it cannot start.
#[derive(Debug)]
pub enum RuntimeError {
    /// A folder under `~/.weave/silk` could not be created.
    Directory { path: String, detail: String },
    /// The tokio runtime could not be built (a thread limit, the OS).
    Threads(String),
}

impl std::fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RuntimeError::Directory { path, detail } => {
                write!(f, "Silk cannot use '{path}' for its state: {detail}")
            }
            RuntimeError::Threads(detail) => {
                write!(f, "Silk cannot start its async runtime: {detail}")
            }
        }
    }
}

impl std::error::Error for RuntimeError {}

/// The steps of §4.1's teardown, in the order they run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ShutdownStep {
    /// Force-stop every run (§4.4).
    Runs,
    /// Deny every open decision (D36/D38).
    Decisions,
    /// Close every MCP session.
    Mcp,
    /// Stop the sidecars (`llama-server` pools, `okf serve` owners).
    Sidecars,
    /// Flush the ledgers.
    Ledgers,
}

impl ShutdownStep {
    /// All of them, in order: what a test asserts against.
    pub const ORDER: [ShutdownStep; 5] = [
        ShutdownStep::Runs,
        ShutdownStep::Decisions,
        ShutdownStep::Mcp,
        ShutdownStep::Sidecars,
        ShutdownStep::Ledgers,
    ];

    /// The word a report carries.
    pub fn as_str(self) -> &'static str {
        match self {
            ShutdownStep::Runs => "runs",
            ShutdownStep::Decisions => "decisions",
            ShutdownStep::Mcp => "mcp",
            ShutdownStep::Sidecars => "sidecars",
            ShutdownStep::Ledgers => "ledgers",
        }
    }
}

/// How one step ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StepOutcome {
    /// It finished inside its bound.
    Done,
    /// It was cut at its bound; teardown moved on.
    TimedOut,
    /// It ran and reported a failure.
    Failed,
}

/// One teardown step: what it did, how long it took, whether it finished.
#[derive(Clone, Debug, Serialize)]
pub struct StepReport {
    pub step: ShutdownStep,
    pub outcome: StepOutcome,
    pub elapsed_ms: u64,
    /// What happened, in the words a log can keep.
    pub detail: String,
}

/// What [`SilkRuntime::shutdown`] did, step by step (§4.1).
#[derive(Clone, Debug, Serialize)]
pub struct ShutdownReport {
    pub steps: Vec<StepReport>,
    /// True when every step finished inside its bound.
    pub complete: bool,
    pub elapsed_ms: u64,
    /// True when this is the report of an earlier call: a second `shutdown`
    /// changes nothing and says so.
    pub repeated: bool,
}

impl ShutdownReport {
    /// The row for one step, when it ran.
    pub fn step(&self, step: ShutdownStep) -> Option<&StepReport> {
        self.steps.iter().find(|row| row.step == step)
    }

    /// One step's outcome, when it ran.
    pub fn outcome(&self, step: ShutdownStep) -> Option<StepOutcome> {
        self.step(step).map(|row| row.outcome)
    }

    /// The steps that did not finish, by name.
    pub fn unfinished(&self) -> Vec<&'static str> {
        self.steps
            .iter()
            .filter(|row| row.outcome != StepOutcome::Done)
            .map(|row| row.step.as_str())
            .collect()
    }

    /// One line per step, for a log on the way out.
    pub fn describe(&self) -> String {
        let mut out = format!(
            "shutdown {} in {} ms{}",
            if self.complete { "complete" } else { "incomplete" },
            self.elapsed_ms,
            if self.repeated { " (already)" } else { "" }
        );
        for row in &self.steps {
            out.push_str(&format!(
                "\n  {}: {} in {} ms — {}",
                row.step.as_str(),
                match row.outcome {
                    StepOutcome::Done => "done",
                    StepOutcome::TimedOut => "timed out",
                    StepOutcome::Failed => "failed",
                },
                row.elapsed_ms,
                row.detail
            ));
        }
        out
    }
}

/// What [`SilkRuntime::shutdown_blocking`] will not do, and where to go
/// instead (`09` §A6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShutdownBlocked {
    /// The call came from inside a `current_thread` tokio runtime: the single
    /// thread that would drive the teardown is the one waiting on it. Await
    /// [`SilkRuntime::shutdown`] instead.
    CurrentThread,
    /// A runtime flavor this build does not know. Treated like
    /// `current_thread`: refusing is recoverable, deadlocking is not.
    UnknownFlavor,
}

impl ShutdownBlocked {
    /// The sentence a caller logs, and the one the tests assert on.
    pub fn detail(self) -> &'static str {
        match self {
            ShutdownBlocked::CurrentThread => {
                "Silk cannot shut down from inside a current_thread tokio runtime: the thread that \
                 would run the teardown is the one waiting for it. Await SilkRuntime::shutdown() \
                 instead, or call shutdown_blocking() outside the runtime."
            }
            ShutdownBlocked::UnknownFlavor => {
                "Silk cannot shut down from inside this tokio runtime flavor, which it does not \
                 know: awaiting SilkRuntime::shutdown() is the way that cannot deadlock."
            }
        }
    }
}

impl std::fmt::Display for ShutdownBlocked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.detail())
    }
}

impl std::error::Error for ShutdownBlocked {}

/// One per process (§4.1). Shared as `Arc<SilkRuntime>`; every field is the
/// manager that already owns that state.
pub struct SilkRuntime {
    /// §4.3: Weave's shared runtime when it has one, else the one this object
    /// built. Every actor in the fields below is a task on it.
    ///
    /// Step A of the two-release migration (W6.5): read it through
    /// [`SilkRuntime::handle`] from now on. This field becomes `pub(crate)` in
    /// `0.6.0`, so a caller that migrates now needs no further change.
    #[deprecated(
        since = "0.5.1",
        note = "use SilkRuntime::handle() instead; rt will become pub(crate) in 0.6.0"
    )]
    pub rt: Handle,
    /// The runtime this object built, when it built one. Stopped when the
    /// runtime is dropped; `shutdown` leaves it up, because a caller's handle
    /// may be shared.
    owned: Mutex<Option<TokioRuntime>>,
    pub config: RuntimeConfig,
    /// D22: by name, from the environment or `secrets.json`.
    pub secrets: Arc<dyn SecretResolver>,
    /// The `ClientPool` (one `reqwest::Client` per endpoint) and the
    /// `LlamaPoolManager` (§4.2).
    pub models: ModelRegistry,
    /// §11.2/§10.6: one `embroider` model host per **resolved** device,
    /// refcounted by lease, with the idle timer owned here (`--idle 0` on the
    /// host).
    pub onnx: OnnxSidecarManager,
    /// §10.7: one `bobine-plugin` converter host per **resolved** device.
    pub converters: OnnxSidecarManager,
    /// §12.2: one `okf serve` owner per canonical database path.
    pub okf: OkfDaemonManager,
    /// §10.8/D12: the client for the `opticswolf/brocart` knowledge-graph
    /// plugin; agent knowledge tools go through this handle.
    pub brocart: Brocart,
    /// OKFGRAPH plan §8.2: the `craie.*` client the `code` tools call — over
    /// [`weave`](Self::weave)'s control channel inside Weave, a lazily started
    /// `craie serve` on stdio otherwise.
    pub craie: CraieClient,
    /// §13: one session per `(node_uid, server_id)`, kept across runs.
    pub mcp: McpSupervisor,
    /// §4.2 `LedgerRegistry`: one session database handle per canonical path.
    pub ledgers: LedgerRegistry,
    /// §9: native tool factories and the pin-checked WASM components.
    pub tools: ToolCatalog,
    /// §4.2 `RunRegistry`: every live run, by id and by node.
    pub runs: RunRegistry,
    /// §4.2 `DecisionRegistry`: every open decision in the process (D59).
    pub decisions: DecisionRegistry,
    /// D35: `AllowAlways` grants, shared with every `ToolBox` this runtime
    /// builds. One store, because a grant is a promise to the person, not to a
    /// run.
    pub grants: Arc<GrantStore>,
    /// §9.6: set by `weave-silk`; `None` under `silk-cli`.
    pub weave: Option<WeaveControlClient>,
    /// §20 (M8): the policies a person set, the estimates loaders reported,
    /// and the ceiling to hold to. Empty at startup, which is what keeps every
    /// loader's own placement until somebody says otherwise.
    pub vram: VramRegistry,
    /// The first report, so a second `shutdown` is a no-op that says what the
    /// first one did.
    report: AsyncMutex<Option<ShutdownReport>>,
}

impl std::fmt::Debug for SilkRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SilkRuntime")
            .field("root", &self.config.root)
            .field("runs", &self.runs.len())
            .field("decisions", &self.decisions.len())
            .finish_non_exhaustive()
    }
}

impl SilkRuntime {
    /// The builder: the one place a manager is constructed (§4.1).
    pub fn builder() -> RuntimeBuilder {
        RuntimeBuilder::default()
    }

    /// §4.3: the tokio [`Handle`] every actor in this object is a task on —
    /// Weave's shared runtime when the builder was given one, else the one
    /// this object built.
    ///
    /// The supported way to reach it (W6.5 step A). `spawn`, `block_on` and
    /// `runtime_flavor` all read the same through the reference this returns,
    /// so `runtime.handle().spawn(..)` is the one-line migration off `rt`,
    /// which becomes `pub(crate)` in `0.6.0`.
    #[allow(deprecated)]
    pub fn handle(&self) -> &Handle {
        &self.rt
    }

    /// The pins D3 approvals live in — the catalog's store, not a second copy
    /// of the file (§8.5).
    pub fn pins(&self) -> &PinStore {
        &self.tools.loader().pins
    }

    /// Whether a shutdown has begun. A node that is mid-`compute` asks this
    /// before it starts something new.
    pub fn is_shutting_down(&self) -> bool {
        // The registry owns the flag: it is the thing that has to refuse a run,
        // and a second copy here is how the two disagree.
        self.runs.is_closing()
    }

    /// The flag as a receiver, so a task can wait for the teardown instead of
    /// polling it.
    pub fn shutdown_token(&self) -> watch::Receiver<bool> {
        self.runs.closing()
    }

    /// T7/D85: a fresh redacted event log for one run.
    ///
    /// One sink per run, not one per process: `RunSink` opens its file from the
    /// first event's `run_id` and never rotates, so a single process-wide sink
    /// would write run B into run A's file.
    pub fn run_sink(&self) -> RunSink {
        self.config.sink()
    }

    /// The `ToolBox` a run gets: the catalog's tools, the approval policy the
    /// run was started with, and the standing grants (§6.5 step 4, D35).
    ///
    /// Two things are bound here rather than left to the caller. The sandbox
    /// refuses `config.root` (`~/.weave/silk`) whatever its rules say — a
    /// durable "always allow `write_file`" record is exactly the thing an
    /// agent must not be able to author (D34/D35) — and the grants are keyed
    /// by the *resolved* project root, so a grant made in a scratch project
    /// never covers a sensitive one (D10).
    ///
    /// Refused once the teardown has begun, like the run it is for: a toolbox
    /// exists to serve a run, and no run may start then.
    pub fn toolbox(&self, sandbox: Arc<Sandbox>, approval: ApprovalPolicy) -> Result<ToolBox, RunError> {
        if self.is_shutting_down() {
            return Err(RunError::ShuttingDown);
        }
        let sandbox = self.protected(sandbox);
        let project = silk_sandbox::project_key(Some(sandbox.root()));
        let root = sandbox.root().to_path_buf();
        let mut toolbox = self.tools.toolbox(sandbox, approval, self.grants.clone()).with_project(project);
        if self.config.code_tools {
            for tool in self.code_tools(&root, None) {
                toolbox.add(tool);
            }
        }
        Ok(toolbox)
    }

    /// OKFGRAPH plan §8.2: the `code` tools over [`craie`](Self::craie), acting
    /// on the project at *root*. *session* is the conversation id mutations
    /// carry as `session_id` (the run id when `None`).
    pub fn code_tools(&self, root: &std::path::Path, session: Option<&str>) -> Vec<Arc<dyn Tool>> {
        let mut env = CodeEnv::new(root);
        if let Some(session) = session {
            env = env.with_session(session);
        }
        silk_tools::code_tools(self.craie.clone(), env)
    }

    /// `sandbox`, with this runtime's own state refused — §4.1's root and
    /// [`RuntimeConfig::state_paths`], so a state file the config puts outside
    /// the root is as untouchable as one under `~/.weave/silk` (D34). A
    /// sandbox that already protects one of them keeps it.
    pub fn protected(&self, sandbox: Arc<Sandbox>) -> Arc<Sandbox> {
        let mut sandbox = sandbox;
        for path in self.config.state_paths() {
            if sandbox.is_protected(&path) {
                continue;
            }
            sandbox = Arc::new(sandbox.as_ref().clone().with_protected_dir(path));
        }
        sandbox
    }

    /// §17.3 `silk.runtime.status`: a snapshot of every manager, taken without
    /// stopping any of them.
    pub async fn status(&self) -> RuntimeStatus {
        let models = pool_rows(self.models.pools(), &self.vram).await;
        let mut onnx = onnx_rows(&self.onnx, &self.vram).await;
        onnx.extend(onnx_rows(&self.converters, &self.vram).await);
        onnx.sort_by(|left, right| {
            left.device.cmp(&right.device).then_with(|| left.plugin.cmp(&right.plugin))
        });
        let okf = okf_rows(&self.okf, &self.vram).await;
        let vram = vram_ops::summary(&self.vram, &models, &onnx, &okf);
        let mcp = mcp_rows(&self.mcp).await;
        RuntimeStatus {
            version: CRATE_VERSION.to_string(),
            root: self.config.root.display().to_string(),
            runs_dir: self.config.runs_dir.display().to_string(),
            secrets_file: self.config.secrets_file.as_ref().map(|path| path.display().to_string()),
            shutting_down: self.is_shutting_down(),
            threads: threads_row(&self.owned, &self.config.limits),
            bounds: bounds_row(&self.config.limits),
            models,
            onnx,
            okf,
            vram,
            mcp,
            ledgers: self.ledgers.paths().await,
            tools: tools_row(&self.tools, self.pins()),
            runs: self.runs.snapshots(),
            runs_finished: self.runs.finished(),
            decisions: self.decisions.list(),
            grants: grants_row(&self.grants, &self.config.grants_file),
            pins: self.pins().all().len(),
            weave: weave_row(self.weave.as_ref()),
        }
    }

    // -- §20 (M8): the explicit VRAM manager --------------------------------

    /// Record what a person decided about *target*'s placement (§20).
    ///
    /// A **target** is the name a manager already uses and [`status`](Self::status)
    /// reports: a pool id (`gguf:<stem>`), `onnx:<device>`, or `okf:<db>`.
    ///
    /// Recording only — nothing is restarted, moved or stopped here. A store
    /// that acted would make reading a saved graph a placement decision, and
    /// M8's first rule is that a loader's placement is unchanged until somebody
    /// says otherwise. [`apply_vram_policy`](Self::apply_vram_policy) carries a
    /// policy out, and [`enforce_vram_budget`](Self::enforce_vram_budget) is
    /// what holds a ceiling.
    pub fn set_vram_policy(&self, target: impl Into<String>, policy: VramPolicy) -> VramPolicyEntry {
        vram_ops::set_policy(&self.vram, target, policy)
    }

    /// The policy recorded for *target*, when one is.
    pub fn vram_policy(&self, target: &str) -> Option<VramPolicyEntry> {
        self.vram.entry(target)
    }

    /// Every recorded policy, by target.
    pub fn vram_policies(&self) -> Vec<VramPolicyEntry> {
        self.vram.policies()
    }

    /// Record what a loader measured: *target* holds *estimated_mb* on
    /// *device* (§20).
    ///
    /// This is where an ONNX host's or a graph owner's number comes from. Silk
    /// does not read another process's allocator: a sidecar that knows what it
    /// loaded says so, and one that does not leaves `status()`'s row as `None`
    /// rather than as a zero a budget would take for free.
    pub fn note_vram_estimate(
        &self,
        target: impl Into<String>,
        device: impl Into<String>,
        estimated_mb: u64,
        note: impl Into<String>,
    ) -> VramEstimateEntry {
        self.vram.note_estimate(target, device, estimated_mb, note)
    }

    /// Everything the runtime holds room for, as an enforcement sees it — read
    /// from [`status`](Self::status), so a budget and the panel beside it can
    /// never disagree.
    pub async fn vram_targets(&self) -> Vec<VramTarget> {
        vram_ops::targets(&self.status().await)
    }

    /// Stop one `llama-server` pool, giving back the room it held (§20).
    ///
    /// A pinned pool is refused: the pin is the person's own statement, and an
    /// unload that quietly overrode it would make the policy a decoration. The
    /// answer names the policy to change. A pool that is already gone answers
    /// the way a second eject always has.
    pub async fn evict_pool(&self, target: &str) -> Result<String, String> {
        vram_ops::evict(&self.vram, self.models.pools(), target).await
    }

    /// Carry out *target*'s recorded policy, and say what it did (§20).
    ///
    /// * [`VramPolicy::DemoteCpu`] on a pool that is on an accelerator restarts
    ///   it with `--n-gpu-layers 0`: the model keeps serving from RAM, which is
    ///   the difference between a demote and an evict.
    /// * [`VramPolicy::PinGpu`] on a pool that had been demoted puts the
    ///   server's own offload back.
    /// * anything else — a policy that only decides *who* goes first, a sidecar
    ///   whose device its own loader chose, a name nothing is running under —
    ///   is a `Keep` with the sentence saying why.
    ///
    /// Nothing is ever moved for a target with no policy: `Default` is the
    /// absence of a decision.
    pub async fn apply_vram_policy(&self, target: &str) -> Result<VramActionRow, String> {
        vram_ops::apply_policy(&self.vram, self.models.pools(), &self.status().await, target).await
    }

    /// Hold a ceiling: demote what a person marked `demote_cpu`, then stop
    /// `evictable` pools until the estimate fits (§20, M8).
    ///
    /// The rules are [`eviction_order`](crate::vram::eviction_order)'s, and they
    /// are deliberately dull: an idle target goes before a busy one, the largest
    /// first, a pinned one never, an unmeasured one never (evicting on a guess is
    /// how a model that fitted gets stopped), and nothing at all is touched
    /// without a budget. Passing `Some(mb)` also records the budget; `None` uses
    /// the one already recorded, and enforces nothing when there is none.
    pub async fn enforce_vram_budget(&self, budget_mb: Option<u64>) -> VramBudgetReport {
        if budget_mb.is_some() {
            self.vram.set_budget(budget_mb);
        }
        vram_ops::enforce(&self.vram, self.models.pools(), &self.status().await, budget_mb).await
    }

    /// §4.1: the lifecycle, in order and bounded.
    ///
    /// 1. **runs** — a force stop on every run (§4.4), bounded; a run that
    ///    outlasts the bound is cut with the abort handle it attached.
    /// 2. **decisions** — every open decision is denied, its own run's first
    ///    (D36/D38).
    /// 3. **mcp** — every MCP session closes (2 s).
    /// 4. **sidecars** — the `llama-server` pools, plugin hosts, the `okf serve`
    ///    owners, an owned Brocart plugin and a standalone `craie serve` (5 s).
    ///    Nothing is killed: `okf` leases go back and the daemon exits on its own
    ///    idle timer (§12.2); a joined Brocart is left running; `craie serve`
    ///    gets EOF on stdin and is killed only if it does not exit.
    /// 5. **ledgers** — every open session database releases its daemon
    ///    lease; the server flushes and exits on its own idle timer.
    ///
    /// Idempotent: the second call returns the first call's report with
    /// `repeated` set, and touches nothing.
    pub async fn shutdown(&self) -> ShutdownReport {
        let mut finished = self.report.lock().await;
        if let Some(done) = finished.as_ref() {
            let mut again = done.clone();
            again.repeated = true;
            return again;
        }
        let started = Instant::now();
        // §4.1: from here on, nothing new starts. Set before step 1 looks, so
        // any run registered before this point is in the map step 1 stops.
        self.runs.begin_shutdown();
        let steps = vec![
            self.shutdown_runs().await,
            self.shutdown_decisions().await,
            self.shutdown_mcp().await,
            self.shutdown_sidecars().await,
            self.shutdown_ledgers().await,
        ];
        let complete = steps.iter().all(|row| row.outcome == StepOutcome::Done);
        let report = ShutdownReport {
            steps,
            complete,
            elapsed_ms: started.elapsed().as_millis() as u64,
            repeated: false,
        };
        *finished = Some(report.clone());
        report
    }

    /// [`shutdown`](Self::shutdown) for a caller that is not async — Weave's
    /// window close, `silk-cli`'s exit path.
    ///
    /// Three callers, three answers (`09` §A6):
    ///
    /// * **Outside a tokio runtime** — this runtime's own `block_on` drives
    ///   the teardown here, on the calling thread.
    /// * **Inside a `MultiThread` runtime** — Weave's, which this object
    ///   usually shares: `block_in_place` hands this worker's other tasks to a
    ///   sibling thread first, which is what makes the nested `block_on`
    ///   legal. The teardown still runs to completion.
    /// * **Inside a `CurrentThread` runtime** — there is no sibling thread to
    ///   hand them to, so blocking would stop the only thread that can run the
    ///   teardown: a deadlock. [`ShutdownBlocked::CurrentThread`] says so
    ///   instead, and the caller awaits [`shutdown`](Self::shutdown).
    ///
    /// A flavor tokio adds later gets the same refusal rather than a guess.
    pub fn shutdown_blocking(&self) -> Result<ShutdownReport, ShutdownBlocked> {
        match Handle::try_current() {
            Err(_) => Ok(self.handle().block_on(self.shutdown())),
            Ok(current) => match current.runtime_flavor() {
                RuntimeFlavor::MultiThread => {
                    Ok(tokio::task::block_in_place(|| self.handle().block_on(self.shutdown())))
                }
                RuntimeFlavor::CurrentThread => Err(ShutdownBlocked::CurrentThread),
                _ => Err(ShutdownBlocked::UnknownFlavor),
            },
        }
    }

    /// §4.1 step 1.
    async fn shutdown_runs(&self) -> StepReport {
        let started = Instant::now();
        let bound = self.config.limits.runs;
        let (asked, drained) = self.runs.force_stop_all(bound).await;
        let (outcome, detail) = if drained {
            (StepOutcome::Done, format!("{asked} run(s) force-stopped"))
        } else {
            let cut = self.runs.abort_all();
            let left: Vec<String> = self.runs.list().iter().map(|run| run.run_id().to_string()).collect();
            (
                StepOutcome::TimedOut,
                format!(
                    "{asked} run(s) asked, {} still live after {} ms; {cut} cut with abort ({})",
                    left.len(),
                    bound.as_millis(),
                    left.join(", ")
                ),
            )
        };
        StepReport {
            step: ShutdownStep::Runs,
            outcome,
            elapsed_ms: started.elapsed().as_millis() as u64,
            detail,
        }
    }

    /// §4.1 step 2.
    async fn shutdown_decisions(&self) -> StepReport {
        let started = Instant::now();
        let bound = self.config.limits.decisions;
        let run_ids: Vec<String> = self.runs.list().iter().map(|run| run.run_id().to_string()).collect();
        // No IO and no `.await`: the bound is here so every step of the report
        // has the same shape, and so a wedged inbox shows up as a step rather
        // than as a hang.
        let denied = tokio::time::timeout(bound, async {
            let mut denied = 0;
            for run_id in &run_ids {
                denied += self.decisions.cancel_run(run_id);
            }
            denied + self.decisions.deny_all("the Silk runtime is shutting down")
        })
        .await;
        let (outcome, detail) = match denied {
            Ok(denied) => (StepOutcome::Done, format!("{denied} open decision(s) denied")),
            Err(_) => (
                StepOutcome::TimedOut,
                format!("the decision registry did not answer within {} ms", bound.as_millis()),
            ),
        };
        StepReport {
            step: ShutdownStep::Decisions,
            outcome,
            elapsed_ms: started.elapsed().as_millis() as u64,
            detail,
        }
    }

    /// §4.1 step 3.
    async fn shutdown_mcp(&self) -> StepReport {
        let started = Instant::now();
        let bound = self.config.limits.mcp;
        let closed = tokio::time::timeout(bound, self.mcp.shutdown()).await;
        let (outcome, detail) = match closed {
            Ok(closed) => (StepOutcome::Done, format!("{closed} MCP session(s) closed")),
            Err(_) => (
                StepOutcome::TimedOut,
                format!("the MCP supervisor did not answer within {} ms", bound.as_millis()),
            ),
        };
        StepReport {
            step: ShutdownStep::Mcp,
            outcome,
            elapsed_ms: started.elapsed().as_millis() as u64,
            detail,
        }
    }

    /// §4.1 step 4.
    ///
    /// The families stop at the same time: a wedged `llama-server` must not eat
    /// the plugin hosts' share of the bound. Each sidecar is announced
    /// (`/admin/shutdown`) and then enforced on its own timer, so "5 s" is a
    /// ceiling and not a per-process cost.
    async fn shutdown_sidecars(&self) -> StepReport {
        let started = Instant::now();
        let bound = self.config.limits.sidecars;
        let stopped = tokio::time::timeout(bound, async {
            let (pools, onnx, converters, okf, brocart, craie) = tokio::join!(
                async {
                    match self.models.pools() {
                        Some(pools) => {
                            let live = pools.status().await.len();
                            pools.shutdown().await;
                            live
                        }
                        None => 0,
                    }
                },
                self.onnx.shutdown(bound),
                self.converters.shutdown(bound),
                self.okf.shutdown(),
                self.brocart.shutdown(),
                self.craie.shutdown(),
            );
            let released = okf.iter().filter(|(_, stop)| matches!(stop, Stop::Released)).count();
            let left = okf.len() - released;
            let sidecars = onnx + converters;
            let brocart = usize::from(brocart);
            let craie = usize::from(craie);
            format!(
                "{pools} llama pool(s) stopped; {sidecars} onnx sidecar(s) stopped; \
                 {brocart} brocart plugin(s) stopped; {craie} craie serve(s) stopped; \
                 {released} okf lease(s) released, {left} owner(s) left running"
            )
        })
        .await;
        let (outcome, detail) = match stopped {
            Ok(detail) => (StepOutcome::Done, detail),
            Err(_) => {
                (StepOutcome::TimedOut, format!("the sidecars did not stop within {} ms", bound.as_millis()))
            }
        };
        StepReport {
            step: ShutdownStep::Sidecars,
            outcome,
            elapsed_ms: started.elapsed().as_millis() as u64,
            detail,
        }
    }

    /// §4.1 step 5: release the session lease of every open session database.
    async fn shutdown_ledgers(&self) -> StepReport {
        let started = Instant::now();
        let bound = self.config.limits.ledgers;
        let open = self.ledgers.len().await;
        let closed = tokio::time::timeout(bound, self.ledgers.close_all()).await;
        let (outcome, detail) = match closed {
            Ok(Ok(closed)) => (StepOutcome::Done, format!("{closed} of {open} session lease(s) released")),
            Ok(Err(e)) => (StepOutcome::Failed, format!("{open} open: {e}")),
            Err(_) => (
                StepOutcome::TimedOut,
                format!("{open} session lease(s) still held after {} ms", bound.as_millis()),
            ),
        };
        StepReport {
            step: ShutdownStep::Ledgers,
            outcome,
            elapsed_ms: started.elapsed().as_millis() as u64,
            detail,
        }
    }
}

/// The `llama-server` pools, each with the policy a person set for it (§20).
async fn pool_rows(pools: Option<&LlamaPoolManager>, vram: &VramRegistry) -> Vec<PoolRow> {
    let Some(pools) = pools else {
        return Vec::new();
    };
    pools.status().await.into_iter().map(|pool| pool_row(pool, vram)).collect()
}

/// One pool's row. The device is read from the row before its fields move out.
fn pool_row(pool: PoolStatus, vram: &VramRegistry) -> PoolRow {
    let device = pool.device().to_string();
    let vram_policy = vram.policy(&pool.id).as_str().to_string();
    PoolRow {
        id: pool.id.clone(),
        model: pool.model,
        url: pool.url,
        state: pool.state.as_str().to_string(),
        slots: pool.slots,
        in_flight: pool.in_flight,
        restarts: pool.restarts,
        backend: pool.backend,
        pid: pool.pid,
        device,
        gpu_layers: pool.gpu_layers,
        estimated_vram_mb: pool.estimated_vram_mb,
        vram_policy,
        error: pool.error,
    }
}

/// The plugin hosts (`embroider` and `bobine-plugin`), each with the estimate
/// its own loader reported and the policy beside it (§11.2, §20, §10.6, §10.7).
async fn onnx_rows(onnx: &OnnxSidecarManager, vram: &VramRegistry) -> Vec<OnnxRow> {
    onnx.status().await.into_iter().map(|sidecar| onnx_row(sidecar, vram)).collect()
}

/// One host's row: `None` when nothing reported an estimate, never a zero.
fn onnx_row(sidecar: OnnxSidecarStatus, vram: &VramRegistry) -> OnnxRow {
    let target = vram_ops::host_target_name(&sidecar.plugin, &sidecar.device);
    OnnxRow {
        plugin: sidecar.plugin,
        estimated_vram_mb: vram.estimate(&target).map(|row| row.estimated_mb),
        vram_policy: vram.policy(&target).as_str().to_string(),
        device: sidecar.device,
        url: sidecar.url,
        pid: sidecar.pid,
        state: sidecar.state,
        leases: sidecar.leases,
        engine_version: sidecar.engine_version,
        views: sidecar.views,
    }
}

/// The `okf serve` owners, sorted by database path so a dock's diff shows what
/// changed rather than a reshuffled list (§12.2).
async fn okf_rows(okf: &OkfDaemonManager, vram: &VramRegistry) -> Vec<OkfRow> {
    let mut rows: Vec<OkfRow> = okf.status().await.into_iter().map(|daemon| okf_row(daemon, vram)).collect();
    rows.sort_by(|left, right| left.db.cmp(&right.db));
    rows
}

/// One graph owner's row. It is filed under `okf:<db>`, which is the name a
/// policy about it uses.
fn okf_row(daemon: DaemonStatus, vram: &VramRegistry) -> OkfRow {
    let db = daemon.db.display().to_string();
    let target = vram_ops::okf_target(&db);
    OkfRow {
        estimated_vram_mb: vram.estimate(&target).map(|row| row.estimated_mb),
        vram_policy: vram.policy(&target).as_str().to_string(),
        db,
        url: daemon.url,
        owned: daemon.owned,
        version: daemon.version,
        contract: daemon.contract,
        pid: daemon.pid,
        leases: daemon.leases,
        jobs: daemon.jobs,
        idle_exit: daemon.idle_exit,
    }
}

/// One row per MCP session (§13).
async fn mcp_rows(mcp: &McpSupervisor) -> Vec<McpRow> {
    mcp.status(None).await.into_iter().map(mcp_row).collect()
}

/// One MCP session's row: the state word a dock shows, and the last error it
/// reported, if one is still standing.
fn mcp_row(server: ServerStatus) -> McpRow {
    McpRow {
        node: server.node_uid,
        server: server.server_id,
        state: server.state.label(),
        tools: server.tools,
        last_error: server.last_error,
        notice: server.notice,
    }
}

/// Which runtime the managers are on (§4.3): Weave's, or the one this object
/// built.
fn threads_row(owned: &Mutex<Option<TokioRuntime>>, limits: &Limits) -> ThreadsRow {
    ThreadsRow {
        external_handle: owned.lock().map(|owned| owned.is_none()).unwrap_or(true),
        worker_threads: limits.worker_threads,
        blocking_threads: limits.blocking_threads,
    }
}

/// The bound §4.1 gives each teardown step, in milliseconds.
fn bounds_row(limits: &Limits) -> BoundsRow {
    BoundsRow {
        runs_ms: limits.runs.as_millis() as u64,
        decisions_ms: limits.decisions.as_millis() as u64,
        mcp_ms: limits.mcp.as_millis() as u64,
        sidecars_ms: limits.sidecars.as_millis() as u64,
        ledgers_ms: limits.ledgers.as_millis() as u64,
    }
}

/// The tools row: where the pins live, what was bound, what a person loaded and
/// could not be bound for a run.
fn tools_row(tools: &ToolCatalog, pins: &PinStore) -> ToolsRow {
    ToolsRow { pins_file: pins.path.display().to_string(), loaded: tools.loaded(), refused: tools.refused() }
}

/// The standing grants (D35), with the file they live in.
fn grants_row(grants: &GrantStore, grants_file: &Path) -> GrantsRow {
    GrantsRow {
        always: grants.standing(),
        grants_file: grants_file.display().to_string(),
        records: grants.all_grants(),
    }
}

/// §9.6: Weave's control client, when this process runs inside Weave.
fn weave_row(weave: Option<&WeaveControlClient>) -> Option<WeaveRow> {
    let client = weave?;
    Some(WeaveRow { revision: client.info().revision.clone(), methods: client.info().methods.len() })
}

impl Drop for SilkRuntime {
    fn drop(&mut self) {
        // A runtime cannot be dropped from inside async code, and this object
        // often is (its last `Arc` is dropped by a task). `shutdown_background`
        // never blocks, so it is safe from either place.
        let owned = self.owned.lock().map(|mut owned| owned.take()).unwrap_or(None);
        if let Some(runtime) = owned {
            runtime.shutdown_background();
        }
    }
}

/// The one place a manager is constructed (§4.1).
///
/// ```text
/// SilkRuntime::builder()
///     .config(RuntimeConfig::at(tmp))     // or .root(dir)
///     .handle(tokio::runtime::Handle::current())
///     .build()?
/// ```
#[derive(Default)]
pub struct RuntimeBuilder {
    config: Option<RuntimeConfig>,
    handle: Option<Handle>,
    secrets: Option<Arc<dyn SecretResolver>>,
    native: Option<ToolFactory>,
    weave: Option<WeaveControlClient>,
    mcp: Option<SupervisorConfig>,
    onnx: Option<OnnxConfig>,
    bobine: Option<OnnxConfig>,
    brocart: Option<BrocartConfig>,
    brocart_client: Option<Brocart>,
    craie: Option<CraieClient>,
}

impl std::fmt::Debug for RuntimeBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimeBuilder")
            .field("config", &self.config)
            .field("external_handle", &self.handle.is_some())
            .finish_non_exhaustive()
    }
}

impl RuntimeBuilder {
    /// Every path and bound (§4.1). Defaults to `~/.weave/silk`.
    pub fn config(mut self, config: RuntimeConfig) -> Self {
        self.config = Some(config);
        self
    }

    /// The state root, keeping every other default: `~/.weave/silk` for the
    /// process, a temporary directory for a test.
    pub fn root(mut self, root: impl Into<std::path::PathBuf>) -> Self {
        self.config = Some(RuntimeConfig::at(root));
        self
    }

    /// §4.3: Weave's shared runtime. Without one, the builder starts its own
    /// with `min(8, cores)` workers and a blocking pool of 64.
    pub fn handle(mut self, handle: Handle) -> Self {
        self.handle = Some(handle);
        self
    }

    /// D22: a resolver of the caller's choosing (a test that must not read
    /// `~/.weave/silk/secrets.json`).
    pub fn secrets(mut self, secrets: Arc<dyn SecretResolver>) -> Self {
        self.secrets = Some(secrets);
        self
    }

    /// §9.2: the native tools every run of this process starts from. The
    /// default is the file tools and `ripgrep_search`.
    pub fn native_tools(mut self, native: ToolFactory) -> Self {
        self.native = Some(native);
        self
    }

    /// §9.6: Weave's control client, when the runtime runs inside Weave.
    pub fn weave(mut self, client: WeaveControlClient) -> Self {
        self.weave = Some(client);
        self
    }

    /// OKFGRAPH plan §8.2: the `craie.*` client, when the caller has its own (a
    /// host's transport, a test's fake). Without one the runtime goes over
    /// [`weave`](Self::weave) when it has a control client, and starts
    /// `craie serve` from [`RuntimeConfig::craie`] otherwise.
    pub fn craie(mut self, client: CraieClient) -> Self {
        self.craie = Some(client);
        self
    }

    /// §13: the supervisor's own knobs (backoff, tick, a test's connector).
    pub fn mcp_config(mut self, config: SupervisorConfig) -> Self {
        self.mcp = Some(config);
        self
    }

    /// §11.2/§10.6: how the `embroider` model host is found, started and
    /// stopped. A test names the binary it just built and a 100 ms idle.
    pub fn onnx_config(mut self, config: OnnxConfig) -> Self {
        self.onnx = Some(config);
        self
    }

    /// §10.7: how the `bobine-plugin` converter host is found, started and
    /// stopped. A test names the binary it just built and a 100 ms idle.
    pub fn bobine_config(mut self, config: OnnxConfig) -> Self {
        self.bobine = Some(config);
        self
    }

    /// §10.8/D12: how the `opticswolf/brocart` plugin is found, started and
    /// stopped. A test names the binary and discovery directory it just built.
    pub fn brocart_config(mut self, config: BrocartConfig) -> Self {
        self.brocart = Some(config);
        self
    }

    /// OKFGRAPH plan §7.3: the Brocart client itself, when the caller has one
    /// (Silk's Weave plugin routes `brocart.*` over its control channel with
    /// [`Brocart::routed`]). Beats [`brocart_config`](Self::brocart_config).
    pub fn brocart(mut self, client: Brocart) -> Self {
        self.brocart_client = Some(client);
        self
    }

    /// Build it: `Arc<SilkRuntime>`, the one handle every other part of Silk
    /// holds.
    #[allow(deprecated)] // The deprecated `rt` field is still what is built.
    pub fn build(self) -> Result<Arc<SilkRuntime>, RuntimeError> {
        let config = self.config.unwrap_or_default();
        config.prepare().map_err(|e| RuntimeError::Directory {
            path: config.runs_dir.display().to_string(),
            detail: e.to_string(),
        })?;
        // §4.3: Weave's handle when it has one, else our own; `owned` keeps the
        // runtime alive for as long as this object is.
        let (rt, owned) = match self.handle {
            Some(handle) => (handle, None),
            None => {
                let limits = &config.limits;
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(limits.worker_threads.max(1))
                    .max_blocking_threads(limits.blocking_threads.max(1))
                    .enable_all()
                    .build()
                    .map_err(|e| RuntimeError::Threads(e.to_string()))?;
                let handle = runtime.handle().clone();
                (handle, Some(runtime))
            }
        };
        let secrets: Arc<dyn SecretResolver> =
            self.secrets.unwrap_or_else(|| Arc::new(config.secrets()) as Arc<dyn SecretResolver>);
        // D35: one grant store, in `grants.json`, shared by every `ToolBox`
        // and by the run registry (whose registrations clear a run's
        // `AllowRun` grants when they drop).
        let grants = config.grants();
        // Every actor below is a task: `enter` is what makes that legal here,
        // outside an async fn. No `.await` happens while it is held.
        let entered = rt.enter();
        let pools = LlamaPoolManager::new();
        let models = ModelRegistry::new(secrets.clone()).with_pools(pools);
        let mcp_config = self.mcp.unwrap_or_else(|| SupervisorConfig::new(secrets.clone()));
        let mcp = McpSupervisor::start(mcp_config);
        // §11.2/§10.6-10.7: the plugin host managers release on the runtime's
        // own threads, so a lease dropped outside async code still counts away.
        let onnx = OnnxSidecarManager::with_config(
            config.limits.onnx_idle,
            self.onnx.unwrap_or_default().with_root(config.root.clone()).for_plugin(PluginKind::Embroider),
        )
        .with_handle(rt.clone());
        let converters = OnnxSidecarManager::with_config(
            config.limits.onnx_idle,
            self.bobine.unwrap_or_default().with_root(config.root.clone()).for_plugin(PluginKind::Bobine),
        )
        .with_handle(rt.clone());
        let native = self.native;
        let tools = match native {
            Some(native) => ToolCatalog::with_native(config.pins(), native),
            None => ToolCatalog::new(config.pins()),
        };
        drop(entered);
        let ledger_daemon = config.ledger_daemon.clone();
        let brocart = match self.brocart_client {
            Some(client) => client,
            None => Brocart::with_config(self.brocart.unwrap_or_else(|| config.brocart.clone())),
        };
        let craie = match (self.craie, self.weave.as_ref()) {
            (Some(client), _) => client,
            (None, Some(weave)) => CraieClient::over_weave(weave.clone()),
            (None, None) => CraieClient::standalone(config.craie.clone()),
        };
        Ok(Arc::new(SilkRuntime {
            rt,
            owned: Mutex::new(owned),
            config,
            secrets,
            models,
            onnx,
            converters,
            okf: OkfDaemonManager::new(),
            brocart,
            craie,
            mcp,
            ledgers: LedgerRegistry::with_options(ledger_daemon),
            tools,
            runs: RunRegistry::with_grants(grants.clone()),
            decisions: DecisionRegistry::new(),
            grants,
            weave: self.weave,
            vram: VramRegistry::new(),
            report: AsyncMutex::new(None),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use silk_sandbox::Access;
    use std::time::Duration;

    /// M6: the sandbox refuses Silk's own state whatever the grants say (D34),
    /// and "its own state" is wherever the config says it is. A deployment that
    /// keeps `grants.json` beside its database, or a test that points
    /// `secrets_file` somewhere it owns, must be as untouchable as the default
    /// `~/.weave/silk` layout — otherwise the record that says "always allow
    /// `write_file`" is a file the agent can author.
    #[test]
    fn state_files_outside_the_root_are_refused_too() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("silk");
        let elsewhere = tmp.path().join("elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        let mut config = crate::config::RuntimeConfig::at(&root).environment_only();
        config.grants_file = elsewhere.join("grants.json");
        config.pins_file = elsewhere.join("suite_pins.json");
        config.secrets_file = Some(elsewhere.join("secrets.json"));
        let rt = SilkRuntime::builder().config(config).build().expect("the runtime builds");

        // The sandbox a run gets, over a project that holds the state files.
        let sandbox = Arc::new(Sandbox::open(tmp.path()).expect("a sandbox over the project"));
        let sandbox = rt.protected(sandbox);

        for rel in [
            "elsewhere/grants.json",
            "elsewhere/grants.json.lock",
            "elsewhere/suite_pins.json",
            "elsewhere/secrets.json",
        ] {
            for access in [Access::Read, Access::Write] {
                let err = sandbox.resolve(rel, access).expect_err("Silk's own state, wherever it lives");
                assert!(err.contains("Silk's own state"), "{rel} {access:?}: {err}");
            }
        }

        // The project beside them is still a project.
        std::fs::write(tmp.path().join("notes.md"), b"# notes").unwrap();
        assert!(sandbox.resolve("notes.md", Access::Read).is_ok(), "an ordinary file is still readable");
        assert!(
            !sandbox.is_protected(&silk_sandbox::path::canonical(&tmp.path().join("notes.md")).unwrap()),
            "and it is not Silk's state"
        );
    }

    /// A runtime over `root` that reads no `secrets.json`: every
    /// `shutdown_blocking` test below builds one the same way.
    fn runtime_at(root: std::path::PathBuf) -> Arc<SilkRuntime> {
        let config = crate::config::RuntimeConfig::at(root).environment_only();
        SilkRuntime::builder().config(config).build().expect("the runtime builds")
    }

    /// W6.5 step A: `rt` still compiles for a `0.3.x` caller — deprecated, not
    /// gone — and `handle()` is the same handle, so the migration Weave has to
    /// make is a rename that changes nothing else.
    #[test]
    #[allow(deprecated)]
    fn the_deprecated_rt_is_the_handle() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = runtime_at(tmp.path().join("silk"));
        assert_eq!(rt.rt.runtime_flavor(), rt.handle().runtime_flavor(), "one runtime, one flavor");
        let spawned = rt.rt.spawn(async { 7 });
        assert_eq!(rt.handle().block_on(spawned).expect("the task answered"), 7);
        let report: ShutdownReport = rt.shutdown_blocking().expect("outside a runtime");
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }

    /// §A6, case 1: a caller with no tokio runtime of its own (Weave's window
    /// close before it enters one, `silk-cli`'s exit path) drives the teardown
    /// on this object's handle.
    #[test]
    fn outside_a_runtime_shutdown_blocking_drives_the_teardown() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = runtime_at(tmp.path().join("silk"));
        let report = rt.shutdown_blocking().expect("outside a runtime, block_on is the whole answer");
        assert!(report.unfinished().is_empty(), "{}", report.describe());
        assert!(!report.repeated, "the first call is the one that ran");
        assert!(rt.is_shutting_down(), "the flag is up for whoever asks next");
        // Idempotent, like the async path: the second call repeats the first
        // report instead of tearing anything down twice.
        let again = rt.shutdown_blocking().expect("still outside a runtime");
        assert!(again.repeated, "the second call says it is a repeat");
        assert_eq!(again.elapsed_ms, report.elapsed_ms, "nothing ran again");
    }

    /// §A6, case 2: the `MultiThread` runtime Weave hands over. `block_on`
    /// alone would panic here — "Cannot start a runtime from within a
    /// runtime" — so the teardown goes through `block_in_place`, and the run
    /// it drives is on the very runtime this thread is inside.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_multi_thread_runtime_blocks_in_place_for_the_teardown() {
        let tmp = tempfile::tempdir().unwrap();
        let config = crate::config::RuntimeConfig::at(tmp.path().join("silk")).environment_only();
        let rt = SilkRuntime::builder()
            .config(config)
            .handle(Handle::current())
            .build()
            .expect("the runtime builds");
        let report = rt.shutdown_blocking().expect("a multi_thread runtime can be blocked in place");
        assert!(report.unfinished().is_empty(), "{}", report.describe());
        assert!(rt.is_shutting_down());
        // The runtime is still usable afterwards: blocking in place hands the
        // worker back, it does not take the runtime down.
        let status = rt.status().await;
        assert!(status.threads.external_handle, "the handle this test gave is the one it used");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_owned_brocart_sidecar_is_stopped_and_reported_by_the_runtime() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let tmp = tempfile::tempdir().unwrap();
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.expect("a loopback port");
        let addr = listener.local_addr().expect("the address");
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else { break };
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let _ = socket.read(&mut buf).await;
                    let body = r#"{"engine":"brocart"}"#;
                    let response = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                });
            }
        });
        let url = format!("http://{addr}");
        let script = tmp.path().join(if cfg!(windows) { "fake-brocart.cmd" } else { "fake-brocart" });
        let text = if cfg!(windows) {
            format!("@echo off\r\necho {{\"url\":\"{url}\"}}\r\nping -n 60 127.0.0.1 >NUL\r\n")
        } else {
            format!("#!/bin/sh\necho '{{\"url\":\"{url}\"}}'\nsleep 60\n")
        };
        std::fs::write(&script, text).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let config = crate::config::RuntimeConfig::at(tmp.path().join("silk")).environment_only();
        let mut brocart = silk_okf::BrocartConfig::default()
            .with_exe(&script)
            .with_discovery_dir(tmp.path().join("discovery"));
        brocart.start_timeout = Duration::from_secs(10);
        let runtime = SilkRuntime::builder()
            .config(config)
            .handle(Handle::current())
            .brocart_config(brocart)
            .build()
            .expect("the runtime builds");
        assert_eq!(runtime.brocart.endpoint().await.expect("Brocart starts"), url);
        let report = runtime.shutdown().await;
        let sidecars = report.step(ShutdownStep::Sidecars).expect("the sidecars step ran");
        assert!(sidecars.detail.contains("1 brocart plugin(s) stopped"), "{}", sidecars.detail);
        server.abort();
    }

    #[test]
    fn runtime_config_and_builder_carry_the_brocart_configuration() {
        let tmp = tempfile::tempdir().unwrap();
        let config = crate::config::RuntimeConfig::at(tmp.path().join("silk")).environment_only();
        assert_eq!(config.brocart.exe, None);
        let configured =
            config.with_brocart(silk_okf::BrocartConfig::default().with_idle_exit(Duration::from_secs(7)));
        assert_eq!(configured.brocart.idle_exit, Duration::from_secs(7));
        let runtime = SilkRuntime::builder()
            .config(configured)
            .brocart_config(silk_okf::BrocartConfig::default().with_idle_exit(Duration::from_secs(11)))
            .build()
            .expect("the runtime builds");
        assert_eq!(runtime.brocart.config().idle_exit, Duration::from_secs(11));
    }

    /// A `craie.*` transport that answers every call with its params and
    /// counts its shutdowns.
    #[derive(Default)]
    struct FakeCraie {
        stopped: std::sync::atomic::AtomicUsize,
    }

    #[async_trait::async_trait]
    impl silk_tools::CraieTransport for FakeCraie {
        fn kind(&self) -> &'static str {
            "fake"
        }
        async fn call(
            &self,
            method: &str,
            params: serde_json::Value,
        ) -> Result<serde_json::Value, silk_tools::CraieError> {
            Ok(serde_json::json!({"method": method, "params": params}))
        }
        async fn shutdown(&self) -> bool {
            self.stopped.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            true
        }
    }

    /// OKFGRAPH plan §8.2: the runtime picks the `craie` transport — the
    /// caller's, else Weave's control channel, else a standalone `craie serve`.
    #[test]
    fn the_craie_transport_is_the_callers_then_weaves_then_stdio() {
        let tmp = tempfile::tempdir().unwrap();
        let config = || crate::config::RuntimeConfig::at(tmp.path().join("silk")).environment_only();
        let standalone = SilkRuntime::builder().config(config()).build().expect("the runtime builds");
        assert_eq!(standalone.craie.transport_kind(), "stdio");

        let transport = silk_tools::weave::Transport::in_memory(|method, _| match method {
            "weave.handshake" => Ok(serde_json::json!({"contract": "weave-control", "revision": "1.1"})),
            _ => Ok(serde_json::Value::Null),
        });
        let weave = WeaveControlClient::connect(transport, "silk-test").expect("the handshake");
        let hosted =
            SilkRuntime::builder().config(config()).weave(weave).build().expect("the runtime builds");
        assert_eq!(hosted.craie.transport_kind(), "weave-control");

        let explicit = SilkRuntime::builder()
            .config(config())
            .craie(CraieClient::new(FakeCraie::default()))
            .build()
            .expect("the runtime builds");
        assert_eq!(explicit.craie.transport_kind(), "fake");
    }

    /// The `code` tools are opt-in for a runtime's every toolbox, and always
    /// available by name through [`SilkRuntime::code_tools`].
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn code_tools_are_opt_in_and_the_transport_stops_with_the_runtime() {
        let tmp = tempfile::tempdir().unwrap();
        let sandbox = Arc::new(Sandbox::open(tmp.path()).expect("a sandbox"));
        let off = SilkRuntime::builder()
            .config(crate::config::RuntimeConfig::at(tmp.path().join("off")).environment_only())
            .handle(Handle::current())
            .build()
            .expect("the runtime builds");
        let names = off.toolbox(sandbox.clone(), ApprovalPolicy::standard()).unwrap().names().to_vec();
        assert!(!names.iter().any(|n| n.starts_with("code_")), "{names:?}");
        let _ = off.shutdown().await;

        let fake = Arc::new(FakeCraie::default());
        let on = SilkRuntime::builder()
            .config(
                crate::config::RuntimeConfig::at(tmp.path().join("on"))
                    .environment_only()
                    .with_code_tools(true),
            )
            .handle(Handle::current())
            .craie(CraieClient::from_arc(fake.clone()))
            .build()
            .expect("the runtime builds");
        let toolbox = on.toolbox(sandbox, ApprovalPolicy::standard()).unwrap();
        for name in silk_tools::code::tool_names() {
            assert!(toolbox.get(name).is_some(), "{name} is in the toolbox");
        }
        let search = toolbox.get("code_search").unwrap().clone();
        let ctx = silk_core::toolbox::ToolCtx {
            call_id: "c".into(),
            run_id: "r".into(),
            control: Default::default(),
            signals: Default::default(),
            decisions: Default::default(),
        };
        let mut args = serde_json::Map::new();
        args.insert("query".into(), serde_json::json!("parse"));
        let reply: serde_json::Value = serde_json::from_str(&search.call(args, &ctx).await.unwrap()).unwrap();
        assert_eq!(reply["result"]["method"], "craie.search");
        assert_eq!(
            reply["result"]["params"]["root"],
            tmp.path().to_string_lossy().as_ref(),
            "the sandbox root is the project"
        );

        let named = on.code_tools(tmp.path(), Some("conv-1"));
        assert_eq!(named.len(), silk_tools::code::OPS.len());

        let report = on.shutdown().await;
        let sidecars = report.step(ShutdownStep::Sidecars).expect("the sidecars step ran");
        assert!(sidecars.detail.contains("1 craie serve(s) stopped"), "{}", sidecars.detail);
        assert_eq!(fake.stopped.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    /// §A6, case 3: a `current_thread` runtime has the single thread the
    /// teardown would run on, so blocking there is a deadlock. The call comes
    /// back with `Err` before it touches anything, and the async path then
    /// does the work.
    #[tokio::test(flavor = "current_thread")]
    async fn a_current_thread_runtime_refuses_to_block_and_says_what_to_await() {
        let tmp = tempfile::tempdir().unwrap();
        let config = crate::config::RuntimeConfig::at(tmp.path().join("silk")).environment_only();
        let rt = SilkRuntime::builder()
            .config(config)
            .handle(Handle::current())
            .build()
            .expect("the runtime builds");
        let blocked = rt.shutdown_blocking().expect_err("the only thread here is the one waiting");
        assert_eq!(blocked, ShutdownBlocked::CurrentThread);
        let detail = blocked.to_string();
        assert!(detail.contains("SilkRuntime::shutdown()"), "it names the way out: {detail}");
        assert!(detail.contains("current_thread"), "and the flavor it refused: {detail}");
        // Refused before step 1: nothing is closing, nothing was torn down.
        assert!(!rt.is_shutting_down(), "the refusal came first, not a half teardown");
        let report = rt.shutdown().await;
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }
}
