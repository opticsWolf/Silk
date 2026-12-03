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

use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::Serialize;
use silk_core::secrets::SecretResolver;
use silk_core::toolbox::{ApprovalPolicy, GrantStore, ToolBox};
use silk_ledger::events::RunSink;
use silk_ledger::registry::LedgerRegistry;
use silk_mcp::supervisor::{McpSupervisor, SupervisorConfig};
use silk_models::llama_pool::LlamaPoolManager;
use silk_models::registry::ModelRegistry;
use silk_okf::daemon::{OkfDaemonManager, Stop};
use silk_sandbox::pins::PinStore;
use silk_sandbox::Sandbox;
use silk_tools::weave::WeaveControlClient;
use tokio::runtime::{Handle, Runtime as TokioRuntime};
use tokio::sync::{watch, Mutex as AsyncMutex};

use crate::config::RuntimeConfig;
use crate::decisions::DecisionRegistry;
use crate::onnx::{OnnxConfig, OnnxSidecarManager};
use crate::runs::{RunError, RunRegistry};
use crate::status::{
    BoundsRow, GrantsRow, McpRow, OkfRow, OnnxRow, PoolRow, RuntimeStatus, ThreadsRow, ToolsRow, WeaveRow,
};
use crate::tools::{ToolCatalog, ToolFactory};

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

/// One per process (§4.1). Shared as `Arc<SilkRuntime>`; every field is the
/// manager that already owns that state.
pub struct SilkRuntime {
    /// §4.3: Weave's shared runtime when it has one, else the one this object
    /// built. Every actor in the fields below is a task on it.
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
    /// §11.2: one `silk-onnx-serve` per **resolved** device, refcounted by
    /// lease, with the idle timer owned here (`--idle 0` on the host).
    pub onnx: OnnxSidecarManager,
    /// §12.2: one `okf serve` owner per canonical database path.
    pub okf: OkfDaemonManager,
    /// §13: one session per `(node_uid, server_id)`, kept across runs.
    pub mcp: McpSupervisor,
    /// §4.2 `LedgerRegistry`: one `macrame` file handle per canonical path.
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
        Ok(self.tools.toolbox(sandbox, approval, self.grants.clone()).with_project(project))
    }

    /// `sandbox`, with this runtime's own state refused — §4.1's root and
    /// [`RuntimeConfig::state_paths`], so a state file the config puts outside
    /// the root is as untouchable as one under `~/.weave/silk` (D34). A
    /// sandbox that already protects one of them keeps it.
    fn protected(&self, sandbox: Arc<Sandbox>) -> Arc<Sandbox> {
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
        let mut models: Vec<PoolRow> = Vec::new();
        if let Some(pools) = self.models.pools() {
            for pool in pools.status().await {
                models.push(PoolRow {
                    id: pool.id,
                    model: pool.model,
                    url: pool.url,
                    state: pool.state.as_str().to_string(),
                    slots: pool.slots,
                    in_flight: pool.in_flight,
                    restarts: pool.restarts,
                    backend: pool.backend,
                    error: pool.error,
                });
            }
        }
        let onnx: Vec<OnnxRow> = self
            .onnx
            .status()
            .await
            .into_iter()
            .map(|sidecar| OnnxRow {
                device: sidecar.device,
                url: sidecar.url,
                pid: sidecar.pid,
                state: sidecar.state,
                leases: sidecar.leases,
                engine_version: sidecar.engine_version,
                views: sidecar.views,
            })
            .collect();
        let mut okf: Vec<OkfRow> = self
            .okf
            .status()
            .await
            .into_iter()
            .map(|daemon| OkfRow {
                db: daemon.db.display().to_string(),
                url: daemon.url,
                owned: daemon.owned,
                version: daemon.version,
                contract: daemon.contract,
                pid: daemon.pid,
                leases: daemon.leases,
                jobs: daemon.jobs,
                idle_exit: daemon.idle_exit,
            })
            .collect();
        okf.sort_by(|left, right| left.db.cmp(&right.db));
        let mcp: Vec<McpRow> = self
            .mcp
            .status(None)
            .await
            .into_iter()
            .map(|server| McpRow {
                node: server.node_uid,
                server: server.server_id,
                state: server.state.label(),
                tools: server.tools,
                last_error: server.last_error,
                notice: server.notice,
            })
            .collect();
        let pins = self.pins().all().len();
        RuntimeStatus {
            version: CRATE_VERSION.to_string(),
            root: self.config.root.display().to_string(),
            runs_dir: self.config.runs_dir.display().to_string(),
            secrets_file: self.config.secrets_file.as_ref().map(|path| path.display().to_string()),
            shutting_down: self.is_shutting_down(),
            threads: ThreadsRow {
                external_handle: self.owned.lock().map(|owned| owned.is_none()).unwrap_or(true),
                worker_threads: self.config.limits.worker_threads,
                blocking_threads: self.config.limits.blocking_threads,
            },
            bounds: BoundsRow {
                runs_ms: self.config.limits.runs.as_millis() as u64,
                decisions_ms: self.config.limits.decisions.as_millis() as u64,
                mcp_ms: self.config.limits.mcp.as_millis() as u64,
                sidecars_ms: self.config.limits.sidecars.as_millis() as u64,
                ledgers_ms: self.config.limits.ledgers.as_millis() as u64,
            },
            models,
            onnx,
            okf,
            mcp,
            ledgers: self.ledgers.paths().await,
            tools: ToolsRow {
                pins_file: self.pins().path.display().to_string(),
                loaded: self.tools.loaded(),
                refused: self.tools.refused(),
            },
            runs: self.runs.snapshots(),
            runs_finished: self.runs.finished(),
            decisions: self.decisions.list(),
            grants: GrantsRow {
                always: self.grants.standing(),
                grants_file: self.config.grants_file.display().to_string(),
                records: self.grants.all_grants(),
            },
            pins,
            weave: self.weave.as_ref().map(|client| WeaveRow {
                revision: client.info().revision.clone(),
                methods: client.info().methods.len(),
            }),
        }
    }

    /// §4.1: the lifecycle, in order and bounded.
    ///
    /// 1. **runs** — a force stop on every run (§4.4), bounded; a run that
    ///    outlasts the bound is cut with the abort handle it attached.
    /// 2. **decisions** — every open decision is denied, its own run's first
    ///    (D36/D38).
    /// 3. **mcp** — every MCP session closes (2 s).
    /// 4. **sidecars** — the `llama-server` pools and the `okf serve` owners
    ///    (5 s). Nothing is killed: `okf` leases go back and the daemon exits on
    ///    its own idle timer (§12.2).
    /// 5. **ledgers** — every open `macrame` file is closed, which writes its
    ///    final snapshot.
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
    /// window close, `silk-cli`'s exit path. Panics only if it is called from
    /// inside the runtime it would drive, which is a programming error, not a
    /// state.
    pub fn shutdown_blocking(&self) -> ShutdownReport {
        self.rt.block_on(self.shutdown())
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
    /// The three families stop at the same time: a wedged `llama-server` must
    /// not eat the `silk-onnx-serve` hosts' share of the bound. Each sidecar
    /// is announced (`/admin/shutdown`) and then enforced on its own timer, so
    /// "5 s" is a ceiling and not a per-process cost.
    async fn shutdown_sidecars(&self) -> StepReport {
        let started = Instant::now();
        let bound = self.config.limits.sidecars;
        let stopped = tokio::time::timeout(bound, async {
            let (pools, onnx, okf) = tokio::join!(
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
                self.okf.shutdown(),
            );
            let released = okf.iter().filter(|(_, stop)| matches!(stop, Stop::Released)).count();
            let left = okf.len() - released;
            format!(
                "{pools} llama pool(s) stopped; {onnx} onnx sidecar(s) stopped; \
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

    /// §4.1 step 5.
    async fn shutdown_ledgers(&self) -> StepReport {
        let started = Instant::now();
        let bound = self.config.limits.ledgers;
        let open = self.ledgers.len().await;
        let closed = tokio::time::timeout(bound, self.ledgers.close_all()).await;
        let (outcome, detail) = match closed {
            Ok(Ok(closed)) => (StepOutcome::Done, format!("{closed} of {open} ledger(s) closed")),
            Ok(Err(e)) => (StepOutcome::Failed, format!("{open} open: {e}")),
            Err(_) => {
                (StepOutcome::TimedOut, format!("{open} ledger(s) still open after {} ms", bound.as_millis()))
            }
        };
        StepReport {
            step: ShutdownStep::Ledgers,
            outcome,
            elapsed_ms: started.elapsed().as_millis() as u64,
            detail,
        }
    }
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

    /// §13: the supervisor's own knobs (backoff, tick, a test's connector).
    pub fn mcp_config(mut self, config: SupervisorConfig) -> Self {
        self.mcp = Some(config);
        self
    }

    /// §11.2: how the `silk-onnx-serve` sidecars are found, started and
    /// stopped. A test names the binary it just built and a 100 ms idle.
    pub fn onnx_config(mut self, config: OnnxConfig) -> Self {
        self.onnx = Some(config);
        self
    }

    /// Build it: `Arc<SilkRuntime>`, the one handle every other part of Silk
    /// holds.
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
        // §11.2: the sidecar manager releases on the runtime's own threads, so
        // a lease dropped outside async code still counts away.
        let onnx = OnnxSidecarManager::with_config(
            config.limits.onnx_idle,
            self.onnx.unwrap_or_default().with_root(config.root.clone()),
        )
        .with_handle(rt.clone());
        let native = self.native;
        let tools = match native {
            Some(native) => ToolCatalog::with_native(config.pins(), native),
            None => ToolCatalog::new(config.pins()),
        };
        drop(entered);
        Ok(Arc::new(SilkRuntime {
            rt,
            owned: Mutex::new(owned),
            config,
            secrets,
            models,
            onnx,
            okf: OkfDaemonManager::new(),
            mcp,
            ledgers: LedgerRegistry::new(),
            tools,
            runs: RunRegistry::with_grants(grants.clone()),
            decisions: DecisionRegistry::new(),
            grants,
            weave: self.weave,
            report: AsyncMutex::new(None),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use silk_sandbox::Access;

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
}
