// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Everything the runtime reads from outside itself: the directories under
//! `~/.weave/silk`, the secrets file, the pins file, and the time bound every
//! teardown step is given (SILK_RUST_PLAN §4.1, §4.3).
//!
//! One [`RuntimeConfig`] per process, built once and then read-only: a run
//! that changed where secrets come from mid-flight would make a status line a
//! lie. Tests override [`RuntimeConfig::at`] with a temporary directory, which
//! is the only difference between the two.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use silk_core::secrets::Secrets;
use silk_core::toolbox::GrantStore;
use silk_ledger::events::RunSink;
use silk_sandbox::pins::{default_dir, PinStore};

/// §4.3: `worker_threads = min(8, cores)`.
pub const MAX_WORKERS: usize = 8;
/// §4.3: a blocking pool of 64, for `spawn_blocking` work (ripgrep, file IO,
/// conversions).
pub const BLOCKING_THREADS: usize = 64;

/// §4.1: how long the force stop waits for the runs to end before it cuts
/// them. Not in the plan's table; the same order of magnitude as the MCP bound
/// because a run that will not end is the one thing that could keep the
/// process alive.
pub const RUNS_SHUTDOWN: Duration = Duration::from_secs(2);
/// Denying every open decision is bookkeeping, not IO: a second is plenty.
pub const DECISIONS_SHUTDOWN: Duration = Duration::from_secs(1);
/// §4.1: 2 s for MCP.
pub const MCP_SHUTDOWN: Duration = Duration::from_secs(2);
/// §4.1: 5 s for sidecars (`llama-server` pools, plugin hosts and `okf serve`
/// owners). The plugin host managers' teardown reads the same number from
/// beside itself (`silk_models::onnx::SIDECARS_SHUTDOWN`), so the bound is one
/// value.
pub use silk_models::onnx::SIDECARS_SHUTDOWN;
/// Releasing every open session database's daemon lease is one local HTTP
/// call per workspace; 5 s covers a slow teardown.
pub const LEDGERS_SHUTDOWN: Duration = Duration::from_secs(5);
/// §4.1: how long a warm plugin host (`embroider` or `bobine-plugin`) with no
/// lease stays up. Ten minutes: long enough that two nodes in one graph share a
/// process, short enough that a desk that stops using ONNX gives the VRAM back.
/// Defined beside the manager that arms it.
pub use silk_models::onnx::ONNX_IDLE;

/// Where Silk keeps its state when the home directory cannot be found: the
/// system temporary directory, so a sandboxed test or a CI run still has a
/// writable root instead of an error.
fn fallback_root() -> PathBuf {
    std::env::temp_dir().join("silk")
}

/// The bounds and thread counts §4.1 and §4.3 state, in one place.
#[derive(Clone, Debug)]
pub struct Limits {
    /// §4.3: `min(8, cores)`, used only when this process builds its own
    /// runtime (Weave's handle brings its own workers).
    pub worker_threads: usize,
    /// §4.3: the blocking pool, for tools that cannot be async.
    pub blocking_threads: usize,
    /// How long `shutdown()` waits for the runs to end.
    pub runs: Duration,
    /// How long `shutdown()` waits for the open decisions to be denied.
    pub decisions: Duration,
    /// §4.1: MCP sessions, 2 s.
    pub mcp: Duration,
    /// §4.1: sidecars, 5 s.
    pub sidecars: Duration,
    /// How long a plugin host with no lease stays warm (`onnx_idle`); a test
    /// says 50 ms to watch the idle timer fire.
    pub onnx_idle: Duration,
    /// How long `shutdown()` waits for the session leases to be released.
    pub ledgers: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            worker_threads: default_workers(),
            blocking_threads: BLOCKING_THREADS,
            runs: RUNS_SHUTDOWN,
            decisions: DECISIONS_SHUTDOWN,
            mcp: MCP_SHUTDOWN,
            sidecars: SIDECARS_SHUTDOWN,
            onnx_idle: ONNX_IDLE,
            ledgers: LEDGERS_SHUTDOWN,
        }
    }
}

/// §4.3: `min(8, cores)`, and never zero.
pub fn default_workers() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(MAX_WORKERS)
}

/// What one process's runtime is built from (§4.1 `RuntimeConfig`).
///
/// The paths are the whole of `~/.weave/silk` that the runtime itself owns:
/// `secrets.json` (read), `suite_pins.json` (read), `grants.json` (read and
/// written, D35), and `runs/` (the redacted event logs). Ledgers and
/// transcripts live under a *sandbox root* — a project directory — not here,
/// because a graph's history belongs beside the graph.
#[derive(Clone, Debug)]
pub struct RuntimeConfig {
    /// `~/.weave/silk`.
    pub root: PathBuf,
    /// `~/.weave/silk/runs`, where a run's redacted event log goes (T7/D85).
    pub runs_dir: PathBuf,
    /// `~/.weave/silk/secrets.json` (D22: names here, values never in a graph).
    /// `None` takes the environment only.
    pub secrets_file: Option<PathBuf>,
    /// `~/.weave/silk/suite_pins.json` (D3: approvals frozen to bytes).
    pub pins_file: PathBuf,
    /// `~/.weave/silk/grants.json` (D35: the standing grants, Python's file
    /// byte for byte, so either Silk reads the other's answers).
    pub grants_file: PathBuf,
    /// The bounds and thread counts.
    pub limits: Limits,
    /// How the runtime's ledger registry finds or starts the session
    /// database's `okf serve`.
    pub ledger_daemon: silk_okf::DaemonOptions,
    /// How the runtime finds and starts the `opticswolf/brocart` plugin.
    pub brocart: silk_okf::BrocartConfig,
    /// How a standalone runtime finds and starts `craie serve` for the `code`
    /// toolbox (OKFGRAPH plan §8.2). Inside Weave the runtime goes over the
    /// control channel instead and this is not read.
    pub craie: silk_tools::CraieConfig,
    /// Whether every [`SilkRuntime::toolbox`] carries the `code` tools (ACP,
    /// CLI). Off by default: a graph's agent ticks the `code_*` tools it wants
    /// in its toolbox instead, and a front end opts in here.
    pub code_tools: bool,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        match default_dir() {
            Some(root) => RuntimeConfig::at(root),
            None => RuntimeConfig::at(fallback_root()),
        }
    }
}

impl RuntimeConfig {
    /// Every path under `root`, which is all a test has to say.
    pub fn at(root: impl Into<PathBuf>) -> Self {
        let root: PathBuf = root.into();
        RuntimeConfig {
            runs_dir: root.join("runs"),
            secrets_file: Some(root.join("secrets.json")),
            pins_file: root.join("suite_pins.json"),
            grants_file: root.join("grants.json"),
            limits: Limits::default(),
            ledger_daemon: silk_okf::DaemonOptions::default(),
            brocart: silk_okf::BrocartConfig::default(),
            craie: silk_tools::CraieConfig::default(),
            code_tools: false,
            root,
        }
    }

    /// The environment only: no secrets file is read.
    pub fn environment_only(mut self) -> Self {
        self.secrets_file = None;
        self
    }

    /// The bounds, replaced as a whole.
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// The daemon options for the session databases the ledger registry opens
    /// (a short idle exit for tests, or an explicit `okf` binary).
    pub fn with_ledger_daemon(mut self, options: silk_okf::DaemonOptions) -> Self {
        self.ledger_daemon = options;
        self
    }

    /// How the runtime's Brocart client finds and starts the plugin (a test's
    /// isolated binary/discovery directory, or a shorter start bound).
    pub fn with_brocart(mut self, config: silk_okf::BrocartConfig) -> Self {
        self.brocart = config;
        self
    }

    /// How a standalone runtime finds and starts `craie serve` (an explicit
    /// binary, a test's plugin root).
    pub fn with_craie(mut self, config: silk_tools::CraieConfig) -> Self {
        self.craie = config;
        self
    }

    /// Put the `code` tools in every toolbox this runtime builds.
    pub fn with_code_tools(mut self, on: bool) -> Self {
        self.code_tools = on;
        self
    }

    /// D22: the credential resolver this config describes.
    pub fn secrets(&self) -> Secrets {
        match self.secrets_file.clone() {
            Some(path) => Secrets::at(path),
            None => Secrets::environment_only(),
        }
    }

    /// D3: the pin store this config describes, as the file beside it.
    pub fn pins(&self) -> PinStore {
        PinStore { path: self.pins_file.clone() }
    }

    /// D35: the standing grants, in `grants.json` beside the pins.
    ///
    /// One file, one advisory lock and an `mtime + len` cache
    /// (`silk_sandbox::grant_store`): a grant Python Silk made is a grant
    /// here, a revocation in another window stops covering a call at once, and
    /// the sandbox refuses the file whatever it says (D34).
    pub fn grants(&self) -> Arc<GrantStore> {
        Arc::new(silk_sandbox::open_grant_store_at(self.grants_file.clone()))
    }

    /// Silk's own state, as paths: the root and the runs directory, plus every
    /// state file a caller configured *outside* them, with the advisory lock a
    /// grant store keeps beside its file.
    ///
    /// This is what a sandbox refuses whatever its rules say (D34): a
    /// `grants.json` beside a database is as much "the record that says always
    /// allow `write_file`" as the one in `~/.weave/silk`, and an agent that can
    /// write it has authorized itself.
    pub fn state_paths(&self) -> Vec<PathBuf> {
        let mut paths = vec![self.root.clone(), self.runs_dir.clone()];
        let files = [self.secrets_file.as_ref(), Some(&self.pins_file), Some(&self.grants_file)];
        for file in files.into_iter().flatten() {
            // Under the root, which is already refused as a whole.
            if silk_sandbox::path::under(file, &self.root) {
                continue;
            }
            paths.push(file.clone());
        }
        if !silk_sandbox::path::under(&self.grants_file, &self.root) {
            paths.push(self.grants_file.with_file_name(silk_sandbox::grant_store::LOCK_FILE));
        }
        paths
    }

    /// T7/D85: the redacted event log, under `runs_dir`.
    pub fn sink(&self) -> RunSink {
        RunSink::new(self.runs_dir.clone())
    }

    /// Create the directories the runtime writes into. Reading is total
    /// (a missing file is no secrets and no pins), writing is not: this is the
    /// one call that can fail for a folder reason.
    pub fn prepare(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.runs_dir)
    }
}
