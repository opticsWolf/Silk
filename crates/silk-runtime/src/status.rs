// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What the runtime says about itself (SILK_RUST_PLAN §4.2, §17.3
//! `silk.runtime.status`).
//!
//! One serde-serialisable snapshot of every manager, taken without stopping
//! any of them: the pools, the plugin hosts (`embroider`, `bobine-plugin`), the `okf serve`
//! owners, the MCP sessions, the open ledgers, the live runs, the open
//! decisions, the standing grants, the pins, and whether a shutdown is in
//! progress. It is a *report*, not a second source of truth — every field is
//! read from the manager that owns it at the moment of the call.
//!
//! Two rules it keeps:
//!
//! * **No secret value, ever** (D22). A row says which secrets file is read,
//!   never what is in it.
//! * **A row per thing, in a stable order**, so a dock's diff shows what changed
//!   rather than a reshuffled list.

use serde::Serialize;
use silk_core::decision::DecisionRequest;
use silk_core::toolbox::Grant;

use crate::runs::RunSnapshot;
use crate::vram::VramSummary;

/// One `llama-server` pool (§10.3).
#[derive(Clone, Debug, Serialize)]
pub struct PoolRow {
    pub id: String,
    pub model: String,
    pub url: String,
    pub state: String,
    pub slots: u32,
    pub in_flight: usize,
    pub restarts: usize,
    pub backend: String,
    /// The server process, when one is up (§20: what an `nvidia-smi` row is
    /// matched against).
    pub pid: Option<u32>,
    /// Where the weights are: `cpu`, or the accelerator the build names
    /// (`cuda`, `vulkan`, `metal`, `dml`), or `unknown` before a server has
    /// said anything.
    pub device: String,
    /// The `--n-gpu-layers` the server was started with; `Some(0)` is a pool
    /// that has been demoted to the CPU, `None` llama.cpp's own default.
    pub gpu_layers: Option<i32>,
    /// What the model is estimated to need — weights plus every slot's KV
    /// cache — in MiB. `None` until the file could be read.
    pub estimated_vram_mb: Option<u64>,
    /// The policy a person set for this pool (§20), `default` for one nobody
    /// has spoken about.
    pub vram_policy: String,
    pub error: Option<String>,
}

/// One `okf serve` owner (§12.2).
#[derive(Clone, Debug, Serialize)]
pub struct OkfRow {
    pub db: String,
    pub url: String,
    /// §12.2: whoever started it, it is used.
    pub owned: bool,
    pub version: Option<String>,
    pub contract: Option<String>,
    pub pid: Option<u32>,
    pub leases: Option<u64>,
    pub jobs: Option<u64>,
    pub idle_exit: Option<f64>,
    /// What its loader reported it holds, in MiB (`SilkRuntime::
    /// note_vram_estimate`, §20). `None` when nothing reported: a graph owner
    /// is usually on the CPU, and a zero would read as a measurement.
    pub estimated_vram_mb: Option<u64>,
    /// The policy a person set for it (§20).
    pub vram_policy: String,
}

/// One MCP server's state (§13).
#[derive(Clone, Debug, Serialize)]
pub struct McpRow {
    pub node: String,
    pub server: String,
    pub state: String,
    pub tools: usize,
    pub last_error: Option<String>,
    pub notice: String,
}

/// One plugin host (`embroider` or `bobine-plugin`) (§11.2, §10.6, §10.7).
/// `device` is the **resolved** device — `cpu`, `cuda` or `dml` — and never
/// the `auto` the host may have been asked for.
#[derive(Clone, Debug, Serialize)]
pub struct OnnxRow {
    /// Which plugin serves the host: `embroider` or `bobine`.
    pub plugin: String,
    pub device: String,
    pub url: String,
    pub pid: Option<u32>,
    /// `ready` or `draining`.
    pub state: String,
    /// Leases this runtime holds: one per pinned model, one per converter.
    pub leases: usize,
    pub engine_version: String,
    /// Views open in the host's own two-tier pool.
    pub views: usize,
    /// What its loader reported it holds on this device, in MiB (§20). `None`
    /// when nothing reported it, which is the honest answer for a host Silk
    /// never asked.
    pub estimated_vram_mb: Option<u64>,
    /// The policy a person set for it (§20).
    pub vram_policy: String,
}

/// What has been allowed always (D35), so the dock that revokes them can list
/// them without reading a file.
#[derive(Clone, Debug, Serialize)]
pub struct GrantsRow {
    /// The tool names a standing grant covers, unique and sorted: what
    /// `GrantManagerDock` has always listed.
    pub always: Vec<String>,
    /// The file those grants live in (`~/.weave/silk/grants.json`).
    pub grants_file: String,
    /// Every standing grant, newest first, with the project it was given for
    /// (D10): a revocation is per project, so a bare tool name is not enough.
    pub records: Vec<Grant>,
}

/// The tools this process can call (§9).
#[derive(Clone, Debug, Serialize)]
pub struct ToolsRow {
    /// The pins store D3 approvals live in.
    pub pins_file: String,
    /// Components compiled so far, by name.
    pub loaded: Vec<String>,
    /// Components a person loaded that could not be bound for a run — a pin
    /// that no longer covers the bytes, a quarantine (D3, D77) — with the
    /// reason, so a tool that vanished from a run is explained.
    pub refused: Vec<String>,
}

/// Which runtime the managers are on (§4.3).
#[derive(Clone, Debug, Serialize)]
pub struct ThreadsRow {
    /// True when `weave-silk` handed its own `Handle` over.
    pub external_handle: bool,
    /// §4.3's `min(8, cores)`. With an external handle the caller's pool
    /// decides, and this is only what this process *would* have used.
    pub worker_threads: usize,
    /// The blocking pool, for `spawn_blocking` work.
    pub blocking_threads: usize,
}

/// The time bounds §4.1 gives each teardown step, in milliseconds.
#[derive(Clone, Debug, Serialize)]
pub struct BoundsRow {
    pub runs_ms: u64,
    pub decisions_ms: u64,
    pub mcp_ms: u64,
    pub sidecars_ms: u64,
    pub ledgers_ms: u64,
}

/// The Weave control client, when one is wired (§9.6).
#[derive(Clone, Debug, Serialize)]
pub struct WeaveRow {
    pub revision: String,
    /// How many methods its handshake listed.
    pub methods: usize,
}

/// Everything the runtime owns, in one snapshot.
#[derive(Clone, Debug, Serialize)]
pub struct RuntimeStatus {
    /// The crate version that built it.
    pub version: String,
    /// `~/.weave/silk`.
    pub root: String,
    /// Where a run's redacted event log goes (T7/D85).
    pub runs_dir: String,
    /// Which secrets file is read, or `None` for the environment only (D22:
    /// the *name* of the file, never a value).
    pub secrets_file: Option<String>,
    /// Whether `shutdown` has begun.
    pub shutting_down: bool,
    pub threads: ThreadsRow,
    pub bounds: BoundsRow,
    pub models: Vec<PoolRow>,
    /// The plugin host processes (`embroider` and `bobine-plugin`), one per
    /// resolved device each (§11.2, §10.6, §10.7).
    pub onnx: Vec<OnnxRow>,
    pub okf: Vec<OkfRow>,
    /// What everything above is estimated to need, and what a person decided
    /// about it (§20, M8): the totals, the devices, the pins, the budget.
    pub vram: VramSummary,
    pub mcp: Vec<McpRow>,
    /// The ledger files open right now, sorted (§4.2 `LedgerRegistry`).
    pub ledgers: Vec<String>,
    pub tools: ToolsRow,
    pub runs: Vec<RunSnapshot>,
    /// Runs that started and ended since this process began.
    pub runs_finished: usize,
    /// Every open decision (D59).
    pub decisions: Vec<DecisionRequest>,
    pub grants: GrantsRow,
    /// How many pins D3 holds.
    pub pins: usize,
    pub weave: Option<WeaveRow>,
}

impl RuntimeStatus {
    /// One line per manager, for a log or a terminal: the shape `silk-cli
    /// status` prints.
    pub fn describe(&self) -> String {
        let mut out = Vec::new();
        out.push(format!(
            "silk {} at {} ({})",
            self.version,
            self.root,
            if self.shutting_down { "shutting down" } else { "running" }
        ));
        out.push(format!(
            "runtime: {} ({} worker(s), {} blocking)",
            if self.threads.external_handle { "Weave's handle" } else { "own runtime" },
            self.threads.worker_threads,
            self.threads.blocking_threads
        ));
        out.push(format!("models: {} pool(s)", self.models.len()));
        for pool in &self.models {
            out.push(format!("  {} {} · {}", pool.id, pool.state, vram_row(pool)));
        }
        out.push(format!("onnx: {} sidecar(s)", self.onnx.len()));
        for sidecar in &self.onnx {
            out.push(format!(
                "  {} {} at {} ({}, {} lease(s), {} view(s) · {})",
                sidecar.plugin,
                sidecar.device,
                sidecar.url,
                sidecar.state,
                sidecar.leases,
                sidecar.views,
                measured(sidecar.estimated_vram_mb, &sidecar.vram_policy)
            ));
        }
        out.push(format!("okf: {} graph(s)", self.okf.len()));
        for daemon in &self.okf {
            out.push(format!(
                "  {} at {} ({}, {})",
                daemon.db,
                daemon.url,
                if daemon.owned { "started by Silk" } else { "found live" },
                measured(daemon.estimated_vram_mb, &daemon.vram_policy)
            ));
        }
        out.push(format!("vram: {}", self.vram.describe()));
        out.push(format!("mcp: {} server(s)", self.mcp.len()));
        for server in &self.mcp {
            out.push(format!("  {} {}: {}", server.node, server.server, server.state));
        }
        out.push(format!("ledgers: {}", self.ledgers.len()));
        out.push(format!(
            "tools: {} component(s) loaded, {} refused, {} pin(s)",
            self.tools.loaded.len(),
            self.tools.refused.len(),
            self.pins
        ));
        out.push(format!("runs: {} live, {} finished", self.runs.len(), self.runs_finished));
        for run in &self.runs {
            out.push(format!("  {}", run.describe()));
        }
        out.push(format!("decisions open: {}", self.decisions.len()));
        out.push(format!("grants: {} standing", self.grants.always.len()));
        out.join(
            "
",
        )
    }
}

/// One pool's VRAM facts, for its line in [`RuntimeStatus::describe`]:
/// `cuda · 6144 MiB, default · pid 4242`.
fn vram_row(pool: &PoolRow) -> String {
    let mut facts = vec![pool.device.clone(), measured(pool.estimated_vram_mb, &pool.vram_policy)];
    if let Some(pid) = pool.pid {
        facts.push(format!("pid {pid}"));
    }
    facts.join(" · ")
}

/// An estimate and the policy beside it, as one phrase: `6144 MiB, pin_gpu`
/// or `unmeasured, default`.
///
/// `unmeasured` is a word and not a zero: a sidecar nothing reported is exactly
/// the thing a budget must not count as free (§20).
fn measured(estimated_vram_mb: Option<u64>, policy: &str) -> String {
    match estimated_vram_mb {
        Some(mb) => format!("{mb} MiB, {policy}"),
        None => format!("unmeasured, {policy}"),
    }
}
