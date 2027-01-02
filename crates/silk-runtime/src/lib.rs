// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! # silk-runtime: one `Arc<SilkRuntime>` per process
//!
//! SILK_RUST_PLAN §4.1–§4.4, milestone M-S9's first step. Every manager Silk
//! already has — the model registry and its `llama-server` pools, the
//! `embroider` and `bobine-plugin` hosts, the `okf` daemon manager, the MCP
//! supervisor, the ledger registry, the tool loader — is constructed **once**,
//! here, and
//! shared. A node, an ACP session or a terminal run names what it needs and
//! looks it up (that is what §5's port values are for); none of them builds a
//! socket, a pool or a database.
//!
//! ```text
//! SilkRuntime::builder() ─► Arc<SilkRuntime> ─┬─► runs.start(spec)      §4.2 RunRegistry
//!                                             │      .spawn(lp, input) §4.4 one control
//!      (config, tokio)                       ├─► decisions.open(req)   §4.2 DecisionRegistry
//!                                            ├─► toolbox(sandbox, …)   §9
//!                                            ├─► status()              §17.3
//!                                            └─► shutdown()            §4.1
//! ```
//!
//! * [`SilkRuntime`] — the object, its builder, [`shutdown`](SilkRuntime::shutdown)
//!   and [`status`](SilkRuntime::status).
//! * [`RuntimeConfig`] — the directories under `~/.weave/silk`, the secrets and
//!   pins files, and the time bound every teardown step gets.
//! * [`RunRegistry`] — every live run, by id and by node (§4.2, §6.4.1).
//! * [`DecisionRegistry`] — every open decision, and the one rule they all end
//!   in: an unanswered question is a deny (D36/D38).
//! * [`ToolCatalog`] — the native factories and the pin-checked WASM
//!   components, and the `ToolBox` a run gets from them (§9).
//! * [`OnnxSidecarManager`] — one `embroider` (models) or `bobine-plugin`
//!   (conversion) host per resolved device, refcounted by lease, with the
//!   `embroider 0.17.1` pin checked twice (§11.2, §10.6, §10.7).
//! * [`RuntimeStatus`] — what `silk.runtime.status` will return.
//!
//! ## The two rules this crate exists to keep
//!
//! **One place constructs.** §3.1's reason for a `silk-runtime` crate is that a
//! second copy of a manager is how a process ends up with two pools, two ledger
//! handles on one file, or two ledgers of truth. Nothing here re-implements a
//! manager: [`SilkRuntime`]'s fields *are* `silk-models`', `silk-okf`'s,
//! `silk-mcp`'s, `silk-ledger`'s and `silk-tools`' types, and the actors keep
//! the shape §4.2 gives them (a task, a `Clone` handle, commands over a
//! channel).
//!
//! **Teardown is bounded and says what it did.** `shutdown()` runs §4.1's five
//! steps in order, each with its own time bound, and returns a
//! [`ShutdownReport`] naming every step, its outcome and how long it took. A
//! step that hangs is cut and the next one runs; nothing is silent, and nothing
//! waits forever on the way out.
//!
//! ## Not here
//!
//! The ACP server (§14.1) lives in `silk-acp`, which depends on this crate and
//! not the other way round: `SilkRuntime` is the process's resources, not a
//! protocol front end. `silk-runtime` has no `acp` feature for exactly that
//! reason — a feature that pulled `silk-acp` in would be the dependency cycle
//! §3.4's row describes before the two crates exist.

pub mod config;
pub mod decisions;
pub mod runs;
pub mod runtime;
pub mod status;
pub mod tools;
pub mod vram;
mod vram_ops;

pub use config::{Limits, RuntimeConfig, BLOCKING_THREADS, MAX_WORKERS, ONNX_IDLE};
pub use decisions::{
    DecisionRegistry, DecisionTicket, InboxItem, QuestionError, QuestionTicket, TYPED_ANSWER_GRACE,
};
// A5.4: both sidecar managers live in silk-models now (next to the pool that
// starts a ), re-exported here so
// and friends keep naming them from the one place Silk constructs them.
pub use runs::{RunError, RunHandle, RunRegistration, RunRegistry, RunSnapshot, RunSpec, RunTask};
pub use runtime::{
    RuntimeBuilder, RuntimeError, ShutdownBlocked, ShutdownReport, ShutdownStep, SilkRuntime, StepOutcome,
    StepReport, CRATE_VERSION,
};
pub use silk_models::onnx;
pub use silk_models::onnx::{
    ConvertRequest, ConvertResponse, OnnxConfig, OnnxConverterLease, OnnxDevice, OnnxDevicePolicy, OnnxError,
    OnnxModelLease, OnnxModelRequest, OnnxSidecarManager, OnnxSidecarStatus, PluginKind,
    EXPECTED_BOBINE_VERSION, EXPECTED_EMBROIDER_VERSION,
};
pub use status::{
    BoundsRow, GrantsRow, McpRow, OkfRow, OnnxRow, PoolRow, RuntimeStatus, ThreadsRow, ToolsRow, WeaveRow,
};
pub use tools::{default_native, ToolCatalog, ToolFactory};
pub use vram::{
    eviction_order, used_mb, VramAction, VramActionRow, VramBudgetReport, VramEstimateEntry, VramPolicy,
    VramPolicyEntry, VramRegistry, VramSummary, VramTarget,
};
