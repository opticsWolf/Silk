// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Silk's Tier 1 tools (SILK_RUST_PLAN §8, M-S3).
//!
//! * `files`: the sixteen file tools, all through a `Sandbox`.
//! * `search`: `ripgrep_search`.
//! * `plan`: the nine plan tools on the task ledger.
//! * `context`: `compact_context` and `recall`.
//! * `toolchain`: the toolchain engine's command tools, as scrubbed children.
//! * `wasm`: the ToolLoader, pinned `weave:fn` components as tools.
//!
//! M-S4, over Weave's control API (`weave`, the `WeaveControlClient`):
//!
//! * `graph`: the fourteen graph-authoring tools and the rules they obey.
//! * `suites`: the load verb (`list_suites`, `load_suite`, `reload_suite`,
//!   `request_relaunch`).
//! * `node_dev`: the ten `node_dev_*` tools over the `weave-dev` CLI.

pub mod context;
pub mod files;
pub mod graph;
pub mod node_dev;
pub mod plan;
pub mod search;
pub mod suites;
pub mod toolchain;
pub mod util;
pub mod wasm;
pub mod weave;
pub mod web;

pub use context::{compact_context, memories, recall, Memory};
pub use files::file_tools;
pub use graph::{graph_tools, GraphBinding, GraphSeam, GraphSlot, RunScope, Whitelist};
pub use node_dev::{node_dev_tools, NodeDevEnv};
pub use plan::{plan_to_json, plan_tools, render_markdown, PlanResult};
pub use search::ripgrep_search;
pub use suites::{suite_tools, RelaunchQueue, SuiteEnv};
pub use toolchain::{probe, toolchain_tools, ToolchainEnv};
pub use wasm::{LoadedComponent, ToolLoader, WasmTool};
pub use weave::{ControlError, Transport, WeaveControlClient};
pub use web::web_tools;
