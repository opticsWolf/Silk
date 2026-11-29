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

pub mod context;
pub mod files;
pub mod plan;
pub mod search;
pub mod toolchain;
pub mod util;
pub mod wasm;

pub use context::{compact_context, memories, recall, Memory};
pub use files::file_tools;
pub use plan::{plan_to_json, plan_tools, render_markdown, PlanResult};
pub use search::ripgrep_search;
pub use toolchain::{probe, toolchain_tools, ToolchainEnv};
pub use wasm::{LoadedComponent, ToolLoader, WasmTool};
