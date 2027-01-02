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
//!
//! M7 step 4, over CodeRadar's `craie.*` RPC (OKFGRAPH plan §8.2):
//!
//! * `craie`: the [`CraieClient`] and its two transports (Weave's control
//!   channel, or a standalone `craie serve` on stdio).
//! * `code`: the `code` toolbox, one typed `craie.*` call per tool.

pub mod ask;
pub mod code;
pub mod context;
pub mod craie;
pub mod files;
pub mod graph;
pub mod node_dev;
pub mod plan;
pub mod search;
pub mod suites;
pub mod toolchain;
pub mod toolchain_rules;
pub mod util;
pub mod wasm;
pub mod weave;
pub mod web;

pub use ask::{ask_user, ASK_USER};
pub use code::{code_tools, code_tools_selected, CodeEnv};
pub use context::{compact_context, memories, recall, Memory};
pub use craie::{CraieClient, CraieConfig, CraieError, CraieTransport};
pub use files::file_tools;
pub use graph::{graph_tools, GraphBinding, GraphSeam, GraphSlot, RunScope, Whitelist};
pub use node_dev::{node_dev_tools, NodeDevEnv};
pub use plan::{plan_to_json, plan_tools, render_markdown, PlanResult};
pub use search::ripgrep_search;
pub use suites::{suite_tools, RelaunchQueue, SuiteEnv};
pub use toolchain::{probe, toolchain_tool_names, toolchain_tools, ToolchainEnv};
pub use toolchain_rules::{GitRules, ToolchainRules};
pub use wasm::{LoadedComponent, ToolLoader, WasmTool};
pub use weave::{ControlError, Transport, WeaveControlClient};
pub use web::web_tools;

use silk_core::{Floor, Risk};

/// The risk of a Silk tool by its un-namespaced name, when it is a tool this
/// crate defines. `code` and `toolchain` ask their own definitions; the rest
/// inherit their floor's default. Used where a node only knows tool names, such
/// as the Role node's ceiling status.
pub fn risk_of(name: &str) -> Option<Risk> {
    if let Some(risk) = code::risk_of(name) {
        return Some(risk);
    }
    if let Some(risk) = toolchain::risk_of(name) {
        return Some(risk);
    }
    let floor = match name {
        "read_file" | "view_file" | "list_directory" | "directory_tree" | "find_files" | "search_files"
        | "file_info" | "diff_files" => Floor::ReadOnly,
        "write_file" | "append_file" | "create_directory" | "edit_file" | "insert_text" | "copy_file"
        | "move_file" | "delete_file" => Floor::Mutating,
        "ripgrep_search" | "ask_user" => Floor::ReadOnly,
        "web_search"
        | "research_by_category"
        | "check_sources"
        | "inspect_html_page"
        | "extract_document"
        | "web_download" => Floor::External,
        "compact_context"
        | "recall"
        | "plan_start"
        | "plan_view"
        | "plan_history"
        | "task_add"
        | "task_update"
        | "task_complete"
        | "task_rescope"
        | "goal_revise"
        | "task_claim"
        | "list_placeable_nodes"
        | "describe_graph"
        | "list_node_settings"
        | "read_output"
        | "find_kinds"
        | "describe_kind"
        | "preview_kind"
        | "node_dev_reference"
        | "node_dev_status"
        | "list_suites"
        | "request_relaunch" => Floor::ReadOnly,
        "place_node"
        | "connect"
        | "disconnect"
        | "remove_node"
        | "set_node_value"
        | "evaluate_graph"
        | "press_node_action"
        | "node_dev_declare"
        | "node_dev_scaffold"
        | "node_dev_write_kernel" => Floor::Mutating,
        "node_dev_build" | "node_dev_prove" | "node_dev_bench" => Floor::Process,
        "node_dev_load" | "node_dev_promote" | "load_suite" | "reload_suite" => Floor::Load,
        _ => return None,
    };
    Some(Risk::from_floor(floor))
}
