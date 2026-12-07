// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The kinds, one module each, and the pattern the rest of them copy.
//!
//! A kind module has three things:
//!
//! * `DECLARATION` — its `declarations/<kind>.json`, `include_str!`ed;
//! * `ENTRY` — the [`KindEntry`](crate::registry::KindEntry) the registry lists;
//! * the kernel — a `Send` struct implementing [`SilkKernel`](crate::kernel::SilkKernel).
//!
//! `silk.task` is the worked example (§15.1 row 10): a pure declaration whose
//! kernel makes one port value from two text inputs and reads one directory.
//!
//! Three modules here are not kinds: [`controls`] reads a control off an input
//! port, [`model_wire`] is a `model_handle` on a wire — `silk_models::ModelHandle`
//! itself, plus the chain rules D87/D89 state — and [`remote_model`] is what the
//! three endpoint kinds share. One home each, named in M-S9a's report.

use serde_json::Value;

pub mod acp_agent;
pub mod agent;
pub mod chat_display;
pub mod classifier;
pub mod classifier_loader;
pub mod clock;
pub mod contract_net;
pub mod controls;
pub mod converter_settings;
pub mod converters;
pub mod debate;
pub mod document_nodes;
pub mod embedder_loader;
pub mod endpoint;
pub mod ensemble;
pub mod file_path;
pub mod gguf_loader;
pub mod gguf_pool;
pub mod graph_invoke;
pub mod hf_cache;
pub mod hf_download;
pub mod hook_monitor;
pub mod human_gate;
pub mod inference_settings;
pub mod jev_loader;
pub mod knowledge_graph;
pub mod map;
pub mod mcp_aggregator;
pub mod mcp_server;
pub mod memory;
pub mod model;
pub mod model_endpoint;
pub mod model_fallback;
pub mod model_router;
pub mod model_wire;
pub mod okf_ingest;
pub mod okf_query;
pub mod okf_tools;
pub mod onnx_loader;
pub mod onnx_roles;
pub mod opencode;
pub mod orchestrator;
pub mod plan_store;
pub mod plan_viewer;
pub mod pool_monitor;
pub mod prompt;
pub mod remote_model;
pub mod reranker_loader;
pub mod role;
pub mod sub_agent;
pub mod task;
pub mod task_hub;
pub mod tool_loader;
pub mod toolbox;
pub mod toolchain;
pub mod toolset;
pub mod verify_gate;
pub mod vram_manager;
pub mod wire_value;
pub mod worker;

pub use endpoint::EndpointKernel;
pub use gguf_loader::GGUFLoaderKernel;
pub use hf_cache::HFCacheKernel;
pub use hf_download::HFDownloadKernel;
pub use inference_settings::InferenceSettingsKernel;
pub use model_endpoint::ModelEndpointKernel;
pub use model_fallback::ModelFallbackKernel;
pub use opencode::{OpenCodeGoKernel, OpenCodeZenKernel};
pub use pool_monitor::PoolMonitorKernel;

/// Parse a kind's declaration text.
///
/// Panics only on a mistake this crate's own tests catch first (every kind's
/// declaration is validated against the contract at build time of the test
/// suite), never on anything a user can cause: the text is `include_str!`ed.
pub fn parse_declaration(text: &str) -> Value {
    serde_json::from_str(text).expect("a kind's embedded declaration is JSON")
}
