// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The kinds, one module each, and the pattern the rest of them copy.
//!
//! A kind module has four things:
//!
//! * `DECLARATION` — its `declarations/<kind>.json`, `include_str!`ed;
//! * `ENTRY` — the [`KindEntry`] the registry lists;
//! * the kernel — a `Send` struct implementing [`SilkKernel`];
//! * its migration — a `migrate_state` in `migrate/<kind>.rs`, re-exported by
//!   the entry.
//!
//! `silk.task` is the worked example (§15.1 row 10): a pure declaration whose
//! kernel makes one port value from two text inputs and reads one directory.

use serde_json::Value;

pub mod classifier_loader;
pub mod converter_settings;
pub mod converters;
pub mod document_nodes;
pub mod embedder_loader;
pub mod ensemble;
pub mod file_path;
pub mod gguf_pool;
pub mod jev_loader;
pub mod knowledge_graph;
pub mod onnx_loader;
pub mod onnx_roles;
pub mod reranker_loader;
pub mod task;

/// Parse a kind's declaration text.
///
/// Panics only on a mistake this crate's own tests catch first (every kind's
/// declaration is validated against the contract at build time of the test
/// suite), never on anything a user can cause: the text is `include_str!`ed.
pub fn parse_declaration(text: &str) -> Value {
    serde_json::from_str(text).expect("a kind's embedded declaration is JSON")
}
