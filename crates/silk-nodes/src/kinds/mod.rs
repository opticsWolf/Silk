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

pub mod chat_display;
pub mod clock;
pub mod hook_monitor;
pub mod mcp_server;
pub mod plan_store;
pub mod plan_viewer;
pub mod task;
pub mod task_hub;
pub mod wire_value;
pub mod worker;

/// Parse a kind's declaration text.
///
/// Panics only on a mistake this crate's own tests catch first (every kind's
/// declaration is validated against the contract at build time of the test
/// suite), never on anything a user can cause: the text is `include_str!`ed.
pub fn parse_declaration(text: &str) -> Value {
    serde_json::from_str(text).expect("a kind's embedded declaration is JSON")
}
