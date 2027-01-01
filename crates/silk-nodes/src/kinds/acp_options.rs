// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Option lists an external agent can report before its node has run.
//!
//! The full ACP integration owns the real ask. Until a node has run once this
//! seam refuses rather than starting a program named by panel settings.

use super::talk::AgentOption;

/// Ask *agent* for its options. A node that has not run has no connection to
/// ask, so the first implementation answers the panel's refusal directly.
pub fn ask(_agent: &str) -> Result<Vec<AgentOption>, String> {
    Err("run this agent once first".to_string())
}
