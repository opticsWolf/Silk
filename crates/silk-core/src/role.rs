// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Roles (SILK_RUST_PLAN §6.8, Python `role.py`).
//!
//! A role's toolset is a hard boundary (I4): a denied tool is left out of
//! the schemas the model sees, and a hallucinated call to it is refused
//! with `role_denied`, a denial reflection treats as final.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::toolbox::{AutoPass, Risk};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RoleSpec {
    pub name: String,
    pub instructions: String,
    /// The tools this role may call; `None` is every tool.
    pub allow: Option<Vec<String>>,
    /// Tools refused even when `allow` would admit them.
    pub deny: Vec<String>,
    /// Highest tool risk this role may use; `None` is no ceiling.
    pub max_risk: Option<Risk>,
    /// Up to which risk this role's calls run without a question; `None`
    /// follows the toolbox.
    pub auto_pass: Option<AutoPass>,
    /// Overrides the loop's `max_rounds`.
    pub max_rounds: Option<u32>,
}

impl RoleSpec {
    pub fn gate(&self) -> RoleGate {
        RoleGate {
            allow: self.allow.as_ref().map(|a| a.iter().cloned().collect()),
            deny: self.deny.iter().cloned().collect(),
            max_risk: self.max_risk,
            auto_pass: self.auto_pass,
        }
    }
}

/// The enforcement half of a role.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RoleGate {
    pub allow: Option<BTreeSet<String>>,
    pub deny: BTreeSet<String>,
    /// Highest tool risk this role may use; `None` is no ceiling.
    pub max_risk: Option<Risk>,
    /// The role's own [`AutoPass`] level; `None` follows the toolbox.
    pub auto_pass: Option<AutoPass>,
}

impl RoleGate {
    /// Every tool.
    pub fn open() -> Self {
        Self::default()
    }

    pub fn only<I: IntoIterator<Item = S>, S: Into<String>>(tools: I) -> Self {
        RoleGate {
            allow: Some(tools.into_iter().map(Into::into).collect()),
            deny: BTreeSet::new(),
            max_risk: None,
            auto_pass: None,
        }
    }

    pub fn permits(&self, tool: &str) -> bool {
        !self.deny.contains(tool) && self.allow.as_ref().is_none_or(|a| a.contains(tool))
    }

    /// Whether a tool of *risk* is at or below the role's ceiling.
    pub fn permits_risk(&self, risk: Risk) -> bool {
        self.max_risk.is_none_or(|ceiling| risk <= ceiling)
    }
}

/// The system prompt, assembled in the order `09-system-prompt-assembly`
/// sets: the role, the capabilities' instructions in order, the tool roster
/// when schemas are fenced, then the plan summary.
pub fn assemble_system_prompt(
    role: &RoleSpec,
    capability_instructions: &[String],
    roster: Option<&str>,
    plan: Option<&str>,
) -> String {
    let mut parts: Vec<&str> = Vec::new();
    if !role.instructions.trim().is_empty() {
        parts.push(role.instructions.trim());
    }
    parts.extend(capability_instructions.iter().map(|s| s.trim()).filter(|s| !s.is_empty()));
    if let Some(r) = roster.map(str::trim).filter(|r| !r.is_empty()) {
        parts.push(r);
    }
    if let Some(p) = plan.map(str::trim).filter(|p| !p.is_empty()) {
        parts.push(p);
    }
    parts.join("\n\n")
}
