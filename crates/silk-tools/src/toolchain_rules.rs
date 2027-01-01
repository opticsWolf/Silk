// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What a person allows agents to do with a toolchain.
//!
//! The Toolchain node's pencil dialog saves, for each toolchain, a switch per
//! command under the command's own name (`"git_push": false`) and, for git, the
//! remotes and branches it may use. A command that is off is never offered. A
//! limit is in the tool's description, so the agent knows it, and is checked
//! before anybody is asked about the call.
//!
//! These rules hold for these tools only. `run_python` runs any code, which can
//! start git too; that is why it asks.

use std::collections::BTreeSet;

use serde_json::Value as J;

use crate::toolchain::{check_git_branch, check_git_remote};
use crate::util::Args;

/// The remote a git command uses when the call names none.
pub const DEFAULT_REMOTE: &str = "origin";

/// Minutes a build or test run may take when the settings do not say.
pub const DEFAULT_TIME_LIMIT_MIN: u32 = 60;
/// The most minutes the settings may ask for: a day.
pub const MOST_TIME_LIMIT_MIN: u32 = 24 * 60;

/// Where git may fetch from and push to, and which branches it may push.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GitRules {
    /// Allowed remotes, by name or URL. Empty: every remote.
    pub remotes: Vec<String>,
    /// Patterns of the branches that may be pushed; `*` stands for any text.
    /// Empty: every branch that is not protected.
    pub push_branches: Vec<String>,
    /// Patterns of the branches that are never pushed.
    pub protected_branches: Vec<String>,
}

impl Default for GitRules {
    fn default() -> Self {
        GitRules {
            remotes: vec![DEFAULT_REMOTE.into()],
            push_branches: Vec::new(),
            protected_branches: vec!["main".into(), "master".into()],
        }
    }
}

/// One toolchain's rules.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolchainRules {
    /// The commands that are switched off, by tool name.
    pub off: BTreeSet<String>,
    pub git: GitRules,
    /// Minutes a command that compiles or tests may take.
    pub time_limit_min: u32,
}

impl Default for ToolchainRules {
    fn default() -> Self {
        ToolchainRules {
            off: BTreeSet::new(),
            git: GitRules::default(),
            time_limit_min: DEFAULT_TIME_LIMIT_MIN,
        }
    }
}

impl ToolchainRules {
    /// The rules *settings* describe. What is missing, or not of the kind it
    /// should be, keeps its default.
    pub fn from_settings(settings: &J) -> Self {
        let list = |name: &str, default: Vec<String>| match settings.get(name).and_then(J::as_array) {
            Some(items) => items
                .iter()
                .filter_map(J::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .map(str::to_string)
                .collect(),
            None => default,
        };
        let git = GitRules::default();
        ToolchainRules {
            off: settings
                .as_object()
                .into_iter()
                .flatten()
                .filter(|(_, value)| value.as_bool() == Some(false))
                .map(|(name, _)| name.clone())
                .collect(),
            git: GitRules {
                remotes: list("remotes", git.remotes),
                push_branches: list("push_branches", git.push_branches),
                protected_branches: list("protected_branches", git.protected_branches),
            },
            time_limit_min: settings
                .get("time_limit_min")
                .and_then(|value| value.as_i64().or_else(|| value.as_f64().map(|number| number as i64)))
                .map_or(DEFAULT_TIME_LIMIT_MIN, |minutes| {
                    minutes.clamp(1, i64::from(MOST_TIME_LIMIT_MIN)) as u32
                }),
        }
    }

    /// Whether *tool* is offered at all.
    pub fn allows(&self, tool: &str) -> bool {
        !self.off.contains(tool)
    }

    /// The limits on *tool* in words, for its description, or nothing.
    pub fn limits(&self, tool: &str) -> String {
        let mut parts = Vec::new();
        if matches!(tool, "git_fetch" | "git_push") && !self.git.remotes.is_empty() {
            parts.push(format!("Allowed remotes: {}.", self.git.remotes.join(", ")));
        }
        if tool == "git_push" {
            if !self.git.push_branches.is_empty() {
                parts.push(format!("Branches it may push: {}.", self.git.push_branches.join(", ")));
            }
            if !self.git.protected_branches.is_empty() {
                parts.push(format!("Never pushed: {}.", self.git.protected_branches.join(", ")));
            }
        }
        parts.join(" ")
    }

    /// Whether a call of *tool* with *args* keeps the rules. The error names
    /// the rule, for the agent and for whoever reads along.
    pub fn check(&self, tool: &str, args: &Args) -> Result<(), String> {
        if !matches!(tool, "git_fetch" | "git_push") {
            return Ok(());
        }
        let text = |name: &str| args.get(name).and_then(J::as_str).map(str::trim).unwrap_or_default();
        let remote = match text("remote") {
            "" => DEFAULT_REMOTE,
            remote => remote,
        };
        check_git_remote(remote)?;
        if !self.git.remotes.is_empty() && !self.git.remotes.iter().any(|allowed| allowed == remote) {
            return Err(format!(
                "the remote '{remote}' is not allowed; the Toolchain node allows: {}",
                self.git.remotes.join(", ")
            ));
        }
        if tool == "git_push" {
            let branch = text("branch");
            check_git_branch(branch)?;
            if let Some(rule) = self.git.protected_branches.iter().find(|rule| matches(rule, branch)) {
                return Err(format!(
                    "the branch '{branch}' is protected ('{rule}' in the Toolchain node); agents never push it"
                ));
            }
            if !self.git.push_branches.is_empty()
                && !self.git.push_branches.iter().any(|rule| matches(rule, branch))
            {
                return Err(format!(
                    "the branch '{branch}' may not be pushed; the Toolchain node allows: {}",
                    self.git.push_branches.join(", ")
                ));
            }
        }
        Ok(())
    }
}

/// Whether *text* is what *pattern* describes, `*` standing for any text, also
/// with slashes in it. Upper and lower case are the same: some Git hosts and
/// file systems treat them so, and a protected branch has to stay protected.
fn matches(pattern: &str, text: &str) -> bool {
    let (pattern, text) = (pattern.to_lowercase(), text.to_lowercase());
    let mut parts = pattern.split('*');
    let first = parts.next().unwrap_or_default();
    let Some(mut rest) = text.strip_prefix(first) else { return false };
    let mut parts: Vec<&str> = parts.collect();
    let Some(last) = parts.pop() else { return rest.is_empty() };
    for part in parts {
        match rest.find(part) {
            Some(at) => rest = &rest[at + part.len()..],
            None => return false,
        }
    }
    rest.ends_with(last)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn args(value: J) -> Args {
        value.as_object().cloned().unwrap()
    }

    #[test]
    fn a_star_stands_for_any_text() {
        for (pattern, text) in [
            ("main", "main"),
            ("main", "Main"),
            ("agent/*", "agent/a/b"),
            ("*", "anything"),
            ("*-wip", "x-wip"),
            ("a*b*c", "a1b2c"),
            ("a*a", "aa"),
        ] {
            assert!(matches(pattern, text), "{pattern} {text}");
        }
        for (pattern, text) in
            [("main", "main2"), ("main", "amain"), ("agent/*", "agent"), ("a*a", "a"), ("a*b*c", "acb")]
        {
            assert!(!matches(pattern, text), "{pattern} {text}");
        }
    }

    #[test]
    fn without_settings_git_stays_with_origin_and_off_main() {
        let rules = ToolchainRules::from_settings(&J::Null);
        assert_eq!(rules, ToolchainRules::default());
        assert!(rules.allows("git_push"));
        assert!(rules.check("git_push", &args(json!({"branch": "agent/x"}))).is_ok());
        assert!(rules.check("git_fetch", &args(json!({}))).is_ok());
        let error = rules.check("git_push", &args(json!({"branch": "main"}))).unwrap_err();
        assert!(error.contains("protected") && error.contains("main"), "{error}");
        let error = rules.check("git_fetch", &args(json!({"remote": "https://x.example/r"}))).unwrap_err();
        assert!(error.contains("origin"), "{error}");
    }

    #[test]
    fn the_time_limit_is_an_hour_and_stays_in_its_range() {
        let minutes =
            |value: J| ToolchainRules::from_settings(&json!({ "time_limit_min": value })).time_limit_min;
        assert_eq!(ToolchainRules::from_settings(&J::Null).time_limit_min, 60);
        assert_eq!(minutes(json!("long")), 60);
        assert_eq!((minutes(json!(90)), minutes(json!(0)), minutes(json!(1e9))), (90, 1, 1440));
    }

    #[test]
    fn settings_switch_commands_off_and_set_the_limits() {
        let rules = ToolchainRules::from_settings(&json!({
            "git_push": false, "git_fetch": true,
            "remotes": ["origin", " fork "], "push_branches": ["agent/*"], "protected_branches": [],
        }));
        assert!(!rules.allows("git_push") && rules.allows("git_fetch"));
        assert!(rules.check("git_push", &args(json!({"branch": "agent/x", "remote": "fork"}))).is_ok());
        let error = rules.check("git_push", &args(json!({"branch": "main"}))).unwrap_err();
        assert!(error.contains("agent/*"), "{error}");
        assert_eq!(rules.limits("git_push"), "Allowed remotes: origin, fork. Branches it may push: agent/*.");
        assert_eq!(rules.limits("cargo_test"), "");
        // An emptied list lifts that limit; a value of the wrong kind does not.
        let open = ToolchainRules::from_settings(&json!({"remotes": [], "protected_branches": "main"}));
        assert!(open.check("git_fetch", &args(json!({"remote": "https://x.example/r"}))).is_ok());
        assert!(open.check("git_push", &args(json!({"branch": "master"}))).is_err());
    }
}
