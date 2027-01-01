// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.verify_gate` (§20, M-S10): form **D** — a declaration and a kernel.
//!
//! A check and a retry, in one node: a candidate goes in, a verdict, the
//! candidate as it ended up, the reason it did not pass and how many tries it
//! took come out. It is the step that turns "the model wrote something" into
//! "the model wrote something that meets the brief".
//!
//! ## Two ways to check, and the cheap one first
//!
//! * **a rule.** `non_empty`, `contains` and `json` cost nothing, cannot
//!   hallucinate and are what most graphs actually need: a summary that is not
//!   blank, a report that carries a `verdict` key, a model that answered JSON.
//! * **a judge.** `model` asks the wired model to answer `PASS` or
//!   `FAIL: <what to fix>`, and on a fail asks it to *rewrite* the candidate
//!   with that critique. The rewrite is what makes a retry worth doing: asking
//!   the same judge about the same text twice earns the same answer, which is
//!   why `max_retries` counts revisions rather than re-readings.
//!
//! `attempts` says how many times a candidate was checked, so a graph can tell
//! "passed first time" from "passed on the third rewrite" — and the second is
//! a graph whose criteria are too vague to be a surprise.
//!
//! ## `contains` has no regex engine, and does not pretend to
//!
//! This crate does not link one (`regex` is not in its dependency set and a
//! kind does not add one), so the pattern rule is stated instead of guessed:
//! the pattern is split on `*`, and every segment must appear in the candidate,
//! in order. `*` is any run of characters, no pattern is a plain "contains",
//! and nothing else is special — `^`, `+`, `\d` are literal text, which is a
//! rule a person can predict from the sentence on the control.
//!
//! ## It never silently passes
//!
//! A `model` check with no model wired, a `contains` check with no pattern, a
//! mode the declaration does not list: each is an error naming what to fix.
//! A gate that answered `passed = true` when it could not check would be worse
//! than no gate at all.

use serde_json::{json, Value};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::model_wire;
use super::parse_declaration;
use super::sub_agent::{self, EngineFactory};

/// The kind's declaration (`declarations/silk.verify_gate.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.verify_gate.json");

/// What is checked.
pub const CANDIDATE_PORT: &str = "candidate";
/// What it must satisfy, in the judge's words.
pub const CRITERIA_PORT: &str = "criteria";
/// The model that judges and revises.
pub const MODEL_PORT: &str = "model_obj";

/// Whether it passed.
pub const PASSED_PORT: &str = "passed";
/// The candidate as it ended up.
pub const RESULT_PORT: &str = "result";
/// Why it did not pass.
pub const FEEDBACK_PORT: &str = "feedback";
/// How many checks it took.
pub const ATTEMPTS_PORT: &str = "attempts";

/// How the candidate is checked.
pub const MODE_CONTROL: &str = "mode";
/// The `contains` rule's pattern.
pub const PATTERN_CONTROL: &str = "pattern";
/// How many revisions the judge may ask for.
pub const MAX_RETRIES_CONTROL: &str = "max_retries";
/// How the judge reads the criteria.
pub const SYSTEM_CONTROL: &str = "system_prompt";
/// The one-line status display.
pub const STATUS_CONTROL: &str = "status";

/// An empty candidate is a fail.
pub const MODE_NON_EMPTY: &str = "non_empty";
/// The candidate must carry the pattern.
pub const MODE_CONTAINS: &str = "contains";
/// The candidate must parse as JSON.
pub const MODE_JSON: &str = "json";
/// A model judges and revises it.
pub const MODE_MODEL: &str = "model";

/// The four modes, in the declaration's order.
pub const MODES: [&str; 4] = [MODE_NON_EMPTY, MODE_CONTAINS, MODE_JSON, MODE_MODEL];

/// How many revisions a rule-less check allows by default.
pub const DEFAULT_RETRIES: i64 = 2;

/// The ceiling the control's own maximum declares.
pub const MAX_RETRIES: i64 = 10;

/// `silk.verify_gate`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.verify_gate", declaration: DECLARATION, make: new_kernel };

/// A new `silk.verify_gate` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(VerifyGateKernel::default())
}

/// The `silk.verify_gate` kernel.
#[derive(Default)]
pub struct VerifyGateKernel {
    /// `None` in production: the runtime's model registry answers (§5).
    engines: Option<EngineFactory>,
}

impl VerifyGateKernel {
    /// A kernel with no engine factory: the runtime's models.
    pub fn new() -> Self {
        Self::default()
    }

    /// This kernel, generating through *factory* instead of the runtime.
    #[must_use]
    pub fn with_engine_factory(mut self, factory: EngineFactory) -> Self {
        self.engines = Some(factory);
        self
    }
}

impl SilkKernel for VerifyGateKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let candidate = text_of(inputs.get(CANDIDATE_PORT));
        let criteria = inputs.text(CRITERIA_PORT)?;
        let mode = controls::text(inputs, MODE_CONTROL, MODE_NON_EMPTY)?;
        let mode = mode.trim().to_string();
        if !MODES.contains(&mode.as_str()) {
            return Err(NodeError::new(format!(
                "'{MODE_CONTROL}' is '{mode}', which is not one of {}",
                MODES.join(", ")
            )));
        }
        // A node above that has not run yet: no judge is asked about nothing.
        if mode == MODE_MODEL && candidate.trim().is_empty() {
            cx.display(STATUS_CONTROL, json!(NOTHING_YET));
            return Ok(Outputs::new()
                .with(PASSED_PORT, json!(false))
                .with(RESULT_PORT, json!(""))
                .with(FEEDBACK_PORT, json!(""))
                .with(ATTEMPTS_PORT, json!(0)));
        }
        let (passed, result, feedback, attempts) = match mode.as_str() {
            MODE_MODEL => self.judge(inputs, cx, &criteria, &candidate)?,
            _ => {
                let (passed, feedback) = rule(&mode, inputs, &candidate)?;
                (passed, candidate.clone(), feedback, 1)
            }
        };

        let line = if passed {
            if attempts == 1 {
                format!("Passed on the first check ({mode}).")
            } else {
                format!("Passed on check {attempts} ({mode}).")
            }
        } else {
            format!("Did not pass after {attempts} check(s): {feedback}")
        };
        cx.display(STATUS_CONTROL, json!(line));
        Ok(Outputs::new()
            .with(PASSED_PORT, json!(passed))
            .with(RESULT_PORT, json!(result))
            .with(FEEDBACK_PORT, json!(feedback))
            .with(ATTEMPTS_PORT, json!(attempts)))
    }
}

/// The status while a judge has no candidate to look at.
pub const NOTHING_YET: &str = "Nothing to check yet.";

impl VerifyGateKernel {
    /// The judge: check, and on a fail ask for a rewritten candidate, up to the
    /// retries the control allows.
    fn judge(
        &mut self,
        inputs: &PortValues,
        cx: &mut SilkCx<'_>,
        criteria: &str,
        candidate: &str,
    ) -> Result<(bool, String, String, i64), NodeError> {
        let Some(handle) = inputs.get(MODEL_PORT).and_then(model_wire::from_value) else {
            return Err(NodeError::new(format!("'{MODE_MODEL}' needs a model wired into '{MODEL_PORT}'")));
        };
        if criteria.trim().is_empty() {
            return Err(NodeError::new(format!("'{CRITERIA_PORT}' is empty: a judge needs the brief")));
        }
        let system = controls::text(inputs, SYSTEM_CONTROL, "")?;
        let retries = controls::int(inputs, MAX_RETRIES_CONTROL, DEFAULT_RETRIES)?.clamp(0, MAX_RETRIES);
        let mut candidate = candidate.to_string();
        let mut attempts = 0i64;
        loop {
            attempts += 1;
            let asked = verify_prompt(criteria, &candidate);
            let verdict = sub_agent::ask(cx, self.engines.as_ref(), &handle, &system, &asked)?;
            let Some(reason) = rejection(&verdict) else {
                return Ok((true, candidate, String::new(), attempts));
            };
            if attempts > retries {
                return Ok((false, candidate, reason, attempts));
            }
            let asked = revise_prompt(criteria, &candidate, &reason);
            let revised =
                sub_agent::ask(cx, self.engines.as_ref(), &handle, &system, &asked)?.trim().to_string();
            if revised.is_empty() {
                return Ok((false, candidate, reason, attempts));
            }
            candidate = revised;
        }
    }
}

/// The three rules: everything a model would otherwise be asked, for nothing.
fn rule(mode: &str, inputs: &PortValues, candidate: &str) -> Result<(bool, String), NodeError> {
    match mode {
        MODE_CONTAINS => {
            let pattern = controls::text(inputs, PATTERN_CONTROL, "")?;
            let pattern = pattern.trim().to_string();
            if pattern.is_empty() {
                return Err(NodeError::new(format!(
                    "'{MODE_CONTAINS}' needs a pattern on '{PATTERN_CONTROL}'"
                )));
            }
            Ok(if matches(candidate, &pattern) {
                (true, String::new())
            } else {
                (false, format!("the candidate does not contain `{pattern}`"))
            })
        }
        MODE_JSON => match serde_json::from_str::<Value>(candidate) {
            Ok(_) => Ok((true, String::new())),
            Err(error) => Ok((false, format!("the candidate is not JSON: {error}"))),
        },
        _ => Ok(if candidate.trim().is_empty() {
            (false, "the candidate is empty".to_string())
        } else {
            (true, String::new())
        }),
    }
}

/// Every `*`-separated segment of *pattern* must appear in *text*, in order.
pub fn matches(text: &str, pattern: &str) -> bool {
    let mut rest = text;
    for segment in pattern.split('*') {
        if segment.is_empty() {
            continue;
        }
        match rest.find(segment) {
            Some(at) => rest = &rest[at + segment.len()..],
            None => return false,
        }
    }
    true
}

/// The judge's answer as a rejection: `None` is a pass, `Some(reason)` is what
/// has to change.
pub fn rejection(verdict: &str) -> Option<String> {
    let trimmed = verdict.trim();
    if trimmed.is_empty() {
        return Some("the judge answered nothing".to_string());
    }
    let first = trimmed.split_whitespace().next().unwrap_or_default();
    let word: String = first.chars().filter(|c| c.is_alphabetic()).collect();
    if word.eq_ignore_ascii_case("pass") {
        return None;
    }
    if !word.eq_ignore_ascii_case("fail") {
        // A judge that answered prose is a judge whose answer is the reason.
        return Some(trimmed.to_string());
    }
    let rest = trimmed[first.len()..].trim_start_matches(':').trim();
    Some(if rest.is_empty() { "the judge said no without saying why".to_string() } else { rest.to_string() })
}

/// The prompt that asks a judge for a verdict.
pub fn verify_prompt(criteria: &str, candidate: &str) -> String {
    format!(
        "Criteria:\n{criteria}\n\nCandidate:\n{candidate}\n\nAnswer PASS if the candidate \
         satisfies the criteria, or FAIL: <what to fix> if it does not."
    )
}

/// The prompt that asks the judge to rewrite a rejected candidate.
pub fn revise_prompt(criteria: &str, candidate: &str, reason: &str) -> String {
    format!(
        "The candidate was rejected: {reason}\n\nCriteria:\n{criteria}\n\nCandidate:\n{candidate}\n\n\
         Rewrite the candidate so it satisfies the criteria. Answer with the new candidate only."
    )
}

/// The candidate as text: a string as it is, anything else as its JSON.
fn text_of(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plain_pattern_is_a_contains_and_a_star_is_a_gap() {
        assert!(matches("the verdict is: pass", "verdict"));
        assert!(matches("a...b...c", "a*b*c"));
        assert!(!matches("c...b...a", "a*b*c"));
        assert!(matches(r#"{"verdict": "pass"}"#, r#""verdict""#));
        assert!(matches("anything", ""), "an empty pattern asks for nothing");
    }

    #[test]
    fn a_verdict_is_pass_or_a_reason() {
        assert_eq!(rejection("PASS"), None);
        assert_eq!(rejection("  pass. "), None);
        assert_eq!(rejection("FAIL: too long"), Some("too long".to_string()));
        assert_eq!(rejection("FAIL"), Some("the judge said no without saying why".to_string()));
        assert_eq!(rejection("Fail: missing a verdict"), Some("missing a verdict".to_string()));
        assert_eq!(rejection("it rambles"), Some("it rambles".to_string()));
        assert_eq!(rejection(""), Some("the judge answered nothing".to_string()));
    }

    #[test]
    fn the_two_prompts_carry_the_brief_and_the_critique() {
        let asked = verify_prompt("be short", "a long answer");
        assert!(asked.contains("Criteria:\nbe short"), "{asked}");
        assert!(asked.contains("Candidate:\na long answer"), "{asked}");
        let asked = revise_prompt("be short", "a long answer", "too long");
        assert!(asked.contains("rejected: too long"), "{asked}");
    }

    #[test]
    fn a_rule_answers_without_a_model() {
        let empty = rule(MODE_NON_EMPTY, &PortValues::new(), "  ").unwrap();
        assert_eq!(empty, (false, "the candidate is empty".to_string()));
        let json_ok = rule(MODE_JSON, &PortValues::new(), "{\"a\": 1}").unwrap();
        assert!(json_ok.0);
        let json_bad = rule(MODE_JSON, &PortValues::new(), "not json").unwrap();
        assert!(json_bad.1.starts_with("the candidate is not JSON"));
        let missing = rule(MODE_CONTAINS, &PortValues::new(), "x").unwrap_err();
        assert!(missing.message.contains("needs a pattern"), "{missing}");
    }

    #[test]
    fn a_candidate_that_is_not_text_is_its_json() {
        assert_eq!(text_of(Some(&json!("a"))), "a");
        assert_eq!(text_of(Some(&json!({"a": 1}))), "{\"a\":1}");
        assert_eq!(text_of(None), "");
    }
}
