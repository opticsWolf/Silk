// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Reflection: nudge the model after a tool or output error (Python
//! `reflection.py`). At most one nudge per round, and never after a final
//! denial: a `role_denied` cannot change mid-run (I4).

use serde_json::Value as J;

#[derive(Clone, Debug, PartialEq)]
pub struct ReflectionConfig {
    /// Tool-error nudges per run.
    pub max_retries: u32,
    /// Output-validation retries per run.
    pub max_output_retries: u32,
    pub tool_error_prompt: String,
    pub output_error_prompt: String,
}

impl Default for ReflectionConfig {
    fn default() -> Self {
        ReflectionConfig {
            max_retries: 3,
            max_output_retries: 2,
            tool_error_prompt: "The tool call arguments did not match the required schema. \
                A corrected schema is provided in the system message above. \
                Fix the arguments and try again."
                .into(),
            output_error_prompt: "Your output did not match the required schema. \
                Please fix the output and try again."
                .into(),
        }
    }
}

/// Error types a retry cannot fix: a refusal, whoever refused, is an answer.
pub const NON_RETRYABLE_ERROR_TYPES: [&str; 4] =
    ["role_denied", "budget_exceeded", "approval_denied", "not_allowed"];

/// `(is_error, message)` for a tool result body, as Python's
/// `parse_tool_error`: a JSON object with a truthy `error`, or text starting
/// `Error:` / `Failed:`. A payload carrying `"error": null` is a success.
pub fn parse_tool_error(content: &str) -> (bool, String) {
    if content.is_empty() {
        return (false, String::new());
    }
    if let Ok(J::Object(data)) = serde_json::from_str::<J>(content) {
        if let Some(err) = data.get("error").filter(|e| truthy(e)) {
            let err = match err {
                J::String(s) => s.clone(),
                other => other.to_string(),
            };
            let details = data.get("details").filter(|d| truthy(d));
            let suggestion = data.get("suggestion").and_then(J::as_str).filter(|s| !s.is_empty());
            if let Some(d) = details {
                let d = match d {
                    J::String(s) => s.clone(),
                    J::Array(items) => {
                        let parts: Vec<String> = items
                            .iter()
                            .map(|i| i.as_str().map_or_else(|| i.to_string(), str::to_string))
                            .collect();
                        format!("[{}]", parts.iter().map(|p| format!("'{p}'")).collect::<Vec<_>>().join(", "))
                    }
                    other => other.to_string(),
                };
                return (true, format!("{err}\nDetails: {d}"));
            }
            if let Some(s) = suggestion {
                return (true, format!("{err}\n{s}"));
            }
            return (true, err);
        }
    }
    for prefix in ["Error:", "error:", "Failed:", "failed:"] {
        if content.starts_with(prefix) {
            return (true, content.to_string());
        }
    }
    (false, String::new())
}

fn truthy(v: &J) -> bool {
    match v {
        J::Null => false,
        J::Bool(b) => *b,
        J::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        J::String(s) => !s.is_empty(),
        J::Array(a) => !a.is_empty(),
        J::Object(o) => !o.is_empty(),
    }
}

/// The structured error type of a result body, if it has one.
pub fn error_type(content: &str) -> Option<String> {
    match serde_json::from_str::<J>(content) {
        Ok(J::Object(data)) => data.get("error_type").and_then(J::as_str).map(str::to_string),
        _ => None,
    }
}

/// Whether a tool error is worth a reflection retry.
pub fn is_retryable_tool_error(content: &str) -> bool {
    !error_type(content).is_some_and(|t| NON_RETRYABLE_ERROR_TYPES.contains(&t.as_str()))
}

/// The `correct_schema` of a structured validation error, pretty-printed.
pub fn correct_schema(content: &str) -> Option<String> {
    match serde_json::from_str::<J>(content) {
        Ok(J::Object(data)) => data.get("correct_schema").and_then(|s| serde_json::to_string_pretty(s).ok()),
        _ => None,
    }
}
