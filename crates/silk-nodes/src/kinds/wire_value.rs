// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Reading a wire value the way Python read the dict it came from.
//!
//! Five of this group's six kinds take an untyped wire — `events` is a `dict`
//! port, a plan arrives as a snapshot, a worker spec is a bare map — so they all
//! kept re-deriving the same questions, and each of the six would have had its
//! own answer:
//!
//! * **the string spelling.** Python wrote `str(value)` for an event's type, a
//!   correlation id or a `from_model`, so `7` printed as `7` and a dict as its
//!   repr. `serde_json`'s `Value::to_string` is that spelling for everything an
//!   event carries (a string is unquoted here, quoted by the caller when it
//!   needs a repr).
//! * **truthiness** — Python's `if event.get("prompt")`, `or DEFAULT_ROLE`,
//!   `if plan.get("error")`. That question is not this module's: it is
//!   `ports::truthy`, the one home, and the validators needed it too.
//!
//! [`event_type`] is the one field every event has, and the one four of these
//! kinds branch on, so it has a home here too. It asks `ports::truthy` — the one
//! home of Python truthiness — because "is this a true value" is the same
//! question whether the value came from a port or from an event.

use serde_json::{Map, Value};

use crate::ports::truthy;

/// Python's `str(value)`, for the values an event carries: text as it stands,
/// a number as it prints, a container as its JSON.
pub fn string(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// The type an event declares, when it declares a true one.
///
/// Python's monitors ask `if event.get("type")` and then print `str(...)` of it,
/// so a `type` that is a number still logs as a line — only a missing, null or
/// empty one is not an event.
pub fn event_type(event: &Map<String, Value>) -> Option<String> {
    event.get("type").filter(|value| truthy(value)).map(string)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_string_spelling_is_pythons() {
        assert_eq!(string(&json!("plain")), "plain");
        assert_eq!(string(&json!(7)), "7");
        assert_eq!(string(&json!(true)), "True");
        assert_eq!(string(&json!(null)), "None");
        assert_eq!(string(&json!(["a"])), "[\"a\"]");
    }

    #[test]
    fn an_event_type_is_a_string_when_it_is_a_true_value() {
        let map = |value: Value| value.as_object().cloned().unwrap();
        assert_eq!(event_type(&map(json!({"type": "tool.call"}))), Some("tool.call".to_string()));
        assert_eq!(event_type(&map(json!({"type": 5}))), Some("5".to_string()));
        assert_eq!(event_type(&map(json!({"type": ""}))), None);
        assert_eq!(event_type(&map(json!({}))), None);
    }
}
