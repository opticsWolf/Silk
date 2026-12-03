// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Reading a wire value the way Python read the dict it came from.
//!
//! Five of this group's six kinds take an untyped wire — `events` is a `dict`
//! port, a plan arrives as a snapshot, a worker spec is a bare map — so they all
//! kept re-deriving the same two questions, and each of the six would have had
//! its own answer:
//!
//! * **truthiness.** Python's `if event.get("prompt")`, `or DEFAULT_ROLE`,
//!   `event.get("type")` and `if plan.get("error")` all rest on it, and it is not
//!   the same as "is present" or "is not null": `""`, `0`, `false`, `[]` and `{}`
//!   are false, and a value that is not there at all is false too.
//! * **the string spelling.** Python wrote `str(value)` for an event's type, a
//!   correlation id or a `from_model`, so `7` printed as `7` and a dict as its
//!   repr. `serde_json`'s `Value::to_string` is that spelling for everything an
//!   event carries (a string is unquoted here, quoted by the caller when it
//!   needs a repr).
//!
//! [`event_type`] is the one field every event has, and the one four of these
//! kinds branch on, so it has a home here too. `ports::truthy` exists for the
//! same rule, but it is private to the validators and a validator's question is
//! "does this *port value* carry the key", which is not the same question: this
//! one is about a value that has already arrived.

use serde_json::{Map, Value};

/// Python's truthiness of a JSON value.
///
/// `null`, `false`, `0`, `""`, `[]` and `{}` are false; everything else is true.
/// A key that is missing is false — [`truthy_field`] is that spelling.
pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::String(text) => !text.is_empty(),
        Value::Number(number) => number.as_f64().is_none_or(|value| value != 0.0),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Whether *key* of *map* is there **and** true, Python's `if d.get(key)`.
pub fn truthy_field(map: &Map<String, Value>, key: &str) -> bool {
    map.get(key).is_some_and(truthy)
}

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
    fn python_truthiness_is_kept() {
        for false_value in [json!(null), json!(false), json!(0), json!(""), json!([]), json!({})] {
            assert!(!truthy(&false_value), "{false_value} is falsy in Python");
        }
        for true_value in [json!(true), json!(1), json!("x"), json!([0]), json!({"a": 1}), json!(-1)] {
            assert!(truthy(&true_value), "{true_value} is truthy in Python");
        }
    }

    #[test]
    fn a_missing_field_is_false_and_a_present_one_is_its_own_answer() {
        let map = json!({"or_empty": "", "or_text": "x"}).as_object().cloned().unwrap();
        assert!(!truthy_field(&map, "absent"));
        assert!(!truthy_field(&map, "or_empty"));
        assert!(truthy_field(&map, "or_text"));
    }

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
