// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Reading a *control's* value off a node's input ports.
//!
//! On the canvas a BIDIRECTIONAL (and every INTERNAL) control is also an input
//! port, so what a person set on a widget arrives in `compute` the same way a
//! wire does — that is how Python read it too (`inputs.get("n_ctx", 4096)`),
//! and it is why every kind in this group starts by reading its controls.
//!
//! The readers keep Python's two rules and nothing else:
//!
//! * **the default applies when the port carries nothing** — an unwired port,
//!   or `null`. A value that *is* there is used, and a value of the wrong shape
//!   is an error naming the port, never a silent fallback: a `text` port that
//!   carries a map is a declaration bug, and sampling with 0.7 because the port
//!   was unreadable is how a graph samples at defaults nobody chose;
//! * **a checkbox is Python's truthiness** (`if inputs.get("use_top_p", True)`):
//!   a bool, or a number that is not zero, or text that is not empty. Weave's
//!   engine hands a `bool` control's value as a JSON boolean, but a hand-built
//!   wire may carry `1`, and Python accepted it.
//!
//! One home, because the kinds read controls this way across all three groups
//! (`silk.inference_settings`, `silk.gguf_loader`, the three endpoint kinds,
//! `silk.hf_download`, the document converters' `recursive` row); a copy per
//! kind is how one of them ends up treating an unreadable port differently from
//! the rest. [Truthiness](crate::ports::truthy) is not here — every untyped
//! wire needs it, so the validators' home owns it — but [`flag`] asks it.

use serde_json::Value;

use crate::kernel::{kind_of, NodeError, PortValues};
use crate::ports::truthy;

/// *number* as a float, for a port typed `float`.
pub fn number(inputs: &PortValues, port: &str, default: f64) -> Result<f64, NodeError> {
    match inputs.get(port) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(number)) => Ok(number.as_f64().unwrap_or(default)),
        Some(other) => Err(NodeError::new(format!("'{port}' needs a number, got {}", kind_of(other)))),
    }
}

/// *number* as an integer. A float is truncated, as Python's `int(value)` does,
/// because a spinner's value may arrive from a slider that carries `4096.0`.
pub fn int(inputs: &PortValues, port: &str, default: i64) -> Result<i64, NodeError> {
    match inputs.get(port) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(number)) => {
            if let Some(value) = number.as_i64() {
                return Ok(value);
            }
            number
                .as_f64()
                .map(|value| value.trunc() as i64)
                .ok_or_else(|| NodeError::new(format!("'{port}' needs an integer, got {number}")))
        }
        Some(other) => Err(NodeError::new(format!("'{port}' needs an integer, got {}", kind_of(other)))),
    }
}

/// A checkbox, with Python's truthiness ([`crate::ports::truthy`], the one home
/// of the rule — a `1` on the wire is `true`, as it was in Python).
pub fn flag(inputs: &PortValues, port: &str, default: bool) -> Result<bool, NodeError> {
    match inputs.get(port) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => Ok(truthy(value)),
    }
}

/// Text, with Python's `inputs.get(port, default)`; a wired value is trimmed
/// only where the Python rule trimmed it (see [`text_trimmed`]).
pub fn text(inputs: &PortValues, port: &str, default: &str) -> Result<String, NodeError> {
    match inputs.get(port) {
        None | Some(Value::Null) => Ok(default.to_string()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(other) => Err(NodeError::new(format!("'{port}' needs text, got {}", kind_of(other)))),
    }
}

/// A choice control's option *label* for the saved *token*, or *token* itself
/// when the option list does not name it.
///
/// A `weave-declaration-2` choice saves a stable token (`google_embeddinggemma_2`),
/// while a kernel's catalogue, cache and wire values are the option's label
/// (`google/embeddinggemma-2`). Reading a choice value through this helper keeps
/// both worlds: a saved token finds its label, and a hand-typed or legacy value
/// passes through unchanged.
pub fn choice_label(declaration: &str, control: &str, token: &str) -> String {
    let parsed = super::parse_declaration(declaration);
    let label = parsed
        .get("controls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|row| row.get("name").and_then(Value::as_str) == Some(control))
        .and_then(|row| row.get("options"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|option| option.get("value").and_then(Value::as_str) == Some(token))
        .and_then(|option| option.get("label"))
        .and_then(Value::as_str);
    label.map(str::to_string).unwrap_or_else(|| token.to_string())
}

/// Text, trimmed — Python's `str(value or "").strip()`, which is what every
/// path, URL and name in this group is read with.
pub fn text_trimmed(inputs: &PortValues, port: &str, default: &str) -> Result<String, NodeError> {
    match inputs.get(port) {
        None | Some(Value::Null) => Ok(default.to_string()),
        Some(Value::String(text)) => Ok(text.trim().to_string()),
        Some(other) => Err(NodeError::new(format!("'{port}' needs text, got {}", kind_of(other)))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_unwired_port_is_its_default() {
        let inputs = PortValues::new().with("null", Value::Null);
        assert_eq!(int(&inputs, "absent", 4096).unwrap(), 4096);
        assert_eq!(int(&inputs, "null", 4096).unwrap(), 4096);
        assert_eq!(number(&inputs, "absent", 0.7).unwrap(), 0.7);
        assert!(flag(&inputs, "absent", true).unwrap());
        assert_eq!(text(&inputs, "absent", "custom").unwrap(), "custom");
        assert_eq!(text_trimmed(&inputs, "absent", "main").unwrap(), "main");
    }

    #[test]
    fn a_wired_value_is_used_and_a_float_truncates() {
        let inputs = PortValues::new()
            .with("n_ctx", 8192)
            .with("ctx_float", json!(4096.9))
            .with("temperature", json!(0.2))
            .with("flag", json!(1))
            .with("off", json!(0))
            .with("text", "  hello  ");
        assert_eq!(int(&inputs, "n_ctx", 4096).unwrap(), 8192);
        assert_eq!(int(&inputs, "ctx_float", 4096).unwrap(), 4096);
        assert_eq!(number(&inputs, "temperature", 0.7).unwrap(), 0.2);
        assert!(flag(&inputs, "flag", false).unwrap());
        assert!(!flag(&inputs, "off", true).unwrap());
        assert_eq!(text(&inputs, "text", "").unwrap(), "  hello  ");
        assert_eq!(text_trimmed(&inputs, "text", "").unwrap(), "hello");
    }

    #[test]
    fn a_port_of_the_wrong_shape_names_itself() {
        let inputs = PortValues::new().with("n_ctx", json!({"a": 1})).with("temperature", json!(["x"]));
        assert_eq!(int(&inputs, "n_ctx", 0).unwrap_err().message, "'n_ctx' needs an integer, got a map");
        assert_eq!(
            number(&inputs, "temperature", 0.0).unwrap_err().message,
            "'temperature' needs a number, got a list"
        );
        assert_eq!(text(&inputs, "n_ctx", "").unwrap_err().message, "'n_ctx' needs text, got a map");
    }

    #[test]
    fn text_is_only_trimmed_where_the_rule_trims_it() {
        let inputs = PortValues::new().with("url", "  http://localhost:1234  ");
        assert_eq!(text(&inputs, "url", "").unwrap(), "  http://localhost:1234  ");
        assert_eq!(text_trimmed(&inputs, "url", "").unwrap(), "http://localhost:1234");
    }
}
