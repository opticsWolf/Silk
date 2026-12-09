// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A small JSON Schema checker, for tool arguments and structured output
//! (Python `output_schema.py` and the ToolBox's argument models).
//!
//! It covers what tool schemas use: `type` (one or a list), `required`,
//! `properties`, `additionalProperties: false`, `enum`, `const`, `items`,
//! `minimum` / `maximum`, `minLength` / `maxLength`, `minItems` /
//! `maxItems`, and `anyOf`. Each error names the path, so the model can be
//! told exactly which field is wrong.

use serde_json::{Map, Value as J};

fn type_name(v: &J) -> &'static str {
    match v {
        J::Null => "null",
        J::Bool(_) => "boolean",
        J::Number(n) if n.is_i64() || n.is_u64() => "integer",
        J::Number(_) => "number",
        J::String(_) => "string",
        J::Array(_) => "array",
        J::Object(_) => "object",
    }
}

fn type_ok(want: &str, v: &J) -> bool {
    let have = type_name(v);
    want == have || (want == "number" && have == "integer")
}

fn at(path: &str) -> String {
    if path.is_empty() {
        "(root)".into()
    } else {
        path.to_string()
    }
}

/// Every way `value` breaks `schema`, as `"path: message"`.
pub fn check(schema: &J, value: &J) -> Vec<String> {
    let mut errors = Vec::new();
    walk(schema, value, "", &mut errors);
    errors
}

fn walk(schema: &J, value: &J, path: &str, errors: &mut Vec<String>) {
    let Some(s) = schema.as_object() else { return };
    // A value of the wrong type is one error, not one per keyword after it.
    if !type_fits(s, value, path, errors) {
        return;
    }
    shared_keywords(s, value, path, errors);
    match value {
        J::Object(obj) => object(s, obj, path, errors),
        J::Array(items) => array(s, items, path, errors),
        J::String(text) => string(s, text, path, errors),
        J::Number(num) => number(s, num, path, errors),
        _ => {}
    }
}

/// `type` (one or a list): whether `value` is one of them, with the error
/// pushed when it is not.
fn type_fits(s: &Map<String, J>, value: &J, path: &str, errors: &mut Vec<String>) -> bool {
    let Some(t) = s.get("type") else { return true };
    let ok = match t {
        J::String(t) => type_ok(t, value),
        J::Array(ts) => ts.iter().filter_map(J::as_str).any(|t| type_ok(t, value)),
        _ => true,
    };
    if !ok {
        errors.push(format!("{}: expected {}, got {}", at(path), t_display(t), type_name(value)));
    }
    ok
}

/// The keywords that hold for a value of any type: `enum`, `const`, `anyOf`.
fn shared_keywords(s: &Map<String, J>, value: &J, path: &str, errors: &mut Vec<String>) {
    if let Some(options) = s.get("enum").and_then(J::as_array) {
        if !options.contains(value) {
            errors.push(format!("{}: must be one of {}", at(path), J::Array(options.clone())));
        }
    }
    if let Some(c) = s.get("const") {
        if c != value {
            errors.push(format!("{}: must be {c}", at(path)));
        }
    }
    if let Some(any) = s.get("anyOf").and_then(J::as_array) {
        if !any.iter().any(|sub| check(sub, value).is_empty()) {
            errors.push(format!("{}: matches none of the allowed shapes", at(path)));
        }
    }
}

/// `minItems`, `maxItems`, and `items` for each element.
fn array(s: &Map<String, J>, items: &[J], path: &str, errors: &mut Vec<String>) {
    let len = items.len() as u64;
    if let Some(n) = s.get("minItems").and_then(J::as_u64).filter(|n| len < *n) {
        errors.push(format!("{}: needs at least {n} items", at(path)));
    }
    if let Some(n) = s.get("maxItems").and_then(J::as_u64).filter(|n| len > *n) {
        errors.push(format!("{}: allows at most {n} items", at(path)));
    }
    if let Some(item_schema) = s.get("items") {
        for (i, item) in items.iter().enumerate() {
            walk(item_schema, item, &format!("{path}[{i}]"), errors);
        }
    }
}

/// `minLength` and `maxLength`, in characters.
fn string(s: &Map<String, J>, text: &str, path: &str, errors: &mut Vec<String>) {
    let n = text.chars().count() as u64;
    if let Some(min) = s.get("minLength").and_then(J::as_u64).filter(|min| n < *min) {
        errors.push(format!("{}: needs at least {min} characters", at(path)));
    }
    if let Some(max) = s.get("maxLength").and_then(J::as_u64).filter(|max| n > *max) {
        errors.push(format!("{}: allows at most {max} characters", at(path)));
    }
}

/// `minimum` and `maximum`.
fn number(s: &Map<String, J>, num: &serde_json::Number, path: &str, errors: &mut Vec<String>) {
    let x = num.as_f64().unwrap_or(0.0);
    if let Some(min) = s.get("minimum").and_then(J::as_f64).filter(|min| x < *min) {
        errors.push(format!("{}: must be at least {min}", at(path)));
    }
    if let Some(max) = s.get("maximum").and_then(J::as_f64).filter(|max| x > *max) {
        errors.push(format!("{}: must be at most {max}", at(path)));
    }
}

fn t_display(t: &J) -> String {
    match t {
        J::String(s) => s.clone(),
        J::Array(ts) => ts.iter().filter_map(J::as_str).collect::<Vec<_>>().join(" or "),
        other => other.to_string(),
    }
}

fn object(s: &Map<String, J>, obj: &Map<String, J>, path: &str, errors: &mut Vec<String>) {
    let props = s.get("properties").and_then(J::as_object);
    if let Some(required) = s.get("required").and_then(J::as_array) {
        for key in required.iter().filter_map(J::as_str) {
            if !obj.contains_key(key) {
                errors.push(format!("{}: field required", join(path, key)));
            }
        }
    }
    for (key, v) in obj {
        match props.and_then(|p| p.get(key)) {
            Some(sub) => walk(sub, v, &join(path, key), errors),
            None => match s.get("additionalProperties") {
                Some(J::Bool(false)) => errors.push(format!("{}: unknown field", join(path, key))),
                Some(sub @ J::Object(_)) => walk(sub, v, &join(path, key), errors),
                _ => {}
            },
        }
    }
}

fn join(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_string()
    } else {
        format!("{path}.{key}")
    }
}

/// Structured output checked against a schema (§6.9): the final answer
/// must be JSON that fits. A ```json fence round it is allowed.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputValidator {
    pub schema: J,
}

impl OutputValidator {
    pub fn new(schema: J) -> Self {
        OutputValidator { schema }
    }

    /// The parsed value, or a message the model can act on.
    pub fn validate(&self, text: &str) -> Result<J, String> {
        let body = strip_fence(text.trim());
        if body.is_empty() {
            return Err("Empty output".into());
        }
        let value: J = serde_json::from_str(body).map_err(|_| {
            let head: String = body.chars().take(200).collect();
            format!("Output is not valid JSON: {head}...")
        })?;
        let errors = check(&self.schema, &value);
        if errors.is_empty() {
            Ok(value)
        } else {
            Err(errors.join("; "))
        }
    }
}

fn strip_fence(text: &str) -> &str {
    let Some(rest) = text.strip_prefix("```") else { return text };
    let rest = rest.strip_prefix("json").unwrap_or(rest);
    rest.strip_suffix("```").unwrap_or(rest).trim()
}
