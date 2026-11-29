// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Argument readers and schema helpers shared by the tools.
//!
//! The registry validates arguments against each tool's schema before the
//! call, so the readers here only supply defaults and clamp ranges.

use serde_json::{json, Map, Value as J};

pub type Args = Map<String, J>;

pub fn s(a: &Args, k: &str, default: &str) -> String {
    a.get(k).and_then(J::as_str).unwrap_or(default).to_string()
}

pub fn opt_s(a: &Args, k: &str) -> Option<String> {
    a.get(k).and_then(J::as_str).map(str::to_string)
}

pub fn i(a: &Args, k: &str, default: i64) -> i64 {
    a.get(k).and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64))).unwrap_or(default)
}

pub fn opt_i(a: &Args, k: &str) -> Option<i64> {
    a.get(k).and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))
}

pub fn b(a: &Args, k: &str, default: bool) -> bool {
    a.get(k).and_then(J::as_bool).unwrap_or(default)
}

pub fn list(a: &Args, k: &str) -> Vec<String> {
    a.get(k)
        .and_then(J::as_array)
        .map(|v| v.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

/// An object schema from `(name, property schema)` pairs and the required
/// names.
pub fn object(props: &[(&str, J)], required: &[&str]) -> J {
    let mut p = Map::new();
    for (k, v) in props {
        p.insert((*k).to_string(), v.clone());
    }
    json!({"type": "object", "properties": p, "required": required})
}

pub fn string(desc: &str) -> J {
    json!({"type": "string", "description": desc})
}

pub fn string_or_null(desc: &str) -> J {
    json!({"type": ["string", "null"], "description": desc})
}

pub fn integer(desc: &str, default: i64, min: Option<i64>, max: Option<i64>) -> J {
    let mut v = json!({"type": "integer", "description": desc, "default": default});
    if let Some(m) = min {
        v["minimum"] = json!(m);
    }
    if let Some(m) = max {
        v["maximum"] = json!(m);
    }
    v
}

pub fn boolean(desc: &str, default: bool) -> J {
    json!({"type": "boolean", "description": desc, "default": default})
}

pub fn strings(desc: &str) -> J {
    json!({"type": "array", "items": {"type": "string"}, "description": desc})
}

/// A reply as the model reads it.
pub fn out(v: J) -> Result<String, String> {
    Ok(v.to_string())
}

/// `json.dumps` with Python's default separators, for text that Python
/// renders the same way.
pub fn py_dumps(v: &J) -> String {
    match v {
        J::Array(xs) => format!("[{}]", xs.iter().map(py_dumps).collect::<Vec<_>>().join(", ")),
        J::Object(m) => format!(
            "{{{}}}",
            m.iter()
                .map(|(k, v)| format!("{}: {}", J::String(k.clone()), py_dumps(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        J::Bool(true) => "true".into(),
        J::Bool(false) => "false".into(),
        other => other.to_string(),
    }
}

/// Cut *text* to at most *max* characters (not bytes).
pub fn chars(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}
