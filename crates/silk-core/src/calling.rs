// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Tool calls out of a model answer (Python `tool_calling.py`,
//! `tool_transport.py`).
//!
//! Two transports: the universal ```` ```tool_call ```` fence, parsed out of
//! the text, and native structured calls the engine captured while
//! streaming. Malformed fences are skipped, never raised: a model that
//! fumbles the format degrades instead of crashing the loop.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{json, Map, Value as J};
use silk_wire::ToolCall;

use crate::engine::AgentEngine;
use crate::message::Message;

static FENCE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)```tool_call\s*\n(.*?)```").expect("a valid pattern"));

static NEXT: AtomicU64 = AtomicU64::new(1);

/// A fresh call id, `call_` and twelve hex digits as Python's.
pub fn new_call_id() -> String {
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let t =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    format!("call_{:012x}", (t ^ n.rotate_left(32)) & 0xffff_ffff_ffff)
}

/// Arguments arrive as a JSON string or an object; events carry objects.
pub fn args_as_map(arguments: &J) -> Map<String, J> {
    match arguments {
        J::Object(m) => m.clone(),
        J::String(s) => match serde_json::from_str::<J>(if s.is_empty() { "{}" } else { s }) {
            Ok(J::Object(m)) => m,
            Ok(other) => {
                let mut m = Map::new();
                m.insert("value".into(), other);
                m
            }
            Err(_) => {
                let mut m = Map::new();
                m.insert("raw".into(), J::String(s.clone()));
                m
            }
        },
        J::Null => Map::new(),
        other => {
            let mut m = Map::new();
            m.insert("value".into(), other.clone());
            m
        }
    }
}

/// Every ```` ```tool_call ```` block in `text`.
pub fn parse_tool_calls(text: &str) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    for cap in FENCE.captures_iter(text) {
        let block = cap[1].trim();
        let Ok(J::Object(data)) = serde_json::from_str::<J>(block) else { continue };
        let name = data.get("name").or_else(|| data.get("tool")).and_then(J::as_str).unwrap_or("");
        if name.is_empty() {
            continue;
        }
        let args = data.get("arguments").or_else(|| data.get("args")).cloned().unwrap_or(json!({}));
        calls.push(ToolCall {
            call_id: new_call_id(),
            tool_name: name.to_string(),
            tool_args: args_as_map(&args),
        });
    }
    calls
}

pub fn has_tool_call(text: &str) -> bool {
    FENCE.is_match(text)
}

/// The JSON a `tool` turn stores: `{"name", "content"}`.
pub fn tool_result_content(name: &str, content: &str) -> String {
    json!({"name": name, "content": content}).to_string()
}

/// Fence text for one call, as a model writes it (tests, transcripts).
pub fn fence(name: &str, args: J) -> String {
    format!("```tool_call\n{}\n```", json!({"name": name, "arguments": args}))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Fence,
    Native,
}

impl Transport {
    /// Native when the engine calls tools natively and there are tools.
    pub fn select(engine: &dyn AgentEngine, has_tools: bool) -> Transport {
        if has_tools && engine.native_tools() {
            Transport::Native
        } else {
            Transport::Fence
        }
    }

    pub fn extract_calls(self, engine: &mut dyn AgentEngine, text: &str) -> Vec<ToolCall> {
        match self {
            Transport::Fence => parse_tool_calls(text),
            Transport::Native => engine.take_tool_calls(),
        }
    }

    pub fn append_tool_result(self, engine: &mut dyn AgentEngine, name: &str, call_id: &str, body: &str) {
        match self {
            Transport::Fence => {
                engine.append(Message::new(crate::Role::Tool, tool_result_content(name, body)))
            }
            Transport::Native => engine.append(Message::tool(name, call_id, body)),
        }
    }

    /// A nudge in a template-safe slot: a user turn.
    pub fn append_nudge(self, engine: &mut dyn AgentEngine, text: &str) {
        engine.append(Message::user(text));
    }
}
