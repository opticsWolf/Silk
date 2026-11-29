// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The scripted engine: silk-core's `FakeEngine` read from a file.
//!
//! ```json
//! {"native": true, "replies": [
//!   {"text": "I'll write it."},
//!   {"text": "", "calls": [{"id": "c1", "name": "write_file", "args": {"path": "a.txt", "content": "hi"}}]},
//!   {"hang": "Thinking"},
//!   {"fail": "the model is down"}
//! ]}
//! ```
//!
//! A bare array of strings is a list of plain answers. Each session gets
//! the script from its first reply.

use std::path::Path;

use serde_json::{Map, Value as J};
use silk_acp::EngineFactory;
use silk_core::fake::{FakeEngine, Reply};
use silk_core::{AgentEngine, Message};
use silk_wire::ToolCall;

pub struct Script {
    native: bool,
    replies: Vec<Reply>,
}

fn reply(v: &J, n: usize) -> Result<Reply, String> {
    let bad = || format!("reply {n} is not a string or an object with text, calls, hang or fail");
    if let Some(s) = v.as_str() {
        return Ok(Reply::text(s));
    }
    let o = v.as_object().ok_or_else(bad)?;
    let text = |k: &str| o.get(k).and_then(J::as_str).map(str::to_string);
    if let Some(e) = text("fail") {
        return Ok(Reply::Fail(e));
    }
    if let Some(t) = text("hang") {
        return Ok(Reply::Hang(t));
    }
    let body = text("text").unwrap_or_default();
    let Some(calls) = o.get("calls") else {
        return if o.contains_key("text") { Ok(Reply::Text(body)) } else { Err(bad()) };
    };
    let calls = calls
        .as_array()
        .ok_or_else(|| format!("reply {n}: calls is a list"))?
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let name =
                c.get("name").and_then(J::as_str).ok_or_else(|| format!("reply {n}, call {i}: no name"))?;
            Ok(ToolCall {
                call_id: c
                    .get("id")
                    .and_then(J::as_str)
                    .map_or_else(|| format!("call_{n}_{i}"), str::to_string),
                tool_name: name.to_string(),
                tool_args: c.get("args").and_then(J::as_object).cloned().unwrap_or_else(Map::new),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Reply::Native(body, calls))
}

impl Script {
    pub fn load(path: &Path) -> Result<Script, String> {
        let raw =
            std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let v: J = serde_json::from_str(&raw).map_err(|e| format!("{} is not JSON: {e}", path.display()))?;
        let (native, list) = match &v {
            J::Array(a) => (false, a.clone()),
            J::Object(o) => (
                o.get("native").and_then(J::as_bool).unwrap_or(true),
                o.get("replies").and_then(J::as_array).cloned().ok_or("the script has no replies list")?,
            ),
            _ => return Err("the script is a list of replies or {\"replies\": [...]}".into()),
        };
        let replies = list.iter().enumerate().map(|(n, r)| reply(r, n)).collect::<Result<_, _>>()?;
        Ok(Script { native, replies })
    }
}

impl EngineFactory for Script {
    fn engine(&self, history: Vec<Message>) -> Result<Box<dyn AgentEngine>, String> {
        let mut e = FakeEngine::new(self.replies.clone()).with_history(history);
        e.native = self.native;
        Ok(e.boxed())
    }
}
