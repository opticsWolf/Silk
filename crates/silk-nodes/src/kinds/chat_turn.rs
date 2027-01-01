// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! One finished run as a `chat.turn`: what was asked, the tools that were used
//! and the answer.
//!
//! An agent's `events` port streams what happens while it happens; the value it
//! holds afterwards is this turn. A Chat Display wired to the port shows it, and
//! shows it again in a graph that was saved. The live events may be skipped on
//! the way to a slower node; the port's last value is not.

use serde_json::{json, Map, Value};

/// How much of a tool's answer a turn carries.
const RESULT_CHARS: usize = 2_000;

/// How much of one argument a turn carries: a whole file may be one.
const ARG_CHARS: usize = 200;

/// The steps between the question and the answer, collected during a run.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChatTurn {
    steps: Vec<Value>,
}

impl ChatTurn {
    /// Take one `{type, body}` event; those that are no step are ignored.
    pub fn note(&mut self, kind: &str, body: &Value) {
        let tool = &body["tool_name"];
        match kind {
            "tool.call" => {
                let args: Map<String, Value> = body["tool_args"]
                    .as_object()
                    .into_iter()
                    .flatten()
                    .map(|(name, value)| (name.clone(), short(value, ARG_CHARS)))
                    .collect();
                self.steps.push(json!({"role": "tool_call", "tool": tool, "args": args}));
            }
            "tool.result" => self.steps.push(json!({
                "role": "tool_result",
                "tool": tool,
                "result": short(&body["result"], RESULT_CHARS),
                "error": body["error"],
            })),
            "run.steered" => self.steps.push(json!({
                "role": "steer",
                "text": body["text"],
                "interrupted": body["interrupted"],
            })),
            _ => {}
        }
    }

    /// An answer that was followed by another message in the same run.
    pub fn said(&mut self, text: &str) {
        if !text.trim().is_empty() {
            self.steps.push(json!({"role": "assistant", "text": text}));
        }
    }

    /// The `events` port's last value: the turn, and *more* about the run.
    pub fn finish(&self, id: &str, user: &str, ai: &str, more: Value) -> Value {
        let mut turn = match more {
            Value::Object(more) => more,
            _ => Map::new(),
        };
        for (name, value) in [
            ("type", json!("chat.turn")),
            ("turn_id", json!(id)),
            ("ts", json!(super::clock::now())),
            ("user", json!(user)),
            ("ai", json!(ai)),
            ("turns", json!(self.steps)),
        ] {
            turn.insert(name.to_string(), value);
        }
        Value::Object(turn)
    }
}

/// *value*, with a long text cut.
fn short(value: &Value, limit: usize) -> Value {
    let text = match value {
        Value::String(text) => text.clone(),
        Value::Object(_) | Value::Array(_) => value.to_string(),
        other => return other.clone(),
    };
    match text.char_indices().nth(limit) {
        Some((end, _)) => json!(format!("{}…", &text[..end])),
        None => value.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_becomes_one_turn_with_its_steps_in_order() {
        let mut turn = ChatTurn::default();
        turn.note("run.prompt", &json!({"text": "hi"}));
        turn.note("tool.call", &json!({"tool_name": "read", "tool_args": {"path": "a"}}));
        turn.note("tool.result", &json!({"tool_name": "read", "result": "body", "error": false}));
        turn.said("first");
        turn.note("run.steered", &json!({"text": "and then?"}));
        let value = turn.finish("r1", "hi", "second", json!({"ending": "final"}));
        let roles: Vec<&str> =
            value["turns"].as_array().unwrap().iter().filter_map(|step| step["role"].as_str()).collect();
        assert_eq!(roles, ["tool_call", "tool_result", "assistant", "steer"]);
        assert_eq!(value["type"], "chat.turn");
        assert_eq!(value["turn_id"], "r1");
        assert_eq!((&value["user"], &value["ai"]), (&json!("hi"), &json!("second")));
        assert_eq!(value["ending"], "final", "what else the run says stays");
    }

    #[test]
    fn a_whole_file_is_cut() {
        let mut turn = ChatTurn::default();
        let file = "ä".repeat(5_000);
        turn.note("tool.call", &json!({"tool_name": "write", "tool_args": {"text": file, "line": 3}}));
        turn.note("tool.result", &json!({"tool_name": "write", "result": file, "error": false}));
        let value = turn.finish("r1", "", "", Value::Null);
        let chars = |text: &Value| text.as_str().unwrap().chars().count();
        assert_eq!(chars(&value["turns"][0]["args"]["text"]), ARG_CHARS + 1);
        assert_eq!(value["turns"][0]["args"]["line"], 3);
        assert_eq!(chars(&value["turns"][1]["result"]), RESULT_CHARS + 1);
    }
}
