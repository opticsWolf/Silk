// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What an external ACP agent says, in Silk's own words.
//!
//! An ACP agent reports a turn as `session/update` notifications. Everything
//! else in Silk reads a run as [`silk.agent`](super::agent) tells it: streamed
//! text, and `{type, seq, ts, body}` events of which `run.prompt`, `tool.call`
//! and `tool.result` become rows of the Transcript panel. [`Told`] turns the
//! first into the second and keeps the conversation for the node's state.
//!
//! One thing is not one to one. An agent may announce a call while it still writes
//! the arguments, and send them piece by piece with later updates. A row of the
//! transcript cannot be changed, so the call is told once, when its arguments are
//! settled: when it starts, when it is asked about, before anything that comes
//! after it, or when nothing more came for a moment ([`Told::settled`]).

use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use silk_acp::client::{update_json, SessionUpdate};
use silk_core::Message;
use silk_wire::ToolCall;

use super::chat_turn::ChatTurn;

/// How much of one tool's arguments or answer the node's state keeps. The live
/// transcript shows all of it; the state is saved with the graph.
pub const KEPT_CHARS: usize = 4_000;

/// How many turns of the conversation the node's state keeps, newest last.
pub const KEPT_TURNS: usize = 400;

/// The name of a call whose agent gave it neither a title nor a name.
const UNNAMED: &str = "tool";

/// A title longer than this is cut: it is the heading of one row.
const TITLE_CHARS: usize = 120;

/// One thing an update says.
#[derive(Clone, Debug, PartialEq)]
pub enum Heard {
    /// More of the answer's text.
    Text(String),
    /// The agent is thinking; what it thinks is not part of the answer.
    Thinking,
    /// An event for the `events` port.
    Event(Value),
}

/// A call the agent announced.
#[derive(Debug, Default)]
struct Call {
    id: String,
    title: String,
    input: Value,
    answer: String,
    told: bool,
    ended: bool,
    /// When the agent last said something about it.
    heard: Option<Instant>,
}

impl Call {
    fn tool(&self) -> String {
        let title = self.title.lines().next().unwrap_or_default().trim();
        if title.is_empty() {
            UNNAMED.to_string()
        } else {
            cut(title, TITLE_CHARS)
        }
    }

    /// The arguments as an object, which is what a call's row shows.
    fn args(&self) -> Map<String, Value> {
        match &self.input {
            Value::Object(fields) => fields.clone(),
            Value::Null => Map::new(),
            other => Map::from_iter([("input".to_string(), other.clone())]),
        }
    }

    fn has_input(&self) -> bool {
        match &self.input {
            Value::Null => false,
            Value::Object(fields) => !fields.is_empty(),
            _ => true,
        }
    }
}

/// The conversation as it is told, one update at a time.
#[derive(Debug, Default)]
pub struct Told {
    seq: u64,
    calls: Vec<Call>,
    /// The answer's text since the last row.
    text: String,
    turns: Vec<Message>,
    tools: usize,
    /// The steps of this run, for the turn it ends as.
    turn: ChatTurn,
}

impl Told {
    /// Go on with a conversation that was kept as [`turns`](Self::turns).
    pub fn with_history(history: &[Value]) -> Self {
        let turns = history.iter().filter_map(|turn| serde_json::from_value(turn.clone()).ok()).collect();
        Told { turns, ..Told::default() }
    }

    /// How many tools were used.
    pub fn tools(&self) -> usize {
        self.tools
    }

    /// The conversation for the node's state, shortened to what it may keep.
    pub fn turns(&self) -> Vec<Value> {
        let skip = self.turns.len().saturating_sub(KEPT_TURNS);
        self.turns[skip..].iter().filter_map(|turn| serde_json::to_value(turn).ok()).collect()
    }

    /// The steps of this run so far.
    pub fn turn(&self) -> &ChatTurn {
        &self.turn
    }

    /// An answer that another message follows in the same run.
    pub fn answered(&mut self, text: &str) {
        self.turn.said(text);
    }

    /// What the person asked: the run's prompt, or a message sent while it ran.
    pub fn asked(&mut self, text: &str, first: bool) -> Value {
        self.turns.push(Message::user(text));
        self.event(if first { "run.prompt" } else { "run.steered" }, json!({"text": text}))
    }

    /// What *update* says, in order.
    pub fn heard(&mut self, update: &SessionUpdate) -> Vec<Heard> {
        let raw = update_json(update);
        let mut out = Vec::new();
        match update {
            SessionUpdate::AgentMessageChunk(_) => {
                let text = block_text(&raw["content"]);
                if !text.is_empty() {
                    self.tell_waiting(&mut out);
                    self.text.push_str(&text);
                    out.push(Heard::Text(text));
                }
            }
            SessionUpdate::AgentThoughtChunk(_) => out.push(Heard::Thinking),
            // The prompt again, from agents that repeat it.
            SessionUpdate::UserMessageChunk(_) => {}
            SessionUpdate::ToolCall(_) | SessionUpdate::ToolCallUpdate(_) => self.call(&raw, &mut out),
            _ => out.push(Heard::Event(self.event("acp.update", raw))),
        }
        out
    }

    /// The agent asks the person something: they see the call before the
    /// question about it.
    pub fn questioned(&mut self) -> Vec<Heard> {
        let mut out = Vec::new();
        self.tell_waiting(&mut out);
        out
    }

    /// Calls nothing more was said about for *quiet*: a command that runs for
    /// minutes is shown while it runs.
    pub fn settled(&mut self, quiet: Duration) -> Vec<Heard> {
        let mut out = Vec::new();
        for at in 0..self.calls.len() {
            let call = &self.calls[at];
            if call.has_input() && call.heard.is_some_and(|heard| heard.elapsed() >= quiet) {
                self.tell(at, &mut out);
            }
        }
        out
    }

    /// The turn is over: whatever was still waiting is told now. *cut* marks an
    /// answer that was stopped short.
    pub fn ended(&mut self, cut: bool) -> Vec<Heard> {
        let mut out = Vec::new();
        self.tell_waiting(&mut out);
        let text = std::mem::take(&mut self.text);
        if !text.trim().is_empty() {
            self.turns.push(Message { partial: cut, ..Message::assistant(text) });
        }
        self.calls.clear();
        out
    }

    fn event(&mut self, kind: &str, body: Value) -> Value {
        self.seq += 1;
        self.turn.note(kind, &body);
        json!({"type": kind, "seq": self.seq, "ts": super::clock::now(), "body": body})
    }

    /// A tool call, or news of one: the fields of both are the same.
    fn call(&mut self, raw: &Value, out: &mut Vec<Heard>) {
        let id = raw["toolCallId"].as_str().unwrap_or_default();
        let at = match self.calls.iter().position(|call| call.id == id) {
            Some(at) => at,
            None => {
                // The arguments of the call before this one are complete.
                self.tell_waiting(out);
                self.calls.push(Call { id: id.to_string(), ..Call::default() });
                self.calls.len() - 1
            }
        };
        let call = &mut self.calls[at];
        call.heard = Some(Instant::now());
        for name in ["title", "name"] {
            if let Some(title) = raw[name].as_str().filter(|title| !title.trim().is_empty()) {
                if name == "title" || call.title.is_empty() {
                    call.title = title.to_string();
                }
            }
        }
        if !raw["rawInput"].is_null() {
            call.input = raw["rawInput"].clone();
        }
        let answer = answer_text(raw);
        if !answer.is_empty() {
            call.answer = answer;
        }
        let status = raw["status"].as_str().unwrap_or_default();
        let over = matches!(status, "completed" | "failed");
        if over || status == "in_progress" {
            self.tell(at, out);
        }
        if over && !self.calls[at].ended {
            self.calls[at].ended = true;
            let (tool, id, answer) =
                (self.calls[at].tool(), self.calls[at].id.clone(), self.calls[at].answer.clone());
            self.turns.push(Message::tool(tool.clone(), id.clone(), cut(&answer, KEPT_CHARS)));
            let body =
                json!({"call_id": id, "tool_name": tool, "result": answer, "error": status == "failed"});
            out.push(Heard::Event(self.event("tool.result", body)));
        }
    }

    fn tell_waiting(&mut self, out: &mut Vec<Heard>) {
        for at in 0..self.calls.len() {
            self.tell(at, out);
        }
    }

    fn tell(&mut self, at: usize, out: &mut Vec<Heard>) {
        let call = &mut self.calls[at];
        if call.told {
            return;
        }
        call.told = true;
        self.tools += 1;
        let (tool, id, args) = (call.tool(), call.id.clone(), call.args());
        let said = std::mem::take(&mut self.text);
        self.turns.push(Message {
            tool_calls: vec![ToolCall {
                call_id: id.clone(),
                tool_name: tool.clone(),
                tool_args: kept_args(&args),
            }],
            ..Message::assistant(said)
        });
        let body = json!({"call_id": id, "tool_name": tool, "tool_args": args});
        out.push(Heard::Event(self.event("tool.call", body)));
    }
}

/// *args* as the state keeps them: long texts, such as a whole file, are cut.
fn kept_args(args: &Map<String, Value>) -> Map<String, Value> {
    args.iter()
        .map(|(name, value)| {
            let kept = match value {
                Value::String(text) => json!(cut(text, KEPT_CHARS)),
                other if other.to_string().len() > KEPT_CHARS => json!(cut(&other.to_string(), KEPT_CHARS)),
                other => other.clone(),
            };
            (name.clone(), kept)
        })
        .collect()
}

fn cut(text: &str, limit: usize) -> String {
    match text.char_indices().nth(limit) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_string(),
    }
}

/// The text of one content block; a block that is no text is named.
fn block_text(block: &Value) -> String {
    match block["type"].as_str().unwrap_or_default() {
        "text" => block["text"].as_str().unwrap_or_default().to_string(),
        "image" => "[picture]".to_string(),
        "audio" => "[sound]".to_string(),
        "resource_link" => block["uri"].as_str().unwrap_or_default().to_string(),
        "resource" => block["resource"]["text"].as_str().unwrap_or("[file]").to_string(),
        _ => String::new(),
    }
}

/// What a call answered: its content, or its raw output when it has none.
fn answer_text(raw: &Value) -> String {
    let parts: Vec<String> = raw["content"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|item| match item["type"].as_str().unwrap_or_default() {
            "content" => block_text(&item["content"]),
            "diff" => format!("Changed {}", item["path"].as_str().unwrap_or("a file")),
            _ => String::new(),
        })
        .filter(|part| !part.is_empty())
        .collect();
    if !parts.is_empty() {
        return parts.join("\n");
    }
    match &raw["rawOutput"] {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn update(raw: Value) -> SessionUpdate {
        serde_json::from_value(raw).unwrap()
    }

    fn says(text: &str) -> SessionUpdate {
        update(json!({"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}}))
    }

    fn kinds(heard: &[Heard]) -> Vec<String> {
        heard
            .iter()
            .map(|one| match one {
                Heard::Text(text) => format!("text:{text}"),
                Heard::Thinking => "thinking".to_string(),
                Heard::Event(event) => event["type"].as_str().unwrap().to_string(),
            })
            .collect()
    }

    #[test]
    fn a_call_is_told_once_and_with_all_its_arguments() {
        let mut told = Told::default();
        let first = told.heard(&update(json!({"sessionUpdate": "tool_call", "toolCallId": "c1",
            "title": "Write", "kind": "edit", "status": "pending", "rawInput": {}})));
        assert!(first.is_empty(), "its arguments are not known yet: {first:?}");
        let second = told.heard(&update(json!({"sessionUpdate": "tool_call_update", "toolCallId": "c1",
            "title": "Write note.txt", "rawInput": {"file_path": "note.txt"}})));
        assert!(second.is_empty(), "more may come: {second:?}");
        assert!(told.settled(Duration::from_secs(60)).is_empty());
        told.heard(&update(json!({"sessionUpdate": "tool_call_update", "toolCallId": "c1",
            "rawInput": {"file_path": "note.txt", "content": "hi"}})));
        let third = told.settled(Duration::ZERO);
        assert_eq!(kinds(&third), ["tool.call"]);
        let Heard::Event(event) = &third[0] else { panic!("an event") };
        assert_eq!(event["body"]["tool_name"], "Write note.txt");
        assert_eq!(event["body"]["tool_args"], json!({"file_path": "note.txt", "content": "hi"}));
        assert!(told.settled(Duration::ZERO).is_empty(), "once");
        let last = told.heard(&update(json!({"sessionUpdate": "tool_call_update", "toolCallId": "c1",
            "status": "completed",
            "content": [{"type": "content", "content": {"type": "text", "text": "Saved."}}]})));
        assert_eq!(kinds(&last), ["tool.result"]);
        let Heard::Event(event) = &last[0] else { panic!("an event") };
        assert_eq!(
            (event["body"]["result"].as_str(), event["body"]["error"].as_bool()),
            (Some("Saved."), Some(false))
        );
        assert_eq!(told.tools(), 1);
    }

    #[test]
    fn a_call_without_arguments_is_told_before_what_follows_it() {
        let mut told = Told::default();
        told.heard(&update(json!({"sessionUpdate": "tool_call", "toolCallId": "c1", "title": "List"})));
        assert_eq!(kinds(&told.heard(&says("Done."))), ["tool.call", "text:Done."]);
    }

    #[test]
    fn the_next_call_settles_the_one_before() {
        let mut told = Told::default();
        let call = |id: &str| {
            update(json!({"sessionUpdate": "tool_call", "toolCallId": id,
            "title": id, "rawInput": {"a": 1}}))
        };
        assert!(told.heard(&call("c1")).is_empty());
        assert_eq!(kinds(&told.heard(&call("c2"))), ["tool.call"]);
        assert_eq!(kinds(&told.questioned()), ["tool.call"]);
    }

    #[test]
    fn a_failed_call_is_an_error_and_uses_its_raw_output() {
        let mut told = Told::default();
        let heard = told.heard(&update(json!({"sessionUpdate": "tool_call", "toolCallId": "c1",
            "title": "Run", "status": "failed", "rawOutput": "no such file"})));
        assert_eq!(kinds(&heard), ["tool.call", "tool.result"]);
        let Heard::Event(event) = &heard[1] else { panic!("an event") };
        assert_eq!(
            (event["body"]["result"].as_str(), event["body"]["error"].as_bool()),
            (Some("no such file"), Some(true))
        );
    }

    #[test]
    fn the_conversation_is_kept_in_order_and_goes_on_later() {
        let mut told = Told::default();
        told.asked("Write a note", true);
        told.heard(&says("I will "));
        told.heard(&says("write it."));
        told.heard(&update(json!({"sessionUpdate": "tool_call", "toolCallId": "c1", "title": "Write",
            "status": "completed", "rawInput": {"text": "x".repeat(KEPT_CHARS * 2)}})));
        told.heard(&says("Done."));
        told.ended(false);
        let turns = told.turns();
        let roles: Vec<&str> = turns.iter().filter_map(|turn| turn["role"].as_str()).collect();
        assert_eq!(roles, ["user", "assistant", "tool", "assistant"]);
        assert_eq!(turns[1]["content"], "I will write it.");
        let kept = turns[1]["tool_calls"][0]["tool_args"]["text"].as_str().unwrap();
        assert_eq!(kept.chars().count(), KEPT_CHARS + 1, "cut, with an ellipsis");
        let mut later = Told::with_history(&turns);
        later.asked("And now?", true);
        assert_eq!(later.turns().len(), 5);
    }

    #[test]
    fn a_stopped_answer_says_it_was_cut() {
        let mut told = Told::default();
        told.heard(&says("Half"));
        told.ended(true);
        assert_eq!(told.turns()[0]["partial"], true);
    }

    #[test]
    fn the_state_keeps_the_newest_turns() {
        let mut told = Told::default();
        for i in 0..KEPT_TURNS + 5 {
            told.asked(&format!("m{i}"), true);
        }
        let turns = told.turns();
        assert_eq!(turns.len(), KEPT_TURNS);
        assert_eq!(turns[0]["content"], "m5");
    }

    #[test]
    fn a_later_message_and_other_news_have_their_own_events() {
        let mut told = Told::default();
        assert_eq!(told.asked("Go", true)["type"], "run.prompt");
        assert_eq!(told.asked("Wait", false)["type"], "run.steered");
        let heard = told.heard(&update(json!({"sessionUpdate": "plan", "entries": []})));
        assert_eq!(kinds(&heard), ["acp.update"]);
        let Heard::Event(event) = &heard[0] else { panic!("an event") };
        assert_eq!(event["seq"], 3, "every event of a run has its own number");
    }
}
