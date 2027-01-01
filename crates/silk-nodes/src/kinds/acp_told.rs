// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What an external ACP agent says, in Silk's own words.
//!
//! An ACP agent reports a turn as `session/update` notifications. Everything
//! else in Silk reads a run as [`silk.agent`](super::agent) tells it: streamed
//! text, and `{type, seq, ts, body}` events of which `run.prompt`, `tool.call`
//! and `tool.result` become rows of the Transcript panel. [`Told`] turns the
//! first into the second and keeps the timestamped conversation for the node's
//! state. Answer text and its tool calls are separate rows, so each keeps the
//! time it happened; a user turn keeps the cursor from before the first output.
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
use super::talk::Origin;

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
    /// The answer's text since the last row, and when its first words came.
    text: String,
    text_at: Option<String>,
    turns: Vec<Value>,
    /// The new user turn a pre-output cursor belongs to.
    cursor_turn: Option<usize>,
    tools: usize,
    /// The steps of this run, for the turn it ends as.
    turn: ChatTurn,
}

impl Told {
    /// Go on with a conversation that was kept as [`turns`](Self::turns).
    pub fn with_history(history: &[Value]) -> Self {
        Told { turns: history.to_vec(), ..Told::default() }
    }

    /// How many tools were used.
    pub fn tools(&self) -> usize {
        self.tools
    }

    /// The conversation for the node's state, shortened to what it may keep.
    pub fn turns(&self) -> Vec<Value> {
        let skip = self.turns.len().saturating_sub(KEPT_TURNS);
        self.turns[skip..].to_vec()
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
        let (event, at) =
            self.event_at(if first { "run.prompt" } else { "run.steered" }, json!({"text": text}));
        self.push_turn(Message::user(text), at);
        self.cursor_turn = self.turns.len().checked_sub(1);
        event
    }

    /// Put a cursor on the new user turn while the agent has sent no output.
    /// Later cursors are remembered on the branch, but do not move this cut.
    pub fn cursor(&mut self, origin: &Origin) {
        let (Some(at), Some(cursor)) = (self.cursor_turn, origin.cursor.as_deref()) else { return };
        if let Some(turn) = self.turns.get_mut(at) {
            turn["cursor"] = json!({"session": origin.session.clone(), "id": cursor});
        }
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
                    self.cursor_turn = None;
                    if self.text.is_empty() {
                        self.text_at = Some(now_at());
                    }
                    self.text.push_str(&text);
                    out.push(Heard::Text(text));
                }
            }
            SessionUpdate::AgentThoughtChunk(_) => {
                self.cursor_turn = None;
                out.push(Heard::Thinking);
            }
            // The prompt again, from agents that repeat it.
            SessionUpdate::UserMessageChunk(_) => {}
            SessionUpdate::ToolCall(_) | SessionUpdate::ToolCallUpdate(_) => {
                self.cursor_turn = None;
                self.call(&raw, &mut out);
            }
            // These change the shared session state, not the Transcript.
            SessionUpdate::UsageUpdate(_)
            | SessionUpdate::CursorUpdate(_)
            | SessionUpdate::ConfigOptionUpdate(_) => {}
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
        self.flush_text(cut);
        self.cursor_turn = None;
        self.calls.clear();
        out
    }

    fn event(&mut self, kind: &str, body: Value) -> Value {
        self.event_at(kind, body).0
    }

    /// An event and the RFC 3339 time its saved turn carries, from one clock read.
    fn event_at(&mut self, kind: &str, body: Value) -> (Value, String) {
        self.seq += 1;
        self.turn.note(kind, &body);
        let ts = super::clock::now();
        let at = silk_ledger::time::iso_at(ts).unwrap_or_else(silk_ledger::now_timestamp);
        (json!({"type": kind, "seq": self.seq, "ts": ts, "body": body}), at)
    }

    fn push_turn(&mut self, message: Message, at: String) {
        if let Ok(mut turn) = serde_json::to_value(message) {
            turn["at"] = json!(at);
            self.turns.push(turn);
        }
    }

    /// Save the answer's accumulated text at the time its first words came.
    fn flush_text(&mut self, partial: bool) {
        let text = std::mem::take(&mut self.text);
        let at = self.text_at.take();
        if text.trim().is_empty() {
            return;
        }
        let at = at.unwrap_or_else(now_at);
        self.push_turn(Message { partial, ..Message::assistant(text) }, at);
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
            let body = json!({
                "call_id": id.clone(), "tool_name": tool.clone(), "result": answer.clone(),
                "error": status == "failed"
            });
            let (event, at) = self.event_at("tool.result", body);
            self.push_turn(Message::tool(tool, id, cut(&answer, KEPT_CHARS)), at);
            out.push(Heard::Event(event));
        }
    }

    fn tell_waiting(&mut self, out: &mut Vec<Heard>) {
        for at in 0..self.calls.len() {
            self.tell(at, out);
        }
    }

    fn tell(&mut self, at: usize, out: &mut Vec<Heard>) {
        {
            let call = &mut self.calls[at];
            if call.told {
                return;
            }
            call.told = true;
        }
        self.tools += 1;
        let (tool, id, args) = {
            let call = &self.calls[at];
            (call.tool(), call.id.clone(), call.args())
        };
        // Text and its tool call are different rows, so each keeps its own time.
        self.flush_text(false);
        let body = json!({"call_id": id.clone(), "tool_name": tool.clone(), "tool_args": args.clone()});
        let (event, at) = self.event_at("tool.call", body);
        self.push_turn(
            Message {
                tool_calls: vec![ToolCall { call_id: id, tool_name: tool, tool_args: kept_args(&args) }],
                ..Message::assistant(String::new())
            },
            at,
        );
        out.push(Heard::Event(event));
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

fn now_at() -> String {
    silk_ledger::time::iso_at(super::clock::now()).unwrap_or_else(silk_ledger::now_timestamp)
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
        assert_eq!(roles, ["user", "assistant", "assistant", "tool", "assistant"]);
        assert_eq!(turns[1]["content"], "I will write it.");
        let kept = turns[2]["tool_calls"][0]["tool_args"]["text"].as_str().unwrap();
        assert_eq!(kept.chars().count(), KEPT_CHARS + 1, "cut, with an ellipsis");
        let mut later = Told::with_history(&turns);
        later.asked("And now?", true);
        assert_eq!(later.turns().len(), 6);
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

    #[test]
    fn turns_keep_their_events_times_and_the_pre_output_cursor() {
        let mut told = Told::default();
        let prompt = told.asked("Go", true);
        let at = |event: &Value| silk_ledger::time::iso_at(event["ts"].as_f64().unwrap()).unwrap();
        told.cursor(&Origin { session: "s1".into(), cursor: Some("before".into()) });
        told.cursor(&Origin { session: "s1".into(), cursor: Some("replacement".into()) });
        told.heard(&says("Answer"));
        told.cursor(&Origin { session: "s1".into(), cursor: Some("after".into()) });
        told.ended(false);
        let turns = told.turns();
        assert_eq!(turns[0]["at"], json!(at(&prompt)));
        assert_eq!(turns[0]["cursor"], json!({"session": "s1", "id": "replacement"}));
        assert!(turns[1]["at"].as_str().is_some_and(|at| at.contains('T')));
    }

    #[test]
    fn tool_turns_use_the_call_and_result_event_times() {
        let mut told = Told::default();
        told.asked("Go", true);
        let heard = told.heard(&update(json!({"sessionUpdate": "tool_call", "toolCallId": "c1",
            "title": "Read", "status": "completed", "rawInput": {"path": "a"}, "rawOutput": "body"})));
        let turns = told.turns();
        for (event, turn) in heard.iter().zip(&turns[1..]) {
            let Heard::Event(event) = event else { panic!("an event") };
            let at = silk_ledger::time::iso_at(event["ts"].as_f64().unwrap()).unwrap();
            assert_eq!(turn["at"], json!(at));
        }
        assert!(told
            .heard(&update(json!({"sessionUpdate": "usage_update", "used": 10, "size": 100})))
            .is_empty());
    }
}
