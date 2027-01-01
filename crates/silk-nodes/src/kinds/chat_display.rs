// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.chat_display` (§15.1 row 5): `ChatDisplayNode`, form **D**.
//!
//! A sink: it appends the chat turns arriving on `events` to a running markdown
//! log and shows the whole thread. Wire an Agent's `events` into `event` — the
//! agent emits one typed stream (D2/D3), and this node keeps `chat.turn` and
//! ignores everything else, so the same wire that feeds a monitor feeds the log.
//! An agent's `context.cleared` (Clear context, or a Prompt node's New chat)
//! starts the log over.
//!
//! A turn is one exchange, not a token: what arrives per turn is a preview, so
//! the log is assembled here rather than streamed token by token.
//!
//! ## What differs from V6, and why
//!
//! * **The value is markdown, not HTML.** Python converted the log with
//!   `MarkDownConverter` and pushed HTML into a `QTextEdit`; the declaration's
//!   `display` control declares `format: "markdown"`, so the markdown *is* the
//!   rendering and a renderer (`silk-gpui`, §16) draws it. The placeholders
//!   follow: `*Waiting for chat data…*` rather than `<i>Waiting…</i>`.
//! * **The log survives a reload.** V6 kept it in the instance, so saving and
//!   reopening a graph lost the conversation; here it is the kernel's
//!   `logic_state` ([`ChatLog`]), which is where a kind's own state belongs.
//! * **The Clear button is a control.** V6 built a `QPushButton` and never
//!   registered it, so its probe could not record one; the declaration carries
//!   it as an `action` control, which is what a Lace form can render (§16).
//! * **A turn is stamped with its own time.** Python read `turn["timestamp"]`,
//!   but `to_wire` renames that field to `ts` — so every V6 log line carried the
//!   moment the node rendered it, not the moment of the exchange. This reads
//!   `timestamp` if a hand-written event has one and `ts` otherwise.
//! * **An event without a type is a turn only when it has something to say**:
//!   a user's text, an answer or steps.

use serde_json::{json, Value};

use crate::kernel::{ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::ports::truthy;
use crate::registry::KindEntry;

use super::clock;
use super::parse_declaration;
use super::wire_value;

/// The kind's declaration (`declarations/silk.chat_display.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.chat_display.json");

/// The action control that empties the log.
pub const CLEAR: &str = "btn_clear";

/// The display control the log is shown on.
const DISPLAY: &str = "display";

/// What an empty log says (Python's `_render_log`, as markdown).
const WAITING: &str = "*Waiting for chat data…*";

/// What clearing says (Python's `_clear_log`, as markdown).
const CLEARED: &str = "*Chat log cleared.*";

/// Tool-result bodies (file contents, …) can be large; cap what the log
/// renders so one read does not flood the thread (Python's `_TOOL_RESULT_MAX`).
const TOOL_RESULT_MAX: usize = 800;

/// `silk.chat_display`'s registry entry.
pub const ENTRY: KindEntry =
    KindEntry { id: "silk.chat_display", declaration: DECLARATION, make: new_kernel };

/// A new `silk.chat_display` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(ChatDisplayKernel::default())
}

/// The log itself: the accumulated markdown, and the turn it last took.
///
/// The two travel together because the dedup key is only meaningful against the
/// log it is deduplicating, and because both are what a saved node restores —
/// which is why they are one state and not two fields on the kernel.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChatLog {
    markdown: String,
    last_turn_id: Option<String>,
}

impl ChatLog {
    /// Take one event. `true` when the page changed (a turn was added, or the
    /// log was cleared).
    ///
    /// Pure state mutation, no widget writes: the renderer asks [`show`] for
    /// what to display, so this is testable without a sink.
    ///
    /// [`show`]: ChatLog::show
    pub fn append(&mut self, event: &Value) -> bool {
        let Some(event) = event.as_object() else {
            return false;
        };
        // Python's test, and it is not `type == "chat.turn"`: an event with no
        // type at all is a hand-wired plain dict and still a turn, and anything
        // else on the one shared events port is somebody else's event.
        match event.get("type") {
            // The agent forgot the conversation: a new chat, a new page.
            Some(Value::String(kind)) if kind == "context.cleared" || kind == "context_cleared" => {
                self.markdown.clear();
                self.last_turn_id = None;
                return true;
            }
            None | Some(Value::Null)
                if ["user", "ai", "turns"].iter().any(|key| event.contains_key(*key)) => {}
            None | Some(Value::Null) => return false,
            Some(Value::String(kind)) if kind == "chat.turn" => {}
            Some(_) => return false,
        }
        // Dedup on the value's spelling, so a numeric id dedups as Python's
        // `turn_id == self._last_turn_id` did.
        let turn_id = event.get("turn_id").filter(|id| truthy(id)).map(wire_value::string);
        // Dedup: spurious re-evaluations and re-delivered previews.
        if turn_id.is_some() && turn_id == self.last_turn_id {
            return false;
        }
        self.last_turn_id = turn_id;
        self.markdown.push_str(&format_turn(event));
        true
    }

    /// Empty the log (the Clear action).
    pub fn clear(&mut self) {
        self.markdown.clear();
        self.last_turn_id = None;
    }

    /// What the display control shows.
    pub fn show(&self) -> String {
        if self.markdown.is_empty() {
            WAITING.to_string()
        } else {
            self.markdown.clone()
        }
    }

    /// The log, for `logic_state`; `Null` while it is empty, so a node that was
    /// never used saves nothing.
    fn to_state(&self) -> Value {
        if self.markdown.is_empty() && self.last_turn_id.is_none() {
            return Value::Null;
        }
        json!({"markdown": self.markdown, "last_turn_id": self.last_turn_id})
    }

    fn from_state(state: &Value) -> Self {
        let text = |key: &str| state.get(key).and_then(Value::as_str).map(str::to_string);
        ChatLog { markdown: text("markdown").unwrap_or_default(), last_turn_id: text("last_turn_id") }
    }
}

/// The kernel.
#[derive(Debug, Default)]
pub struct ChatDisplayKernel {
    log: ChatLog,
}

impl SilkKernel for ChatDisplayKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        // A plain dict wired into `event` is the fallback path; an agent's own
        // turns arrive as stream previews, which reach the sink the same way.
        let event = inputs.get("event").cloned().unwrap_or(Value::Null);
        self.log.append(&event);
        cx.display(DISPLAY, json!(self.log.show()));
        // A sink returns nothing (Python's rule, R9.5).
        Ok(Outputs::new())
    }

    fn get_state(&self) -> Value {
        self.log.to_state()
    }

    fn set_state(&mut self, state: &Value) {
        self.log = ChatLog::from_state(state);
    }

    /// The Clear button: empty the page, in place. No re-evaluation — clearing a
    /// log changes no input (Python's `_clear_log`).
    fn on_action(&mut self, action: &str, cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        if action == CLEAR {
            self.log.clear();
            cx.display(DISPLAY, json!(CLEARED));
        }
        Ok(ActionOutcome::Continue)
    }
}

/// Render one `chat.turn` event to markdown, tool turns included.
///
/// Backward compatible with V6: a turn without a `turns` list renders exactly
/// the old user/AI pair. Tool calls and results are interleaved between the
/// prompt and the answer, in the order the agent produced them.
pub fn format_turn(turn: &serde_json::Map<String, Value>) -> String {
    let stamp = clock::hh_mm_ampm(
        turn.get("timestamp").or_else(|| turn.get("ts")).and_then(Value::as_f64).unwrap_or_else(clock::now),
    );
    let text = |key: &str| turn.get(key).and_then(Value::as_str).unwrap_or_default().to_string();
    let mut parts = vec![format!("**👤 User** ({stamp}):\n\n{}\n\n", text("user"))];

    for step in turn.get("turns").and_then(Value::as_array).into_iter().flatten() {
        let Some(step) = step.as_object() else {
            continue;
        };
        let role = step.get("role").and_then(Value::as_str).unwrap_or_default();
        let tool = step.get("tool").and_then(Value::as_str).unwrap_or("?");
        match role {
            "tool_call" => {
                let args = match step.get("args") {
                    Some(Value::Object(args)) => args
                        .iter()
                        .map(|(key, value)| format!("{key}={}", py_repr(value)))
                        .collect::<Vec<_>>()
                        .join(", "),
                    other => other.and_then(Value::as_str).unwrap_or_default().to_string(),
                };
                parts.push(format!("**🔧 Tool call** — `{tool}({args})`\n\n"));
            }
            "tool_result" => {
                let mark = if step.get("error").is_some_and(is_true) { "⚠️" } else { "✓" };
                let body = format_tool_result(step.get("result"));
                parts.push(format!("**🔧 Tool result** {mark} `{tool}`:\n\n```\n{body}\n```\n\n"));
            }
            "steer" => {
                // A message the user sent into the running turn.
                let how =
                    if step.get("interrupted").is_some_and(is_true) { "⚡ Interrupt" } else { "↪ Steer" };
                parts.push(format!(
                    "**👤 User — {how}**:\n\n{}\n\n",
                    step.get("text").and_then(Value::as_str).unwrap_or_default()
                ));
            }
            "assistant" => {
                let said = step.get("text").and_then(Value::as_str).unwrap_or_default();
                parts.push(format!("**🤖 AI**:\n\n{said}\n\n"));
            }
            _ => {}
        }
    }

    let answer = text("ai");
    if !answer.is_empty() {
        parts.push(format!("**🤖 AI** ({stamp}):\n\n{answer}\n\n"));
    }
    parts.push("---\n\n".to_string());
    // The log is text: a picture is its name here.
    silk_core::pictures::named(&parts.concat()).0
}

/// Python truthiness of an event field.
fn is_true(value: &Value) -> bool {
    truthy(value)
}

/// Compact, readable rendering of a tool-result body: unwraps a `{"content": …}`
/// envelope so a file read shows its text rather than escaped JSON, and
/// truncates what is left (Python's `_format_tool_result`).
pub fn format_tool_result(body: Option<&Value>) -> String {
    let mut text = match body {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
    };
    if let Ok(Value::Object(envelope)) = serde_json::from_str::<Value>(&text) {
        if let Some(content) = envelope.get("content").and_then(Value::as_str) {
            text = content.to_string();
        }
    }
    let total = text.chars().count();
    if total > TOOL_RESULT_MAX {
        let head: String = text.chars().take(TOOL_RESULT_MAX).collect();
        return format!("{head}\n… ({total} chars total)");
    }
    text
}

/// Python's `{value!r}`, for a tool call's arguments: a string quoted with
/// single quotes, `True`/`False`/`None`, a map in Python's own braces and
/// quotes. The point is that a V6 log line and this one read the same.
fn py_repr(value: &Value) -> String {
    match value {
        Value::String(text) => quote(text),
        Value::Array(items) => {
            format!("[{}]", items.iter().map(py_repr).collect::<Vec<_>>().join(", "))
        }
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(key, value)| format!("{}: {}", quote(key), py_repr(value)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => wire_value::string(other),
    }
}

/// Python's `repr` of a string: single quotes, unless the text holds one and no
/// double quote — then it switches rather than escaping.
fn quote(text: &str) -> String {
    if text.contains('\'') && !text.contains('"') {
        format!("\"{text}\"")
    } else {
        format!("'{}'", text.replace('\'', "\\'"))
    }
}

/// The frames a sink recorded, for the tests below: the display values, in
/// order.
#[cfg(test)]
fn shown(sink: &crate::sinks::RecordingSink) -> Vec<String> {
    sink.frames()
        .iter()
        .filter_map(|frame| match frame {
            crate::sinks::Frame::Display { name, value } if name == DISPLAY => {
                value.as_str().map(str::to_string)
            }
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn compute(kernel: &mut ChatDisplayKernel, event: Value) -> (Vec<String>, Outputs) {
        let mut sink = RecordingSink::new();
        let outputs = {
            let mut cx = SilkCx::detached("uid-chat", &mut sink);
            kernel
                .compute(&PortValues::new().with("event", event), &mut cx)
                .expect("a chat log never fails its node")
        };
        (shown(&sink), outputs)
    }

    fn turn() -> Value {
        json!({
            "type": "chat.turn",
            "turn_id": "t1",
            // 2026-01-01T19:42:07Z
            "timestamp": 70_927.0,
            "user": "what is in a.txt?",
            "ai": "It says hello.",
            "turns": [
                {"role": "tool_call", "tool": "read_file", "args": {"path": "a.txt", "n": 1}},
                {"role": "tool_result", "tool": "read_file", "result": "{\"content\": \"hello\"}"},
                {"role": "steer", "text": "and b.txt", "interrupted": false},
            ],
        })
    }

    #[test]
    fn a_turn_becomes_pythons_markdown_and_is_shown() {
        let mut kernel = ChatDisplayKernel::default();
        let (displays, outputs) = compute(&mut kernel, turn());
        assert_eq!(outputs, Outputs::new(), "a sink returns nothing");
        assert_eq!(
            displays.last().unwrap(),
            "**👤 User** (7:42 PM):\n\n\
             what is in a.txt?\n\n\
             **🔧 Tool call** — `read_file(path='a.txt', n=1)`\n\n\
             **🔧 Tool result** ✓ `read_file`:\n\n```\nhello\n```\n\n\
             **👤 User — ↪ Steer**:\n\n\
             and b.txt\n\n\
             **🤖 AI** (7:42 PM):\n\n\
             It says hello.\n\n\
             ---\n\n"
        );
    }

    #[test]
    fn an_empty_log_shows_the_placeholder() {
        let mut kernel = ChatDisplayKernel::default();
        let (displays, _outputs) = compute(&mut kernel, json!(null));
        assert_eq!(displays, vec![WAITING.to_string()]);
    }

    #[test]
    fn a_second_delivery_of_one_turn_is_ignored() {
        let mut kernel = ChatDisplayKernel::default();
        let _ = compute(&mut kernel, turn());
        let (displays, _outputs) = compute(&mut kernel, turn());
        let shown = displays.last().unwrap();
        assert_eq!(shown.matches("**👤 User**").count(), 1, "one turn, one entry: {shown}");
    }

    #[test]
    fn a_cleared_context_starts_the_log_over() {
        let mut kernel = ChatDisplayKernel::default();
        let _ = compute(&mut kernel, turn());
        let (displays, _outputs) = compute(&mut kernel, json!({"type": "context.cleared"}));
        assert_eq!(displays.last().unwrap(), WAITING);
    }

    #[test]
    fn somebody_elses_event_is_not_a_chat_turn() {
        let mut kernel = ChatDisplayKernel::default();
        let (displays, _outputs) = compute(&mut kernel, json!({"type": "tool.call"}));
        assert_eq!(displays, vec![WAITING.to_string()], "the page did not change");
    }

    #[test]
    fn an_event_that_says_nothing_is_no_turn() {
        let mut log = ChatLog::default();
        assert!(!log.append(&json!({"ending": "final", "summary": {}})));
        assert!(!log.append(&json!({})));
        assert_eq!(log.show(), WAITING);
    }

    #[test]
    fn what_an_agent_ends_with_is_a_turn_of_the_log() {
        let mut turn = crate::kinds::chat_turn::ChatTurn::default();
        turn.note("tool.call", &json!({"tool_name": "read", "tool_args": {"path": "a.md"}}));
        turn.said("One moment.");
        let mut log = ChatLog::default();
        let end = turn.finish("r1", "What is it?", "A file.", json!({"ending": "final"}));
        assert!(log.append(&end));
        assert!(!log.append(&end), "the same run again is no new turn");
        for part in ["What is it?", "`read(path='a.md')`", "One moment.", "A file."] {
            assert!(log.show().contains(part), "{part}: {}", log.show());
        }
        assert!(log.append(&json!({"type": "context_cleared"})), "Clear on the agent starts a new page");
        assert_eq!(log.show(), WAITING);
    }

    #[test]
    fn an_event_with_no_type_is_a_hand_wired_turn() {
        let mut log = ChatLog::default();
        assert!(log.append(&json!({"user": "hi", "ai": "there", "timestamp": 0.0})));
        assert!(log.show().contains("**🤖 AI** (12:00 AM):"), "{}", log.show());
    }

    #[test]
    fn the_log_is_the_kernels_saved_state() {
        let mut kernel = ChatDisplayKernel::default();
        // Nothing yet: nothing to save.
        assert_eq!(kernel.get_state(), Value::Null);
        let _ = compute(&mut kernel, turn());
        let saved = kernel.get_state();
        assert_eq!(saved["last_turn_id"], "t1");
        let mut restored = ChatDisplayKernel::default();
        restored.set_state(&saved);
        let (displays, _outputs) = compute(&mut restored, json!({"type": "context.cleared"}));
        assert_eq!(displays.last().unwrap(), WAITING, "the restored log was cleared, so it was real");
        assert_eq!(restored.get_state(), Value::Null);
    }

    #[test]
    fn the_clear_action_empties_the_page_in_place() {
        let mut kernel = ChatDisplayKernel::default();
        let _ = compute(&mut kernel, turn());
        let mut sink = RecordingSink::new();
        {
            let mut cx = SilkCx::detached("uid-chat", &mut sink);
            assert_eq!(kernel.on_action(CLEAR, &mut cx).unwrap(), ActionOutcome::Continue);
        }
        assert_eq!(shown(&sink), vec![CLEARED.to_string()]);
        assert_eq!(kernel.get_state(), Value::Null);
    }

    #[test]
    fn a_tool_results_envelope_is_unwrapped_and_a_long_one_is_capped() {
        assert_eq!(format_tool_result(Some(&json!("{\"content\": \"text\"}"))), "text");
        assert_eq!(format_tool_result(Some(&json!("plain"))), "plain");
        assert_eq!(format_tool_result(None), "");
        let long = "x".repeat(TOOL_RESULT_MAX + 5);
        let capped = format_tool_result(Some(&json!(long)));
        assert!(capped.ends_with("… (805 chars total)"), "{capped}");
        assert_eq!(capped.lines().count(), 2);
    }

    #[test]
    fn an_erroring_tool_result_is_marked() {
        let mut log = ChatLog::default();
        log.append(&json!({
            "type": "chat.turn", "timestamp": 0.0,
            "turns": [{"role": "tool_result", "tool": "read_file", "result": "no", "error": true}],
        }));
        assert!(log.show().contains("**🔧 Tool result** ⚠️ `read_file`"), "{}", log.show());
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = ChatDisplayKernel::declaration();
        assert_eq!(declaration["kind"], "silk.chat_display");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "ChatDisplayNode: a v7 declaration aliases no V6 class"
        );
        assert!(declaration["ports"]["outputs"].as_array().unwrap().is_empty(), "a sink has no outputs");
    }
}
