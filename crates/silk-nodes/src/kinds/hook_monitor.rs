// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.hook_monitor` (§15.1 row 13): `SilkHookMonitorNode`, form **D**.
//!
//! A graph-native observability sink for an agent's `events` stream: a rolling
//! log of every event the run produces — lifecycle, model rounds, tool calls,
//! plan advances, decisions — with per-type and per-tool counters. This is the
//! "events out as ports" half of the hook design; behaviour in is configured on
//! the ToolBox and Role nodes and never flows through a port.
//!
//! One vocabulary on one port (D2/D3), so the monitor sees everything rather
//! than the tool subset it used to get. A `chat.turn` is skipped: it carries the
//! conversation itself, and a monitor showing prompt and answer in full is a
//! chat log, not a monitor (the Chat Log Display is that node).
//!
//! ## What differs from V6, and why
//!
//! * **The log is a fenced code block, not `<code>…<br>…</code>`.** The
//!   declaration's `log` control declares `format: "markdown"`, so the markdown
//!   is the rendering; what Python fed a `QTextEdit` as HTML has to be markdown
//!   here or a renderer would escape it. Same monospaced block, same lines.
//! * **The stamp is UTC.** Python read the desktop's clock; see `kinds::clock`.
//! * **Tool arguments are digested with compact separators** (`{"path":"a.txt"}`)
//!   where Python's `json.dumps` wrote `{"path": "a.txt"}`. A log line, not a
//!   protocol; nothing parses it back.
//! * **`most_common` ties break by name**, not by first appearance, so the same
//!   events give the same summary line in a second run.

use std::collections::{BTreeMap, VecDeque};

use serde_json::{json, Map, Value};

use crate::kernel::{ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::ports::truthy;
use crate::registry::KindEntry;

use super::clock;
use super::parse_declaration;
use super::wire_value;

/// The kind's declaration (`declarations/silk.hook_monitor.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.hook_monitor.json");

/// The action control that empties the monitor.
pub const CLEAR: &str = "btn_clear";

/// The rolling log's length, in lines (Python's `LOG_CAPACITY`).
pub const LOG_CAPACITY: usize = 200;

/// What an empty monitor says (Python's `_log_html`, as markdown).
const WAITING: &str = "*Waiting for agent events…*";

/// What the summary says before the first event (Python's `_summary_text`).
const NO_EVENTS: &str = "No events yet.";

/// What clearing says (Python's `_clear` log line, as markdown).
const CLEARED: &str = "*Monitor cleared.*";

/// What a tool-call digest is cut at, in characters (Python's `limit`).
const ARGS_DIGEST: usize = 80;

/// `silk.hook_monitor`'s registry entry.
pub const ENTRY: KindEntry =
    KindEntry { id: "silk.hook_monitor", declaration: DECLARATION, make: new_kernel };

/// A new `silk.hook_monitor` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(HookMonitorKernel::default())
}

/// The dedup key: `(run_id, seq)`, when the event carries both.
pub type EventKey = (String, i64);

/// Per-type and per-tool counters over an `events` stream.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EventCounter {
    /// How many of each type arrived, by wire string.
    pub kinds: BTreeMap<String, u64>,
    /// How many calls each tool got.
    pub tools: BTreeMap<String, u64>,
}

impl EventCounter {
    /// Count one event.
    pub fn record(&mut self, event: &Map<String, Value>) {
        let kind = wire_value::event_type(event).unwrap_or_else(|| "?".to_string());
        *self.kinds.entry(kind.clone()).or_default() += 1;
        if kind == "tool.call" {
            if let Some(tool) = event.get("tool_name").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                *self.tools.entry(tool.to_string()).or_default() += 1;
            }
        }
    }

    /// Nothing counted yet.
    pub fn clear(&mut self) {
        self.kinds.clear();
        self.tools.clear();
    }

    /// The summary line: Python's `summary`, over the counters as they stand.
    pub fn summary(&self) -> String {
        let count = |kind: &str| self.kinds.get(kind).copied().unwrap_or(0);
        let mut text = format!("runs: {} · tool calls: {}", count("run.finished"), count("tool.call"));
        let denied = count("tool.denied");
        if denied > 0 {
            text.push_str(&format!(" · denied: {denied}"));
        }
        let mut tools: Vec<(&String, &u64)> = self.tools.iter().collect();
        // Most calls first; a tie by name, so the same events read the same.
        tools.sort_by(|left, right| right.1.cmp(left.1).then_with(|| left.0.cmp(right.0)));
        let per_tool = if tools.is_empty() {
            "—".to_string()
        } else {
            // Python's `f"{n}×{c}"`: the name first, then how many times.
            tools.iter().map(|(name, calls)| format!("{name}×{calls}")).collect::<Vec<_>>().join(", ")
        };
        format!("{text}\n{per_tool}")
    }

    /// The `counts` output port: Python's `as_dict`.
    pub fn to_value(&self) -> Value {
        json!({"kinds": self.kinds, "tools": self.tools})
    }
}

/// One human-readable log line for a wire event (Python's `format_event`).
///
/// One vocabulary, so one formatter (D2): a type this build does not know still
/// logs as its own name rather than being dropped.
pub fn format_event(event: &Map<String, Value>) -> String {
    let kind = wire_value::event_type(event).unwrap_or_else(|| "?".to_string());
    let stamp = clock::hh_mm_ss(event.get("ts").and_then(Value::as_f64).unwrap_or_else(clock::now));
    let fields = Fields(event);
    let body = run_line(&kind, &fields)
        .or_else(|| tool_line(&kind, &fields))
        .or_else(|| control_line(&kind, &fields))
        .or_else(|| chat_line(&kind, &fields))
        .unwrap_or_else(|| kind.clone());

    match event.get("agent").and_then(Value::as_str).filter(|who| !who.is_empty()) {
        Some(who) => format!("[{stamp}] {who} · {body}"),
        None => format!("[{stamp}] {body}"),
    }
}

/// How a log line reads an event's fields.
struct Fields<'a>(&'a Map<String, Value>);

impl Fields<'_> {
    fn number(&self, key: &str) -> Option<f64> {
        self.0.get(key).and_then(Value::as_f64)
    }

    /// The field as text, `?` when it is absent.
    fn or_question(&self, key: &str) -> String {
        match self.0.get(key) {
            Some(Value::String(text)) => text.clone(),
            Some(Value::Number(number)) => number.to_string(),
            Some(other) => other.to_string(),
            None => "?".to_string(),
        }
    }

    /// Python wrote `event.get(key, 0)` for the three counts, so an absent one
    /// is `0` and not `?`.
    fn or_zero(&self, key: &str) -> String {
        match self.number(key) {
            Some(value) => value.to_string(),
            None => "0".to_string(),
        }
    }

    /// A string field, empty when it is absent.
    fn text(&self, key: &str) -> String {
        self.str_or(key, "").to_string()
    }

    /// A string field, or `default`.
    fn str_or<'b>(&'b self, key: &str, default: &'b str) -> &'b str {
        self.0.get(key).and_then(Value::as_str).unwrap_or(default)
    }

    /// Whether a flag field is set.
    fn flag(&self, key: &str) -> bool {
        self.0.get(key).is_some_and(truthy)
    }
}

/// The run and model lines: a run's start, end and result, and each round.
fn run_line(kind: &str, f: &Fields<'_>) -> Option<String> {
    let line = match kind {
        "run.start" => {
            let room = match f.number("context_length") {
                Some(window) if window != 0.0 => format!(" — context {window}"),
                _ => String::new(),
            };
            format!("▶ run started{room}")
        }
        "run.finished" => {
            let timing = match f.number("elapsed_s") {
                Some(elapsed) => format!(", {elapsed:.1}s"),
                None => String::new(),
            };
            format!("■ run finished — {} round(s){timing}", f.or_question("rounds"))
        }
        "run.result" => format!("✓ {}", f.str_or("outcome", "completed")),
        "model.request" => format!("· model round {}…", f.or_question("round")),
        "model.response" => {
            format!("· response round {} ({} chars)", f.or_question("round"), f.or_zero("chars"))
        }
        "model.switch" => format!(
            "⇄ {} failed ({}) → {} [{}/{}]",
            f.or_question("from_model"),
            f.str_or("kind", "error"),
            f.or_question("to_model"),
            f.or_question("position"),
            f.or_question("chain_length")
        ),
        _ => return None,
    };
    Some(line)
}

/// The tool lines, and the two that change what the model sees: a plan
/// revision and a compaction.
fn tool_line(kind: &str, f: &Fields<'_>) -> Option<String> {
    let tool = f.str_or("tool_name", "");
    let line = match kind {
        "tool.call" => format!("→ {tool} {}", args_digest(f.0.get("tool_args"))),
        "tool.result" => {
            let mark = if f.flag("error") { "⚠" } else { "←" };
            format!("{mark} {tool} ({} chars)", f.or_zero("chars"))
        }
        "tool.denied" => format!("✗ {tool} DENIED by role"),
        "plan.summary" => format!("◆ plan revision {}", f.or_question("revision")),
        "compaction" => {
            let cost = match f.number("prefill_tokens") {
                Some(prefill) if prefill != 0.0 => format!(", ~{prefill} to re-prefill"),
                _ => String::new(),
            };
            format!(
                "⇲ compacted {} turn(s): {} → {}{cost}",
                f.or_zero("turns_dropped"),
                f.or_question("tokens_before"),
                f.or_question("tokens_after")
            )
        }
        _ => return None,
    };
    Some(line)
}

/// The lines where something stepped in: a decision, an error, a limit, a
/// retry, a person's steer.
fn control_line(kind: &str, f: &Fields<'_>) -> Option<String> {
    let line = match kind {
        "decision.request" => format!("? {} needed — {}", f.str_or("kind", "approval"), f.text("prompt")),
        "decision.response" => format!(
            "! {} {}",
            f.str_or("kind", "approval"),
            if f.flag("approved") { "approved" } else { "denied" }
        ),
        "error" => format!("✗ {}: {}", f.str_or("context", "error"), f.text("error")),
        "hook.note" => format!("⚙ {}: {}", f.str_or("hook", "hook"), f.text("text")),
        "usage_limit" => format!(
            "⊘ {} reached ({}/{})",
            f.str_or("limit_type", "limit"),
            f.or_question("current_value"),
            f.or_question("limit_value")
        ),
        "reflection" => format!(
            "↺ retry {}/{} — {}",
            f.number("retry_count").unwrap_or(0.0) as i64 + 1,
            f.or_question("max_retries"),
            f.text("error_type")
        ),
        "run.steered" => {
            let mark = match f.text("mode").as_str() {
                _ if f.flag("interrupted") => "⚡ interrupted",
                "queue" => "↪ next message",
                _ => "↪ steered",
            };
            let said: String = f.text("text").chars().take(ARGS_DIGEST).collect();
            format!("{mark}: {said}")
        }
        _ => return None,
    };
    Some(line)
}

/// The lines of a worker relaying, and of a chat.
fn chat_line(kind: &str, f: &Fields<'_>) -> Option<String> {
    let line = match kind {
        "worker.event" => {
            format!("⇢ {}: {} {}", f.str_or("worker", "?"), f.text("event_type"), f.text("digest"))
                .trim_end()
                .to_string()
        }
        "chat.turn" => format!("💬 turn ({} chars)", f.text("ai").chars().count()),
        "context.cleared" => format!("⌫ context cleared ({} entries)", f.or_zero("turns_dropped")),
        _ => return None,
    };
    Some(line)
}

/// A tool call's arguments, shortened: Python's `_args_digest`.
fn args_digest(args: Option<&Value>) -> String {
    let text = match args {
        None | Some(Value::Null) => "{}".to_string(),
        Some(value) => value.to_string(),
    };
    if text.chars().count() > ARGS_DIGEST {
        let head: String = text.chars().take(ARGS_DIGEST).collect();
        format!("{head}…")
    } else {
        text
    }
}

/// The dedup key Python's `event_key` builds, or `None` when the event carries
/// no run identity (a hand-wired event, an event outside a run).
pub fn event_key(event: &Map<String, Value>) -> Option<EventKey> {
    // Python's rule is "not `None`", not "a non-empty string": an event whose
    // run id is `""` still dedups, and `seq` is coerced to an int.
    let run = event.get("run_id").filter(|id| !id.is_null())?;
    let seq = event.get("seq").filter(|seq| !seq.is_null())?;
    let seq = seq.as_i64().or_else(|| seq.as_f64().map(|value| value as i64))?;
    Some((wire_value::string(run), seq))
}

/// The rolling log and its counters: what one monitor has seen.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Monitored {
    /// The most recent [`LOG_CAPACITY`] lines, oldest first.
    pub lines: VecDeque<String>,
    /// The counters over everything seen.
    pub counter: EventCounter,
    /// The last event's key, for dedup.
    pub seen: Option<EventKey>,
}

impl Monitored {
    /// Record one event. `true` when it was new — not a dedup, not a chat turn,
    /// and an event at all.
    pub fn record(&mut self, event: Option<&Value>) -> bool {
        let Some(Value::Object(event)) = event else {
            return false;
        };
        // A chat turn carries the conversation itself. It travels the same port
        // because there is one port, but a monitor showing prompt and answer in
        // full is a chat log, not a monitor.
        let Some(kind) = wire_value::event_type(event) else {
            return false;
        };
        if kind == "chat.turn" {
            return false;
        }
        let key = event_key(event);
        // Dedup: spurious re-evaluations and re-delivered previews.
        if key.is_some() && key == self.seen {
            return false;
        }
        self.seen = key;
        self.lines.push_back(format_event(event));
        if self.lines.len() > LOG_CAPACITY {
            self.lines.pop_front();
        }
        self.counter.record(event);
        true
    }

    /// Empty both halves (the Clear action).
    pub fn clear(&mut self) {
        self.lines.clear();
        self.counter.clear();
        self.seen = None;
    }

    /// The `log` display: a fenced block of the lines, or the placeholder.
    pub fn show(&self) -> String {
        if self.lines.is_empty() {
            WAITING.to_string()
        } else {
            format!("```\n{}\n```", self.lines.iter().cloned().collect::<Vec<_>>().join("\n"))
        }
    }

    /// The `summary` display: Python's `_summary_text`.
    pub fn summary(&self) -> String {
        if self.counter.kinds.is_empty() {
            NO_EVENTS.to_string()
        } else {
            self.counter.summary()
        }
    }
}

/// The kernel.
#[derive(Debug, Default)]
pub struct HookMonitorKernel {
    monitored: Monitored,
}

impl SilkKernel for HookMonitorKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        // The fallback for a non-streaming source wired into `event`; an agent's
        // own events arrive as previews through the same sink.
        let event = inputs.get("event").cloned();
        self.monitored.record(event.as_ref());
        cx.display("log", json!(self.monitored.show()));
        cx.display("summary", json!(self.monitored.summary()));
        Ok(Outputs::new().with("counts", self.monitored.counter.to_value()))
    }

    /// The Clear button: empty the log and the counters, in place.
    fn on_action(&mut self, action: &str, cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        if action == CLEAR {
            self.monitored.clear();
            cx.display("log", json!(CLEARED));
            cx.display("summary", json!(NO_EVENTS));
        }
        Ok(ActionOutcome::Continue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;
    use serde_json::json;

    fn map(value: Value) -> Map<String, Value> {
        value.as_object().cloned().unwrap_or_default()
    }

    fn compute(kernel: &mut HookMonitorKernel, event: Value) -> (String, String, Value) {
        let mut sink = RecordingSink::new();
        let counts = {
            let mut cx = SilkCx::detached("uid-hooks", &mut sink);
            kernel
                .compute(&PortValues::new().with("event", event), &mut cx)
                .expect("a monitor never fails its node")
                .get("counts")
                .cloned()
                .unwrap_or(Value::Null)
        };
        let log = sink.last_display("log").and_then(Value::as_str).unwrap_or("").to_string();
        let summary = sink.last_display("summary").and_then(Value::as_str).unwrap_or("").to_string();
        (log, summary, counts)
    }

    #[test]
    fn one_event_becomes_one_line_and_two_counters() {
        let mut kernel = HookMonitorKernel::default();
        let event = json!({"type": "tool.call", "ts": 70_927.0, "agent": "Planner",
                           "tool_name": "read_file", "tool_args": {"path": "a.txt"}});
        let (log, summary, counts) = compute(&mut kernel, event);
        assert_eq!(log, "```\n[19:42:07] Planner · → read_file {\"path\":\"a.txt\"}\n```");
        assert_eq!(summary, "runs: 0 · tool calls: 1\nread_file×1");
        assert_eq!(counts, json!({"kinds": {"tool.call": 1}, "tools": {"read_file": 1}}));
    }

    #[test]
    fn an_empty_monitor_says_so() {
        let mut kernel = HookMonitorKernel::default();
        let (log, summary, counts) = compute(&mut kernel, Value::Null);
        assert_eq!(log, WAITING);
        assert_eq!(summary, NO_EVENTS);
        assert_eq!(counts, json!({"kinds": {}, "tools": {}}));
    }

    #[test]
    fn a_chat_turn_is_not_a_monitor_line() {
        let mut kernel = HookMonitorKernel::default();
        let (log, _summary, counts) = compute(&mut kernel, json!({"type": "chat.turn", "ai": "hello"}));
        assert_eq!(log, WAITING);
        assert_eq!(counts["kinds"], json!({}));
    }

    #[test]
    fn a_redelivered_event_is_counted_once() {
        let mut kernel = HookMonitorKernel::default();
        let event = json!({"type": "tool.call", "run_id": "r1", "seq": 4, "tool_name": "read_file"});
        let _ = compute(&mut kernel, event.clone());
        let (_log, summary, counts) = compute(&mut kernel, event);
        assert_eq!(counts["kinds"]["tool.call"], 1);
        assert_eq!(summary, "runs: 0 · tool calls: 1\nread_file×1");
    }

    #[test]
    fn an_event_without_a_type_is_not_an_event() {
        assert!(!Monitored::default().record(Some(&json!({"tool_name": "x"}))));
        assert!(!Monitored::default().record(Some(&json!("text"))));
        assert!(!Monitored::default().record(None));
    }

    #[test]
    fn the_log_stops_at_its_capacity() {
        let mut monitored = Monitored::default();
        for seq in 0..(LOG_CAPACITY + 5) {
            monitored.record(Some(&json!({"type": "run.start", "run_id": "r", "seq": seq})));
        }
        assert_eq!(monitored.lines.len(), LOG_CAPACITY);
        assert!(monitored.lines.front().unwrap().contains("run started"));
    }

    #[test]
    fn the_clear_action_empties_both_halves() {
        let mut kernel = HookMonitorKernel::default();
        let _ = compute(&mut kernel, json!({"type": "run.finished", "rounds": 2}));
        let mut sink = RecordingSink::new();
        {
            let mut cx = SilkCx::detached("uid-hooks", &mut sink);
            assert_eq!(kernel.on_action(CLEAR, &mut cx).unwrap(), ActionOutcome::Continue);
        }
        assert_eq!(sink.last_display("log"), Some(&json!(CLEARED)));
        assert_eq!(sink.last_display("summary"), Some(&json!(NO_EVENTS)));
    }

    #[test]
    fn every_type_python_formats_has_a_line() {
        let cases: Vec<(Value, &str)> = vec![
            (json!({"type": "run.start", "context_length": 8192}), "▶ run started — context 8192"),
            (
                json!({"type": "run.finished", "rounds": 3, "elapsed_s": 1.25}),
                "■ run finished — 3 round(s), 1.2s",
            ),
            (json!({"type": "run.result"}), "✓ completed"),
            (json!({"type": "model.request", "round": 2}), "· model round 2…"),
            (json!({"type": "model.response", "round": 2, "chars": 40}), "· response round 2 (40 chars)"),
            (json!({"type": "tool.result", "tool_name": "x", "chars": 9}), "← x (9 chars)"),
            (json!({"type": "tool.result", "tool_name": "x", "error": true}), "⚠ x (0 chars)"),
            (json!({"type": "tool.denied", "tool_name": "shell"}), "✗ shell DENIED by role"),
            (json!({"type": "plan.summary", "revision": 4}), "◆ plan revision 4"),
            (
                json!({"type": "compaction", "turns_dropped": 6, "tokens_before": 900, "tokens_after": 300}),
                "⇲ compacted 6 turn(s): 900 → 300",
            ),
            (
                json!({"type": "model.switch", "from_model": "a", "to_model": "b", "position": 1, "chain_length": 2}),
                "⇄ a failed (error) → b [1/2]",
            ),
            (json!({"type": "decision.request", "prompt": "write a.txt"}), "? approval needed — write a.txt"),
            (json!({"type": "decision.response", "approved": true}), "! approval approved"),
            (json!({"type": "error", "context": "stream", "error": "boom"}), "✗ stream: boom"),
            (
                json!({"type": "usage_limit", "limit_type": "requests", "current_value": 5, "limit_value": 5}),
                "⊘ requests reached (5/5)",
            ),
            (
                json!({"type": "reflection", "retry_count": 0, "max_retries": 2, "error_type": "schema"}),
                "↺ retry 1/2 — schema",
            ),
            (json!({"type": "run.steered", "text": "stop"}), "↪ steered: stop"),
            (json!({"type": "run.steered", "text": "and now?", "mode": "queue"}), "↪ next message: and now?"),
            (json!({"type": "run.steered", "text": "stop", "interrupted": true}), "⚡ interrupted: stop"),
            (
                json!({"type": "worker.event", "worker": "w1", "event_type": "tool.call", "digest": "read"}),
                "⇢ w1: tool.call read",
            ),
            (json!({"type": "chat.turn", "ai": "hello"}), "💬 turn (5 chars)"),
            (json!({"type": "context.cleared", "turns_dropped": 3}), "⌫ context cleared (3 entries)"),
            // A type this build does not know still logs as its own name.
            (json!({"type": "prefix.changed"}), "prefix.changed"),
        ];
        for (event, expected) in cases {
            let line = format_event(&map(event));
            assert!(line.ends_with(expected), "{line} does not end with {expected}");
        }
    }

    #[test]
    fn a_tool_calls_arguments_are_shortened() {
        let long = json!({"type": "tool.call", "tool_name": "t", "tool_args": {"body": "y".repeat(200)}});
        let line = format_event(&map(long));
        assert!(line.contains('…'), "{line}");
        // No arguments at all reads as Python's `json.dumps(args or {})`.
        assert!(format_event(&map(json!({"type": "tool.call", "tool_name": "t"}))).ends_with("→ t {}"));
    }

    #[test]
    fn a_tie_between_tools_breaks_by_name_not_by_arrival() {
        let mut counter = EventCounter::default();
        for tool in ["zeta", "alpha"] {
            counter.record(&map(json!({"type": "tool.call", "tool_name": tool})));
        }
        assert!(counter.summary().ends_with("alpha×1, zeta×1"), "{}", counter.summary());
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = HookMonitorKernel::declaration();
        assert_eq!(declaration["kind"], "silk.hook_monitor");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "SilkHookMonitorNode: a v7 declaration aliases no V6 class"
        );
    }
}
