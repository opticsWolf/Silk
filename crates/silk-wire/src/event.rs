// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The stream-event vocabulary (SILK_RUST_PLAN §6.6).
//!
//! Every event Silk emits has a `type` string, identical to Python Silk's
//! `EventType` values, so a V6 Hook Monitor log and a Rust one read the same.
//! On the wire an event is one flat JSON object, as Python's `to_wire` writes
//! it:
//!
//! ```json
//! {"type": "tool.call", "ts": 1764400000.5,
//!  "tool_name": "read_file", "tool_args": {"path": "a.txt"}, "call_id": "c1",
//!  "run_id": "r1", "seq": 4, "agent": "Planner", "agent_id": "node-7"}
//! ```
//!
//! `type` and `ts` come first, then the event's own fields, then the
//! envelope, which is applied last so an event can never overwrite the
//! identity of the run that produced it. A type this crate does not know
//! still parses and passes through: a monitor that does not know a type
//! still logs it.
//!
//! The typed event bodies arrive with `silk-core` (M-S1); here the body is a
//! JSON map.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value as J};

use crate::ids::RunId;

/// Every event type, with its wire string.
///
/// The wire word is written once, on the variant (`#[strum(serialize = …)]`,
/// D10): [`EventType::into_str`] reads it out and [`strum::EnumString`]'s
/// `FromStr` parses it back, so the two directions cannot disagree and neither
/// can gain a type the other lacks. The strings are Python's `EventType`
/// values, byte for byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, strum::EnumString, strum::IntoStaticStr)]
#[strum(const_into_str)]
pub enum EventType {
    // Yielded by the agent loop.
    #[strum(serialize = "run.start")]
    RunStart,
    #[strum(serialize = "model.delta")]
    Delta,
    #[strum(serialize = "tool.call")]
    ToolCall,
    #[strum(serialize = "tool.result")]
    ToolResult,
    #[strum(serialize = "reflection")]
    Reflection,
    #[strum(serialize = "run.steered")]
    Steered,
    #[strum(serialize = "model.switch")]
    ModelSwitch,
    #[strum(serialize = "usage_limit")]
    UsageLimit,
    #[strum(serialize = "error")]
    Error,
    #[strum(serialize = "run.result")]
    RunResult,
    #[strum(serialize = "final_result")]
    FinalResult,
    // Emitted from hook callbacks.
    #[strum(serialize = "run.finished")]
    RunFinished,
    #[strum(serialize = "model.request")]
    ModelRequest,
    #[strum(serialize = "model.response")]
    ModelResponse,
    #[strum(serialize = "tool.denied")]
    ToolDenied,
    #[strum(serialize = "plan.summary")]
    Plan,
    #[strum(serialize = "compaction")]
    Compaction,
    #[strum(serialize = "decision.request")]
    DecisionRequest,
    #[strum(serialize = "decision.response")]
    DecisionResponse,
    // Emitted by the node.
    #[strum(serialize = "chat.turn")]
    ChatTurn,
    #[strum(serialize = "worker.event")]
    Worker,
    #[strum(serialize = "context.cleared")]
    ContextCleared,
    // New in Rust Silk.
    /// The cached prompt prefix changed (the prefix guard, §6).
    #[strum(serialize = "prefix.changed")]
    PrefixChanged,
    /// The run's cost so far (D90).
    #[strum(serialize = "cost.update")]
    CostUpdate,
    /// What one of the run's hooks reported.
    #[strum(serialize = "hook.note")]
    HookNote,
}

impl EventType {
    /// Every type, Python's 22 first in `stream_events.py` order, then the
    /// three Rust adds.
    pub const ALL: [EventType; 25] = [
        EventType::RunStart,
        EventType::Delta,
        EventType::ToolCall,
        EventType::ToolResult,
        EventType::Reflection,
        EventType::Steered,
        EventType::ModelSwitch,
        EventType::UsageLimit,
        EventType::Error,
        EventType::RunResult,
        EventType::FinalResult,
        EventType::RunFinished,
        EventType::ModelRequest,
        EventType::ModelResponse,
        EventType::ToolDenied,
        EventType::Plan,
        EventType::Compaction,
        EventType::DecisionRequest,
        EventType::DecisionResponse,
        EventType::ChatTurn,
        EventType::Worker,
        EventType::ContextCleared,
        EventType::PrefixChanged,
        EventType::CostUpdate,
        EventType::HookNote,
    ];

    /// The `type` string on the wire.
    ///
    /// The derived [`EventType::into_str`] is the table; this is the name the
    /// stream, the wire and their tests already call it by.
    pub const fn as_str(self) -> &'static str {
        self.into_str()
    }

    /// The type a wire string names, if it is one this crate knows.
    pub fn parse(s: &str) -> Option<EventType> {
        s.parse().ok()
    }

    /// Fields that are content and never go on the wire (Python's
    /// `_CONTENT_FIELDS`): events report that something happened and how
    /// much, not what was said. The plan snapshot and the chat turn are
    /// content by definition and keep theirs.
    pub const fn content_fields(self) -> &'static [&'static str] {
        match self {
            EventType::ToolResult => &["result"],
            EventType::Delta => &["cumulative_text"],
            EventType::RunStart => &["system_prompt"],
            _ => &[],
        }
    }
}

/// How a run ended, on `run.result`'s `outcome`. Key off this, never off
/// "is there a final text": a run that hit `max_rounds` produces text and is
/// not a success (G13).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    #[default]
    Completed,
    Stopped,
    UsageLimited,
    Error,
}

/// The run-scoped identity a consumer needs to merge streams (D60.1).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Envelope {
    /// Empty for an event outside any run (a cleared context).
    pub run_id: RunId,
    /// Per run and gap-free, so a consumer can see a drop.
    pub seq: u64,
    /// The agent's display name (its node title).
    pub agent: String,
    /// The node that produced the line (its `unique_id`).
    pub agent_id: String,
    /// For a delegated run: the worker's name.
    pub worker: Option<String>,
}

impl Envelope {
    /// The wire keys of an envelope.
    pub const KEYS: [&'static str; 5] = ["run_id", "seq", "agent", "agent_id", "worker"];
}

/// One event as it travels the `events` port.
#[derive(Clone, Debug, PartialEq)]
pub struct WireEvent {
    /// The `type` string; may be one [`EventType`] does not know.
    pub kind: String,
    /// Seconds since the Unix epoch.
    pub ts: f64,
    /// The event's own fields.
    pub body: Map<String, J>,
    pub envelope: Envelope,
}

impl WireEvent {
    pub fn new(kind: EventType, ts: f64, body: Map<String, J>, envelope: Envelope) -> Self {
        let mut ev = WireEvent { kind: kind.as_str().to_string(), ts, body, envelope };
        ev.strip_content();
        ev
    }

    /// The known type, or `None` for one this crate does not know.
    pub fn event_type(&self) -> Option<EventType> {
        EventType::parse(&self.kind)
    }

    /// Drop the fields that never go on the wire, as Python's `to_wire`
    /// does. A tool result or a delta still says how much came back.
    pub fn strip_content(&mut self) {
        let Some(t) = self.event_type() else { return };
        let len = |v: Option<&J>| v.and_then(J::as_str).map_or(0, |s| s.chars().count());
        // Sizes are derived before the content goes.
        let size = match t {
            EventType::RunStart => Some(("system_prompt_chars", len(self.body.get("system_prompt")))),
            EventType::ToolResult => Some(("chars", len(self.body.get("result")))),
            EventType::Delta => Some(("chars", len(self.body.get("delta")))),
            _ => None,
        };
        for field in t.content_fields() {
            self.body.remove(*field);
        }
        if let Some((key, n)) = size {
            self.body.entry(key).or_insert(J::from(n));
        }
    }

    /// The flat JSON object: `type`, `ts`, the body, then the envelope.
    pub fn to_json(&self) -> J {
        let mut out = Map::new();
        out.insert("type".into(), J::String(self.kind.clone()));
        out.insert("ts".into(), J::from(self.ts));
        for (k, v) in &self.body {
            if k != "type" && k != "ts" && !Envelope::KEYS.contains(&k.as_str()) {
                out.insert(k.clone(), v.clone());
            }
        }
        let e = &self.envelope;
        out.insert("run_id".into(), J::String(e.run_id.0.clone()));
        out.insert("seq".into(), J::from(e.seq));
        out.insert("agent".into(), J::String(e.agent.clone()));
        out.insert("agent_id".into(), J::String(e.agent_id.clone()));
        if let Some(w) = &e.worker {
            out.insert("worker".into(), J::String(w.clone()));
        }
        J::Object(out)
    }

    /// Parse a flat wire object. Only `type` is required; a missing envelope
    /// field takes its default, as an event outside any run has none.
    pub fn from_json(value: &J) -> Result<WireEvent, String> {
        let obj = value.as_object().ok_or("a wire event is a JSON object")?;
        let kind = obj
            .get("type")
            .and_then(J::as_str)
            .filter(|s| !s.is_empty())
            .ok_or("a wire event needs a \"type\"")?;
        let text = |k: &str| obj.get(k).and_then(J::as_str).unwrap_or("").to_string();
        let envelope = Envelope {
            run_id: RunId(text("run_id")),
            seq: obj.get("seq").and_then(J::as_u64).unwrap_or(0),
            agent: text("agent"),
            agent_id: text("agent_id"),
            worker: obj.get("worker").and_then(J::as_str).map(str::to_string),
        };
        let body = obj
            .iter()
            .filter(|(k, _)| {
                k.as_str() != "type" && k.as_str() != "ts" && !Envelope::KEYS.contains(&k.as_str())
            })
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Ok(WireEvent {
            kind: kind.to_string(),
            ts: obj.get("ts").and_then(J::as_f64).unwrap_or(0.0),
            body,
            envelope,
        })
    }
}

impl Serialize for WireEvent {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.to_json().serialize(s)
    }
}

impl<'de> Deserialize<'de> for WireEvent {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v = J::deserialize(d)?;
        WireEvent::from_json(&v).map_err(D::Error::custom)
    }
}
