// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The typed stream events (SILK_RUST_PLAN §6.6).
//!
//! One variant per [`EventType`], with the field names of Python's
//! `stream_events.py` dataclasses, so `serde_json::to_value` of an event is
//! the body Python's `to_dict` writes. [`StreamEvent::to_wire`] adds the
//! envelope and drops the content fields, as Python's `to_wire` does.
//!
//! Fields Rust adds are marked; each is optional or defaulted, so a V6
//! consumer that does not know them reads the event as before.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as J};

use crate::event::{Envelope, EventType, Outcome, WireEvent};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum StreamEvent {
    #[serde(rename = "run.start")]
    RunStart {
        model: Option<String>,
        settings: Map<String, J>,
        input_tokens: Option<u64>,
        /// Content: on the typed event only, never on the wire (§22 q3).
        system_prompt: Option<String>,
        context_length: Option<u64>,
    },
    #[serde(rename = "model.delta")]
    Delta { delta: String, total_tokens: u64, cumulative_text: String, tps: f64 },
    #[serde(rename = "tool.call")]
    ToolCall { tool_name: String, tool_args: Map<String, J>, call_id: String },
    #[serde(rename = "tool.result")]
    ToolResult {
        tool_name: String,
        result: String,
        call_id: String,
        error: bool,
        error_message: Option<String>,
    },
    #[serde(rename = "reflection")]
    Reflection { retry_count: u32, max_retries: u32, error_type: String, error_message: String },
    #[serde(rename = "run.steered")]
    Steered { text: String, mode: String, interrupted: bool },
    #[serde(rename = "model.switch")]
    ModelSwitch {
        from_model: String,
        to_model: String,
        position: u32,
        chain_length: u32,
        kind: String,
        error: String,
    },
    #[serde(rename = "usage_limit")]
    UsageLimit { limit_type: String, scope: String, limit_value: f64, current_value: f64 },
    #[serde(rename = "error")]
    Error { error: String, context: String, recoverable: bool, kind: String },
    #[serde(rename = "run.result")]
    RunResult {
        text: String,
        tokens: u64,
        input_tokens: u64,
        tps: f64,
        finish_reason: String,
        tool_calls: Vec<J>,
        tool_results: Vec<J>,
        error: Option<String>,
        usage_stats: Map<String, J>,
        outcome: Outcome,
    },
    #[serde(rename = "final_result")]
    FinalResult {
        text: String,
        tokens: u64,
        input_tokens: u64,
        tps: f64,
        finish_reason: String,
        error: Option<String>,
    },
    #[serde(rename = "run.finished")]
    RunFinished {
        rounds: u32,
        elapsed_s: f64,
        chars: u64,
        /// Rust: the run's `RunOutcome`, tagged by `kind` (G13).
        #[serde(default, skip_serializing_if = "J::is_null")]
        ending: J,
    },
    #[serde(rename = "model.request")]
    ModelRequest { round: u32 },
    #[serde(rename = "model.response")]
    ModelResponse { round: u32, chars: u64, finish_reason: Option<String> },
    #[serde(rename = "tool.denied")]
    ToolDenied { tool_name: String, reason: String },
    #[serde(rename = "plan.summary")]
    Plan { revision: u64, plan: Map<String, J> },
    #[serde(rename = "compaction")]
    Compaction {
        turns_dropped: u64,
        tokens_before: Option<u64>,
        tokens_after: Option<u64>,
        prefill_tokens: Option<u64>,
        summary_ref: String,
        /// Rust: `pressure`, `overflow` or `manual`.
        #[serde(default)]
        reason: String,
    },
    #[serde(rename = "decision.request")]
    DecisionRequest {
        decision_id: String,
        kind: String,
        prompt: String,
        tool_name: String,
        tool_args: Map<String, J>,
        #[serde(default)]
        risk: String,
    },
    #[serde(rename = "decision.response")]
    DecisionResponse { decision_id: String, kind: String, approved: bool, reason: String, actor: String },
    #[serde(rename = "chat.turn")]
    ChatTurn { turn_id: String, user: String, ai: String, turns: Vec<J> },
    #[serde(rename = "worker.event")]
    Worker { worker: String, event_type: String, digest: String },
    #[serde(rename = "context.cleared")]
    ContextCleared { turns_dropped: u64 },
    /// Rust: the prefix guard saw a request stop extending its predecessor (I11).
    #[serde(rename = "prefix.changed")]
    PrefixChanged { kind: String, request_index: u64, position: i64, detail: String },
    /// Rust: the run's spend so far (D90).
    #[serde(rename = "cost.update")]
    CostUpdate { cost: f64, currency: String },
    /// Rust: what one of the run's hooks reported. For the person watching;
    /// the model never sees it.
    #[serde(rename = "hook.note")]
    HookNote { hook: String, text: String },
}

impl StreamEvent {
    pub fn event_type(&self) -> EventType {
        use StreamEvent as S;
        match self {
            S::RunStart { .. } => EventType::RunStart,
            S::Delta { .. } => EventType::Delta,
            S::ToolCall { .. } => EventType::ToolCall,
            S::ToolResult { .. } => EventType::ToolResult,
            S::Reflection { .. } => EventType::Reflection,
            S::Steered { .. } => EventType::Steered,
            S::ModelSwitch { .. } => EventType::ModelSwitch,
            S::UsageLimit { .. } => EventType::UsageLimit,
            S::Error { .. } => EventType::Error,
            S::RunResult { .. } => EventType::RunResult,
            S::FinalResult { .. } => EventType::FinalResult,
            S::RunFinished { .. } => EventType::RunFinished,
            S::ModelRequest { .. } => EventType::ModelRequest,
            S::ModelResponse { .. } => EventType::ModelResponse,
            S::ToolDenied { .. } => EventType::ToolDenied,
            S::Plan { .. } => EventType::Plan,
            S::Compaction { .. } => EventType::Compaction,
            S::DecisionRequest { .. } => EventType::DecisionRequest,
            S::DecisionResponse { .. } => EventType::DecisionResponse,
            S::ChatTurn { .. } => EventType::ChatTurn,
            S::Worker { .. } => EventType::Worker,
            S::ContextCleared { .. } => EventType::ContextCleared,
            S::PrefixChanged { .. } => EventType::PrefixChanged,
            S::CostUpdate { .. } => EventType::CostUpdate,
            S::HookNote { .. } => EventType::HookNote,
        }
    }

    /// The `type` string.
    pub fn kind(&self) -> &'static str {
        self.event_type().as_str()
    }

    /// The event's own fields, as Python's `to_dict` writes them (without
    /// `type`).
    pub fn body(&self) -> Map<String, J> {
        match serde_json::to_value(self) {
            Ok(J::Object(mut m)) => {
                m.remove("type");
                m
            }
            _ => Map::new(),
        }
    }

    /// The event as it goes on the `events` wire: content stripped, the
    /// envelope applied last.
    pub fn to_wire(&self, ts: f64, envelope: Envelope) -> WireEvent {
        WireEvent::new(self.event_type(), ts, self.body(), envelope)
    }
}
