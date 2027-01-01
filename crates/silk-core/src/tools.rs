// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The tool side of the loop (SILK_RUST_PLAN §6.1).
//!
//! The loop never executes a tool (I3): it holds a `dyn ToolRegistry` and
//! hands it whole batches. A registry returns exactly one result per call,
//! in call order (I1); every failure is a result, never an `Err`.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as J};
use silk_wire::{StreamEvent, ToolCall, ToolResult};
use tokio::sync::mpsc;

use crate::control::RunControl;
use crate::decision::DecisionScope;
use crate::hooks::{HookChain, HookEvent, HookOutcome};
use crate::role::RoleGate;

/// What the model is told about one tool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolSchema {
    pub name: String,
    pub description: String,
    /// A JSON Schema for the arguments.
    pub parameters: J,
}

/// What a batch may ask of the loop once it is over.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Signals {
    /// `compact_context` was called: compact before the next request, with
    /// this focus (may be empty).
    pub compaction: Option<String>,
    /// The agent ended its own run for sign-off, naming the plan.
    pub park: Option<String>,
}

/// Shared between the loop and the tools of one run.
pub type SignalBox = Arc<Mutex<Signals>>;

/// What a registry may use while it runs a batch.
#[derive(Clone)]
pub struct BatchCtx {
    pub run_id: String,
    pub role: RoleGate,
    pub control: RunControl,
    pub decisions: DecisionScope,
    pub hooks: Arc<HookChain>,
    /// Events the batch produces (decision requests and answers). The loop
    /// puts them on the run's stream.
    pub events: mpsc::UnboundedSender<StreamEvent>,
    pub signals: SignalBox,
}

impl BatchCtx {
    /// A context with nothing attached: an open role, no answerer, no
    /// hooks. The receiver gets the batch's events.
    pub fn detached() -> (BatchCtx, mpsc::UnboundedReceiver<StreamEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (
            BatchCtx {
                run_id: String::new(),
                role: RoleGate::open(),
                control: RunControl::default(),
                decisions: DecisionScope::none(),
                hooks: Arc::new(HookChain::new()),
                events: tx,
                signals: SignalBox::default(),
            },
            rx,
        )
    }

    pub fn emit(&self, event: StreamEvent) {
        let _ = self.events.send(event);
    }

    /// Ask the run's hooks about one event; their notes go on the stream.
    pub fn hook(&self, event: HookEvent, data: Map<String, J>) -> HookOutcome {
        let outcome = self.hooks.emit(event, data);
        for note in &outcome.notes {
            self.emit(StreamEvent::HookNote { hook: note.hook.clone(), text: note.text.clone() });
        }
        outcome
    }
}

#[async_trait]
pub trait ToolRegistry: Send + Sync {
    /// What the model may see under `role`: a denied tool is not in it (I4).
    fn schemas(&self, role: &RoleGate) -> Vec<ToolSchema>;

    /// One result per call, in call order (I1).
    async fn execute_batch(&self, calls: Vec<ToolCall>, ctx: &BatchCtx) -> Vec<ToolResult>;
}

/// Make a batch's results line up with its calls, whatever the registry
/// returned: one per call, in order, matched by call id. A missing result
/// becomes a failure that says so. This is the loop's own I1 floor, under
/// the registry's.
pub fn align_results(calls: &[ToolCall], mut results: Vec<ToolResult>) -> Vec<ToolResult> {
    let in_order =
        results.len() == calls.len() && results.iter().zip(calls).all(|(r, c)| r.call_id == c.call_id);
    if in_order {
        return results;
    }
    calls
        .iter()
        .map(|c| match results.iter().position(|r| r.call_id == c.call_id) {
            Some(i) => results.swap_remove(i),
            None => ToolResult::failed(
                c,
                serde_json::json!({
                    "error": format!("The tool registry returned no result for '{}'.", c.tool_name),
                    "error_type": "missing_result",
                })
                .to_string(),
            ),
        })
        .collect()
}
