// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The engine side of the loop (SILK_RUST_PLAN §6.1, Python `protocols.py`).
//!
//! An engine owns the history and performs exactly one model request per
//! [`AgentEngine::stream_response`]. It never executes tools and never
//! loops: multi-turn behaviour belongs to the `AgentLoop`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use futures::stream::BoxStream;
use serde_json::{Map, Value as J};
use silk_wire::ToolCall;
use tokio::sync::Notify;

use crate::message::Message;
use crate::tools::ToolSchema;

/// Generation parameters, passed through to the backend as given.
pub type GenParams = Map<String, J>;

/// Cut the action in progress: the stream ends at the next token.
///
/// One per model request. `RunControl` holds the current one while the
/// request runs, so an interrupt or a force stop reaches it (§4.4).
#[derive(Clone, Debug, Default)]
pub struct CancelToken(Arc<CancelInner>);

#[derive(Debug, Default)]
struct CancelInner {
    cancelled: AtomicBool,
    notify: Notify,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.cancelled.store(true, Ordering::SeqCst);
        self.0.notify.notify_waiters();
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.cancelled.load(Ordering::SeqCst)
    }

    /// Resolves once [`cancel`](Self::cancel) has been called.
    pub async fn cancelled(&self) {
        loop {
            let notified = self.0.notify.notified();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }
}

/// What a model request ended with, as Python's `last_stats` dict holds it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RequestStats {
    /// Output tokens, when the backend reports them.
    pub tokens: Option<u64>,
    pub input_tokens: Option<u64>,
    pub tps: Option<f64>,
    pub finish_reason: Option<String>,
    /// The request failed without raising (an error the stream reported).
    pub error: Option<String>,
    /// The stream ended without a finish reason (D43).
    pub truncated: bool,
    /// What this request cost, when the model is priced (D88/D90).
    pub cost: Option<f64>,
}

/// A failed model request, before it is classified (`model_errors`).
#[derive(Clone, Debug, PartialEq)]
pub struct ModelError(pub String);

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModelError {}

impl<S: Into<String>> From<S> for ModelError {
    fn from(s: S) -> Self {
        ModelError(s.into())
    }
}

/// Sees every history change (T11: the transcript ledger).
pub trait HistoryObserver: Send + Sync {
    fn appended(&self, message: &Message);
    fn replaced_prefix(&self, upto: usize, summary: &Message);
}

#[async_trait]
pub trait AgentEngine: Send + Sync {
    /// One model request: text deltas until the answer ends, `cancel` fires
    /// or the request fails. Sets [`last_stats`](Self::last_stats).
    fn stream_response<'a>(
        &'a mut self,
        gen: &'a GenParams,
        cancel: CancelToken,
    ) -> BoxStream<'a, Result<String, ModelError>>;

    fn append(&mut self, message: Message);

    fn history(&self) -> &[Message];

    /// Replace the first `upto` turns with `summary`; the turns dropped.
    /// Compaction is the only caller, and only on a round boundary (I9).
    fn replace_history_prefix(&mut self, upto: usize, summary: Message) -> usize;

    /// The prompt size now: the backend's tokenizer, or an estimate.
    async fn count_prompt_tokens(&self) -> Result<u64, ModelError>;

    fn last_stats(&self) -> &RequestStats;

    /// An engine over the same backend with its own empty history: the
    /// compactor's summarizer (D25). `None` when the backend cannot.
    fn sibling(&self) -> Option<Box<dyn AgentEngine>> {
        None
    }

    fn observe(&mut self, _observer: Arc<dyn HistoryObserver>) {}

    /// What the model is told, or `None` when the engine assembles it
    /// elsewhere.
    fn system_prompt(&self) -> Option<String> {
        None
    }

    /// The context window, or `None` when the backend does not say. Never
    /// a guess: an unknown window means no pressure can be measured.
    fn context_length(&self) -> Option<u64> {
        None
    }

    fn model_name(&self) -> String {
        String::new()
    }

    /// Whether the model calls tools natively (else the fence protocol).
    fn native_tools(&self) -> bool {
        false
    }

    /// The schemas to advertise natively, before a request.
    fn set_tool_schemas(&mut self, _schemas: &[ToolSchema]) {}

    /// The structured calls the last request produced (native transport).
    fn take_tool_calls(&mut self) -> Vec<ToolCall> {
        Vec::new()
    }

    /// Move to the next model in a fallback chain (D89); its name, or
    /// `None` at the end of the chain.
    fn advance_model(&mut self) -> Option<String> {
        None
    }

    /// `(position, length)` in the fallback chain, from one.
    fn chain_position(&self) -> (u32, u32) {
        (1, 1)
    }

    /// Whether the model quotes a price, so a cost cap can bind (D88).
    fn can_price(&self) -> bool {
        false
    }
}
