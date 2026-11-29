// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Test doubles that drive every core test (SILK_RUST_PLAN §6.1, G11).
//!
//! [`FakeEngine`] answers from a script and streams each answer as Python's
//! test `FakeEngine` does (`"word "` per delta), so an event stream recorded
//! from Python and one from Rust line up delta for delta. [`FakeTools`] is
//! Python's `FakeToolbox`: a scripted body per tool name, counting calls.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use serde_json::{json, Value as J};
use silk_wire::{ToolCall, ToolResult};

use crate::engine::{AgentEngine, CancelToken, GenParams, ModelError, RequestStats};
use crate::message::Message;
use crate::role::RoleGate;
use crate::tools::{BatchCtx, ToolRegistry, ToolSchema};

/// One scripted model request.
#[derive(Clone, Debug, PartialEq)]
pub enum Reply {
    /// An answer, finishing with `stop`.
    Text(String),
    /// The request fails before any delta.
    Fail(String),
    /// `n` deltas of the text, then the request fails.
    FailAfter(String, usize),
    /// An answer with these stats (an error the stream reported, a
    /// truncation, a `length` finish).
    WithStats(String, RequestStats),
    /// An answer with structured tool calls (native transport).
    Native(String, Vec<ToolCall>),
    /// The deltas, then nothing until the request is cut.
    Hang(String),
}

impl Reply {
    pub fn text(s: impl Into<String>) -> Reply {
        Reply::Text(s.into())
    }
}

/// Python's test engine split: `text.split(" ")`, each word plus a space.
pub fn deltas(text: &str) -> Vec<String> {
    text.split(' ').map(|w| format!("{w} ")).collect()
}

fn stats_for(text: &str) -> RequestStats {
    RequestStats {
        tokens: Some(text.split_whitespace().count() as u64),
        input_tokens: Some(1),
        tps: Some(1.0),
        finish_reason: Some("stop".into()),
        ..Default::default()
    }
}

pub struct FakeEngine {
    script: Arc<Mutex<VecDeque<Reply>>>,
    history: Vec<Message>,
    stats: RequestStats,
    pub system: Option<String>,
    pub window: Option<u64>,
    /// A fixed prompt size; `None` estimates from the history.
    pub prompt_tokens: Option<u64>,
    pub native: bool,
    pending: Vec<ToolCall>,
    /// Requests made, across clones of the counter.
    pub requests: Arc<AtomicUsize>,
    /// What the sibling (the summarizer) answers.
    pub summary: Option<String>,
    /// Fallback models after this one (D89).
    pub chain: Vec<String>,
    position: usize,
    pub priced: bool,
    pub cost_per_request: Option<f64>,
    /// The history as each request saw it.
    pub seen: Arc<Mutex<Vec<Vec<Message>>>>,
}

impl FakeEngine {
    pub fn new<I: IntoIterator<Item = Reply>>(script: I) -> Self {
        FakeEngine {
            script: Arc::new(Mutex::new(script.into_iter().collect())),
            history: Vec::new(),
            stats: RequestStats::default(),
            system: None,
            window: None,
            prompt_tokens: Some(1),
            native: false,
            pending: Vec::new(),
            requests: Arc::default(),
            summary: None,
            chain: Vec::new(),
            position: 0,
            priced: false,
            cost_per_request: None,
            seen: Arc::default(),
        }
    }

    /// Plain answers, one per request.
    pub fn answers<I: IntoIterator<Item = S>, S: Into<String>>(answers: I) -> Self {
        Self::new(answers.into_iter().map(|a| Reply::Text(a.into())))
    }

    pub fn boxed(self) -> Box<dyn AgentEngine> {
        Box::new(self)
    }

    /// A handle to push more replies while a run is going.
    pub fn script(&self) -> Arc<Mutex<VecDeque<Reply>>> {
        self.script.clone()
    }

    pub fn with_history(mut self, history: Vec<Message>) -> Self {
        self.history = history;
        self
    }
}

#[async_trait]
impl AgentEngine for FakeEngine {
    fn stream_response<'a>(
        &'a mut self,
        _gen: &'a GenParams,
        cancel: CancelToken,
    ) -> BoxStream<'a, Result<String, ModelError>> {
        self.requests.fetch_add(1, Ordering::SeqCst);
        self.seen.lock().unwrap_or_else(|e| e.into_inner()).push(self.history.clone());
        let reply = self
            .script
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
            .unwrap_or_else(|| Reply::Text("(exhausted)".into()));
        let mut cost = self.cost_per_request;
        let items: Vec<Result<String, ModelError>> = match reply {
            Reply::Text(t) => {
                self.stats = stats_for(&t);
                deltas(&t).into_iter().map(Ok).collect()
            }
            Reply::Fail(e) => {
                self.stats = RequestStats::default();
                cost = None;
                vec![Err(ModelError(e))]
            }
            Reply::FailAfter(t, n) => {
                self.stats = RequestStats::default();
                let mut v: Vec<_> = deltas(&t).into_iter().take(n).map(Ok).collect();
                v.push(Err(ModelError("connection reset mid-stream".into())));
                v
            }
            Reply::WithStats(t, s) => {
                self.stats = s;
                deltas(&t).into_iter().map(Ok).collect()
            }
            Reply::Native(t, calls) => {
                self.stats = stats_for(&t);
                self.pending = calls;
                deltas(&t).into_iter().map(Ok).collect()
            }
            Reply::Hang(t) => {
                self.stats = stats_for(&t);
                let head = stream::iter(deltas(&t).into_iter().map(Ok));
                let tail =
                    stream::once(async move { cancel.cancelled().await }).filter_map(|_| async { None });
                return head.chain(tail).boxed();
            }
        };
        self.stats.cost = cost;
        stream::iter(items).boxed()
    }

    fn append(&mut self, message: Message) {
        self.history.push(message);
    }

    fn history(&self) -> &[Message] {
        &self.history
    }

    fn replace_history_prefix(&mut self, upto: usize, summary: Message) -> usize {
        let upto = upto.min(self.history.len());
        self.history.splice(..upto, [summary]);
        upto
    }

    async fn count_prompt_tokens(&self) -> Result<u64, ModelError> {
        Ok(self.prompt_tokens.unwrap_or_else(|| self.history.iter().map(Message::estimated_tokens).sum()))
    }

    fn last_stats(&self) -> &RequestStats {
        &self.stats
    }

    fn sibling(&self) -> Option<Box<dyn AgentEngine>> {
        let summary = self.summary.clone()?;
        Some(Box::new(FakeEngine::answers([summary])))
    }

    fn system_prompt(&self) -> Option<String> {
        self.system.clone()
    }

    fn context_length(&self) -> Option<u64> {
        self.window
    }

    fn model_name(&self) -> String {
        if self.position == 0 {
            "fake".into()
        } else {
            self.chain[self.position - 1].clone()
        }
    }

    fn native_tools(&self) -> bool {
        self.native
    }

    fn take_tool_calls(&mut self) -> Vec<ToolCall> {
        std::mem::take(&mut self.pending)
    }

    fn advance_model(&mut self) -> Option<String> {
        let next = self.chain.get(self.position)?.clone();
        self.position += 1;
        Some(next)
    }

    fn chain_position(&self) -> (u32, u32) {
        (self.position as u32 + 1, self.chain.len() as u32 + 1)
    }

    fn can_price(&self) -> bool {
        self.priced
    }
}

/// What a scripted tool does.
#[derive(Clone, Debug, PartialEq)]
pub enum Behaviour {
    /// Return this body.
    Body(String),
    /// Wait, then return the body.
    Slow(Duration, String),
    /// Panic (the loop must still get one result per call).
    Panic,
}

/// Python's `FakeToolbox`: a body per tool name; an unknown name answers
/// `{"error": "Tool '<name>' is not registered."}`. No role gate: the
/// production gate lives in `ToolBox`.
#[derive(Default)]
pub struct FakeTools {
    behaviours: Mutex<BTreeMap<String, Behaviour>>,
    schemas: Mutex<Vec<ToolSchema>>,
    pub executed: Mutex<Vec<String>>,
}

impl FakeTools {
    pub fn new<I: IntoIterator<Item = (S, B)>, S: Into<String>, B: Into<String>>(bodies: I) -> Self {
        let tools = FakeTools::default();
        for (name, body) in bodies {
            tools.set(&name.into(), Behaviour::Body(body.into()));
        }
        tools
    }

    pub fn set(&self, name: &str, behaviour: Behaviour) {
        self.behaviours.lock().unwrap_or_else(|e| e.into_inner()).insert(name.to_string(), behaviour);
        self.add_schema(name);
    }

    /// Advertise one more tool (a capability loaded mid-run).
    pub fn add_schema(&self, name: &str) {
        let mut s = self.schemas.lock().unwrap_or_else(|e| e.into_inner());
        if !s.iter().any(|t| t.name == name) {
            s.push(ToolSchema {
                name: name.into(),
                description: format!("The {name} tool."),
                parameters: json!({"type": "object"}),
            });
        }
    }

    pub fn executed(&self) -> Vec<String> {
        self.executed.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

#[async_trait]
impl ToolRegistry for FakeTools {
    fn schemas(&self, role: &RoleGate) -> Vec<ToolSchema> {
        self.schemas
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|s| role.permits(&s.name))
            .cloned()
            .collect()
    }

    async fn execute_batch(&self, calls: Vec<ToolCall>, _ctx: &BatchCtx) -> Vec<ToolResult> {
        let mut out = Vec::new();
        for call in calls {
            self.executed.lock().unwrap_or_else(|e| e.into_inner()).push(call.tool_name.clone());
            let behaviour =
                self.behaviours.lock().unwrap_or_else(|e| e.into_inner()).get(&call.tool_name).cloned();
            let body = match behaviour {
                Some(Behaviour::Body(b)) => b,
                Some(Behaviour::Slow(d, b)) => {
                    tokio::time::sleep(d).await;
                    b
                }
                Some(Behaviour::Panic) => panic!("scripted tool panic"),
                // Python's `json.dumps` spacing, so the bodies compare equal.
                None => format!(
                    "{{\"error\": {}}}",
                    J::String(format!("Tool '{}' is not registered.", call.tool_name))
                ),
            };
            out.push(ToolResult::ok(&call, body));
        }
        out
    }
}
