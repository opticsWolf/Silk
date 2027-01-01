// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `GraphEngine`: the production `AgentEngine` (SILK_RUST_PLAN §6.1, §10.2,
//! Python `graph_engine.py`).
//!
//! It owns the history and performs exactly one model request per
//! [`AgentEngine::stream_response`]; it never executes tools and never
//! loops. Everything above it is `silk-core`'s `AgentLoop`, unchanged — the
//! only thing this file adds is a real backend under it.
//!
//! What it keeps from the Python engine, because the loop depends on it:
//!
//! * `last_stats` is set even when the request fails: a failed request is
//!   still a request, and it was still prefilled;
//! * a stream that ends without a finish reason is `truncated` (D43), which
//!   is how a shared server cutting an answer is caught rather than
//!   reasoned over;
//! * the prompt is charged before it is sent and the output per delta, so a
//!   cost cap can stop a run mid-answer (D88);
//! * `advance_model` walks the chain without touching the conversation, the
//!   budget or the transport (D89);
//! * the prompt count is the backend's tokenizer when it has one and the
//!   estimate when it does not.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use serde_json::{Map, Value as J};
use silk_core::engine::{AgentEngine, CancelToken, GenParams, HistoryObserver, ModelError, RequestStats};
use silk_core::message::Message;
use silk_core::tools::ToolSchema;
use silk_wire::ToolCall;

use crate::client::{wire_messages, Capabilities, ChatClient, ChatRequest, ModelDelta, ToolSupport};
use crate::pricing::Pricing;

/// One member of the chain, ready to run: a client, what it can do, and
/// what it costs.
#[derive(Clone)]
pub struct ResolvedModel {
    pub client: Arc<dyn ChatClient>,
    pub label: String,
    /// The backend name (`openai`, `gguf`, `anthropic`), for the event.
    pub backend: String,
    pub capabilities: Capabilities,
    pub pricing: Option<Pricing>,
    pub context_length: Option<u64>,
    /// Payload keys this backend accepts, when it is narrower than the
    /// generic OpenAI set (kept for a future per-provider filter).
    pub gen_keys: Option<Vec<String>>,
}

impl ResolvedModel {
    pub fn new(client: Arc<dyn ChatClient>) -> Self {
        let capabilities = client.capabilities().clone();
        ResolvedModel {
            label: client.label(),
            backend: client.label().split(':').next().unwrap_or("model").to_string(),
            context_length: capabilities.context_length,
            client,
            capabilities,
            pricing: None,
            gen_keys: None,
        }
    }

    pub fn with_pricing(mut self, pricing: Option<Pricing>) -> Self {
        self.pricing = pricing;
        self
    }

    /// Whether this backend calls tools natively.
    pub fn native_tools(&self) -> bool {
        self.capabilities.tools == ToolSupport::Native
    }
}

impl std::fmt::Debug for ResolvedModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResolvedModel")
            .field("label", &self.label)
            .field("backend", &self.backend)
            .field("capabilities", &self.capabilities)
            .field("pricing", &self.pricing)
            .field("context_length", &self.context_length)
            .finish()
    }
}

/// What one member of the chain consumed (D90). A single total would
/// attribute the whole run to whichever model happened to finish it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spend {
    pub model: String,
    pub backend: String,
    pub requests: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_tokens: u64,
    /// `None` for an unpriced model, and distinct from 0.0 all the way out
    /// to the ledger: zero claims the tokens were free, `None` says nobody
    /// quoted a price (D88).
    pub cost: Option<f64>,
}

impl Spend {
    fn new(model: &ResolvedModel) -> Self {
        Spend { model: model.label.clone(), backend: model.backend.clone(), ..Default::default() }
    }
}

/// The production engine: one client per request, a chain behind it.
pub struct GraphEngine {
    models: Vec<ResolvedModel>,
    index: usize,
    history: Vec<Message>,
    system: String,
    session_id: String,
    stats: RequestStats,
    schemas: Vec<ToolSchema>,
    pending: Vec<ToolCall>,
    observers: Vec<Arc<dyn HistoryObserver>>,
    spend: Vec<Spend>,
}

impl GraphEngine {
    /// An engine over a resolved chain, first member first.
    pub fn new(models: Vec<ResolvedModel>) -> Self {
        let spend = models.iter().map(Spend::new).collect();
        GraphEngine {
            models,
            index: 0,
            history: Vec::new(),
            system: String::new(),
            session_id: "default".into(),
            stats: RequestStats::default(),
            schemas: Vec::new(),
            pending: Vec::new(),
            observers: Vec::new(),
            spend,
        }
    }

    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.system = system.into();
        self
    }

    /// The conversation id the pool's affinity is keyed by (D47).
    pub fn with_session(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = session_id.into();
        self
    }

    pub fn with_history(mut self, history: Vec<Message>) -> Self {
        self.history = history;
        self
    }

    /// The chain as it will be walked.
    pub fn chain(&self) -> &[ResolvedModel] {
        &self.models
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// What each model of the chain consumed this engine's lifetime.
    /// Members never reached are left out: a chain of three that never
    /// needed its fallbacks should not report two models at zero, which
    /// reads like they were tried and cost nothing.
    pub fn spend_report(&self) -> Vec<Spend> {
        self.spend.iter().filter(|s| s.requests > 0).cloned().collect()
    }

    /// The total this engine spent, or `None` when any member that ran was
    /// unpriced.
    pub fn total_cost(&self) -> Option<f64> {
        let ran: Vec<&Spend> = self.spend.iter().filter(|s| s.requests > 0).collect();
        if ran.is_empty() || ran.iter().any(|s| s.cost.is_none()) {
            return None;
        }
        Some(ran.iter().filter_map(|s| s.cost).sum())
    }

    /// The messages this state sends, in the transport's shape.
    pub fn build_messages(&self) -> Vec<crate::client::WireMessage> {
        let mut messages = wire_messages(&self.history, Some(&self.system), self.native_tools());
        let vision = self.current().is_some_and(|model| model.capabilities.vision);
        crate::client::attach_pictures(&mut messages, vision);
        messages
    }

    /// What the whole prompt would cost at the current member's rate.
    pub fn prompt_cost(&self) -> Option<f64> {
        let price = self.models.get(self.index)?.pricing.as_ref()?;
        let tokens = estimate_after_compaction(&self.history) + estimate(&self.system);
        Some(price.cost(tokens, 0, 0))
    }

    fn current(&self) -> Option<&ResolvedModel> {
        self.models.get(self.index)
    }

    /// The price of the member serving requests right now.
    pub fn price(&self) -> Option<Pricing> {
        self.current().and_then(|m| m.pricing.clone())
    }

    /// A request for the current member: the history, the generation
    /// parameters and, on the native transport, the tools.
    fn request(&self, gen: &GenParams) -> ChatRequest {
        let native = self.native_tools();
        let mut gen = gen.clone();
        if !native {
            // A fence-only model is handed no `tools` field: a server that
            // cannot render it refuses the whole request.
            gen.remove("tools");
            gen.remove("tool_choice");
        }
        let tool_choice = if native { forced_tool(gen.get("tool_choice")) } else { None };
        ChatRequest {
            // Empty: the member's client sends the name it was made with. The
            // label (`custom:qwen3`) is for people; no server knows it.
            model: String::new(),
            messages: self.build_messages(),
            gen,
            tools: if native { self.schemas.clone() } else { Vec::new() },
            tool_choice,
            session_id: Some(self.session_id.clone()),
        }
    }
}

fn forced_tool(value: Option<&J>) -> Option<String> {
    match value? {
        J::String(_) => None,
        J::Object(o) => {
            o.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()).map(|s| s.to_string())
        }
        _ => None,
    }
}

fn estimate(text: &str) -> u64 {
    (text.chars().count() / 4).max(1) as u64
}

fn estimate_after_compaction(history: &[Message]) -> u64 {
    history.iter().map(|m| m.estimated_tokens()).sum::<u64>().max(1)
}

/// The fragments of one streamed tool call, merged as they arrive.
#[derive(Clone, Debug, Default)]
struct Frag {
    id: String,
    name: String,
    args: String,
}

/// What the stream keeps while it runs: the deltas still queued and the
/// accounting that must be written by the time it ends.
struct Run<'a> {
    inner: BoxStream<'static, Result<ModelDelta, ModelError>>,
    stats: &'a mut RequestStats,
    spend: &'a mut Spend,
    price: Option<Pricing>,
    /// Tool calls accumulated here, handed out by `take_tool_calls`.
    pending: &'a mut Vec<ToolCall>,
    frags: BTreeMap<u32, Frag>,
    cancel: CancelToken,
    started: Instant,
    input_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
    saw_finish: bool,
    ended: bool,
}

impl Run<'_> {
    fn finish(&mut self, truncated: bool) {
        if self.ended {
            return;
        }
        self.ended = true;
        let elapsed = self.started.elapsed().as_secs_f64();
        self.stats.tokens = Some(self.output_tokens);
        self.stats.input_tokens = Some(self.input_tokens);
        self.stats.tps = (elapsed > 0.0).then_some(self.output_tokens as f64 / elapsed);
        self.stats.truncated = truncated && self.stats.error.is_none();
        self.spend.requests += 1;
        self.spend.input_tokens += self.input_tokens;
        self.spend.output_tokens += self.output_tokens;
        self.spend.cached_tokens += self.cached_tokens;
        if let Some(price) = &self.price {
            let cost = price.cost(self.input_tokens, self.output_tokens, self.cached_tokens);
            self.spend.cost = Some(self.spend.cost.unwrap_or(0.0) + cost);
            self.stats.cost = Some(cost);
        }
    }

    fn absorb(&mut self, delta: ModelDelta) -> Option<String> {
        match delta {
            ModelDelta::Text(text) => {
                self.output_tokens += 1;
                // Charged per delta, which is what lets a cost cap stop a
                // run mid-answer (D88).
                if let Some(price) = &self.price {
                    let cost = price.cost(0, 1, 0);
                    self.spend.cost = Some(self.spend.cost.unwrap_or(0.0) + cost);
                    self.stats.cost = Some(self.stats.cost.unwrap_or(0.0) + cost);
                }
                Some(text)
            }
            ModelDelta::ToolCall { index, id, name_part, args_part } => {
                let frag = self.frags.entry(index).or_default();
                if let Some(id) = id {
                    frag.id = id;
                }
                if let Some(name) = name_part {
                    frag.name = name;
                }
                if let Some(args) = args_part {
                    frag.args.push_str(&args);
                }
                None
            }
            ModelDelta::Usage { input_tokens, output_tokens, cached_tokens } => {
                if let Some(n) = input_tokens {
                    self.input_tokens = n;
                }
                if let Some(n) = output_tokens {
                    self.output_tokens = n.max(self.output_tokens);
                }
                if let Some(n) = cached_tokens {
                    self.cached_tokens = n;
                }
                None
            }
            ModelDelta::Done { finish_reason } => {
                self.saw_finish = true;
                self.stats.finish_reason = finish_reason;
                None
            }
        }
    }

    /// Turn the accumulated fragments into the calls the loop dispatches.
    fn collect_calls(&mut self) {
        let frags = std::mem::take(&mut self.frags);
        for (i, (_index, frag)) in frags.into_iter().enumerate() {
            if frag.name.is_empty() {
                continue; // a fragment with no name is unusable -- skip it
            }
            let args = serde_json::from_str::<J>(if frag.args.trim().is_empty() { "{}" } else { &frag.args })
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_else(|| {
                    let mut map = Map::new();
                    map.insert("_raw_args".into(), J::String(frag.args.clone()));
                    map
                });
            self.pending.push(ToolCall {
                call_id: if frag.id.is_empty() { format!("call_{i}") } else { frag.id },
                tool_name: frag.name,
                tool_args: args,
            });
        }
    }
}

#[async_trait]
impl AgentEngine for GraphEngine {
    fn stream_response<'a>(
        &'a mut self,
        gen: &'a GenParams,
        cancel: CancelToken,
    ) -> BoxStream<'a, Result<String, ModelError>> {
        let Some(model) = self.current().cloned() else {
            let message = "the model chain is empty: wire a GGUF Loader or a Model node, or check \
that the pool is still running";
            self.stats = RequestStats { error: Some(message.into()), ..Default::default() };
            let mapped = stream::once(async move { Err(ModelError(message.to_string())) });
            return mapped.boxed();
        };
        let request = self.request(gen);
        self.stats = RequestStats::default();
        self.pending.clear();

        // The prompt is charged before it is sent, because after it is sent
        // the money is spent whatever we decide.
        let price = model.pricing.clone();
        let input_tokens = estimate_after_compaction(&self.history) + estimate(&self.system);
        let spend = &mut self.spend[self.index];
        spend.input_tokens += input_tokens;
        if let Some(price) = &price {
            let cost = price.cost(input_tokens, 0, 0);
            spend.cost = Some(spend.cost.unwrap_or(0.0) + cost);
        }

        let stats = &mut self.stats;
        let pending = &mut self.pending;
        if let Some(price) = &price {
            stats.cost = Some(price.cost(input_tokens, 0, 0));
        }
        let run = Run {
            inner: model.client.stream(request, cancel.clone()),
            stats,
            spend,
            price,
            pending,
            frags: BTreeMap::new(),
            cancel,
            started: Instant::now(),
            input_tokens,
            output_tokens: 0,
            cached_tokens: 0,
            saw_finish: false,
            ended: false,
        };

        stream::unfold(run, |mut run| async move {
            if run.ended {
                return None;
            }
            loop {
                if run.cancel.is_cancelled() {
                    run.collect_calls();
                    run.finish(false);
                    return Some((Err(ModelError("cancelled".into())), run));
                }
                match run.inner.next().await {
                    None => {
                        run.collect_calls();
                        let truncated = !run.saw_finish;
                        run.finish(truncated);
                        return None;
                    }
                    Some(Err(error)) => {
                        run.stats.error = Some(error.0.clone());
                        run.finish(false);
                        return Some((Err(error), run));
                    }
                    Some(Ok(delta)) => {
                        if let Some(text) = run.absorb(delta) {
                            return Some((Ok(text), run));
                        }
                        // A delta with nothing to say (a tool fragment, the
                        // usage block, the finish reason) is absorbed and
                        // the loop goes on: the stream must not end here.
                    }
                }
            }
        })
        .boxed()
    }

    fn append(&mut self, message: Message) {
        for observer in &self.observers {
            observer.appended(&message);
        }
        self.history.push(message);
    }

    fn history(&self) -> &[Message] {
        &self.history
    }

    fn replace_history_prefix(&mut self, upto: usize, summary: Message) -> usize {
        if upto == 0 {
            return 0;
        }
        let cut = upto.min(self.history.len());
        // Refuse a cut that would orphan a tool result (I9): the compactor
        // plans on round boundaries, and this is the check that makes the
        // invariant a property of the operation rather than of one caller.
        if cut < self.history.len() && self.history[cut].role == silk_core::message::Role::Tool {
            return 0;
        }
        for observer in &self.observers {
            observer.replaced_prefix(cut, &summary);
        }
        self.history.splice(0..cut, std::iter::once(summary));
        cut
    }

    async fn count_prompt_tokens(&self) -> Result<u64, ModelError> {
        let Some(model) = self.current() else { return Ok(0) };
        let mut text = String::new();
        if !self.system.is_empty() {
            text.push_str(&self.system);
        }
        for message in &self.history {
            text.push_str(&message.content);
            text.push('\n');
        }
        if let Some(name) = self.schemas.first() {
            text.push_str(&name.name);
        }
        match model.client.tokenize(&text).await {
            Ok(tokens) => Ok(tokens.max(1) as u64),
            Err(_) => Ok(estimate(&text)),
        }
    }

    fn last_stats(&self) -> &RequestStats {
        &self.stats
    }

    /// A second engine over the same chain with its own empty history: what
    /// D25 means by "the agent's own model does the summarizing", so no
    /// second model is resident and the summarization is metered against
    /// the same budget.
    fn sibling(&self) -> Option<Box<dyn AgentEngine>> {
        if self.models.is_empty() {
            return None;
        }
        let mut sibling = GraphEngine::new(self.models.clone());
        sibling.session_id = self.session_id.clone();
        Some(Box::new(sibling))
    }

    fn observe(&mut self, observer: Arc<dyn HistoryObserver>) {
        self.observers.push(observer);
    }

    fn system_prompt(&self) -> Option<String> {
        (!self.system.is_empty()).then(|| self.system.clone())
    }

    fn context_length(&self) -> Option<u64> {
        let known: Vec<u64> =
            self.models.iter().filter_map(|m| m.context_length.filter(|n| *n > 0)).collect();
        known.iter().copied().min()
    }

    fn model_name(&self) -> String {
        self.current().map(|m| m.label.clone()).unwrap_or_default()
    }

    fn native_tools(&self) -> bool {
        !self.models.is_empty() && self.models.iter().all(|m| m.native_tools())
    }

    fn set_tool_schemas(&mut self, schemas: &[ToolSchema]) {
        self.schemas = schemas.to_vec();
    }

    fn take_tool_calls(&mut self) -> Vec<ToolCall> {
        std::mem::take(&mut self.pending)
    }

    fn advance_model(&mut self) -> Option<String> {
        if self.index + 1 >= self.models.len() {
            return None;
        }
        self.index += 1;
        Some(self.model_name())
    }

    fn chain_position(&self) -> (u32, u32) {
        (self.index as u32 + 1, self.models.len().max(1) as u32)
    }

    fn can_price(&self) -> bool {
        !self.models.is_empty() && self.models.iter().all(|m| m.pricing.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{Script, ScriptedClient};

    fn engine(script: Script) -> GraphEngine {
        GraphEngine::new(vec![ResolvedModel::new(Arc::new(ScriptedClient::new(script)))])
    }

    fn gen() -> &'static GenParams {
        static GEN: std::sync::OnceLock<GenParams> = std::sync::OnceLock::new();
        GEN.get_or_init(GenParams::new)
    }

    #[tokio::test]
    async fn one_request_yields_its_text_and_stats() {
        let mut e = engine(Script::text("hello world"));
        let mut stream = e.stream_response(gen(), CancelToken::new());
        let mut text = String::new();
        while let Some(item) = stream.next().await {
            text.push_str(&item.unwrap());
        }
        drop(stream);
        assert_eq!(text, "hello world ");
        let stats = e.last_stats();
        assert_eq!(stats.finish_reason.as_deref(), Some("stop"));
        assert!(!stats.truncated);
        assert!(stats.tokens.unwrap() >= 1);
    }

    #[tokio::test]
    async fn a_stream_without_a_finish_reason_is_truncated() {
        let mut e = engine(Script::truncated("half an answer"));
        let mut stream = e.stream_response(gen(), CancelToken::new());
        while stream.next().await.is_some() {}
        drop(stream);
        assert!(e.last_stats().truncated, "D43: a cut stream is not a stop");
    }

    #[tokio::test]
    async fn a_failure_sets_the_error_and_keeps_the_input_count() {
        let mut e = engine(Script::fail("429 too many requests"));
        let mut stream = e.stream_response(gen(), CancelToken::new());
        let mut failed = false;
        while let Some(item) = stream.next().await {
            if let Err(error) = item {
                failed = true;
                assert!(error.0.contains("429"));
            }
        }
        drop(stream);
        assert!(failed);
        assert!(e.last_stats().error.is_some());
        assert!(e.last_stats().input_tokens.unwrap() > 0);
        assert!(!e.last_stats().truncated);
    }

    #[tokio::test]
    async fn native_tool_fragments_become_calls_after_the_stream() {
        let mut e = GraphEngine::new(vec![ResolvedModel {
            capabilities: Capabilities { tools: ToolSupport::Native, ..Default::default() },
            ..ResolvedModel::new(Arc::new(ScriptedClient::new(Script::tool_calls())))
        }]);
        e.set_tool_schemas(&[ToolSchema {
            name: "read_file".into(),
            description: "read".into(),
            parameters: serde_json::json!({"type": "object", "properties": {}}),
        }]);
        let mut stream = e.stream_response(gen(), CancelToken::new());
        while stream.next().await.is_some() {}
        drop(stream);
        let calls = e.take_tool_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].tool_name, "read_file");
        assert_eq!(calls[0].tool_args.get("path").unwrap(), "notes.txt");
        assert!(e.take_tool_calls().is_empty(), "calls are handed out once");
    }

    #[tokio::test]
    async fn a_fence_only_model_is_not_sent_a_tools_field() {
        let mut e = engine(Script::text("ok"));
        e.set_tool_schemas(&[ToolSchema {
            name: "read_file".into(),
            description: "read".into(),
            parameters: serde_json::json!({}),
        }]);
        assert!(!e.native_tools());
        let request = e.request(gen());
        assert!(request.tools.is_empty());
    }

    #[tokio::test]
    async fn the_chain_advances_without_touching_the_history() {
        let a = ResolvedModel::new(Arc::new(ScriptedClient::named("a", Script::fail("401"))));
        let b = ResolvedModel::new(Arc::new(ScriptedClient::named("b", Script::text("ok"))));
        let mut e = GraphEngine::new(vec![a, b]);
        e.append(Message::user("hi"));
        assert_eq!(e.chain_position(), (1, 2));
        assert_eq!(e.advance_model().as_deref(), Some("scripted:b"));
        assert_eq!(e.chain_position(), (2, 2));
        assert_eq!(e.history().len(), 1);
        assert_eq!(e.advance_model(), None);
    }

    #[tokio::test]
    async fn a_prefix_cut_that_would_orphan_a_tool_turn_is_refused() {
        let mut e = engine(Script::text("ok"));
        e.append(Message::user("one"));
        e.append(Message::assistant("two"));
        e.append(Message::tool("read_file", "c1", "out"));
        assert_eq!(e.replace_history_prefix(2, Message::user("summary")), 0);
        assert_eq!(e.history().len(), 3);
        assert_eq!(e.replace_history_prefix(1, Message::user("summary")), 1);
        assert_eq!(e.history()[0].content, "summary");
    }

    #[tokio::test]
    async fn the_prompt_count_comes_from_the_backend_when_it_has_one() {
        let mut client = ScriptedClient::new(Script::text("ok"));
        client.fixed_tokens = Some(99);
        let mut e = GraphEngine::new(vec![ResolvedModel::new(Arc::new(client))]);
        e.append(Message::user("a long enough prompt to count"));
        assert_eq!(e.count_prompt_tokens().await.unwrap(), 99);
    }

    #[tokio::test]
    async fn a_sibling_has_its_own_history_and_the_same_chain() {
        let mut e = engine(Script::text("ok"));
        e.append(Message::user("the run's own history"));
        let sibling = e.sibling().unwrap();
        assert!(sibling.history().is_empty());
        assert_eq!(sibling.context_length(), e.context_length());
    }

    #[tokio::test]
    async fn spend_is_attributed_to_the_model_that_spent_it() {
        let priced = ResolvedModel::new(Arc::new(ScriptedClient::new(Script::text("ok ok"))))
            .with_pricing(Some(Pricing::manual(1_000_000.0, 0.0)));
        let mut e = GraphEngine::new(vec![priced]);
        let mut stream = e.stream_response(gen(), CancelToken::new());
        while stream.next().await.is_some() {}
        drop(stream);
        let report = e.spend_report();
        assert_eq!(report.len(), 1);
        assert_eq!(report[0].requests, 1);
        assert!(report[0].cost.unwrap() > 0.0);
        assert!(e.can_price());
    }

    #[tokio::test]
    async fn an_unpriced_chain_cannot_be_measured() {
        let unpriced = ResolvedModel::new(Arc::new(ScriptedClient::new(Script::text("ok"))));
        let e = GraphEngine::new(vec![unpriced]);
        assert!(!e.can_price());
        assert_eq!(e.total_cost(), None);
    }

    #[tokio::test]
    async fn an_empty_chain_fails_the_request_with_a_fix() {
        let mut e = GraphEngine::new(Vec::new());
        let mut stream = e.stream_response(gen(), CancelToken::new());
        let first = stream.next().await.unwrap();
        assert!(first.unwrap_err().0.contains("GGUF Loader"));
        drop(stream);
        assert!(e.last_stats().error.is_some());
    }

    #[tokio::test]
    async fn the_system_prompt_is_a_message_and_not_a_turn() {
        let mut e = engine(Script::text("ok")).with_system("be brief");
        e.append(Message::user("hi"));
        let messages = e.build_messages();
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[0].content, "be brief");
        assert_eq!(e.history().len(), 1);
    }

    #[tokio::test]
    async fn cancellation_stops_the_stream_as_cancelled() {
        let mut e = engine(Script::hang("first "));
        let cancel = CancelToken::new();
        let mut stream = e.stream_response(gen(), cancel.clone());
        let _ = stream.next().await;
        cancel.cancel();
        let mut errors = Vec::new();
        while let Some(item) = stream.next().await {
            if let Err(error) = item {
                errors.push(error.0);
            }
        }
        drop(stream);
        assert_eq!(errors, vec!["cancelled".to_string()]);
        assert_eq!(e.last_stats().finish_reason, None);
    }
}
