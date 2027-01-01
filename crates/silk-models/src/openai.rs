// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The OpenAI-compatible client: one HTTP client for OpenAI, llama-server,
//! LM Studio, vLLM, OpenRouter, litellm, OpenCode and anything else that
//! serves `/v1/chat/completions` (SILK_RUST_PLAN §10.1, Python
//! `model_pool.OpenAICompatClient`).
//!
//! Streaming is SSE, and every `delta` is normalised: text, tool-call
//! fragments (keyed by index, because OpenAI splits one call over many
//! chunks), the usage block, and the finish reason. The same client also
//! speaks the routes llama-server serves beside it — `/v1/embeddings`,
//! `/v1/rerank`, `/v1/systemone`, `/tokenize`, `/slots` — because a
//! reranker or an embedder is the same server, not a second one.

use std::collections::{BTreeMap, VecDeque};
use std::time::Duration;

use async_trait::async_trait;
use eventsource_stream::Eventsource;
use futures::stream::{self, BoxStream, StreamExt};
use serde_json::{json, Value as J};
use silk_core::engine::{CancelToken, ModelError};
use silk_core::secrets::SecretResolver;

use crate::client::{Capabilities, ChatClient, ChatRequest, ModelDelta, Tokenizer, ToolSupport};
use crate::endpoint::{root_url, EndpointSpec};
use crate::errors::{idle_failure, transport_failure, Idle, ModelFailure, STREAM_IDLE_TIMEOUT};

/// One relevant document, as a reranker scored it.
#[derive(Clone, Debug, PartialEq)]
pub struct RerankScore {
    pub index: usize,
    pub score: f32,
}

/// A llama-server slot, from `/slots`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlotInfo {
    pub id: u32,
    pub n_ctx: Option<u64>,
    pub is_processing: bool,
}

/// A decision-model answer from `/v1/systemone` (Jev or Laya).
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionResponse {
    pub answers: J,
    pub usage: J,
}

/// The client. Cheap to clone (one `reqwest::Client` and a header map).
#[derive(Clone)]
pub struct OpenAiCompat {
    http: reqwest::Client,
    spec: EndpointSpec,
    headers: BTreeMap<String, String>,
    model: String,
    caps: Capabilities,
    /// The root of the server (`.../v1` minus `v1`), where llama.cpp
    /// serves `/tokenize`, `/health` and `/slots`.
    root: String,
}

impl OpenAiCompat {
    /// Build a client for an endpoint and model name. Resolves the
    /// credential once, here, and keeps only the headers: a saved graph
    /// carries the name and nothing else (D22).
    pub fn new(
        http: reqwest::Client,
        spec: EndpointSpec,
        model: impl Into<String>,
        secrets: &dyn SecretResolver,
    ) -> Result<Self, String> {
        if !spec.is_configured() {
            return Err("No URL. Pick a preset, or type the endpoint's base URL.".into());
        }
        let headers = spec.headers(secrets)?;
        let base = spec.url();
        let root = root_url(&base);
        Ok(OpenAiCompat { http, spec, headers, model: model.into(), caps: Capabilities::openai(), root })
    }

    /// A client with no credential: a local server, a test double.
    pub fn local(http: reqwest::Client, base_url: impl Into<String>, model: impl Into<String>) -> Self {
        let spec = EndpointSpec::openai(base_url);
        let root = spec.root_url();
        OpenAiCompat {
            http,
            spec,
            headers: BTreeMap::new(),
            model: model.into(),
            caps: Capabilities::openai(),
            root,
        }
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn endpoint(&self) -> &EndpointSpec {
        &self.spec
    }

    /// What the caller knows about the model it is addressing: native
    /// tools, the context window, embeddings.
    pub fn with_capabilities(mut self, caps: Capabilities) -> Self {
        self.caps = caps;
        self
    }

    /// Set the context window once the endpoint or the GGUF said.
    pub fn with_context_window(mut self, context_length: Option<u64>) -> Self {
        self.caps.context_length = context_length;
        self
    }

    fn url(&self, route: &str) -> String {
        format!("{}/{}", self.spec.url(), route.trim_start_matches('/'))
    }

    fn root_url(&self, route: &str) -> String {
        format!("{}/{}", self.root, route.trim_start_matches('/'))
    }

    fn request(&self, method: reqwest::Method, url: &str) -> reqwest::RequestBuilder {
        let mut request = self.http.request(method, url);
        for (name, value) in &self.headers {
            request = request.header(name, value);
        }
        request
    }

    async fn failure(&self, response: reqwest::Response, url: &str) -> ModelFailure {
        let status = response.status().as_u16();
        let retry_after =
            response.headers().get("retry-after").and_then(|v| v.to_str().ok()).map(|v| v.to_string());
        let body = response.text().await.unwrap_or_default();
        crate::errors::http_failure(url, status, &body, retry_after.as_deref())
    }

    // -- routes beside chat -------------------------------------------------

    /// `POST /v1/embeddings`: one vector per input, in input order.
    pub async fn embed(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>, ModelFailure> {
        let url = self.url("embeddings");
        let body = json!({"model": self.model, "input": inputs});
        let response = self
            .request(reqwest::Method::POST, &url)
            .json(&body)
            .timeout(Duration::from_secs(60))
            .send()
            .await
            .map_err(|e| transport_failure(&url, &e.to_string()))?;
        if !response.status().is_success() {
            return Err(self.failure(response, &url).await);
        }
        let payload: J = response
            .json()
            .await
            .map_err(|e| transport_failure(&url, &format!("unreadable response: {e}")))?;
        let rows = payload.get("data").and_then(|d| d.as_array()).cloned().unwrap_or_default();
        let mut vectors = Vec::with_capacity(rows.len());
        for row in rows {
            let vector = row
                .get("embedding")
                .and_then(|e| e.as_array())
                .map(|values| {
                    values.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect::<Vec<f32>>()
                })
                .unwrap_or_default();
            vectors.push(vector);
        }
        Ok(vectors)
    }

    /// `POST /v1/rerank` (Cohere/Jina shape, which llama-server serves).
    pub async fn rerank(&self, query: &str, documents: &[String]) -> Result<Vec<RerankScore>, ModelFailure> {
        let url = self.url("rerank");
        let body = json!({"model": self.model, "query": query, "documents": documents});
        let response = self
            .request(reqwest::Method::POST, &url)
            .json(&body)
            .timeout(Duration::from_secs(120))
            .send()
            .await
            .map_err(|e| transport_failure(&url, &e.to_string()))?;
        if !response.status().is_success() {
            return Err(self.failure(response, &url).await);
        }
        let payload: J = response
            .json()
            .await
            .map_err(|e| transport_failure(&url, &format!("unreadable response: {e}")))?;
        let rows = payload.get("results").and_then(|r| r.as_array()).cloned().unwrap_or_default();
        let mut scores: Vec<RerankScore> = rows
            .iter()
            .filter_map(|row| {
                let index = row.get("index")?.as_u64()? as usize;
                let score = row
                    .get("relevance_score")
                    .or_else(|| row.get("score"))
                    .and_then(|s| s.as_f64())
                    .unwrap_or(0.0);
                Some(RerankScore { index, score: score as f32 })
            })
            .collect();
        scores.sort_by_key(|s| s.index);
        Ok(scores)
    }

    /// A causal reranker's score for one document, read from the model's
    /// own log-probabilities (a Qwen3 reranker without a classification
    /// head, §10.3).
    ///
    /// The prompt asks a yes/no question and the answer is never sampled:
    /// the score is `P(yes) / (P(yes) + P(no))`, read from the top
    /// log-probabilities of the first generated token. Sampling would make
    /// the order of a search depend on a seed.
    pub async fn rerank_logprob(
        &self,
        query: &str,
        documents: &[String],
    ) -> Result<Vec<RerankScore>, ModelFailure> {
        let url = self.url("completions");
        let mut scores = Vec::with_capacity(documents.len());
        for (index, document) in documents.iter().enumerate() {
            let prompt = rerank_prompt(query, document);
            let body = json!({
                "model": self.model,
                "prompt": prompt,
                "max_tokens": 1,
                "temperature": 0.0,
                // `/completions` takes the legacy integer form; `true` plus
                // `top_logprobs` returns only the sampled token there.
                "logprobs": 20,
                "stream": false,
            });
            let response = self
                .request(reqwest::Method::POST, &url)
                .json(&body)
                .timeout(Duration::from_secs(120))
                .send()
                .await
                .map_err(|e| transport_failure(&url, &e.to_string()))?;
            if !response.status().is_success() {
                return Err(self.failure(response, &url).await);
            }
            let payload: J = response
                .json()
                .await
                .map_err(|e| transport_failure(&url, &format!("unreadable response: {e}")))?;
            scores.push(RerankScore { index, score: score_from_logprobs(&payload) });
        }
        Ok(scores)
    }

    /// `POST /v1/systemone`: a typed decision, not a chat turn.
    pub async fn systemone(&self, state: &J, questions: &J) -> Result<DecisionResponse, ModelFailure> {
        let url = self.url("systemone");
        let body = json!({"model": self.model, "state": state, "questions": questions});
        let response = self
            .request(reqwest::Method::POST, &url)
            .json(&body)
            .timeout(Duration::from_secs(60))
            .send()
            .await
            .map_err(|e| transport_failure(&url, &e.to_string()))?;
        if !response.status().is_success() {
            return Err(self.failure(response, &url).await);
        }
        let payload: J = response
            .json()
            .await
            .map_err(|e| transport_failure(&url, &format!("unreadable response: {e}")))?;
        Ok(DecisionResponse {
            answers: payload.get("answers").cloned().unwrap_or(J::Null),
            usage: payload.get("usage").cloned().unwrap_or(J::Null),
        })
    }

    /// llama-server's `POST /tokenize`: `{content, add_special}` in,
    /// `{tokens}` out. Exact, when the server has it.
    pub async fn tokenize_exact(&self, text: &str) -> Result<Vec<u32>, ModelFailure> {
        let url = self.root_url("tokenize");
        let body = json!({"content": text, "add_special": false});
        let response = self
            .request(reqwest::Method::POST, &url)
            .json(&body)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| transport_failure(&url, &e.to_string()))?;
        if !response.status().is_success() {
            return Err(self.failure(response, &url).await);
        }
        let payload: J = response
            .json()
            .await
            .map_err(|e| transport_failure(&url, &format!("unreadable response: {e}")))?;
        Ok(payload
            .get("tokens")
            .and_then(|t| t.as_array())
            .map(|tokens| tokens.iter().filter_map(|t| t.as_u64()).map(|t| t as u32).collect())
            .unwrap_or_default())
    }

    /// `GET /health`: whether a llama-server is up and its model loaded.
    pub async fn health(&self) -> bool {
        let url = self.root_url("health");
        match self.request(reqwest::Method::GET, &url).timeout(Duration::from_secs(2)).send().await {
            Ok(response) => response.status().is_success(),
            Err(_) => false,
        }
    }

    /// `GET /props`: what the running server says about itself (the context
    /// window it was started with, the model's chat template).
    pub async fn props(&self) -> Result<J, ModelFailure> {
        let url = self.root_url("props");
        let response = self
            .request(reqwest::Method::GET, &url)
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .map_err(|e| transport_failure(&url, &e.to_string()))?;
        if !response.status().is_success() {
            return Err(self.failure(response, &url).await);
        }
        response.json().await.map_err(|e| transport_failure(&url, &format!("unreadable response: {e}")))
    }

    /// `GET /slots`: which slots exist and which are busy (D47 affinity).
    pub async fn slots(&self) -> Result<Vec<SlotInfo>, ModelFailure> {
        let url = self.root_url("slots");
        let response = self
            .request(reqwest::Method::GET, &url)
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .map_err(|e| transport_failure(&url, &e.to_string()))?;
        if !response.status().is_success() {
            return Err(self.failure(response, &url).await);
        }
        let payload: J = response
            .json()
            .await
            .map_err(|e| transport_failure(&url, &format!("unreadable response: {e}")))?;
        let rows = payload.as_array().cloned().unwrap_or_default();
        Ok(rows
            .iter()
            .filter_map(|row| {
                Some(SlotInfo {
                    id: row.get("id")?.as_u64()? as u32,
                    n_ctx: row.get("n_ctx").and_then(|v| v.as_u64()),
                    is_processing: row.get("is_processing").and_then(|v| v.as_bool()).unwrap_or(false),
                })
            })
            .collect())
    }

    /// The body a chat request turns into, for a test to compare and for a
    /// backend that wants the same request without the stream.
    pub fn body(&self, req: &ChatRequest, stream: bool) -> J {
        let mut body = serde_json::Map::new();
        body.insert("model".into(), json!(if req.model.is_empty() { &self.model } else { &req.model }));
        body.insert("messages".into(), json!(messages_json(&req.messages)));
        body.insert("stream".into(), json!(stream));
        for (key, value) in &req.gen {
            if !value.is_null() {
                body.insert(key.clone(), value.clone());
            }
        }
        if !req.tools.is_empty() {
            body.insert("tools".into(), json!(req.tool_payload()));
            body.insert(
                "tool_choice".into(),
                match req.tool_choice.as_deref() {
                    Some(name) => json!({"type": "function", "function": {"name": name}}),
                    None => json!("auto"),
                },
            );
        }
        J::Object(body)
    }
}

/// A history as `chat/completions` rows.
///
/// A `tool` row takes text only in this shape, so the pictures tools answered
/// with follow in one user row — after the last answer of the batch, because
/// every call must be answered before anybody else speaks.
fn messages_json(messages: &[crate::client::WireMessage]) -> Vec<J> {
    let mut rows = Vec::with_capacity(messages.len());
    let mut waiting: Vec<J> = Vec::new();
    for message in messages {
        let tool = message.role == "tool";
        if !tool && !waiting.is_empty() {
            rows.push(pictures_row(std::mem::take(&mut waiting)));
        }
        rows.push(message_json(message));
        if tool {
            waiting.extend(message.images.iter().map(image_part));
        }
    }
    if !waiting.is_empty() {
        rows.push(pictures_row(waiting));
    }
    rows
}

fn image_part(image: &crate::client::WireImage) -> J {
    json!({"type": "image_url", "image_url": {"url": image.data_url()}})
}

fn pictures_row(images: Vec<J>) -> J {
    let mut parts = vec![json!({"type": "text", "text": "The pictures from the tool results above:"})];
    parts.extend(images);
    json!({"role": "user", "content": parts})
}

fn message_json(m: &crate::client::WireMessage) -> J {
    let mut row = serde_json::Map::new();
    row.insert("role".into(), json!(m.role));
    if m.images.is_empty() || m.role == "tool" {
        row.insert("content".into(), json!(m.content));
    } else {
        let mut parts = vec![json!({"type": "text", "text": m.content})];
        parts.extend(m.images.iter().map(image_part));
        row.insert("content".into(), json!(parts));
    }
    if !m.tool_calls.is_empty() {
        let calls: Vec<J> = m
            .tool_calls
            .iter()
            .map(|c| {
                json!({
                    "id": c.call_id,
                    "type": "function",
                    "function": {
                        "name": c.tool_name,
                        "arguments": serde_json::to_string(&c.tool_args).unwrap_or_else(|_| "{}".into()),
                    }
                })
            })
            .collect();
        row.insert("tool_calls".into(), json!(calls));
    }
    if let Some(id) = &m.tool_call_id {
        row.insert("tool_call_id".into(), json!(id));
    }
    if let Some(name) = &m.name {
        row.insert("name".into(), json!(name));
    }
    J::Object(row)
}

/// The question a causal reranker answers, in the shape Qwen3 expects.
pub fn rerank_prompt(query: &str, document: &str) -> String {
    format!(
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query \
provided. Note that the answer must be exactly \"yes\" or \"no\".<|im_end|>\n\
<|im_start|>user\n<Query>: {query}\n<Document>: {document}<|im_end|>\n\
<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
}

/// The first token's top log-probabilities as `(token, logprob)` pairs.
///
/// llama-server answers `/completions` in the chat shape
/// (`logprobs.content[0].top_logprobs` = `[{token, logprob}]`); OpenAI's
/// legacy shape is `logprobs.top_logprobs[0]` = `{token: logprob}`. Both
/// are read.
fn first_token_top(payload: &J) -> Vec<(String, f64)> {
    let Some(logprobs) = payload.get("choices").and_then(|c| c.get(0)).and_then(|c| c.get("logprobs")) else {
        return Vec::new();
    };
    if let Some(rows) = logprobs
        .get("content")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("top_logprobs"))
        .and_then(|t| t.as_array())
    {
        return rows
            .iter()
            .filter_map(|row| Some((row.get("token")?.as_str()?.to_string(), row.get("logprob")?.as_f64()?)))
            .collect();
    }
    logprobs
        .get("top_logprobs")
        .and_then(|t| t.get(0))
        .and_then(|t| t.as_object())
        .map(|top| top.iter().filter_map(|(token, value)| Some((token.clone(), value.as_f64()?))).collect())
        .unwrap_or_default()
}

/// `P(yes) / (P(yes) + P(no))` from a `/completions` response's first
/// token's top log-probabilities. Case and spacing variants (`yes`, ` Yes`)
/// add up. A side the top list did not offer is bounded by the smallest
/// probability it did offer. 0.5 when neither was offered: an answer this
/// endpoint could not give must not become a confident score.
pub fn score_from_logprobs(payload: &J) -> f32 {
    let top = first_token_top(payload);
    let mut p_yes = 0.0f64;
    let mut p_no = 0.0f64;
    let mut floor = f64::INFINITY;
    for (token, logprob) in &top {
        let p = logprob.exp();
        floor = floor.min(p);
        match token.trim().to_lowercase().as_str() {
            "yes" => p_yes += p,
            "no" => p_no += p,
            _ => {}
        }
    }
    if p_yes == 0.0 && p_no == 0.0 {
        return 0.5;
    }
    if p_yes == 0.0 {
        p_yes = floor;
    }
    if p_no == 0.0 {
        p_no = floor;
    }
    (p_yes / (p_yes + p_no)) as f32
}

#[async_trait]
impl ChatClient for OpenAiCompat {
    fn label(&self) -> String {
        crate::client::model_label(self.spec.provider().key, &self.model)
    }

    fn base_url(&self) -> &str {
        self.spec.base_url.as_str()
    }

    fn capabilities(&self) -> &Capabilities {
        &self.caps
    }

    fn headers(&self) -> BTreeMap<String, String> {
        self.headers.clone()
    }

    fn stream(
        &self,
        req: ChatRequest,
        cancel: CancelToken,
    ) -> BoxStream<'static, Result<ModelDelta, ModelError>> {
        let url = self.url("chat/completions");
        let body = self.body(&req, true);
        let mut request = self.request(reqwest::Method::POST, &url).json(&body);
        let session_header = self.spec.session_header();
        if !session_header.is_empty() {
            if let Some(session) = req.session_id.as_deref().filter(|s| !s.is_empty()) {
                request = request.header(session_header, session);
            }
        }
        stream::once(async move {
            // The send itself is raced: a server that accepts the connection
            // and then says nothing has no body to cancel, only a future.
            let waiting = cancel.clone();
            let sent = tokio::select! {
                biased;
                _ = waiting.cancelled() => None,
                sent = request.send() => Some(sent),
            };
            let Some(sent) = sent else { return stopped_once() };
            let response = match sent {
                Ok(response) => response,
                Err(e) => {
                    let failure = transport_failure(&url, &e.to_string());
                    return once_error(failure.message());
                }
            };
            if !response.status().is_success() {
                let status = response.status().as_u16();
                let retry_after = response
                    .headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok())
                    .map(|v| v.to_string());
                let body = response.text().await.unwrap_or_default();
                let failure = crate::errors::http_failure(&url, status, &body, retry_after.as_deref());
                return once_error(failure.message());
            }
            openai_sse_at(response, cancel, url.clone())
        })
        .flatten()
        .boxed()
    }

    async fn tokenize(&self, text: &str) -> Result<u32, ModelError> {
        match self.tokenize_exact(text).await {
            Ok(tokens) => Ok(tokens.len().max(1) as u32),
            Err(_) => Ok(crate::client::estimate_tokens(text)),
        }
    }
}

fn once_error(message: String) -> BoxStream<'static, Result<ModelDelta, ModelError>> {
    stream::once(async move { Err(ModelError(message)) }).boxed()
}

/// A stream that ends immediately: a cancel that arrives before the first
/// byte, as the caller sees it.
fn stopped_once() -> BoxStream<'static, Result<ModelDelta, ModelError>> {
    stream::once(async move { Ok(ModelDelta::Done { finish_reason: Some("stopped".into()) }) }).boxed()
}

/// Parse an SSE chat-completion stream into normalised deltas.
///
/// The state machine is a queue because one SSE event can carry text, two
/// tool-call fragments and the finish reason at once, and the caller wants
/// them one at a time.
///
/// Every wait is raced against `cancel` and an idle watchdog, because
/// `events.next()` is the whole wait and a silent server never completes
/// it: cancellation would otherwise only be seen at the next token.
fn openai_sse_at(
    response: reqwest::Response,
    cancel: CancelToken,
    endpoint: String,
) -> BoxStream<'static, Result<ModelDelta, ModelError>> {
    openai_sse_with_idle(response, cancel, endpoint, STREAM_IDLE_TIMEOUT)
}

fn openai_sse_with_idle(
    response: reqwest::Response,
    cancel: CancelToken,
    endpoint: String,
    idle: Duration,
) -> BoxStream<'static, Result<ModelDelta, ModelError>> {
    let watch = Idle::new(idle);
    // Bytes are pulled only while the reader waits, so a chunk the SSE parser
    // swallows (a `: keep-alive` comment some gateways send through a long
    // prefill) still says the server is alive (G20 keeps both halves).
    let touched = watch.clone();
    let events = response.bytes_stream().inspect(move |_| touched.touch()).eventsource();
    let state = (events, VecDeque::new(), cancel, watch, false, endpoint);
    stream::unfold(state, |(mut events, mut queue, cancel, watch, mut done, endpoint)| async move {
        loop {
            if let Some(delta) = queue.pop_front() {
                return Some((Ok(delta), (events, queue, cancel, watch, done, endpoint)));
            }
            if done {
                return None;
            }
            if cancel.is_cancelled() {
                return Some((
                    Ok(ModelDelta::Done { finish_reason: Some("stopped".into()) }),
                    (events, queue, cancel, watch, true, endpoint),
                ));
            }
            // The stream is polled before the watchdog: see [`crate::streams`]
            // for why a reader that paused is not a silent server (G20).
            let next = match crate::streams::next_or_idle(&mut events, &cancel, &watch).await {
                crate::streams::Polled::Item(item) => Some(item),
                crate::streams::Polled::Cancelled | crate::streams::Polled::Idle => None,
            };
            let Some(event) = next else {
                // A cancel or a silence, and a cancel wins the tie. Either
                // way the stream ends and the response is dropped with it,
                // which closes the connection.
                let delta = if cancel.is_cancelled() {
                    Ok(ModelDelta::Done { finish_reason: Some("stopped".into()) })
                } else {
                    let failure = idle_failure(&endpoint, &watch);
                    Err(ModelError(failure.message()))
                };
                return Some((delta, (events, queue, cancel, watch, true, endpoint)));
            };
            match event {
                None => {
                    // A stream that ended without a finish reason is a
                    // truncation (D43); the engine reads the None.
                    return Some((
                        Ok(ModelDelta::Done { finish_reason: None }),
                        (events, queue, cancel, watch, true, endpoint),
                    ));
                }
                Some(Err(error)) => {
                    let failure = crate::errors::stream_failure(
                        &endpoint,
                        &format!("the response stream stopped mid-answer: {error}"),
                    );
                    return Some((
                        Err(ModelError(failure.message())),
                        (events, queue, cancel, watch, true, endpoint),
                    ));
                }
                Some(Ok(event)) => {
                    let data = event.data.trim().to_string();
                    if data.is_empty() {
                        continue;
                    }
                    if data == "[DONE]" {
                        done = true;
                        continue;
                    }
                    match serde_json::from_str::<J>(&data) {
                        Err(_) => continue,
                        Ok(chunk) => {
                            if let Some(error) = chunk.get("error") {
                                let text = crate::errors::detail_of(&error.to_string());
                                return Some((
                                    Err(ModelError(format!("the model server reported: {text}"))),
                                    (events, queue, cancel, watch, true, endpoint),
                                ));
                            }
                            queue.extend(chunk_deltas(&chunk));
                        }
                    }
                }
            }
        }
    })
    .boxed()
}

/// One `chat.completion.chunk` as the deltas it carries.
pub fn chunk_deltas(chunk: &J) -> Vec<ModelDelta> {
    let mut out = Vec::new();
    let choice = chunk.get("choices").and_then(|c| c.get(0));
    if let Some(delta) = choice.and_then(|c| c.get("delta")) {
        if let Some(text) = delta.get("content").and_then(|t| t.as_str()) {
            if !text.is_empty() {
                out.push(ModelDelta::Text(text.to_string()));
            }
        }
        if let Some(calls) = delta.get("tool_calls").and_then(|c| c.as_array()) {
            for call in calls {
                let index = call.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as u32;
                let id = call.get("id").and_then(|i| i.as_str()).map(|s| s.to_string());
                let function = call.get("function");
                let name = function
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    .filter(|n| !n.is_empty())
                    .map(|s| s.to_string());
                let args = function
                    .and_then(|f| f.get("arguments"))
                    .and_then(|a| a.as_str())
                    .filter(|a| !a.is_empty())
                    .map(|s| s.to_string());
                if id.is_some() || name.is_some() || args.is_some() {
                    out.push(ModelDelta::ToolCall { index, id, name_part: name, args_part: args });
                }
            }
        }
    }
    if let Some(reason) = choice.and_then(|c| c.get("finish_reason")).and_then(|r| r.as_str()) {
        out.push(ModelDelta::Done { finish_reason: Some(reason.to_string()) });
    }
    if let Some(usage) = chunk.get("usage").filter(|u| !u.is_null()) {
        let cached = usage
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .or_else(|| usage.get("tokens_cached"))
            .and_then(|c| c.as_u64());
        out.push(ModelDelta::Usage {
            input_tokens: usage.get("prompt_tokens").and_then(|p| p.as_u64()),
            output_tokens: usage.get("completion_tokens").and_then(|c| c.as_u64()),
            cached_tokens: cached,
        });
    } else if let Some(timings) = chunk.get("timings").filter(|t| !t.is_null()) {
        out.push(ModelDelta::Usage {
            input_tokens: timings.get("prompt_n").and_then(|p| p.as_u64()),
            output_tokens: timings.get("predicted_n").and_then(|p| p.as_u64()),
            cached_tokens: timings.get("cache_n").and_then(|c| c.as_u64()),
        });
    }
    out
}

/// Whether this client can serve decisions and embeddings: llama-server
/// does, a plain OpenAI-compatible gateway does not.
pub fn llama_capabilities(context_length: Option<u64>) -> Capabilities {
    Capabilities {
        tools: ToolSupport::Native,
        tokenizer: Tokenizer::Exact,
        embeddings: true,
        rerank: true,
        systemone: true,
        context_length,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_stream_that_goes_silent_ends_as_a_transient_no_data_failure() {
        // A server that sends its headers and then nothing: the idle
        // watchdog is the only thing that can end this, because there is no
        // next event to check the cancel token against. The limit is 150 ms
        // here so the test does not wait the real five minutes.
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let Ok((mut socket, _)) = listener.accept().await else { return };
            let mut head = [0u8; 2048];
            let _ = socket.read(&mut head).await;
            let _ = socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n").await;
            let _ = socket.flush().await;
            tokio::time::sleep(Duration::from_secs(5)).await;
        });
        let response = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .body("{}")
            .send()
            .await
            .unwrap();
        let mut stream = openai_sse_with_idle(
            response,
            CancelToken::new(),
            format!("http://127.0.0.1:{port}/v1/chat/completions"),
            Duration::from_millis(150),
        );
        let started = std::time::Instant::now();
        let item = stream.next().await.expect("the idle watchdog must end the stream");
        let message = match item {
            Err(ModelError(message)) => message,
            Ok(delta) => panic!("silence must be a failure, not {delta:?}"),
        };
        assert!(message.contains("no data for 0.15 s"), "{message}");
        assert!(started.elapsed() < Duration::from_secs(2), "took {:?}", started.elapsed());
        // Transient, so the loop retries rather than ending the round.
        assert!(silk_core::model_errors::classify_model_error(&message, false).is_retryable(), "{message}");
        // And the stream is over: the failure is the last item.
        assert!(stream.next().await.is_none());
        server.abort();
    }

    #[tokio::test]
    async fn a_slow_reader_gets_the_chunks_that_were_waiting_for_it() {
        // G20: the idle clock was touched only when a chunk was pulled, and
        // the watchdog was polled before `events.next()`, so a consumer busy
        // for longer than the limit -- with the answer already in the
        // connection -- was told "no data for 0.15 s" and the answer thrown
        // away as retryable.
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let Ok((mut socket, _)) = listener.accept().await else { return };
            let mut head = [0u8; 2048];
            let _ = socket.read(&mut head).await;
            let _ = socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n").await;
            for text in ["one", "two", "three"] {
                let frame = format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"{text}\"}}}}]}}\n\n");
                let _ = socket.write_all(frame.as_bytes()).await;
                let _ = socket.flush().await;
            }
            let _ = socket
                .write_all(
                    b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
                )
                .await;
            let _ = socket.flush().await;
            tokio::time::sleep(Duration::from_secs(5)).await;
        });
        let response = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .body("{}")
            .send()
            .await
            .unwrap();
        let mut stream = openai_sse_with_idle(
            response,
            CancelToken::new(),
            format!("http://127.0.0.1:{port}/v1/chat/completions"),
            Duration::from_millis(150),
        );
        // The reader is busy for longer than the limit while the answer sits in
        // the connection, unread.
        tokio::time::sleep(Duration::from_millis(400)).await;
        let mut deltas = Vec::new();
        while let Some(item) = stream.next().await {
            match item {
                Ok(delta) => deltas.push(delta),
                Err(error) => panic!("a slow reader is not a silent server: {}", error.0),
            }
        }
        assert_eq!(
            deltas,
            vec![
                ModelDelta::Text("one".into()),
                ModelDelta::Text("two".into()),
                ModelDelta::Text("three".into()),
                ModelDelta::Done { finish_reason: Some("stop".into()) },
            ]
        );
        server.abort();
    }

    #[tokio::test]
    async fn a_stream_that_goes_silent_while_polled_still_ends_as_no_data() {
        // The other half of G20: a server that stops talking mid-answer is
        // still a failure. The reader was polling and got nothing, so the
        // watchdog -- not a slow reader -- is what ended this.
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let Ok((mut socket, _)) = listener.accept().await else { return };
            let mut head = [0u8; 2048];
            let _ = socket.read(&mut head).await;
            let _ = socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n").await;
            let _ = socket.write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"one\"}}]}\n\n").await;
            let _ = socket.flush().await;
            tokio::time::sleep(Duration::from_secs(5)).await;
        });
        let response = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .body("{}")
            .send()
            .await
            .unwrap();
        let mut stream = openai_sse_with_idle(
            response,
            CancelToken::new(),
            format!("http://127.0.0.1:{port}/v1/chat/completions"),
            Duration::from_millis(150),
        );
        assert_eq!(stream.next().await, Some(Ok(ModelDelta::Text("one".into()))));
        let started = std::time::Instant::now();
        let item = stream.next().await.expect("the idle watchdog must end the stream");
        let message = match item {
            Err(ModelError(message)) => message,
            Ok(delta) => panic!("silence must be a failure, not {delta:?}"),
        };
        assert!(message.contains("no data for 0.15 s"), "{message}");
        assert!(started.elapsed() < Duration::from_secs(2), "took {:?}", started.elapsed());
        assert!(stream.next().await.is_none(), "the failure is the last item");
        server.abort();
    }

    #[tokio::test]
    async fn keep_alive_comments_keep_a_quiet_stream_alive() {
        // A gateway that sends `: keep-alive` comments through a long prefill
        // is not silent, though the SSE parser yields no event for them. The
        // byte stream's touch is what says so; without it this stream would
        // end as "no data" after 150 ms.
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let Ok((mut socket, _)) = listener.accept().await else { return };
            let mut head = [0u8; 2048];
            let _ = socket.read(&mut head).await;
            let _ = socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n").await;
            for _ in 0..8 {
                let _ = socket.write_all(b": keep-alive\n\n").await;
                let _ = socket.flush().await;
                tokio::time::sleep(Duration::from_millis(60)).await;
            }
            let _ = socket.write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"late\"}}]}\n\n").await;
            let _ = socket.write_all(b"data: [DONE]\n\n").await;
            let _ = socket.flush().await;
        });
        let response = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .body("{}")
            .send()
            .await
            .unwrap();
        let mut stream = openai_sse_with_idle(
            response,
            CancelToken::new(),
            format!("http://127.0.0.1:{port}/v1/chat/completions"),
            Duration::from_millis(150),
        );
        // 8 x 60 ms of comments is well past the 150 ms limit.
        assert_eq!(stream.next().await, Some(Ok(ModelDelta::Text("late".into()))));
        server.abort();
    }

    #[test]
    fn a_text_delta_comes_out_of_the_chunk() {
        let chunk = json!({"choices": [{"delta": {"content": "Hel"}}]});
        assert_eq!(chunk_deltas(&chunk), vec![ModelDelta::Text("Hel".into())]);
    }

    #[test]
    fn a_tool_call_fragment_keeps_its_index_and_parts() {
        let chunk = json!({"choices": [{"delta": {"tool_calls": [
            {"index": 1, "id": "call_a", "function": {"name": "read_file", "arguments": "{\"pa"}}
        ]}}]});
        assert_eq!(
            chunk_deltas(&chunk),
            vec![ModelDelta::ToolCall {
                index: 1,
                id: Some("call_a".into()),
                name_part: Some("read_file".into()),
                args_part: Some("{\"pa".into()),
            }]
        );
    }

    #[test]
    fn an_empty_fragment_is_not_a_delta() {
        let chunk = json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {}}]}}]});
        assert!(chunk_deltas(&chunk).is_empty());
    }

    #[test]
    fn a_finish_reason_and_usage_close_the_stream() {
        let chunk = json!({
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3,
                      "prompt_tokens_details": {"cached_tokens": 4}}
        });
        let deltas = chunk_deltas(&chunk);
        assert_eq!(deltas[0], ModelDelta::Done { finish_reason: Some("stop".into()) });
        assert_eq!(
            deltas[1],
            ModelDelta::Usage { input_tokens: Some(12), output_tokens: Some(3), cached_tokens: Some(4) }
        );
    }

    #[test]
    fn llama_cpp_timings_are_read_as_usage() {
        let chunk = json!({"timings": {"prompt_n": 20, "predicted_n": 5, "cache_n": 8}});
        assert_eq!(
            chunk_deltas(&chunk),
            vec![ModelDelta::Usage {
                input_tokens: Some(20),
                output_tokens: Some(5),
                cached_tokens: Some(8)
            }]
        );
    }

    #[test]
    fn the_body_carries_the_generation_parameters_and_tools() {
        let client = OpenAiCompat::local(reqwest::Client::new(), "http://127.0.0.1:1/v1", "m");
        let mut gen = serde_json::Map::new();
        gen.insert("temperature".into(), json!(0.2));
        gen.insert("max_tokens".into(), json!(64));
        let req = ChatRequest {
            model: String::new(),
            messages: vec![crate::client::WireMessage::new("user", "hi")],
            gen,
            tools: vec![silk_core::tools::ToolSchema {
                name: "read_file".into(),
                description: "read".into(),
                parameters: json!({"type": "object", "properties": {}}),
            }],
            tool_choice: Some("read_file".into()),
            session_id: None,
        };
        let body = client.body(&req, true);
        assert_eq!(body["model"], "m");
        assert_eq!(body["stream"], true);
        assert_eq!(body["temperature"], 0.2);
        assert_eq!(body["tool_choice"]["function"]["name"], "read_file");
        assert_eq!(body["messages"][0]["content"], "hi");
    }

    #[test]
    fn a_yes_no_logprob_pair_becomes_a_score() {
        let payload = json!({"choices": [{"logprobs": {"top_logprobs": [
            {" yes": -0.2, " no": -2.0}
        ]}}]});
        let score = score_from_logprobs(&payload);
        assert!(score > 0.8 && score < 0.9, "score was {score}");
        // Nothing offered is the coin flip, not a confident zero.
        assert_eq!(score_from_logprobs(&json!({"choices": [{}]})), 0.5);
    }

    #[test]
    fn llama_servers_content_shape_is_read_and_case_variants_add_up() {
        // llama-server b12870's `/v1/completions` answer with `logprobs: 20`.
        let payload = json!({"choices": [{"logprobs": {"content": [{"token": "yes", "top_logprobs": [
            {"token": "yes", "logprob": -0.394},
            {"token": "no", "logprob": -1.225},
            {"token": "Yes", "logprob": -5.77},
            {"token": "<think>", "logprob": -4.09}
        ]}]}}]});
        let score = score_from_logprobs(&payload);
        // A later "Yes" must not overwrite "yes": both count.
        assert!(score > 0.69 && score < 0.71, "score was {score}");
        // One side missing: bounded by the smallest offered probability.
        let only_no = json!({"choices": [{"logprobs": {"content": [{"top_logprobs": [
            {"token": "no", "logprob": -0.02}, {"token": "The", "logprob": -5.5}
        ]}]}}]});
        assert!(score_from_logprobs(&only_no) < 0.01);
    }

    #[test]
    fn the_rerank_prompt_names_the_query_and_the_document() {
        let prompt = rerank_prompt("q1", "d1");
        assert!(prompt.contains("<Query>: q1"));
        assert!(prompt.contains("<Document>: d1"));
        // Qwen3-Reranker's template closes an empty think block, so a
        // thinking model's first token is the answer, not `<think>`.
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }
}
