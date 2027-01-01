// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The native clients: Anthropic, Gemini and Ollama (SILK_RUST_PLAN §10.1).
//!
//! These three do not speak the OpenAI chat API, so each gets its own
//! envelope and its own parser. What they share is the contract: one
//! normalised [`ModelDelta`] stream, so the engine above never learns which
//! backend it is talking to.
//!
//! * **Anthropic** (`POST /messages`, native SSE events): `content_block_delta`
//!   text and `input_json_delta` tool arguments, `message_delta`'s stop
//!   reason, and prompt caching as `cache_control` on the system block —
//!   which is why `cached_tokens` is read from
//!   `cache_read_input_tokens` rather than guessed.
//! * **Gemini** (`streamGenerateContent?alt=sse`): `parts` carry text and
//!   `functionCall` as whole objects, so there are no argument fragments to
//!   join; the key travels as the `x-goog-api-key` header, never in the
//!   URL — a URL lands in status lines and logs, a header does not.
//! * **Ollama** (`POST /api/chat`, NDJSON): one JSON object per line, with
//!   whole tool calls and the counts on the `done` line.
//!
//! All three keep the request in their own shape and hand the caller only
//! deltas. Tool names and arguments are ordinary JSON on the way in; the
//! fence/native decision was made above, in the engine.
//!
//! Every stream here is read through one loop that races three things: the
//! next frame, `CancelToken::cancelled` and an idle watchdog. A server that
//! sends headers and then goes quiet — a long prefill, a stalled proxy —
//! would otherwise hold a cancelled request open until the response
//! timeout, because "drop the stream" only happens once the caller touches
//! it again. The wire shape is the only thing a provider brings to that loop
//! ([`Framing`]: SSE events or NDJSON lines) and its decoder the only thing it
//! brings to a frame; the loop itself is written once.

use std::collections::{BTreeMap, VecDeque};
use std::time::Duration;

use async_trait::async_trait;
use eventsource_stream::Eventsource;
use futures::stream::{self, BoxStream, StreamExt};
use serde_json::{json, Value as J};
use silk_core::engine::{CancelToken, ModelError};
use silk_core::secrets::SecretResolver;

use crate::client::{
    Capabilities, ChatClient, ChatRequest, ModelDelta, Tokenizer, ToolSupport, WireImage, WireMessage,
};
use crate::endpoint::EndpointSpec;
use crate::errors::{
    http_failure, idle_failure, stream_failure, transport_failure, Idle, STREAM_IDLE_TIMEOUT,
};

/// Shared request plumbing: headers, JSON body, and a failure that names
/// the endpoint.
#[derive(Clone)]
struct Http {
    http: reqwest::Client,
    spec: EndpointSpec,
    headers: BTreeMap<String, String>,
}

impl Http {
    /// A POST carrying the endpoint's headers and `body`, bounded by the
    /// request timeout every provider stream shares: a server that takes the
    /// connection and then stalls is ended by one or the other.
    fn post(&self, url: &str, body: &J) -> reqwest::RequestBuilder {
        let mut request = self.http.post(url).timeout(Duration::from_secs(600)).json(body);
        for (name, value) in &self.headers {
            request = request.header(name, value);
        }
        request
    }
}

#[derive(Clone)]
pub struct Anthropic {
    http: Http,
    model: String,
    caps: Capabilities,
    max_tokens: u32,
}

impl Anthropic {
    pub fn new(
        http: reqwest::Client,
        spec: EndpointSpec,
        model: impl Into<String>,
        secrets: &dyn SecretResolver,
    ) -> Result<Self, String> {
        let headers = spec.headers(secrets)?;
        let mut caps = Capabilities {
            tools: ToolSupport::Native,
            vision: true,
            json_schema: true,
            tokenizer: Tokenizer::Estimate,
            context_length: None,
            ..Default::default()
        };
        caps.reasoning = true;
        Ok(Anthropic { http: Http { http, spec, headers }, model: model.into(), caps, max_tokens: 4096 })
    }

    pub fn with_context_window(mut self, context_length: Option<u64>) -> Self {
        self.caps.context_length = context_length;
        self
    }

    /// The body a request turns into. Split out so a test can look at it
    /// without a server: the message shape is where Anthropic differs most.
    pub fn body(&self, req: &ChatRequest) -> J {
        let mut system: Option<J> = None;
        let mut messages: Vec<J> = Vec::new();
        for message in &req.messages {
            match message.role.as_str() {
                "system" => {
                    // Prompt caching is a `cache_control` on the system
                    // block, and it is the cheapest win on a long system
                    // prompt (D88's cached rate).
                    system = Some(json!([{
                        "type": "text",
                        "text": message.content,
                        "cache_control": {"type": "ephemeral"}
                    }]));
                }
                "tool" => messages.push(json!({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": message.tool_call_id.clone().unwrap_or_default(),
                        "content": anthropic_content(message),
                    }]
                })),
                "assistant" => {
                    let mut content: Vec<J> = Vec::new();
                    if !message.content.is_empty() {
                        content.push(json!({"type": "text", "text": message.content}));
                    }
                    for call in &message.tool_calls {
                        content.push(json!({
                            "type": "tool_use",
                            "id": call.call_id,
                            "name": call.tool_name,
                            "input": call.tool_args,
                        }));
                    }
                    if content.is_empty() {
                        content.push(json!({"type": "text", "text": ""}));
                    }
                    messages.push(json!({"role": "assistant", "content": content}));
                }
                _ => messages.push(json!({
                    "role": "user",
                    "content": anthropic_blocks(message),
                })),
            }
        }
        let mut body = serde_json::Map::new();
        body.insert("model".into(), json!(if req.model.is_empty() { &self.model } else { &req.model }));
        body.insert("messages".into(), json!(messages));
        body.insert("stream".into(), json!(true));
        body.insert("max_tokens".into(), json!(self.max_tokens));
        if let Some(system) = system {
            body.insert("system".into(), system);
        }
        for (key, value) in &req.gen {
            match key.as_str() {
                "max_tokens" => {
                    body.insert("max_tokens".into(), value.clone());
                }
                // Anthropic names them differently; anything it does not
                // know is dropped rather than refused.
                "stop" => {
                    body.insert("stop_sequences".into(), value.clone());
                }
                "temperature" | "top_p" | "top_k" | "metadata" => {
                    body.insert(key.clone(), value.clone());
                }
                _ => {}
            }
        }
        if !req.tools.is_empty() {
            let tools: Vec<J> = req
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "input_schema": crate::client::sanitize_parameters(&t.parameters),
                    })
                })
                .collect();
            body.insert("tools".into(), json!(tools));
            body.insert(
                "tool_choice".into(),
                match req.tool_choice.as_deref() {
                    Some(name) => json!({"type": "tool", "name": name}),
                    None => json!({"type": "auto"}),
                },
            );
        }
        J::Object(body)
    }
}

#[async_trait]
impl ChatClient for Anthropic {
    fn label(&self) -> String {
        crate::client::model_label("anthropic", &self.model)
    }

    fn base_url(&self) -> &str {
        &self.http.spec.base_url
    }

    fn capabilities(&self) -> &Capabilities {
        &self.caps
    }

    fn headers(&self) -> BTreeMap<String, String> {
        self.http.headers.clone()
    }

    fn stream(
        &self,
        req: ChatRequest,
        cancel: CancelToken,
    ) -> BoxStream<'static, Result<ModelDelta, ModelError>> {
        let url = format!("{}/messages", self.http.spec.url());
        let body = self.body(&req);
        sse_stream(self.http.post(&url, &body), url, cancel, Framing::Sse, anthropic_event)
    }
}

/// One Anthropic SSE event as the deltas it carries. An `error` event sets
/// `reported` instead: the caller turns that into a failed request.
pub fn anthropic_event(event: &str, data: &J, reported: &mut Option<String>) -> Vec<ModelDelta> {
    let event =
        if event.is_empty() { data.get("type").and_then(|t| t.as_str()).unwrap_or("") } else { event };
    match event {
        "message_start" => {
            let usage = data.get("message").and_then(|m| m.get("usage"));
            usage.map(usage_delta).into_iter().collect()
        }
        "content_block_start" => {
            let index = data.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as u32;
            let block = data.get("content_block");
            if block.and_then(|b| b.get("type")).and_then(|t| t.as_str()) == Some("tool_use") {
                return vec![ModelDelta::ToolCall {
                    index,
                    id: block.and_then(|b| b.get("id")).and_then(|i| i.as_str()).map(|s| s.to_string()),
                    name_part: block
                        .and_then(|b| b.get("name"))
                        .and_then(|n| n.as_str())
                        .map(|s| s.to_string()),
                    args_part: None,
                }];
            }
            Vec::new()
        }
        "content_block_delta" => {
            let index = data.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as u32;
            let delta = data.get("delta");
            match delta.and_then(|d| d.get("type")).and_then(|t| t.as_str()) {
                Some("text_delta") => delta
                    .and_then(|d| d.get("text"))
                    .and_then(|t| t.as_str())
                    .filter(|t| !t.is_empty())
                    .map(|t| vec![ModelDelta::Text(t.to_string())])
                    .unwrap_or_default(),
                Some("input_json_delta") => delta
                    .and_then(|d| d.get("partial_json"))
                    .and_then(|t| t.as_str())
                    .filter(|t| !t.is_empty())
                    .map(|t| {
                        vec![ModelDelta::ToolCall {
                            index,
                            id: None,
                            name_part: None,
                            args_part: Some(t.to_string()),
                        }]
                    })
                    .unwrap_or_default(),
                _ => Vec::new(),
            }
        }
        "message_delta" => {
            let mut out = Vec::new();
            if let Some(reason) =
                data.get("delta").and_then(|d| d.get("stop_reason")).and_then(|r| r.as_str())
            {
                out.push(ModelDelta::Done { finish_reason: Some(anthropic_reason(reason).into()) });
            }
            if let Some(usage) = data.get("usage") {
                out.push(usage_delta(usage));
            }
            out
        }
        "error" => {
            let message = data
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(|m| m.as_str())
                .unwrap_or("the Anthropic stream reported an error");
            *reported = Some(format!("the Anthropic stream reported: {message}"));
            Vec::new()
        }
        _ => Vec::new(),
    }
}

/// A turn's text and its pictures as Anthropic's blocks.
fn anthropic_blocks(message: &WireMessage) -> J {
    let mut blocks = vec![json!({"type": "text", "text": message.content})];
    blocks.extend(message.images.iter().map(|image| {
        json!({
            "type": "image",
            "source": {"type": "base64", "media_type": image.mime, "data": image.data},
        })
    }));
    J::Array(blocks)
}

/// A tool's answer: plain text, or blocks when it came with a picture.
fn anthropic_content(message: &WireMessage) -> J {
    if message.images.is_empty() {
        json!(message.content)
    } else {
        anthropic_blocks(message)
    }
}

fn anthropic_reason(reason: &str) -> &'static str {
    match reason {
        "end_turn" | "stop_sequence" => "stop",
        "tool_use" => "tool_calls",
        "max_tokens" => "length",
        _ => "stop",
    }
}

fn usage_delta(usage: &J) -> ModelDelta {
    ModelDelta::Usage {
        input_tokens: usage.get("input_tokens").and_then(|v| v.as_u64()),
        output_tokens: usage.get("output_tokens").and_then(|v| v.as_u64()),
        cached_tokens: usage
            .get("cache_read_input_tokens")
            .or_else(|| usage.get("cache_creation_input_tokens"))
            .and_then(|v| v.as_u64()),
    }
}

// -- Gemini -----------------------------------------------------------------

/// The `streamGenerateContent` client.
#[derive(Clone)]
pub struct Gemini {
    http: Http,
    model: String,
    caps: Capabilities,
    api_key: Option<String>,
}

impl Gemini {
    pub fn new(
        http: reqwest::Client,
        spec: EndpointSpec,
        model: impl Into<String>,
        secrets: &dyn SecretResolver,
    ) -> Result<Self, String> {
        let headers = spec.headers(secrets)?;
        let api_key = if spec.credential.trim().is_empty() {
            None
        } else {
            Some(
                secrets
                    .resolve(&spec.credential)
                    .ok_or_else(|| silk_core::secrets::missing_credential(&spec.credential))?,
            )
        };
        let caps = Capabilities {
            tools: ToolSupport::Native,
            vision: true,
            json_schema: true,
            tokenizer: Tokenizer::Estimate,
            ..Default::default()
        };
        Ok(Gemini { http: Http { http, spec, headers }, model: model.into(), caps, api_key })
    }

    pub fn with_context_window(mut self, context_length: Option<u64>) -> Self {
        self.caps.context_length = context_length;
        self
    }

    pub fn body(&self, req: &ChatRequest) -> J {
        let mut contents: Vec<J> = Vec::new();
        let mut system: Option<J> = None;
        for message in &req.messages {
            match message.role.as_str() {
                "system" => {
                    system = Some(json!({"parts": [{"text": message.content}]}));
                }
                "tool" => {
                    let mut parts = vec![json!({
                        "functionResponse": {
                            "name": message.name.clone().unwrap_or_default(),
                            "response": {"result": message.content},
                        }
                    })];
                    parts.extend(message.images.iter().map(gemini_image));
                    contents.push(json!({"role": "user", "parts": parts}));
                }
                "assistant" => {
                    let mut parts: Vec<J> = Vec::new();
                    if !message.content.is_empty() {
                        parts.push(json!({"text": message.content}));
                    }
                    for call in &message.tool_calls {
                        parts.push(json!({
                            "functionCall": {
                                "name": call.tool_name,
                                "args": call.tool_args,
                            }
                        }));
                    }
                    if parts.is_empty() {
                        parts.push(json!({"text": ""}));
                    }
                    contents.push(json!({"role": "model", "parts": parts}));
                }
                _ => {
                    let mut parts = vec![json!({"text": message.content})];
                    parts.extend(message.images.iter().map(gemini_image));
                    contents.push(json!({"role": "user", "parts": parts}));
                }
            }
        }
        let mut body = serde_json::Map::new();
        body.insert("contents".into(), json!(contents));
        if let Some(system) = system {
            body.insert("systemInstruction".into(), system);
        }
        let mut config = serde_json::Map::new();
        for (key, value) in &req.gen {
            match key.as_str() {
                "temperature" | "top_p" | "top_k" | "seed" => {
                    config.insert(key.clone(), value.clone());
                }
                "max_tokens" => {
                    config.insert("maxOutputTokens".into(), value.clone());
                }
                "stop" => {
                    config.insert("stopSequences".into(), value.clone());
                }
                _ => {}
            }
        }
        if !config.is_empty() {
            body.insert("generationConfig".into(), J::Object(config));
        }
        if !req.tools.is_empty() {
            let declarations: Vec<J> = req
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "parameters": crate::client::sanitize_parameters(&t.parameters),
                    })
                })
                .collect();
            body.insert("tools".into(), json!([{"functionDeclarations": declarations}]));
        }
        J::Object(body)
    }
}

#[async_trait]
impl ChatClient for Gemini {
    fn label(&self) -> String {
        crate::client::model_label("gemini", &self.model)
    }

    fn base_url(&self) -> &str {
        &self.http.spec.base_url
    }

    fn capabilities(&self) -> &Capabilities {
        &self.caps
    }

    fn headers(&self) -> BTreeMap<String, String> {
        self.http.headers.clone()
    }

    fn stream(
        &self,
        req: ChatRequest,
        cancel: CancelToken,
    ) -> BoxStream<'static, Result<ModelDelta, ModelError>> {
        let model = if req.model.is_empty() { self.model.clone() } else { req.model.clone() };
        let model = model.rsplit('/').next().unwrap_or(&model).to_string();
        let url = self.stream_url(&model);
        let body = self.body(&req);
        let mut request = self.http.post(&url, &body);
        // Gemini's own header for the key: the URL is what a status line, a
        // proxy log and reqwest's error text all repeat, so the credential
        // must not be in it.
        if let Some(key) = &self.api_key {
            request = request.header(GOOGLE_API_KEY_HEADER, key);
        }
        sse_stream(request, url, cancel, Framing::Sse, gemini_chunk)
    }
}

/// The header Gemini accepts a key in. Header first, query string never:
/// the URL is the string every layer repeats back (status lines, proxy
/// logs, `reqwest`'s own error text), and a credential must not be in it.
pub const GOOGLE_API_KEY_HEADER: &str = "x-goog-api-key";

impl Gemini {
    /// The URL a `streamGenerateContent` request goes to: the base, the
    /// model and `alt=sse`, and nothing else. Public because it is the
    /// contract the key must stay out of, and a test can say so.
    pub fn stream_url(&self, model: &str) -> String {
        format!("{}/models/{}:streamGenerateContent?alt=sse", self.http.spec.url(), model)
    }
}

/// One `streamGenerateContent` chunk as deltas.
pub fn gemini_chunk(_event: &str, data: &J, reported: &mut Option<String>) -> Vec<ModelDelta> {
    let mut out = Vec::new();
    if let Some(error) = data.get("error").and_then(|e| e.get("message")).and_then(|m| m.as_str()) {
        *reported = Some(format!("Gemini reported: {error}"));
        return out;
    }
    let candidate = data.get("candidates").and_then(|c| c.get(0));
    if let Some(parts) =
        candidate.and_then(|c| c.get("content")).and_then(|c| c.get("parts")).and_then(|p| p.as_array())
    {
        for (index, part) in parts.iter().enumerate() {
            if let Some(text) = part.get("text").and_then(|t| t.as_str()) {
                if !text.is_empty() {
                    out.push(ModelDelta::Text(text.to_string()));
                }
            }
            if let Some(call) = part.get("functionCall") {
                let name = call.get("name").and_then(|n| n.as_str()).unwrap_or("");
                if name.is_empty() {
                    continue;
                }
                let args = call.get("args").map(|a| a.to_string()).unwrap_or_else(|| "{}".into());
                out.push(ModelDelta::ToolCall {
                    index: index as u32,
                    id: None,
                    name_part: Some(name.to_string()),
                    args_part: Some(args),
                });
            }
        }
    }
    if let Some(reason) = candidate.and_then(|c| c.get("finishReason")).and_then(|r| r.as_str()) {
        out.push(ModelDelta::Done { finish_reason: Some(gemini_reason(reason).into()) });
    }
    if let Some(usage) = data.get("usageMetadata") {
        out.push(ModelDelta::Usage {
            input_tokens: usage.get("promptTokenCount").and_then(|v| v.as_u64()),
            output_tokens: usage.get("candidatesTokenCount").and_then(|v| v.as_u64()),
            cached_tokens: usage.get("cachedContentTokenCount").and_then(|v| v.as_u64()),
        });
    }
    out
}

/// One picture as Gemini takes it. It reads no GIF, and says so by refusing
/// the whole request; the model is told instead.
fn gemini_image(image: &WireImage) -> J {
    if image.mime == "image/gif" {
        json!({"text": "(The picture is a GIF, which this model cannot read.)"})
    } else {
        json!({"inlineData": {"mimeType": image.mime, "data": image.data}})
    }
}

fn gemini_reason(reason: &str) -> &'static str {
    match reason {
        "STOP" => "stop",
        "MAX_TOKENS" => "length",
        "SAFETY" | "RECITATION" | "BLOCKLIST" => "content_filter",
        _ => "stop",
    }
}

// -- Ollama -----------------------------------------------------------------

/// The native `/api/chat` client: NDJSON, whole tool calls, counts on the
/// `done` line.
#[derive(Clone)]
pub struct Ollama {
    http: Http,
    model: String,
    caps: Capabilities,
}

impl Ollama {
    pub fn new(
        http: reqwest::Client,
        spec: EndpointSpec,
        model: impl Into<String>,
        secrets: &dyn SecretResolver,
    ) -> Result<Self, String> {
        let headers = spec.headers(secrets)?;
        let caps =
            Capabilities { tools: ToolSupport::Native, tokenizer: Tokenizer::Estimate, ..Default::default() };
        Ok(Ollama { http: Http { http, spec, headers }, model: model.into(), caps })
    }

    pub fn with_context_window(mut self, context_length: Option<u64>) -> Self {
        self.caps.context_length = context_length;
        self
    }

    /// `/api/chat` lives at the server root, not under `/v1`.
    fn url(&self) -> String {
        format!("{}/api/chat", self.http.spec.root_url())
    }

    pub fn body(&self, req: &ChatRequest) -> J {
        let messages: Vec<J> = req
            .messages
            .iter()
            .map(|m: &WireMessage| {
                let mut row = serde_json::Map::new();
                row.insert("role".into(), json!(m.role));
                row.insert("content".into(), json!(m.content));
                if !m.images.is_empty() {
                    let images: Vec<&str> = m.images.iter().map(|image| image.data.as_str()).collect();
                    row.insert("images".into(), json!(images));
                }
                if !m.tool_calls.is_empty() {
                    let calls: Vec<J> = m
                        .tool_calls
                        .iter()
                        .map(|c| json!({"function": {"name": c.tool_name, "arguments": c.tool_args}}))
                        .collect();
                    row.insert("tool_calls".into(), json!(calls));
                }
                J::Object(row)
            })
            .collect();
        let mut body = serde_json::Map::new();
        body.insert("model".into(), json!(if req.model.is_empty() { &self.model } else { &req.model }));
        body.insert("messages".into(), json!(messages));
        body.insert("stream".into(), json!(true));
        let mut options = serde_json::Map::new();
        for (key, value) in &req.gen {
            match key.as_str() {
                "temperature" | "top_p" | "top_k" | "seed" | "num_predict" | "repeat_penalty" => {
                    options.insert(key.clone(), value.clone());
                }
                "max_tokens" => {
                    options.insert("num_predict".into(), value.clone());
                }
                _ => {}
            }
        }
        if !options.is_empty() {
            body.insert("options".into(), J::Object(options));
        }
        if !req.tools.is_empty() {
            let tools: Vec<J> = req
                .tools
                .iter()
                .map(|t| {
                    json!({"type": "function", "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": crate::client::sanitize_parameters(&t.parameters),
                    }})
                })
                .collect();
            body.insert("tools".into(), json!(tools));
        }
        J::Object(body)
    }
}

#[async_trait]
impl ChatClient for Ollama {
    fn label(&self) -> String {
        crate::client::model_label("ollama", &self.model)
    }

    fn base_url(&self) -> &str {
        &self.http.spec.base_url
    }

    fn capabilities(&self) -> &Capabilities {
        &self.caps
    }

    fn headers(&self) -> BTreeMap<String, String> {
        self.http.headers.clone()
    }

    fn stream(
        &self,
        req: ChatRequest,
        cancel: CancelToken,
    ) -> BoxStream<'static, Result<ModelDelta, ModelError>> {
        let url = self.url();
        let body = self.body(&req);
        // Ollama's frames are whole lines with no `event:` name, and its error
        // line is a `Done` of its own: nothing is ever reported through the
        // SSE out-parameter.
        let decode = |_event: &str, line: &J, _reported: &mut Option<String>| ollama_line(line);
        sse_stream(self.http.post(&url, &body), url, cancel, Framing::Ndjson, decode)
    }
}

/// One `/api/chat` NDJSON line as deltas.
pub fn ollama_line(line: &J) -> Vec<ModelDelta> {
    let mut out = Vec::new();
    if let Some(error) = line.get("error").and_then(|e| e.as_str()) {
        out.push(ModelDelta::Text(String::new()));
        out.push(ModelDelta::Done { finish_reason: Some(format!("error: {error}")) });
        return out;
    }
    if let Some(message) = line.get("message") {
        if let Some(text) = message.get("content").and_then(|c| c.as_str()) {
            if !text.is_empty() {
                out.push(ModelDelta::Text(text.to_string()));
            }
        }
        if let Some(calls) = message.get("tool_calls").and_then(|c| c.as_array()) {
            for (index, call) in calls.iter().enumerate() {
                let function = call.get("function");
                let name = function.and_then(|f| f.get("name")).and_then(|n| n.as_str()).unwrap_or("");
                if name.is_empty() {
                    continue;
                }
                let args = function
                    .and_then(|f| f.get("arguments"))
                    .map(|a| a.to_string())
                    .unwrap_or_else(|| "{}".into());
                out.push(ModelDelta::ToolCall {
                    index: index as u32,
                    id: None,
                    name_part: Some(name.to_string()),
                    args_part: Some(args),
                });
            }
        }
    }
    if line.get("done").and_then(|d| d.as_bool()).unwrap_or(false) {
        let reason = line
            .get("done_reason")
            .and_then(|r| r.as_str())
            .map(|r| if r == "length" { "length".to_string() } else { "stop".to_string() })
            .unwrap_or_else(|| "stop".into());
        out.push(ModelDelta::Usage {
            input_tokens: line.get("prompt_eval_count").and_then(|v| v.as_u64()),
            output_tokens: line.get("eval_count").and_then(|v| v.as_u64()),
            cached_tokens: None,
        });
        out.push(ModelDelta::Done { finish_reason: Some(reason) });
    }
    out
}

// -- shared stream plumbing -------------------------------------------------

fn error_once(message: String) -> BoxStream<'static, Result<ModelDelta, ModelError>> {
    stream::once(async move { Err(ModelError(message)) }).boxed()
}

/// A stream that ends immediately: what a cancel that arrives before the
/// first byte looks like to the caller.
fn stopped_once() -> BoxStream<'static, Result<ModelDelta, ModelError>> {
    stream::once(async move { Ok(ModelDelta::Done { finish_reason: Some("stopped".into()) }) }).boxed()
}

/// One frame of a provider's response body.
enum Frame {
    /// A payload the provider's decoder reads: the SSE `event:` name — empty on
    /// a wire that has none — and the data it carried.
    Data { event: String, data: String },
    /// The `[DONE]` an SSE stream ends its answer with. It is not a payload any
    /// decoder could read, and it ends the stream with no delta of its own, so
    /// a finish reason the provider already sent still stands.
    End,
}

/// How a provider cuts its answer into [`Frame`]s.
///
/// The wire shape is the only thing that differs between the three readers, so
/// it is the only thing the reader is told; what a frame *means* stays with the
/// provider's own decoder.
#[derive(Clone, Copy)]
enum Framing {
    /// `text/event-stream`, as Anthropic and Gemini send it: `eventsource`
    /// reassembles one event from its `event:` and `data:` lines, and a
    /// `[DONE]` payload is the end of the answer ([`Frame::End`]).
    Sse,
    /// NDJSON, as Ollama's `/api/chat` sends it: one JSON object per line, and
    /// no marker of its own.
    Ndjson,
}

impl Framing {
    /// The frames of `response`, with every byte chunk touching `watch`: bytes
    /// the framer is still holding — half a line, a keep-alive comment the
    /// event parser swallows — are still the server speaking, and a server that
    /// is speaking is not silent (G20 keeps both halves).
    fn frames(self, response: reqwest::Response, watch: Idle) -> BoxStream<'static, Result<Frame, String>> {
        let touched = watch;
        let bytes = response.bytes_stream().inspect(move |_| touched.touch());
        match self {
            Framing::Sse => bytes
                .eventsource()
                .map(|event| match event {
                    // `[DONE]` is the end of the answer, not a payload a decoder
                    // could read: it is handed over as the marker it is.
                    Ok(event) if event.data.trim() == "[DONE]" => Ok(Frame::End),
                    Ok(event) => Ok(Frame::Data { event: event.event, data: event.data }),
                    Err(error) => Err(format!("the stream stopped mid-answer: {error}")),
                })
                .boxed(),
            Framing::Ndjson => {
                let state = (bytes, Vec::<u8>::new(), VecDeque::<Frame>::new());
                stream::unfold(state, |(mut bytes, mut buffer, mut frames)| async move {
                    loop {
                        if let Some(frame) = frames.pop_front() {
                            return Some((Ok(frame), (bytes, buffer, frames)));
                        }
                        match bytes.next().await {
                            None => return None,
                            Some(Ok(chunk)) => {
                                buffer.extend_from_slice(&chunk);
                                while let Some(position) = buffer.iter().position(|b| *b == b'\n') {
                                    let line: Vec<u8> = buffer.drain(..=position).collect();
                                    let line = String::from_utf8_lossy(&line).trim().to_string();
                                    if !line.is_empty() {
                                        frames.push_back(Frame::Data { event: String::new(), data: line });
                                    }
                                }
                            }
                            Some(Err(error)) => {
                                let reason = format!("the stream stopped mid-answer: {error}");
                                return Some((Err(reason), (bytes, buffer, frames)));
                            }
                        }
                    }
                })
                .boxed()
            }
        }
    }
}

/// One provider's answer, end to end: the request, and the deltas that
/// provider's decoder finds in each frame of the response body.
///
/// The send is raced as well as the read: a server that takes the connection
/// and then says nothing has no body to cancel, only a future.
fn sse_stream<D>(
    request: reqwest::RequestBuilder,
    url: String,
    cancel: CancelToken,
    framing: Framing,
    decode: D,
) -> BoxStream<'static, Result<ModelDelta, ModelError>>
where
    D: Fn(&str, &J, &mut Option<String>) -> Vec<ModelDelta> + Send + 'static,
{
    stream::once(async move {
        let waiting = cancel.clone();
        let sent = tokio::select! {
            biased;
            _ = waiting.cancelled() => None,
            sent = request.send() => Some(sent),
        };
        let Some(sent) = sent else { return stopped_once() };
        let response = match sent {
            Ok(response) => response,
            Err(e) => return error_once(transport_failure(&url, &e.to_string()).message()),
        };
        if !response.status().is_success() {
            let status = response.status().as_u16();
            let body = response.text().await.unwrap_or_default();
            return error_once(http_failure(&url, status, &body, None).message());
        }
        let watch = Idle::new(STREAM_IDLE_TIMEOUT);
        let frames = framing.frames(response, watch.clone());
        decode_frames(frames, cancel, url, watch, decode)
    })
    .flatten()
    .boxed()
}

/// The one loop all three providers are read through: take a frame, hand it to
/// `decode`, and end the stream on a cancel, a silence, a broken connection or
/// a backend error event.
///
/// Every wait is raced: the next frame, `cancel.cancelled()` and the idle
/// watchdog. A cancel that arrives while the server is silent must end the
/// stream now, not at the next token, and dropping the response with it is what
/// closes the connection. One frame may carry several deltas, so they are
/// queued and handed out one at a time.
fn decode_frames<D>(
    frames: BoxStream<'static, Result<Frame, String>>,
    cancel: CancelToken,
    endpoint: String,
    watch: Idle,
    decode: D,
) -> BoxStream<'static, Result<ModelDelta, ModelError>>
where
    D: Fn(&str, &J, &mut Option<String>) -> Vec<ModelDelta> + Send + 'static,
{
    let state = (frames, VecDeque::new(), cancel, watch, false, endpoint, decode);
    stream::unfold(state, |(mut frames, mut queue, cancel, watch, done, endpoint, decode)| async move {
        loop {
            if let Some(delta) = queue.pop_front() {
                return Some((Ok(delta), (frames, queue, cancel, watch, done, endpoint, decode)));
            }
            if done {
                return None;
            }
            if cancel.is_cancelled() {
                return Some((
                    Ok(ModelDelta::Done { finish_reason: Some("stopped".into()) }),
                    (frames, queue, cancel, watch, true, endpoint, decode),
                ));
            }
            // The stream is polled before the watchdog: see [`crate::streams`]
            // for why a reader that paused is not a silent server (G20).
            let next = match crate::streams::next_or_idle(&mut frames, &cancel, &watch).await {
                crate::streams::Polled::Item(item) => Some(item),
                crate::streams::Polled::Cancelled | crate::streams::Polled::Idle => None,
            };
            let Some(frame) = next else {
                // Either a cancel or a silence: a cancel wins the tie, and both
                // end the stream (the response is dropped with it).
                let delta = if cancel.is_cancelled() {
                    Ok(ModelDelta::Done { finish_reason: Some("stopped".into()) })
                } else {
                    Err(ModelError(idle_failure(&endpoint, &watch).message()))
                };
                return Some((delta, (frames, queue, cancel, watch, true, endpoint, decode)));
            };
            match frame {
                None => {
                    // The body ended with no finish reason: the caller reads
                    // that `None` as an answer that was cut short.
                    return Some((
                        Ok(ModelDelta::Done { finish_reason: None }),
                        (frames, queue, cancel, watch, true, endpoint, decode),
                    ));
                }
                Some(Err(reason)) => {
                    let failure = stream_failure(&endpoint, &reason);
                    return Some((
                        Err(ModelError(failure.message())),
                        (frames, queue, cancel, watch, true, endpoint, decode),
                    ));
                }
                Some(Ok(Frame::End)) => {
                    // The marker ends the answer. Everything before it has
                    // already been handed out, and nothing takes its place, so
                    // the finish reason the provider sent stands.
                    return None;
                }
                Some(Ok(Frame::Data { event, data })) => {
                    if data.trim().is_empty() {
                        continue;
                    }
                    let Ok(value) = serde_json::from_str::<J>(&data) else { continue };
                    // A backend error event is a failure, not a finished
                    // answer: it must reach the loop as one so it can be
                    // classified.
                    let mut reported: Option<String> = None;
                    queue.extend(decode(&event, &value, &mut reported));
                    if let Some(message) = reported {
                        return Some((
                            Err(ModelError(message)),
                            (frames, queue, cancel, watch, true, endpoint, decode),
                        ));
                    }
                }
            }
        }
    })
    .boxed()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::endpoint::EndpointSpec;
    use silk_core::secrets::Secrets;
    use silk_wire::ToolCall;

    fn spec(base: &str, provider: &str) -> EndpointSpec {
        let mut spec = EndpointSpec::openai(base);
        spec.provider = provider.into();
        spec
    }

    #[test]
    fn the_anthropic_body_folds_the_system_prompt_and_pairs_tool_results() {
        let client = Anthropic::new(
            reqwest::Client::new(),
            spec("https://api.anthropic.com/v1", "anthropic"),
            "claude-3",
            &Secrets::environment_only(),
        )
        .unwrap();
        let mut assistant = WireMessage::new("assistant", "let me look");
        assistant.tool_calls = vec![ToolCall {
            call_id: "tu_1".into(),
            tool_name: "read_file".into(),
            tool_args: serde_json::json!({"path": "a"}).as_object().unwrap().clone(),
        }];
        let mut gen = serde_json::Map::new();
        gen.insert("max_tokens".into(), json!(512));
        gen.insert("temperature".into(), json!(0.2));
        gen.insert("top_k".into(), json!(40));
        gen.insert("stop".into(), json!(["END"]));
        let req = ChatRequest {
            model: String::new(),
            messages: vec![
                WireMessage::new("system", "be brief"),
                WireMessage::new("user", "hi"),
                assistant,
                WireMessage {
                    role: "tool".into(),
                    content: "file body".into(),
                    tool_call_id: Some("tu_1".into()),
                    ..Default::default()
                },
            ],
            gen,
            tools: vec![silk_core::tools::ToolSchema {
                name: "read_file".into(),
                description: "read".into(),
                parameters: json!({"type": "object", "properties": {}}),
            }],
            tool_choice: None,
            session_id: None,
        };
        let body = client.body(&req);
        assert_eq!(body["model"], "claude-3");
        assert_eq!(body["max_tokens"], 512);
        assert_eq!(body["temperature"], 0.2);
        assert_eq!(body["top_k"], 40);
        assert_eq!(body["stop_sequences"][0], "END");
        assert_eq!(body["system"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][1]["content"][1]["type"], "tool_use");
        assert_eq!(body["messages"][2]["content"][0]["type"], "tool_result");
        assert_eq!(body["messages"][2]["content"][0]["tool_use_id"], "tu_1");
        assert_eq!(body["tools"][0]["input_schema"]["type"], "object");
        assert_eq!(body["tool_choice"]["type"], "auto");
    }

    #[test]
    fn anthropic_events_are_normalised() {
        let start = json!({"type": "message_start", "message": {"usage": {
            "input_tokens": 12, "cache_read_input_tokens": 8
        }}});
        assert_eq!(
            anthropic_event("", &start, &mut None),
            vec![ModelDelta::Usage { input_tokens: Some(12), output_tokens: None, cached_tokens: Some(8) }]
        );
        let text = json!({"type": "content_block_delta", "index": 0,
                          "delta": {"type": "text_delta", "text": "Hello"}});
        assert_eq!(
            anthropic_event("content_block_delta", &text, &mut None),
            vec![ModelDelta::Text("Hello".into())]
        );
        let tool = json!({"type": "content_block_start", "index": 1, "content_block":
                          {"type": "tool_use", "id": "tu_1", "name": "read_file"}});
        assert_eq!(
            anthropic_event("", &tool, &mut None),
            vec![ModelDelta::ToolCall {
                index: 1,
                id: Some("tu_1".into()),
                name_part: Some("read_file".into()),
                args_part: None
            }]
        );
        let args = json!({"type": "content_block_delta", "index": 1,
                          "delta": {"type": "input_json_delta", "partial_json": "{\"path\":"}});
        assert_eq!(
            anthropic_event("", &args, &mut None),
            vec![ModelDelta::ToolCall {
                index: 1,
                id: None,
                name_part: None,
                args_part: Some("{\"path\":".into())
            }]
        );
        let end = json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"},
                          "usage": {"output_tokens": 5}});
        let deltas = anthropic_event("", &end, &mut None);
        assert_eq!(deltas[0], ModelDelta::Done { finish_reason: Some("tool_calls".into()) });
        assert_eq!(
            deltas[1],
            ModelDelta::Usage { input_tokens: None, output_tokens: Some(5), cached_tokens: None }
        );
        assert_eq!(anthropic_reason("max_tokens"), "length");
        assert_eq!(anthropic_reason("end_turn"), "stop");
    }

    #[test]
    fn the_gemini_body_uses_its_own_names() {
        let client = Gemini::new(
            reqwest::Client::new(),
            spec("https://generativelanguage.googleapis.com/v1beta", "gemini"),
            "gemini-2.0-flash",
            &Secrets::environment_only(),
        )
        .unwrap();
        let mut gen = serde_json::Map::new();
        gen.insert("max_tokens".into(), json!(256));
        gen.insert("temperature".into(), json!(0.1));
        gen.insert("stop".into(), json!(["END"]));
        let req = ChatRequest {
            model: String::new(),
            messages: vec![WireMessage::new("system", "be brief"), WireMessage::new("user", "hi")],
            gen,
            tools: vec![silk_core::tools::ToolSchema {
                name: "read_file".into(),
                description: "read".into(),
                parameters: json!({"type": "object", "properties": {}}),
            }],
            ..Default::default()
        };
        let body = client.body(&req);
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "be brief");
        assert_eq!(body["contents"][0]["role"], "user");
        assert_eq!(body["generationConfig"]["maxOutputTokens"], 256);
        assert_eq!(body["generationConfig"]["stopSequences"][0], "END");
        assert_eq!(body["tools"][0]["functionDeclarations"][0]["name"], "read_file");
    }

    #[test]
    fn a_gemini_chunk_carries_text_tool_calls_and_usage() {
        let chunk = json!({
            "candidates": [{"content": {"parts": [
                {"text": "Hi"},
                {"functionCall": {"name": "read_file", "args": {"path": "a"}}}
            ]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 3}
        });
        let deltas = gemini_chunk("", &chunk, &mut None);
        assert_eq!(deltas[0], ModelDelta::Text("Hi".into()));
        assert_eq!(
            deltas[1],
            ModelDelta::ToolCall {
                index: 1,
                id: None,
                name_part: Some("read_file".into()),
                args_part: Some("{\"path\":\"a\"}".into())
            }
        );
        assert_eq!(deltas[2], ModelDelta::Done { finish_reason: Some("stop".into()) });
        assert_eq!(
            deltas[3],
            ModelDelta::Usage { input_tokens: Some(9), output_tokens: Some(3), cached_tokens: None }
        );
        assert_eq!(gemini_reason("MAX_TOKENS"), "length");
        assert_eq!(gemini_reason("SAFETY"), "content_filter");
    }

    #[test]
    fn the_ollama_body_speaks_its_own_options() {
        let client = Ollama::new(
            reqwest::Client::new(),
            spec("http://localhost:11434/v1", "ollama"),
            "llama3",
            &Secrets::environment_only(),
        )
        .unwrap();
        assert_eq!(client.url(), "http://localhost:11434/api/chat");
        let mut gen = serde_json::Map::new();
        gen.insert("max_tokens".into(), json!(64));
        gen.insert("seed".into(), json!(7));
        let req = ChatRequest { messages: vec![WireMessage::new("user", "hi")], gen, ..Default::default() };
        let body = client.body(&req);
        assert_eq!(body["model"], "llama3");
        assert_eq!(body["stream"], true);
        assert_eq!(body["options"]["num_predict"], 64);
        assert_eq!(body["options"]["seed"], 7);
        assert_eq!(body["messages"][0]["role"], "user");
    }

    #[test]
    fn an_ollama_line_carries_text_tools_and_the_counts() {
        let text = json!({"message": {"role": "assistant", "content": "Hel"}, "done": false});
        assert_eq!(ollama_line(&text), vec![ModelDelta::Text("Hel".into())]);
        let tool = json!({"message": {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "a"}}}]}});
        assert_eq!(
            ollama_line(&tool),
            vec![ModelDelta::ToolCall {
                index: 0,
                id: None,
                name_part: Some("read_file".into()),
                args_part: Some("{\"path\":\"a\"}".into())
            }]
        );
        let done = json!({"message": {"content": ""}, "done": true, "done_reason": "stop",
                          "prompt_eval_count": 10, "eval_count": 4});
        let deltas = ollama_line(&done);
        assert_eq!(
            deltas[0],
            ModelDelta::Usage { input_tokens: Some(10), output_tokens: Some(4), cached_tokens: None }
        );
        assert_eq!(deltas[1], ModelDelta::Done { finish_reason: Some("stop".into()) });
    }

    #[test]
    fn the_gemini_url_carries_no_credential() {
        // The base, the model and `alt=sse`: a key in here is a key in every
        // status line, proxy log and reqwest error that repeats the URL.
        let client = Gemini::new(
            reqwest::Client::new(),
            spec("https://generativelanguage.googleapis.com/v1beta", "gemini"),
            "gemini-2.0-flash",
            &Secrets::environment_only(),
        )
        .unwrap();
        let url = client.stream_url("gemini-2.0-flash");
        assert_eq!(
            url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:streamGenerateContent?alt=sse"
        );
        assert!(!url.contains("key"), "{url}");
        assert_eq!(GOOGLE_API_KEY_HEADER, "x-goog-api-key");
    }

    #[test]
    fn an_endpoint_url_with_a_token_is_redacted_in_a_failure() {
        // A custom endpoint pasted with its key in the query is the one way
        // a credential still reaches a URL; the message must not repeat it.
        let url = "https://proxy.example/v1?token=SILK-SECRET-123&alt=sse";
        let failure = transport_failure(url, "error sending request for url (https://proxy.example)");
        assert_eq!(failure.endpoint, "https://proxy.example/v1?token=REDACTED&alt=sse");
        assert!(!failure.message().contains("SILK-SECRET-123"));
        // A body that echoes the request URL is the other way it leaks.
        let http = http_failure(
            "https://x/v1",
            400,
            "bad request for https://x/v1/models/m:stream?alt=sse&key=abc123",
            None,
        );
        assert!(!http.detail.contains("abc123"), "{}", http.detail);
        assert_eq!(http.detail, "bad request for https://x/v1/models/m:stream?alt=sse&key=REDACTED");
        // Plain prose is left alone: no credential parameter, no change.
        assert_eq!(crate::errors::redact_credentials("the api key was refused"), "the api key was refused");
        assert_eq!(crate::errors::redact_credentials("https://x/v1?alt=sse"), "https://x/v1?alt=sse");
    }

    #[test]
    fn a_missing_credential_says_where_to_put_it() {
        let mut spec = spec("https://generativelanguage.googleapis.com/v1beta", "gemini");
        spec.credential = "SILK_GEMINI_KEY_UNSET".into();
        let error =
            match Gemini::new(reqwest::Client::new(), spec, "gemini-2.0-flash", &Secrets::environment_only())
            {
                Ok(_) => panic!("a named but unset credential must be an error"),
                Err(error) => error,
            };
        assert!(error.contains("secrets.json"), "{error}");
    }

    #[tokio::test]
    async fn a_slow_reader_of_an_ndjson_stream_gets_the_lines_that_were_waiting() {
        // The same rule as openai's SSE (G20), on the byte-chunk path: the
        // lines were already in the connection while the reader was busy, so
        // the reader is slow, not the server silent.
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let Ok((mut socket, _)) = listener.accept().await else { return };
            let mut head = [0u8; 2048];
            let _ = socket.read(&mut head).await;
            let _ = socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n").await;
            let _ = socket
                .write_all(
                    b"{\"message\":{\"content\":\"one\"},\"done\":false}\n\
                      {\"message\":{\"content\":\"two\"},\"done\":false}\n\
                      {\"message\":{\"content\":\"\"},\"done\":true,\"done_reason\":\"stop\"}\n",
                )
                .await;
            let _ = socket.flush().await;
            // The body ends here: the stream is over, and the pause below is
            // the reader's, not the server's.
        });
        let url = format!("http://127.0.0.1:{port}/api/chat");
        let response =
            reqwest::Client::new().post(&url).body("{}").send().await.expect("the fake server answers");
        // The two halves `Ollama::stream` wires together, with a watchdog short
        // enough for a test.
        let watch = Idle::new(Duration::from_millis(150));
        let frames = Framing::Ndjson.frames(response, watch.clone());
        let mut stream = decode_frames(frames, CancelToken::new(), url, watch, |_event, line, _reported| {
            ollama_line(line)
        });
        tokio::time::sleep(Duration::from_millis(400)).await;
        let mut deltas = Vec::new();
        while let Some(item) = stream.next().await {
            match item {
                Ok(delta) => deltas.push(delta),
                Err(error) => panic!("a slow reader is not a silent server: {}", error.0),
            }
        }
        assert_eq!(deltas.first(), Some(&ModelDelta::Text("one".into())));
        assert_eq!(deltas.get(1), Some(&ModelDelta::Text("two".into())));
        assert!(deltas.contains(&ModelDelta::Done { finish_reason: Some("stop".into()) }), "{deltas:?}");
        server.abort();
    }

    #[tokio::test]
    async fn a_done_marker_ends_an_sse_answer_without_a_delta_of_its_own() {
        // Anthropic's own events, then the `[DONE]` a compatible proxy may
        // append. The marker is not a payload, and the engine keeps the *last*
        // `Done` it sees, so an empty one after the finish reason would erase
        // it and read as a truncated answer.
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let Ok((mut socket, _)) = listener.accept().await else { return };
            let mut head = [0u8; 2048];
            let _ = socket.read(&mut head).await;
            let _ = socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n").await;
            let _ = socket
                .write_all(
                    b"event: content_block_delta\n\
                      data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hel\"}}\n\n\
                      event: message_delta\n\
                      data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n\
                      data: [DONE]\n\n",
                )
                .await;
            let _ = socket.flush().await;
        });
        let url = format!("http://127.0.0.1:{port}/v1/messages");
        let response =
            reqwest::Client::new().post(&url).body("{}").send().await.expect("the fake server answers");
        let watch = Idle::new(Duration::from_secs(10));
        let frames = Framing::Sse.frames(response, watch.clone());
        let mut stream = decode_frames(frames, CancelToken::new(), url, watch, anthropic_event);
        let mut deltas = Vec::new();
        while let Some(item) = stream.next().await {
            match item {
                Ok(delta) => deltas.push(delta),
                Err(error) => panic!("the stream failed: {}", error.0),
            }
        }
        assert_eq!(
            deltas,
            vec![ModelDelta::Text("Hel".into()), ModelDelta::Done { finish_reason: Some("stop".into()) },],
            "the marker must add no delta of its own"
        );
        server.abort();
    }
}
