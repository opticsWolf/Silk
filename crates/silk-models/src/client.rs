// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! One trait over the four wire formats (SILK_RUST_PLAN §10.1).
//!
//! OpenAI-compatible, Anthropic, Gemini and Ollama all stream tokens and
//! eventually tool calls; what differs is the envelope every delta arrives
//! in. A client normalises them to [`ModelDelta`]: one `Text`, one
//! `ToolCall` fragment per streamed piece, one `Usage`, at most one
//! `Done`. Everything above this line — the engine, the loop, the
//! classifier — sees one shape.
//!
//! A client is `Send + Sync` and shared: one per endpoint, created by the
//! registry and kept for the life of the process, so `reqwest`'s
//! connection pool is the one the whole process uses.
//!
//! Cancellation is by dropping the stream. The stream owns the HTTP body,
//! so dropping it closes the request; the `CancelToken` is checked between
//! deltas as well, because a byte-level wait cannot be dropped from inside
//! a `poll` (Python's generator needed the same check).

use std::collections::BTreeMap;

use async_trait::async_trait;
use futures::stream::BoxStream;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as J};
use silk_core::engine::{CancelToken, GenParams, ModelError};
use silk_core::message::Message;
use silk_core::tools::ToolSchema;
use silk_wire::ToolCall;

/// How a model calls tools.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolSupport {
    /// No tools at all.
    #[default]
    None,
    /// Tools travel as a text fence (works everywhere).
    Fenced,
    /// Native `tools` in the request; structured calls come back.
    Native,
}

/// Whether `tokenize` is exact or the four-characters-a-token estimate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tokenizer {
    /// The backend has a tokenizer endpoint.
    Exact,
    /// No endpoint: the estimate is the only answer (G14c says say so).
    #[default]
    Estimate,
}

/// What a model can do, without asking it (§5.2 `Capabilities`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Capabilities {
    pub tools: ToolSupport,
    pub vision: bool,
    pub json_schema: bool,
    pub reasoning: bool,
    pub tokenizer: Tokenizer,
    pub embeddings: bool,
    pub rerank: bool,
    pub systemone: bool,
    /// The context window, when the backend or the file says. Never a
    /// guess: an unknown window means no pressure can be measured.
    pub context_length: Option<u64>,
}

impl Capabilities {
    /// The capabilities of an OpenAI-compatible server: chat, and maybe
    /// more. Tools and the window are filled in by the caller that knows.
    pub fn openai() -> Self {
        Capabilities { tokenizer: Tokenizer::Exact, ..Default::default() }
    }
}

/// One message as a wire wants it. Roles keep Python's names so the fence
/// path renders exactly as it did.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WireMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl WireMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        WireMessage { role: role.into(), content: content.into(), ..Default::default() }
    }

    /// One history turn as the wire wants it.
    ///
    /// Native transport keeps the `tool` role and the assistant's
    /// `tool_calls`, because the model's chat template renders them. The
    /// fence transport maps a `tool` turn to a user turn with a
    /// `Tool Output:` wrapper: local GGUF models have no native tool role,
    /// and the fence protocol documents exactly that convention.
    pub fn from_message(message: &Message, native: bool) -> Self {
        let content = message.content.clone();
        let mut wire = WireMessage::new(message.role.as_str(), content);
        match message.role {
            silk_core::message::Role::Tool if !native => {
                wire.role = "user".into();
                wire.content = format!("Tool Output:\n{}", message.content);
            }
            silk_core::message::Role::Tool => {
                wire.tool_call_id = message.tool_call_id.clone();
                wire.name = message.name.clone();
            }
            silk_core::message::Role::Assistant if native => {
                wire.tool_calls = message.tool_calls.clone();
            }
            _ => {}
        }
        wire
    }
}

/// One model request. The engine builds it; a client sends it.
#[derive(Clone, Debug, Default)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<WireMessage>,
    /// Passed to the backend as given (no key filtering here: a server
    /// that ignores a field is cheaper than one that refuses it).
    pub gen: GenParams,
    pub tools: Vec<ToolSchema>,
    /// A tool the next request must call, when the transport is native.
    pub tool_choice: Option<String>,
    /// A conversation id for a gateway that routes by one (OpenCode).
    pub session_id: Option<String>,
}

impl ChatRequest {
    pub fn new(model: impl Into<String>, messages: Vec<WireMessage>) -> Self {
        ChatRequest { model: model.into(), messages, ..Default::default() }
    }

    /// The `tools` array in the OpenAI shape.
    pub fn tool_payload(&self) -> Vec<J> {
        self.tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": sanitize_parameters(&t.parameters),
                    }
                })
            })
            .collect()
    }
}

/// A JSON Schema a strict server will not refuse: an object with
/// properties, which is what every tool schema is.
pub fn sanitize_parameters(parameters: &J) -> J {
    match parameters {
        J::Object(o) if o.contains_key("type") => parameters.clone(),
        J::Object(o) => {
            let mut out = Map::new();
            out.insert("type".into(), J::String("object".into()));
            out.insert("properties".into(), J::Object(o.clone()));
            J::Object(out)
        }
        _ => serde_json::json!({"type": "object", "properties": {}}),
    }
}

/// One piece of a streamed answer, normalised across the four formats.
#[derive(Clone, Debug, PartialEq)]
pub enum ModelDelta {
    /// Text the model produced.
    Text(String),
    /// A fragment of a structured tool call. OpenAI splits one call over
    /// many chunks: the first carries `id` and `name`, the rest append
    /// `args`. `index` keeps parallel calls apart.
    ToolCall { index: u32, id: Option<String>, name_part: Option<String>, args_part: Option<String> },
    /// The token accounting the backend reported at the end.
    Usage { input_tokens: Option<u64>, output_tokens: Option<u64>, cached_tokens: Option<u64> },
    /// The answer ended, with the backend's finish reason when it gave one.
    /// A stream that ends without this was truncated (D43).
    Done { finish_reason: Option<String> },
}

/// What the four clients share.
#[async_trait]
pub trait ChatClient: Send + Sync {
    /// How this client names itself in a status line (`openai:gpt-x`).
    fn label(&self) -> String;

    /// The base URL requests go to, for an error message a person can act
    /// on.
    fn base_url(&self) -> &str;

    fn capabilities(&self) -> &Capabilities;

    /// Headers a caller repeating this endpoint's requests must carry
    /// (the embedder posts to the same server).
    fn headers(&self) -> BTreeMap<String, String>;

    /// One streamed request. The stream owns the HTTP body, so dropping it
    /// cancels the request.
    fn stream(
        &self,
        req: ChatRequest,
        cancel: CancelToken,
    ) -> BoxStream<'static, Result<ModelDelta, ModelError>>;

    /// Exact when the backend has a tokenizer, else the estimate. Never an
    /// error for an estimate: a count that cannot be made is not a failure
    /// of the request.
    async fn tokenize(&self, text: &str) -> Result<u32, ModelError> {
        Ok(estimate_tokens(text))
    }

    /// A request whose answer is worth waiting for whole (the classifier's
    /// single pass, a summarizer's short reply).
    async fn complete(&self, req: ChatRequest) -> Result<String, ModelError> {
        use futures::StreamExt;
        let mut stream = self.stream(req, CancelToken::new());
        let mut text = String::new();
        while let Some(item) = stream.next().await {
            match item? {
                ModelDelta::Text(t) => text.push_str(&t),
                ModelDelta::Done { .. } => break,
                _ => {}
            }
        }
        Ok(text)
    }
}

/// Python's estimate: four characters a token, never zero.
pub fn estimate_tokens(text: &str) -> u32 {
    (text.chars().count() / 4).max(1) as u32
}

/// `openai:gpt-x` / `gguf:qwen3-8b` — backend first, because what a reader
/// needs from a model name is which kind of thing backs it: a local pool
/// and a paid endpoint have different failure modes and a different bill.
pub fn model_label(backend: &str, alias: &str) -> String {
    let name = alias.rsplit(['/', '\\']).next().unwrap_or(alias);
    if name.is_empty() {
        backend.to_string()
    } else {
        format!("{backend}:{name}")
    }
}

/// The `chat/completions` message array for a history, up to the model's
/// template.
pub fn wire_messages(history: &[Message], system: Option<&str>, native: bool) -> Vec<WireMessage> {
    let mut messages = Vec::with_capacity(history.len() + 1);
    if let Some(system) = system.filter(|s| !s.is_empty()) {
        messages.push(WireMessage::new("system", system));
    }
    messages.extend(history.iter().map(|m| WireMessage::from_message(m, native)));
    messages
}

#[cfg(test)]
mod tests {
    use super::*;
    use silk_core::message::Role;

    #[test]
    fn a_tool_turn_becomes_a_user_turn_on_the_fence_path() {
        let msg = Message::tool("read_file", "call_1", "line one");
        let wire = WireMessage::from_message(&msg, false);
        assert_eq!(wire.role, "user");
        assert_eq!(wire.content, "Tool Output:\nline one");
        assert!(wire.tool_call_id.is_none());
    }

    #[test]
    fn a_tool_turn_keeps_its_role_on_the_native_path() {
        let msg = Message::tool("read_file", "call_1", "line one");
        let wire = WireMessage::from_message(&msg, true);
        assert_eq!(wire.role, "tool");
        assert_eq!(wire.tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(wire.name.as_deref(), Some("read_file"));
    }

    #[test]
    fn a_native_assistant_turn_carries_its_calls() {
        let mut msg = Message::assistant("");
        msg.tool_calls = vec![ToolCall {
            call_id: "c1".into(),
            tool_name: "read_file".into(),
            tool_args: serde_json::json!({"path": "a"}).as_object().unwrap().clone(),
        }];
        let wire = WireMessage::from_message(&msg, true);
        assert_eq!(wire.tool_calls.len(), 1);
        assert!(WireMessage::from_message(&msg, false).tool_calls.is_empty());
    }

    #[test]
    fn a_system_prompt_stays_out_of_the_history() {
        let history =
            vec![Message::user("hi"), Message { role: Role::Assistant, ..Message::assistant("hello") }];
        let wire = wire_messages(&history, Some("be brief"), false);
        assert_eq!(wire.len(), 3);
        assert_eq!(wire[0].role, "system");
        assert_eq!(wire[2].content, "hello");
        assert_eq!(wire_messages(&history, None, false).len(), 2);
    }

    #[test]
    fn a_tool_payload_is_the_openai_shape() {
        let req = ChatRequest {
            tools: vec![ToolSchema {
                name: "read_file".into(),
                description: "read".into(),
                parameters: serde_json::json!({"type": "object", "properties": {"path": {"type": "string"}}}),
            }],
            ..Default::default()
        };
        let payload = req.tool_payload();
        assert_eq!(payload[0]["type"], "function");
        assert_eq!(payload[0]["function"]["name"], "read_file");
        assert_eq!(payload[0]["function"]["parameters"]["type"], "object");
    }

    #[test]
    fn a_bare_properties_object_gains_its_type() {
        let params = serde_json::json!({"path": {"type": "string"}});
        let fixed = sanitize_parameters(&params);
        assert_eq!(fixed["type"], "object");
        assert_eq!(fixed["properties"]["path"]["type"], "string");
    }

    #[test]
    fn labels_are_backend_first_and_bare() {
        assert_eq!(model_label("openai", "openai/gpt-4o"), "openai:gpt-4o");
        assert_eq!(model_label("gguf", "C:\\models\\qwen3-8b.gguf"), "gguf:qwen3-8b.gguf");
        assert_eq!(model_label("openai", ""), "openai");
    }

    #[test]
    fn the_estimate_is_four_characters_a_token_and_never_zero() {
        assert_eq!(estimate_tokens(""), 1);
        assert_eq!(estimate_tokens("1234"), 1);
        assert_eq!(estimate_tokens("12345678"), 2);
    }
}
