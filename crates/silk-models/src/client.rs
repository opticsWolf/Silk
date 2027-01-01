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
use base64::Engine as _;
use futures::stream::BoxStream;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as J};
use silk_core::engine::{CancelToken, GenParams, ModelError};
use silk_core::message::Message;
use silk_core::pictures;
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

/// What a tool's answer starts with on the fence transport.
const FENCED_TOOL: &str = "Tool Output:\n";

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
    /// Pictures that travel with the text, for a model that reads them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<WireImage>,
}

/// One picture on its way to a model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WireImage {
    pub mime: String,
    /// The bytes, base64.
    pub data: String,
}

impl WireImage {
    /// The `data:` address OpenAI's shape wants.
    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.mime, self.data)
    }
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
                wire.content = format!("{FENCED_TOOL}{}", message.content);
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

/// The newest pictures of a history a request carries; older ones are named.
const MAX_IMAGES: usize = 10;
/// The most picture bytes one request carries.
const MAX_IMAGE_TOTAL: usize = 20 * 1024 * 1024;
/// The largest single picture a hosted model takes: 5 MB once it is base64.
const MAX_IMAGE_BYTES: usize = 3_750_000;
/// The longest side a hosted model takes.
const MAX_IMAGE_SIDE: u32 = 8_000;
/// The most of a drawing's source a message carries as text.
const MAX_DRAWING_BYTES: usize = 64 * 1024;

/// Turn the history's picture references into what this model can use: the
/// picture itself, or a note in its place. No reference ever leaves Silk.
///
/// Newest first, because the limits are per request and the picture a person
/// just sent is the one they ask about. A picture is only attached to what a
/// person or a tool said; a model that repeats a reference gets its name back.
pub fn attach_pictures(messages: &mut [WireMessage], vision: bool) {
    let mut left = MAX_IMAGES;
    let mut room = MAX_IMAGE_TOTAL;
    for message in messages.iter_mut().rev() {
        let found = pictures::find(&message.content);
        if found.is_empty() {
            continue;
        }
        let takes = matches!(message.role.as_str(), "user" | "tool");
        // A tool's answer has the drawing's text already.
        let tool = message.role == "tool" || message.content.starts_with(FENCED_TOOL);
        let mut images = Vec::new();
        message.content = pictures::replace(&message.content, |picture| {
            if !takes {
                return format!("[picture: {}]", picture.name);
            }
            if !picture.is_raster() {
                return drawing(picture, tool);
            }
            let note = |why: &str| format!("[picture: {}, {}; {why}]", picture.name, picture.facts());
            if !vision {
                return note("not attached, this model is not set up to read pictures");
            }
            if picture.width.max(picture.height) > MAX_IMAGE_SIDE {
                return note("not attached, it is too large for a model");
            }
            let Some(bytes) = pictures::bytes(&picture.blob) else {
                return note("no longer stored");
            };
            if bytes.len() > MAX_IMAGE_BYTES {
                return note("not attached, it is too large for a model");
            }
            if left == 0 || bytes.len() > room {
                return note("not attached again, newer pictures took its place");
            }
            left -= 1;
            room -= bytes.len();
            images.push(WireImage {
                mime: picture.mime.clone(),
                data: base64::engine::general_purpose::STANDARD.encode(bytes.as_slice()),
            });
            format!("[picture: {}, attached]", picture.name)
        });
        message.images = images;
    }
}

/// A drawing (SVG) in words a model reads: its source, when that is short.
fn drawing(picture: &pictures::Picture, tool: bool) -> String {
    if tool {
        return format!("[picture: {}]", picture.name);
    }
    let source = pictures::bytes(&picture.blob).filter(|bytes| bytes.len() <= MAX_DRAWING_BYTES);
    match source.as_deref().and_then(|bytes| std::str::from_utf8(bytes).ok()) {
        Some(source) => format!("[drawing: {}]\n{source}", picture.name),
        None => format!("[drawing: {}, {}; its source is not included]", picture.name, picture.facts()),
    }
}

/// Whether a model called *name* reads pictures, as far as its name says. An
/// unknown name is "no": a server that cannot take a picture refuses the whole
/// request, and a person can always answer the question on the node.
pub fn reads_pictures(name: &str) -> bool {
    static KNOWN: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(concat!(
            r"^(gpt-4o|gpt-4\.[1-9]|gpt-4-turbo|gpt-([5-9]|[1-9]\d)|chatgpt-4o|o1$|o1-pro|o3|o4)",
            r"|^claude-(3|opus|sonnet|haiku|fable)",
            r"|^gemini-|^gemma-?[34]|^llama-?4|^grok-[4-9]|^pixtral|^mistral-(small|medium)-[3-9]",
            r"|llava|bakllava|moondream|minicpm-?v|internvl|molmo|smolvlm|glm-4\.?\d?v",
            r"|(^|[-_.])(vl|vlm|vision|omni)($|[-_.:\d])|\dvl($|[-_.:])",
        ))
        .expect("the names of models that read pictures")
    });
    let lower = name.trim().to_lowercase();
    let bare = lower.rsplit('/').next().unwrap_or(&lower);
    let text_only = ["embed", "rerank", "tts", "audio", "transcribe", "realtime", "codex-spark", "o3-mini"];
    !text_only.iter().any(|word| bare.contains(word)) && KNOWN.is_match(bare)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_goes_to_a_model_that_reads_it_and_a_note_to_the_others() {
        let picture = pictures::put("cat.png", pictures::ONE_PIXEL).unwrap();
        let history = [Message::user(format!("What is this?\n{}", picture.reference()))];
        let mut wire = wire_messages(&history, None, true);
        attach_pictures(&mut wire, true);
        assert_eq!(wire[0].content, "What is this?\n[picture: cat.png, attached]");
        assert_eq!(wire[0].images.len(), 1);
        assert!(wire[0].images[0].data_url().starts_with("data:image/png;base64,iVBOR"));

        let mut wire = wire_messages(&history, None, true);
        attach_pictures(&mut wire, false);
        assert!(wire[0].images.is_empty());
        assert!(wire[0].content.contains("cat.png, image/png, 1 × 1; not attached"), "{}", wire[0].content);
    }

    #[test]
    fn only_the_newest_pictures_travel_and_a_lost_one_is_named() {
        let picture = pictures::put("a.png", pictures::ONE_PIXEL).unwrap();
        let lost = pictures::Picture { blob: "0".repeat(64), ..picture.clone() };
        let mut history = vec![Message::user(lost.reference())];
        history.extend((0..MAX_IMAGES + 1).map(|_| Message::tool("view_file", "c", picture.reference())));
        history.push(Message::assistant(picture.reference()));
        let mut wire = wire_messages(&history, None, true);
        attach_pictures(&mut wire, true);
        assert!(wire[0].content.contains("no longer stored"));
        assert!(wire[1].content.contains("newer pictures"));
        assert_eq!(wire.iter().map(|m| m.images.len()).sum::<usize>(), MAX_IMAGES);
        assert_eq!(wire.last().unwrap().content, "[picture: a.png]");
    }

    #[test]
    fn a_drawing_is_its_source() {
        let picture = pictures::put("a.svg", b"<svg width='4' height='4'/>").unwrap();
        let mut wire = wire_messages(
            &[Message::user(picture.reference()), Message::tool("view_file", "c", picture.reference())],
            None,
            false,
        );
        attach_pictures(&mut wire, false);
        assert_eq!(wire[0].content, "[drawing: a.svg]\n<svg width='4' height='4'/>");
        assert_eq!(wire[1].content, "Tool Output:\n[picture: a.svg]");
    }

    #[test]
    fn a_models_name_says_whether_it_reads_pictures() {
        for name in [
            "openai/gpt-4o",
            "gpt-4.1-mini",
            "gpt-5.5",
            "claude-opus-5-5",
            "anthropic/claude-3-haiku",
            "gemini-3.8-flash",
            "google/gemma-3-27b-it",
            "qwen2.5vl:7b",
            "Qwen/Qwen3-VL-8B",
            "llava:13b",
            "llama-4-scout",
            "llama3.2-vision",
            "pixtral-12b",
            "nemotron-3.5-super-vl-free",
            "grok-4.7",
        ] {
            assert!(reads_pictures(name), "{name}");
        }
        for name in [
            "",
            "gpt-3.5-turbo",
            "gpt-4",
            "gpt-oss-120b",
            "gpt-5.3-codex-spark",
            "claude-2.1",
            "qwen3-8b",
            "deepseek-v4-pro",
            "mistral-7b",
            "llama-3.3-70b",
            "gemini-embedding-001",
            "o3-mini",
            "revlm2x",
        ] {
            assert!(!reads_pictures(name), "{name}");
        }
    }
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
