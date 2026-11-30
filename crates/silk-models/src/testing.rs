// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A scripted client: Python's `OpenAIClientMock`, demoted to what it always
//! was (SILK_RUST_PLAN §6.1, G11).
//!
//! Every test above the wire uses this instead of a server: it answers from
//! a script, produces the same normalised deltas a real client does, and can
//! be told to fail, to be cut mid-answer, or to hang until the request is
//! cancelled. The real HTTP paths are tested against a mock server
//! (`tests/mock_server.rs`), so a scripted client here cannot hide a wire
//! bug.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use silk_core::engine::{CancelToken, ModelError};

use crate::client::{Capabilities, ChatClient, ChatRequest, ModelDelta, ToolSupport};

/// What one request answers.
#[derive(Clone, Debug, PartialEq)]
pub enum Script {
    /// Deltas for the text, then a `stop`.
    Text(String),
    /// The deltas, then nothing: a cut stream, which is D43's case.
    Truncated(String),
    /// The request fails before any delta.
    Fail(String),
    /// An answer made of tool-call fragments (native transport), then a
    /// `tool_calls` finish.
    ToolCalls,
    /// One delta, then silence until the token is cancelled or the test
    /// gives up.
    Hang(String),
}

impl Script {
    pub fn text(text: impl Into<String>) -> Script {
        Script::Text(text.into())
    }

    pub fn fail(message: impl Into<String>) -> Script {
        Script::Fail(message.into())
    }

    pub fn truncated(text: impl Into<String>) -> Script {
        Script::Truncated(text.into())
    }

    pub fn tool_calls() -> Script {
        Script::ToolCalls
    }

    pub fn hang(first: impl Into<String>) -> Script {
        Script::Hang(first.into())
    }
}

/// A client that answers from a script, in order, and records what it was
/// asked.
pub struct ScriptedClient {
    name: String,
    script: Arc<Mutex<Vec<Script>>>,
    caps: Capabilities,
    /// A fixed prompt size; when set, `tokenize` answers it.
    pub fixed_tokens: Option<u32>,
    /// The requests seen, for assertions about messages and tools.
    pub seen: Arc<Mutex<Vec<ChatRequest>>>,
    pub requests: Arc<AtomicUsize>,
}

impl ScriptedClient {
    pub fn new(script: Script) -> Self {
        ScriptedClient::named("scripted", script)
    }

    pub fn named(name: impl Into<String>, script: Script) -> Self {
        ScriptedClient {
            name: name.into(),
            script: Arc::new(Mutex::new(vec![script])),
            caps: Capabilities { tools: ToolSupport::Fenced, ..Default::default() },
            fixed_tokens: None,
            seen: Arc::default(),
            requests: Arc::default(),
        }
    }

    /// Several answers, one per request.
    pub fn answers(scripts: Vec<Script>) -> Self {
        let mut client = ScriptedClient::named("scripted", Script::text(""));
        client.script = Arc::new(Mutex::new(scripts));
        client
    }

    pub fn with_capabilities(mut self, caps: Capabilities) -> Self {
        self.caps = caps;
        self
    }

    pub fn named_label(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    fn next_script(&self) -> Script {
        let mut script = self.script.lock().unwrap_or_else(|e| e.into_inner());
        if script.len() > 1 {
            script.remove(0)
        } else {
            script.first().cloned().unwrap_or(Script::Text(String::new()))
        }
    }
}

/// Python's test split: one delta per word, each with its space.
pub fn word_deltas(text: &str) -> Vec<String> {
    text.split(' ').map(|word| format!("{word} ")).collect()
}

fn script_stream(script: Script) -> BoxStream<'static, Result<ModelDelta, ModelError>> {
    match script {
        Script::Text(text) => {
            let mut deltas: Vec<Result<ModelDelta, ModelError>> =
                word_deltas(&text).into_iter().map(|d| Ok(ModelDelta::Text(d))).collect();
            deltas.push(Ok(ModelDelta::Done { finish_reason: Some("stop".into()) }));
            stream::iter(deltas).boxed()
        }
        Script::Truncated(text) => {
            let deltas: Vec<Result<ModelDelta, ModelError>> =
                word_deltas(&text).into_iter().map(|d| Ok(ModelDelta::Text(d))).collect();
            stream::iter(deltas).boxed()
        }
        Script::Fail(message) => stream::once(async move { Err(ModelError(message)) }).boxed(),
        Script::ToolCalls => {
            let deltas = vec![
                Ok(ModelDelta::ToolCall {
                    index: 0,
                    id: Some("call_1".into()),
                    name_part: Some("read_file".into()),
                    args_part: Some("{\"path\":".into()),
                }),
                Ok(ModelDelta::ToolCall {
                    index: 0,
                    id: None,
                    name_part: None,
                    args_part: Some("\"notes.txt\"}".into()),
                }),
                Ok(ModelDelta::Done { finish_reason: Some("tool_calls".into()) }),
            ];
            stream::iter(deltas).boxed()
        }
        Script::Hang(first) => {
            let first = Ok(ModelDelta::Text(first));
            stream::once(async move { first })
                .chain(stream::once(async {
                    tokio::time::sleep(Duration::from_secs(3600)).await;
                    Ok(ModelDelta::Done { finish_reason: None })
                }))
                .boxed()
        }
    }
}

#[async_trait]
impl ChatClient for ScriptedClient {
    fn label(&self) -> String {
        format!("scripted:{}", self.name)
    }

    fn base_url(&self) -> &str {
        "scripted://local"
    }

    fn capabilities(&self) -> &Capabilities {
        &self.caps
    }

    fn headers(&self) -> BTreeMap<String, String> {
        BTreeMap::new()
    }

    fn stream(
        &self,
        req: ChatRequest,
        cancel: CancelToken,
    ) -> BoxStream<'static, Result<ModelDelta, ModelError>> {
        self.requests.fetch_add(1, Ordering::SeqCst);
        self.seen.lock().unwrap_or_else(|e| e.into_inner()).push(req);
        let script = self.next_script();
        match script {
            Script::Hang(_) => {
                let deltas = script_stream(script);
                stream::unfold((deltas, cancel), |(mut deltas, cancel)| async move {
                    tokio::select! {
                        item = deltas.next() => item.map(|item| (item, (deltas, cancel))),
                        _ = cancel.cancelled() => None,
                    }
                })
                .boxed()
            }
            other => script_stream(other),
        }
    }

    async fn tokenize(&self, text: &str) -> Result<u32, ModelError> {
        Ok(self.fixed_tokens.unwrap_or_else(|| crate::client::estimate_tokens(text)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_scripted_answer_streams_word_by_word() {
        let client = ScriptedClient::new(Script::text("one two"));
        let mut stream = client.stream(ChatRequest::default(), CancelToken::new());
        let mut items = Vec::new();
        while let Some(item) = stream.next().await {
            items.push(item.unwrap());
        }
        assert_eq!(items[0], ModelDelta::Text("one ".into()));
        assert_eq!(items.last().unwrap(), &ModelDelta::Done { finish_reason: Some("stop".into()) });
        drop(stream);
        assert_eq!(client.requests.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn the_script_advances_and_the_last_answer_sticks() {
        let client = ScriptedClient::answers(vec![Script::text("a"), Script::text("b")]);
        assert_eq!(client.next_script(), Script::text("a"));
        assert_eq!(client.next_script(), Script::text("b"));
        assert_eq!(client.next_script(), Script::text("b"));
    }
}
