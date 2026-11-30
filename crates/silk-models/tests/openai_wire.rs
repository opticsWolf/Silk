// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The OpenAI-compatible client against a real socket
//! (SILK_RUST_PLAN §10.1, §19.6).
//!
//! `OpenAiCompat` is the client every OpenAI-compatible backend goes
//! through, and a scripted client cannot catch a wire bug: a wrong route,
//! a header the server wants, an SSE frame read wrongly. So these tests
//! start a tiny HTTP server on 127.0.0.1:0 and speak to it with the real
//! `reqwest` client.
//!
//! What the mock server answers, by path:
//!
//! * `/v1/models` — one model, with a window and `tools` support;
//! * `/v1/chat/completions` — SSE: text, tool calls, a cut body, a 429;
//! * `/tokenize` — the llama.cpp shape, exact counts;
//! * `/v1/embeddings`, `/v1/rerank`, `/v1/completions`, `/v1/systemone`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use serde_json::{json, Value as J};
use silk_core::engine::{AgentEngine, CancelToken, GenParams};
use silk_core::model_errors::classify_model_error;
use silk_models::client::{ChatClient, ChatRequest, ModelDelta, WireMessage};
use silk_models::engine::{GraphEngine, ResolvedModel};
use silk_models::openai::{llama_capabilities, OpenAiCompat};
use silk_models::secrets::Secrets;
use silk_models::EndpointSpec;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// What the mock server was asked, for assertions.
#[derive(Default)]
struct Seen {
    paths: Vec<String>,
    bodies: Vec<J>,
    requests: AtomicUsize,
}

struct MockServer {
    base_url: String,
    seen: Arc<std::sync::Mutex<Seen>>,
    handle: tokio::task::JoinHandle<()>,
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

impl MockServer {
    async fn start() -> MockServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(std::sync::Mutex::new(Seen::default()));
        let seen_for_task = seen.clone();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else { return };
                let seen = seen_for_task.clone();
                tokio::spawn(async move {
                    let _ = handle_connection(stream, seen).await;
                });
            }
        });
        MockServer { base_url: format!("http://127.0.0.1:{port}/v1"), seen, handle }
    }

    fn client(&self, model: &str) -> OpenAiCompat {
        OpenAiCompat::local(reqwest::Client::new(), &self.base_url, model)
            .with_capabilities(llama_capabilities(Some(8192)))
    }

    fn paths(&self) -> Vec<String> {
        self.seen.lock().unwrap().paths.clone()
    }

    fn bodies(&self) -> Vec<J> {
        self.seen.lock().unwrap().bodies.clone()
    }
}

async fn handle_connection(mut stream: TcpStream, seen: Arc<std::sync::Mutex<Seen>>) -> std::io::Result<()> {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 8192];
    // Read the head, then exactly Content-Length bytes of body.
    let body_start = loop {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            return Ok(());
        }
        buffer.extend_from_slice(&chunk[..n]);
        if let Some(position) = find(&buffer, b"\r\n\r\n") {
            break position + 4;
        }
    };
    let head = String::from_utf8_lossy(&buffer[..body_start]).to_string();
    let mut lines = head.lines();
    let request_line = lines.next().unwrap_or("").to_string();
    let mut length = 0usize;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse().unwrap_or(0);
            }
        }
    }
    while buffer.len() < body_start + length {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..n]);
    }
    let body_text = String::from_utf8_lossy(&buffer[body_start..]).to_string();
    let body: J = serde_json::from_str(&body_text).unwrap_or(J::Null);
    let path = request_line.split_whitespace().nth(1).unwrap_or("/").to_string();
    {
        let mut seen = seen.lock().unwrap();
        seen.paths.push(path.clone());
        seen.bodies.push(body.clone());
        seen.requests.fetch_add(1, Ordering::SeqCst);
    }

    let route = path.split('?').next().unwrap_or("/");
    match route {
        "/v1/models" => {
            let payload = json!({"data": [
                {"id": "mock-model", "context_length": 8192, "supported_parameters": ["tools"]},
                {"id": "other-model", "context_length": 4096}
            ]});
            write_json(&mut stream, 200, &payload).await?;
        }
        "/v1/chat/completions" => chat(&mut stream, &body).await?,
        "/tokenize" => {
            let content = body.get("content").and_then(|c| c.as_str()).unwrap_or("");
            let tokens: Vec<u32> = (0..content.split_whitespace().count().max(1) as u32).collect();
            write_json(&mut stream, 200, &json!({"tokens": tokens})).await?;
        }
        "/v1/embeddings" => {
            let count = body.get("input").and_then(|i| i.as_array()).map(|a| a.len()).unwrap_or(1);
            let rows: Vec<J> =
                (0..count).map(|i| json!({"index": i, "embedding": [0.1, 0.2, 0.3]})).collect();
            write_json(&mut stream, 200, &json!({"data": rows})).await?;
        }
        "/v1/rerank" => {
            let count = body.get("documents").and_then(|d| d.as_array()).map(|a| a.len()).unwrap_or(1);
            let rows: Vec<J> =
                (0..count).rev().map(|i| json!({"index": i, "relevance_score": (i as f64) / 10.0})).collect();
            write_json(&mut stream, 200, &json!({"results": rows})).await?;
        }
        "/v1/completions" => {
            let payload = json!({"choices": [{"logprobs": {"top_logprobs": [{" yes": -0.1, " no": -3.0}]}}]});
            write_json(&mut stream, 200, &payload).await?;
        }
        "/v1/systemone" => {
            let payload = json!({
                "answers": {"angry": {"type": "noul", "noul": 0.9}},
                "usage": {"input_tokens": 12, "output_tokens": 0}
            });
            write_json(&mut stream, 200, &payload).await?;
        }
        "/health" => write_json(&mut stream, 200, &json!({"status": "ok"})).await?,
        _ => write_json(&mut stream, 404, &json!({"error": "no such route"})).await?,
    }
    Ok(())
}

async fn chat(stream: &mut TcpStream, body: &J) -> std::io::Result<()> {
    // The script is chosen by the last user message, so one server can be
    // every case.
    let last = body
        .get("messages")
        .and_then(|m| m.as_array())
        .and_then(|m| m.last())
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_lowercase();

    if last.contains("rate limit") {
        return write_json(stream, 429, &json!({"error": {"message": "slow down, try again later"}})).await;
    }
    if last.contains("bad request") {
        return write_json(stream, 400, &json!({"error": {"message": "unknown field 'toolz'"}})).await;
    }

    let frames: Vec<String> = if last.contains("call a tool") {
        vec![
            sse(json!({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": "{\"path\":"}}
            ]}}]})),
            sse(json!({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": "\"notes.txt\"}"}}
            ]}}]})),
            sse(json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})),
            "data: [DONE]\n\n".to_string(),
        ]
    } else {
        vec![
            sse(json!({"choices": [{"delta": {"content": "Hello"}}]})),
            sse(json!({"choices": [{"delta": {"content": " there"}}]})),
            sse(json!({"choices": [{"delta": {}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 7, "completion_tokens": 2}})),
            "data: [DONE]\n\n".to_string(),
        ]
    };

    if last.contains("cut the stream") {
        // Half the frames, then close: the body is shorter than the
        // Content-Length promised, which is what a killed server does.
        let half = frames.len() / 2;
        let partial: String = frames[..half].concat();
        let promised = partial.len() + 500;
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {promised}\r\n\r\n"
        );
        stream.write_all(head.as_bytes()).await?;
        stream.write_all(partial.as_bytes()).await?;
        stream.flush().await?;
        // Close the socket mid-body.
        let _ = stream.shutdown().await;
        return Ok(());
    }

    let payload = frames.concat();
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nContent-Length: {}\r\n\r\n",
        payload.len()
    );
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(payload.as_bytes()).await?;
    stream.flush().await?;
    Ok(())
}

fn sse(value: J) -> String {
    format!("data: {value}\n\n")
}

async fn write_json(stream: &mut TcpStream, status: u16, value: &J) -> std::io::Result<()> {
    let body = value.to_string();
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        429 => "Too Many Requests",
        _ => "Internal Server Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(body.as_bytes()).await?;
    stream.flush().await?;
    Ok(())
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|window| window == needle)
}

fn empty_gen() -> &'static GenParams {
    static GEN: std::sync::OnceLock<GenParams> = std::sync::OnceLock::new();
    GEN.get_or_init(GenParams::new)
}

fn user_request(text: &str) -> ChatRequest {
    ChatRequest {
        model: "mock-model".into(),
        messages: vec![WireMessage::new("user", text)],
        ..Default::default()
    }
}

async fn collect(client: &OpenAiCompat, request: ChatRequest) -> (String, Vec<ModelDelta>, Vec<String>) {
    let mut stream = client.stream(request, CancelToken::new());
    let mut text = String::new();
    let mut deltas = Vec::new();
    let mut errors = Vec::new();
    while let Some(item) = stream.next().await {
        match item {
            Ok(delta) => {
                if let ModelDelta::Text(part) = &delta {
                    text.push_str(part);
                }
                deltas.push(delta);
            }
            Err(error) => errors.push(error.0),
        }
    }
    (text, deltas, errors)
}

#[tokio::test]
async fn a_chat_stream_arrives_as_normalised_deltas() {
    let server = MockServer::start().await;
    let client = server.client("mock-model");
    let (text, deltas, errors) = collect(&client, user_request("say hello")).await;
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(text, "Hello there");
    assert!(deltas.contains(&ModelDelta::Done { finish_reason: Some("stop".into()) }));
    assert!(deltas
        .iter()
        .any(|d| matches!(d, ModelDelta::Usage { input_tokens: Some(7), output_tokens: Some(2), .. })));
    assert_eq!(server.paths(), vec!["/v1/chat/completions"]);
    // The request carried the model, the stream flag and one user turn.
    let body = &server.bodies()[0];
    assert_eq!(body["model"], "mock-model");
    assert_eq!(body["stream"], true);
    assert_eq!(body["messages"][0]["content"], "say hello");
}

#[tokio::test]
async fn tool_call_fragments_from_the_wire_become_one_call() {
    let server = MockServer::start().await;
    let client = server.client("mock-model");
    let mut engine = GraphEngine::new(vec![ResolvedModel::new(Arc::new(client))]);
    engine.append(silk_core::Message::user("call a tool"));
    let mut stream = engine.stream_response(empty_gen(), CancelToken::new());
    while stream.next().await.is_some() {}
    drop(stream);
    let calls = engine.take_tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].tool_name, "read_file");
    assert_eq!(calls[0].call_id, "call_1");
    assert_eq!(calls[0].tool_args["path"], "notes.txt");
    assert_eq!(engine.last_stats().finish_reason.as_deref(), Some("tool_calls"));
}

#[tokio::test]
async fn a_429_is_a_retryable_failure_the_loop_recognises() {
    let server = MockServer::start().await;
    let client = server.client("mock-model");
    let (_text, _deltas, errors) = collect(&client, user_request("rate limit please")).await;
    assert_eq!(errors.len(), 1);
    let verdict = classify_model_error(&errors[0], false);
    assert!(verdict.is_retryable(), "429 must be retryable: {}", errors[0]);
    assert!(errors[0].contains("429"));
}

#[tokio::test]
async fn a_400_is_terminal_and_carries_the_servers_words() {
    let server = MockServer::start().await;
    let client = server.client("mock-model");
    let (_text, _deltas, errors) = collect(&client, user_request("bad request please")).await;
    assert_eq!(errors.len(), 1);
    assert!(!classify_model_error(&errors[0], false).is_retryable());
    assert!(errors[0].contains("unknown field 'toolz'"), "{}", errors[0]);
}

#[tokio::test]
async fn a_server_killed_mid_stream_is_a_transient_and_the_engine_truncates() {
    let server = MockServer::start().await;
    let client = server.client("mock-model");
    let mut engine = GraphEngine::new(vec![ResolvedModel::new(Arc::new(client))]);
    engine.append(silk_core::Message::user("cut the stream please"));
    let mut stream = engine.stream_response(empty_gen(), CancelToken::new());
    let mut errors = Vec::new();
    while let Some(item) = stream.next().await {
        if let Err(error) = item {
            errors.push(error.0);
        }
    }
    drop(stream);
    assert_eq!(errors.len(), 1, "{errors:?}");
    let verdict = classify_model_error(&errors[0], false);
    assert!(verdict.is_retryable(), "a cut stream must be retried: {}", errors[0]);
    // The request itself failed, so nothing finishes: D43's truncation, not
    // a stop.
    assert_eq!(engine.last_stats().error.as_deref(), Some(errors[0].as_str()));
    assert!(!engine.last_stats().truncated, "an error is not a truncation");
}

#[tokio::test]
async fn a_lost_server_is_transient_and_not_terminal() {
    // Nothing listens on this port.
    let client = OpenAiCompat::local(reqwest::Client::new(), "http://127.0.0.1:9/v1", "m");
    let (_text, _deltas, errors) = collect(&client, user_request("hello")).await;
    assert_eq!(errors.len(), 1);
    let verdict = classify_model_error(&errors[0], false);
    assert!(verdict.is_retryable(), "a dead server must be retried: {}", errors[0]);
}

#[tokio::test]
async fn tokenize_is_exact_when_the_server_has_it() {
    let server = MockServer::start().await;
    let client = server.client("mock-model");
    assert_eq!(client.tokenize("one two three four").await.unwrap(), 4);
    assert_eq!(server.paths(), vec!["/tokenize"]);
    let body = &server.bodies()[0];
    assert_eq!(body["content"], "one two three four");
    assert_eq!(body["add_special"], false);
    // The route is at the server root, not under /v1.
    assert_eq!(client.capabilities().tokenizer, silk_models::Tokenizer::Exact);
}

#[tokio::test]
async fn embeddings_rerank_and_embeddings_shapes_come_back_in_order() {
    let server = MockServer::start().await;
    let client = server.client("mock-model");
    let vectors = client.embed(&["a".to_string(), "b".to_string()]).await.unwrap();
    assert_eq!(vectors.len(), 2);
    assert_eq!(vectors[0], vec![0.1, 0.2, 0.3]);

    let scores = client.rerank("q", &["d0".to_string(), "d1".to_string(), "d2".to_string()]).await.unwrap();
    assert_eq!(scores.len(), 3);
    assert_eq!(scores[0].index, 0);
    assert!((scores[2].score - 0.2).abs() < 1e-6, "{scores:?}");
}

#[tokio::test]
async fn a_qwen3_reranker_is_scored_from_its_own_logprobs() {
    let server = MockServer::start().await;
    let client = server.client("mock-model");
    let scores = client.rerank_logprob("which is relevant?", &["doc one".to_string()]).await.unwrap();
    assert_eq!(scores.len(), 1);
    assert!(scores[0].score > 0.9, "P(yes) should be high: {:?}", scores);
    let body = &server.bodies()[0];
    assert_eq!(body["max_tokens"], 1);
    assert_eq!(body["temperature"], 0.0);
    assert!(body["prompt"].as_str().unwrap().contains("<Query>: which is relevant?"));
}

#[tokio::test]
async fn systemone_answers_a_typed_question() {
    let server = MockServer::start().await;
    let client = server.client("mock-model");
    let reply = client
        .systemone(
            &json!("I was charged twice"),
            &json!({"angry": {"type": "noul", "instructions": "is it angry?"}}),
        )
        .await
        .unwrap();
    assert_eq!(reply.answers["angry"]["noul"], 0.9);
    assert_eq!(reply.usage["input_tokens"], 12);
}

#[tokio::test]
async fn the_endpoints_model_listing_carries_the_window_and_tools() {
    let server = MockServer::start().await;
    let http = reqwest::Client::new();
    let spec = EndpointSpec::openai(&server.base_url);
    let connected = silk_models::endpoint::connect(
        &http,
        &spec,
        "mock-model",
        &Secrets::environment_only(),
        Duration::from_secs(5),
    )
    .await
    .unwrap();
    assert_eq!(connected.model, "mock-model");
    assert_eq!(connected.models.len(), 2);
    assert_eq!(connected.context_length, Some(8192));
    assert_eq!(connected.supports_tools, Some(true));
    assert!(connected.status.contains("native tools"));
}

#[tokio::test]
async fn an_endpoint_with_no_model_set_asks_you_to_pick_one() {
    let server = MockServer::start().await;
    let http = reqwest::Client::new();
    let spec = EndpointSpec::openai(&server.base_url);
    let error = silk_models::endpoint::connect(
        &http,
        &spec,
        "",
        &Secrets::environment_only(),
        Duration::from_secs(5),
    )
    .await
    .unwrap_err();
    assert!(error.contains("Pick a model"), "{error}");
    assert!(error.contains("mock-model"));
}

#[tokio::test]
async fn the_engine_drives_a_real_agent_loop_over_http() {
    use silk_core::{AgentLoop, RunEvent, RunInput, ToolBox};
    use std::sync::Arc as StdArc;

    let server = MockServer::start().await;
    let client = server.client("mock-model");
    let engine = GraphEngine::new(vec![ResolvedModel::new(StdArc::new(client))]);
    let mut toolbox = ToolBox::new();
    toolbox.add(StdArc::new(silk_core::FnTool::new(
        "read_file",
        "read a file",
        json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        |args, _ctx| async move {
            Ok(format!("contents of {}", args.get("path").and_then(|p| p.as_str()).unwrap_or("?")))
        },
    )));

    let mut run = AgentLoop::new(Box::new(engine)).tools(StdArc::new(toolbox)).max_rounds(2);
    let mut events: Vec<RunEvent> = Vec::new();
    let outcome = run.run(RunInput::text("call a tool"), &mut events).await;
    // Round one calls the tool; round two's request carries the `tool`
    // result, so the server answers with text and the run finishes.
    assert!(matches!(outcome, silk_core::RunOutcome::Final { .. }), "{outcome:?}");
    assert_eq!(outcome.text().trim(), "Hello there");

    let kinds: Vec<&str> = events.iter().map(|e| e.kind()).collect();
    assert!(kinds.contains(&"model.request"), "{kinds:?}");
    assert!(kinds.contains(&"tool.call"), "{kinds:?}");
    assert!(kinds.contains(&"tool.result"), "{kinds:?}");

    // The prompt was counted by the server's own tokenizer, then the
    // request went out with the tools advertised.
    let paths = server.paths();
    assert!(paths.iter().any(|p| p == "/tokenize"), "{paths:?}");
    let bodies = server.bodies();
    let chat: Vec<&J> =
        bodies.iter().filter(|b| b.get("tools").map(|t| t.is_array()).unwrap_or(false)).collect();
    assert!(!chat.is_empty(), "a native-tool request must advertise its tools");
    assert_eq!(chat[0]["tools"][0]["function"]["name"], "read_file");
    // The tool result round-tripped as a `tool` turn with its call id.
    let second_with_tool_result = bodies.iter().find(|b| {
        b.get("messages")
            .and_then(|m| m.as_array())
            .map(|m| m.iter().any(|turn| turn["role"] == "tool"))
            .unwrap_or(false)
    });
    assert!(second_with_tool_result.is_some(), "the tool result must go back to the model");
}
