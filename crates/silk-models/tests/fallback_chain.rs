// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The fallback chain under a real agent loop: D87 (retry a transient
//! failure on the same model) and D89 (move down the chain when retrying
//! cannot help), end to end over HTTP against a mock server.
//!
//! These are the tests that would have caught a chain that looks right in
//! isolation but never actually advances, because the retry budget, the
//! `emitted == 0` guard and `advance_model` have to agree with one another.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value as J};
use silk_core::{AgentLoop, RetryPolicy, RunEvent, RunInput, RunOutcome};
use silk_models::{GraphEngine, OpenAiCompat, ResolvedModel};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Script {
    /// The first attempt on `flaky` is a 503; the second answers.
    RetryOnce,
    /// `flaky` is refused outright: a 400, which no retry can fix.
    Terminal,
    /// `flaky` is always 503: the retry budget runs out and the chain
    /// advances.
    Always503,
}

struct Seen {
    models: Vec<String>,
}

struct MockServer {
    base_url: String,
    seen: Arc<Mutex<Seen>>,
    handle: tokio::task::JoinHandle<()>,
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

impl MockServer {
    async fn start(script: Script) -> MockServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Seen { models: Vec::new() }));
        let seen_for_task = seen.clone();
        let handle = tokio::spawn(async move {
            let mut attempts: Vec<(String, usize)> = Vec::new();
            loop {
                let Ok((stream, _)) = listener.accept().await else { return };
                let seen = seen_for_task.clone();
                let attempt = attempts.clone();
                let mut next = attempts.clone();
                // Handle one connection at a time: a chain test wants a
                // deterministic order, not concurrency.
                let outcome = handle_connection(stream, seen, script, &attempt).await;
                if let Some((model, count)) = outcome {
                    match next.iter_mut().find(|(name, _)| name == &model) {
                        Some(entry) => entry.1 = count,
                        None => next.push((model, count)),
                    }
                    attempts = next;
                }
            }
        });
        MockServer { base_url: format!("http://127.0.0.1:{port}/v1"), seen, handle }
    }

    fn client(&self, model: &str) -> OpenAiCompat {
        OpenAiCompat::local(reqwest::Client::new(), &self.base_url, model)
            .with_capabilities(silk_models::openai::llama_capabilities(Some(8192)))
    }

    fn requests_to(&self, model: &str) -> usize {
        self.seen.lock().unwrap().models.iter().filter(|m| *m == model).count()
    }
}

/// Answer one request; returns the model and how many attempts it has had.
async fn handle_connection(
    mut stream: TcpStream,
    seen: Arc<Mutex<Seen>>,
    script: Script,
    attempts: &[(String, usize)],
) -> Option<(String, usize)> {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let read = stream.read(&mut chunk).await.ok()?;
        if read == 0 {
            return None;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if let Some(pos) = find_headers_end(&buffer) {
            break pos;
        }
    };
    let head = String::from_utf8_lossy(&buffer[..header_end]).to_string();
    let length: usize = head
        .lines()
        .find_map(|line| {
            let lower = line.to_ascii_lowercase();
            lower.strip_prefix("content-length:").and_then(|value| value.trim().parse::<usize>().ok())
        })
        .unwrap_or(0);
    let body_start = header_end + 4;
    while buffer.len() < body_start + length {
        let read = stream.read(&mut chunk).await.ok()?;
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
    }
    let body: J = serde_json::from_slice(&buffer[body_start..]).unwrap_or(J::Null);
    let path = head.split_whitespace().nth(1).unwrap_or("/").to_string();

    if path.starts_with("/tokenize") {
        let text = body.get("content").and_then(|c| c.as_str()).unwrap_or("");
        let tokens: Vec<u32> = (0..text.split_whitespace().count().max(1) as u32).collect();
        return respond_json(&mut stream, 200, &json!({"tokens": tokens}))
            .await
            .then_some(())
            .map(|_| ("".into(), 0));
    }

    // The client labels itself `custom:<model>`, so the mock keys on the
    // bare model name.
    let model = body.get("model").and_then(|m| m.as_str()).unwrap_or("");
    let model = model.rsplit(':').next().unwrap_or(model).to_string();
    {
        let mut seen = seen.lock().unwrap();
        seen.models.push(model.clone());
    }
    let attempt = attempts.iter().find(|(name, _)| name == &model).map(|(_, count)| *count).unwrap_or(0) + 1;

    let after = Some((model.clone(), attempt));

    if model == "good" {
        let _ = sse_text(&mut stream, "recovered on the second model").await;
        return after;
    }

    match script {
        Script::RetryOnce => {
            if attempt == 1 {
                let _ = respond_json(
                    &mut stream,
                    503,
                    &json!({"error": {"message": "the server is restarting"}}),
                )
                .await;
            } else {
                let _ = sse_text(&mut stream, "recovered after a retry").await;
            }
        }
        Script::Terminal => {
            let _ = respond_json(
                &mut stream,
                400,
                &json!({"error": {"message": "this model cannot do that", "type": "invalid_request_error"}}),
            )
            .await;
        }
        Script::Always503 => {
            let _ = respond_json(&mut stream, 503, &json!({"error": {"message": "still down"}})).await;
        }
    }
    after
}

fn find_headers_end(buffer: &[u8]) -> Option<usize> {
    buffer.windows(4).position(|w| w == b"\r\n\r\n")
}

async fn respond_json(stream: &mut TcpStream, status: u16, body: &J) -> bool {
    let text = body.to_string();
    let head = format!(
        "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        text.len()
    );
    stream.write_all(head.as_bytes()).await.is_ok() && stream.write_all(text.as_bytes()).await.is_ok()
}

async fn sse_text(stream: &mut TcpStream, text: &str) -> bool {
    let chunks = [
        json!({"choices": [{"delta": {"content": text}, "index": 0}]}).to_string(),
        json!({"choices": [{"delta": {}, "finish_reason": "stop", "index": 0}]}).to_string(),
        "[DONE]".to_string(),
    ];
    let mut body = String::new();
    for chunk in chunks {
        body.push_str(&format!("data: {chunk}\n\n"));
    }
    let head = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await.is_ok() && stream.write_all(body.as_bytes()).await.is_ok()
}

fn chain(server: &MockServer) -> GraphEngine {
    GraphEngine::new(vec![
        ResolvedModel::new(Arc::new(server.client("flaky"))),
        ResolvedModel::new(Arc::new(server.client("good"))),
    ])
}

fn retry_policy(retries: u32) -> RetryPolicy {
    RetryPolicy { retries, base: Duration::from_millis(1), jitter: 0.0 }
}

fn switches(events: &[RunEvent]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match &event.event {
            silk_wire::StreamEvent::ModelSwitch { from_model, to_model, .. } => {
                Some(format!("{from_model} → {to_model}"))
            }
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_transient_failure_is_retried_on_the_same_model() {
    let server = MockServer::start(Script::RetryOnce).await;
    let mut run = AgentLoop::new(Box::new(chain(&server))).retry(retry_policy(2));
    let mut events: Vec<RunEvent> = Vec::new();
    let outcome = run.run(RunInput::text("hello"), &mut events).await;

    assert!(matches!(outcome, RunOutcome::Final { .. }), "{outcome:?}");
    assert_eq!(outcome.text().trim(), "recovered after a retry");
    // Twice on the first model, and the chain never moved: a 503 is a
    // "try again", not a "give up" (D87).
    assert_eq!(server.requests_to("flaky"), 2);
    assert_eq!(server.requests_to("good"), 0);
    assert!(switches(&events).is_empty(), "{:?}", switches(&events));
}

#[tokio::test]
async fn a_terminal_failure_advances_to_the_next_model() {
    let server = MockServer::start(Script::Terminal).await;
    let mut run = AgentLoop::new(Box::new(chain(&server))).retry(retry_policy(3));
    let mut events: Vec<RunEvent> = Vec::new();
    let outcome = run.run(RunInput::text("hello"), &mut events).await;

    assert!(matches!(outcome, RunOutcome::Final { .. }), "{outcome:?}");
    assert_eq!(outcome.text().trim(), "recovered on the second model");
    // A 400 is not retried: retrying cannot change the answer (D89).
    assert_eq!(server.requests_to("flaky"), 1);
    assert_eq!(server.requests_to("good"), 1);
    let switches = switches(&events);
    assert_eq!(switches.len(), 1, "{switches:?}");
    assert!(switches[0].ends_with("flaky → custom:good"), "{switches:?}");
    assert!(
        events.iter().any(
            |e| matches!(&e.event, silk_wire::StreamEvent::ModelSwitch { kind, .. } if kind == "terminal")
        ),
        "{:?}",
        events.iter().map(|e| e.kind()).collect::<Vec<_>>()
    );
}

#[tokio::test]
async fn a_transient_failure_that_outlasts_the_retry_budget_advances() {
    let server = MockServer::start(Script::Always503).await;
    let mut run = AgentLoop::new(Box::new(chain(&server))).retry(retry_policy(1));
    let mut events: Vec<RunEvent> = Vec::new();
    let outcome = run.run(RunInput::text("hello"), &mut events).await;

    assert!(matches!(outcome, RunOutcome::Final { .. }), "{outcome:?}");
    assert_eq!(outcome.text().trim(), "recovered on the second model");
    // One attempt plus one retry, then the chain advances rather than
    // failing the run.
    assert_eq!(server.requests_to("flaky"), 2);
    assert_eq!(server.requests_to("good"), 1);
    assert_eq!(switches(&events).len(), 1);
}

#[tokio::test]
async fn a_chain_with_nobody_left_reports_the_failure_instead_of_hanging() {
    let server = MockServer::start(Script::Terminal).await;
    let engine = GraphEngine::new(vec![ResolvedModel::new(Arc::new(server.client("flaky")))]);
    let mut run = AgentLoop::new(Box::new(engine)).retry(retry_policy(2));
    let mut events: Vec<RunEvent> = Vec::new();
    let outcome = run.run(RunInput::text("hello"), &mut events).await;

    match outcome {
        RunOutcome::ModelError { kind, message } => {
            assert_eq!(kind.as_str(), "terminal", "{kind:?}");
            assert!(message.contains("cannot do that"), "{message}");
        }
        other => panic!("expected a model error, got {other:?}"),
    }
    assert_eq!(server.requests_to("flaky"), 1);
}
