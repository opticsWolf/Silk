// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The Gemini client keeps its key out of everything a person can see.
//!
//! `secrets.rs` promises a key stays out of "every status line, tooltip
//! and log", and a `ModelFailure` is exactly what reaches all three: the
//! message lands in `RequestStats::error`, in the loop's classification
//! and in the terminal. So the key travels as `x-goog-api-key`, never as a
//! query parameter, and no error text may carry it.
//!
//! The tests below point a real `Gemini` client at `127.0.0.1`: a server
//! that answers 500, one that closes mid-stream, and a port nobody listens
//! on. A fourth case records the request head and proves the header went
//! out with the key in it.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use serde_json::json;
use silk_core::engine::{CancelToken, ModelError};
use silk_models::client::{ChatClient, ChatRequest, ModelDelta, WireMessage};
use silk_models::endpoint::Api;
use silk_models::errors::{http_failure, stream_failure, transport_failure};
use silk_models::providers::Gemini;
use silk_models::secrets::SecretResolver;
use silk_models::EndpointSpec;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// Recognisable on purpose: if it shows up anywhere, a test says where.
const KEY: &str = "SILK-TEST-KEY-9f3c1d-NOT-A-REAL-KEY";
const KEY_NAME: &str = "SILK_TEST_GEMINI_KEY";

/// The only credential the resolver knows, by name (D22).
struct OneKey;

impl SecretResolver for OneKey {
    fn resolve(&self, name: &str) -> Option<String> {
        (name == KEY_NAME).then(|| KEY.to_string())
    }
}

/// One request as the server saw it.
#[derive(Clone, Debug, Default)]
struct Request {
    /// The request target, query string included.
    target: String,
    headers: Vec<(String, String)>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(header, _)| header.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

#[derive(Default)]
struct Seen {
    requests: Mutex<Vec<Request>>,
    accepted: AtomicUsize,
}

/// What the mock server does after it has read the request.
#[derive(Clone, Copy)]
enum Script {
    /// `500`, with the request target echoed back in the body — a server
    /// that repeats what it was asked, so a key in the URL would land in
    /// the failure detail too.
    Answer500,
    /// SSE headers, one partial event, then the socket closes.
    CutMidStream,
    /// A well-formed generation.
    Answer,
}

struct MockServer {
    base: String,
    seen: Arc<Seen>,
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
        let seen = Arc::new(Seen::default());
        let task_seen = seen.clone();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else { return };
                task_seen.accepted.fetch_add(1, Ordering::SeqCst);
                let seen = task_seen.clone();
                tokio::spawn(async move {
                    let _ = answer(stream, script, seen).await;
                });
            }
        });
        MockServer { base: format!("http://127.0.0.1:{port}/v1"), seen, handle }
    }

    fn client(&self) -> Gemini {
        let mut spec = EndpointSpec::openai(&self.base);
        spec.provider = "gemini".into();
        spec.api = Api::Gemini;
        spec.credential = KEY_NAME.into();
        Gemini::new(reqwest::Client::new(), spec, "gemini-2.0-flash", &OneKey).expect("the test key resolves")
    }

    fn requests(&self) -> Vec<Request> {
        self.seen.requests.lock().unwrap().clone()
    }
}

/// A "server" that is only a port: bound, then closed again.
async fn a_closed_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    for _ in 0..50 {
        if TcpStream::connect(("127.0.0.1", port)).await.is_err() {
            return port;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    port
}

async fn answer(mut stream: TcpStream, script: Script, seen: Arc<Seen>) -> std::io::Result<()> {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        let read = stream.read(&mut chunk).await?;
        if read == 0 {
            return Ok(());
        }
        buffer.extend_from_slice(&chunk[..read]);
        if let Some(position) = find(&buffer, b"\r\n\r\n") {
            break position + 4;
        }
    };
    let head = String::from_utf8_lossy(&buffer[..head_end]).to_string();
    let mut lines = head.lines();
    let request_line = lines.next().unwrap_or("").to_string();
    let mut request = Request {
        target: request_line.split_whitespace().nth(1).unwrap_or("/").to_string(),
        headers: Vec::new(),
    };
    let mut length = 0usize;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            let name = name.trim().to_string();
            let value = value.trim().to_string();
            if name.eq_ignore_ascii_case("content-length") {
                length = value.parse().unwrap_or(0);
            }
            request.headers.push((name, value));
        }
    }
    while buffer.len() < head_end + length {
        let read = stream.read(&mut chunk).await?;
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
    }
    seen.requests.lock().unwrap().push(request.clone());

    match script {
        Script::Answer500 => {
            // The body repeats the target: whatever was in the URL comes
            // back in the failure detail.
            let body = json!({"error": {"message": format!("bad request for {}", request.target)}});
            write_json(&mut stream, 500, &body).await
        }
        Script::CutMidStream => {
            let partial =
                format!("data: {}\n\n", json!({"candidates": [{"content": {"parts": [{"text": "half"}]}}]}));
            let promised = partial.len() + 400;
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {promised}\r\n\r\n"
            );
            stream.write_all(head.as_bytes()).await?;
            stream.write_all(partial.as_bytes()).await?;
            stream.flush().await?;
            let _ = stream.shutdown().await;
            Ok(())
        }
        Script::Answer => {
            let frames = [
                format!("data: {}\n\n", json!({"candidates": [{"content": {"parts": [{"text": "Hello"}]}}]})),
                format!(
                    "data: {}\n\n",
                    json!({"candidates": [{"content": {"parts": [{"text": " there"}]},
                                          "finishReason": "STOP"}]})
                ),
            ]
            .concat();
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n",
                frames.len()
            );
            stream.write_all(head.as_bytes()).await?;
            stream.write_all(frames.as_bytes()).await?;
            stream.flush().await?;
            Ok(())
        }
    }
}

async fn write_json(stream: &mut TcpStream, status: u16, value: &serde_json::Value) -> std::io::Result<()> {
    let body = value.to_string();
    let head = format!(
        "HTTP/1.1 {status} Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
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

fn request() -> ChatRequest {
    ChatRequest {
        model: "gemini-2.0-flash".into(),
        messages: vec![WireMessage::new("user", "say hello")],
        ..Default::default()
    }
}

/// Everything the stream produced, text and errors alike.
async fn collect(client: &Gemini) -> (String, Vec<ModelDelta>, Vec<String>) {
    let mut stream = client.stream(request(), CancelToken::new());
    let mut text = String::new();
    let mut deltas = Vec::new();
    let mut errors = Vec::new();
    while let Some(item) = stream.next().await {
        match item {
            Ok(ModelDelta::Text(part)) => {
                text.push_str(&part);
                deltas.push(ModelDelta::Text(part));
            }
            Ok(delta) => deltas.push(delta),
            Err(ModelError(message)) => errors.push(message),
        }
    }
    (text, deltas, errors)
}

/// The whole failure, field by field: nothing may carry the key.
fn assert_clean(failure: &silk_models::ModelFailure) {
    for field in [&failure.endpoint, &failure.detail, &failure.message()] {
        assert!(!field.contains(KEY), "a credential reached a failure: {field}");
        assert!(!field.contains("key="), "a key= parameter reached a failure: {field}");
    }
}

#[tokio::test]
async fn a_500_carries_no_key_in_the_message_or_a_failure_field() {
    let server = MockServer::start(Script::Answer500).await;
    let client = server.client();
    let (_text, _deltas, errors) = collect(&client).await;
    assert_eq!(errors.len(), 1, "{errors:?}");
    for message in &errors {
        assert!(!message.contains(KEY), "the key is in the error message: {message}");
        assert!(!message.contains("key="), "a key= parameter is in the error message: {message}");
    }
    // The request the server saw: the key is a header, and the URL is
    // clean. A key in the URL is what put it in the failure above.
    let request = server.requests().first().expect("the server was asked").clone();
    assert!(request.target.contains("streamGenerateContent"), "{}", request.target);
    assert!(request.target.contains("alt=sse"), "{}", request.target);
    assert!(!request.target.contains(KEY), "the key is in the URL: {}", request.target);
    assert!(!request.target.contains("key="), "a key= parameter is in the URL: {}", request.target);
    assert_eq!(request.header("x-goog-api-key"), Some(KEY), "the key must travel as a header");
}

#[tokio::test]
async fn a_refused_connection_carries_no_key() {
    let port = a_closed_port().await;
    let mut spec = EndpointSpec::openai(format!("http://127.0.0.1:{port}/v1"));
    spec.provider = "gemini".into();
    spec.api = Api::Gemini;
    spec.credential = KEY_NAME.into();
    let client =
        Gemini::new(reqwest::Client::new(), spec, "gemini-2.0-flash", &OneKey).expect("key resolves");
    let (_text, _deltas, errors) = collect(&client).await;
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(!errors[0].contains(KEY), "reqwest's own text leaked the key: {}", errors[0]);
    assert!(!errors[0].contains("key="), "reqwest's own text leaked a key= parameter: {}", errors[0]);
}

#[tokio::test]
async fn a_stream_cut_mid_answer_carries_no_key() {
    let server = MockServer::start(Script::CutMidStream).await;
    let client = server.client();
    let (_text, _deltas, errors) = collect(&client).await;
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(!errors[0].contains(KEY), "the mid-stream failure leaked the key: {}", errors[0]);
    assert!(!errors[0].contains("key="), "the mid-stream failure leaked key=: {}", errors[0]);
}

#[tokio::test]
async fn no_failure_field_can_hold_the_key() {
    // The three failures a request can become, built on the URL the client
    // actually uses: endpoint, detail and message are all clean.
    let mut spec = EndpointSpec::openai("https://generativelanguage.googleapis.com/v1beta");
    spec.provider = "gemini".into();
    spec.api = Api::Gemini;
    spec.credential = KEY_NAME.into();
    let client =
        Gemini::new(reqwest::Client::new(), spec, "gemini-2.0-flash", &OneKey).expect("key resolves");
    let url = client.stream_url("gemini-2.0-flash");
    assert!(!url.contains(KEY), "{url}");
    assert!(!url.contains("key"), "{url}");
    let failures = [
        transport_failure(&url, "connection refused"),
        http_failure(&url, 500, "{}", None),
        stream_failure(&url, "the stream stopped mid-answer"),
    ];
    for failure in failures {
        assert_clean(&failure);
        assert_eq!(failure.endpoint, url);
    }
}

#[tokio::test]
async fn a_good_answer_still_works_over_the_header() {
    let server = MockServer::start(Script::Answer).await;
    let client = server.client();
    let (text, deltas, errors) = collect(&client).await;
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(text, "Hello there");
    assert!(deltas.contains(&ModelDelta::Done { finish_reason: Some("stop".into()) }));
}
