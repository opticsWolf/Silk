// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Cancel must not wait for the next byte.
//!
//! Every client here checks `cancel` between deltas, which is enough while
//! tokens are flowing and useless while the server is silent: a prompt
//! still prefilling, a stalled proxy, a hung backend. The response body is
//! the thing being awaited, so the wait has to be raced against
//! `CancelToken::cancelled`, and the stream has to end with the same
//! `Done { finish_reason: "stopped" }` the checked path already emits.
//!
//! Each test starts a server that sends response headers and then nothing
//! at all, cancels after 100 ms and requires the stream to be over inside a
//! second. It also requires the connection to be closed: the response is
//! dropped, so the server sees the socket go.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use silk_core::engine::{CancelToken, ModelError};
use silk_models::client::{ChatClient, ChatRequest, ModelDelta, WireMessage};
use silk_models::endpoint::Api;
use silk_models::openai::OpenAiCompat;
use silk_models::providers::{Anthropic, Gemini, Ollama};
use silk_models::secrets::Secrets;
use silk_models::EndpointSpec;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// A server that says 200 and then holds its tongue — or one that never
/// answers at all.
#[derive(Clone, Copy)]
enum Mode {
    /// Headers, then silence.
    HeadersThenSilence,
    /// Accept the connection and never say anything: a hung backend, where
    /// the wait is on the response, not on the body.
    NothingAtAll,
}

struct SilentServer {
    base: String,
    /// Set when the client closed the connection.
    closed: Arc<AtomicBool>,
    handle: tokio::task::JoinHandle<()>,
}

impl Drop for SilentServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

impl SilentServer {
    async fn start() -> SilentServer {
        SilentServer::start_in(Mode::HeadersThenSilence).await
    }

    async fn start_in(mode: Mode) -> SilentServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let closed = Arc::new(AtomicBool::new(false));
        let task_closed = closed.clone();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else { return };
                let closed = task_closed.clone();
                tokio::spawn(async move {
                    let _ = hold(stream, mode, closed).await;
                });
            }
        });
        SilentServer { base: format!("http://127.0.0.1:{port}"), closed, handle }
    }

    fn base_url(&self) -> String {
        format!("{}/v1", self.base)
    }

    fn seen_close(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }
}

/// Read the request, answer with SSE headers, then never write again.
///
/// `closed` is set when the client drops the response: a read that returns
/// zero bytes (a normal close) or an error (a reset) both count.
async fn hold(mut stream: TcpStream, mode: Mode, closed: Arc<AtomicBool>) -> std::io::Result<()> {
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
    let mut length = 0usize;
    for line in head.lines().skip(1) {
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse().unwrap_or(0);
            }
        }
    }
    while buffer.len() < head_end + length {
        let read = stream.read(&mut chunk).await?;
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
    }
    if let Mode::HeadersThenSilence = mode {
        // No Content-Length and no chunking: the body ends when the
        // connection does, which is exactly the silence under test.
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: keep-alive\r\n\r\n",
            )
            .await?;
        stream.flush().await?;
    }
    // Nothing else. Wait for the client to hang up.
    let mut sink = [0u8; 64];
    loop {
        match stream.read(&mut sink).await {
            Ok(0) | Err(_) => {
                closed.store(true, Ordering::SeqCst);
                return Ok(());
            }
            Ok(_) => {}
        }
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|window| window == needle)
}

fn request() -> ChatRequest {
    ChatRequest {
        model: "silent-model".into(),
        messages: vec![WireMessage::new("user", "say nothing")],
        ..Default::default()
    }
}

fn endpoint(base: &str, provider: &str, api: Api) -> EndpointSpec {
    let mut spec = EndpointSpec::openai(base);
    spec.provider = provider.into();
    spec.api = api;
    spec
}

/// Cancel 100 ms in, and require the answered stream to end inside a
/// second with the stopped `Done`.
async fn expect_a_stopped_end(client: &dyn ChatClient, what: &str) {
    let cancel = CancelToken::new();
    let token = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        token.cancel();
    });
    let mut stream = client.stream(request(), cancel);
    let started = std::time::Instant::now();
    let collected = tokio::time::timeout(Duration::from_secs(1), async {
        let mut deltas = Vec::new();
        let mut errors: Vec<ModelError> = Vec::new();
        while let Some(item) = stream.next().await {
            match item {
                Ok(delta) => deltas.push(delta),
                Err(error) => errors.push(error),
            }
        }
        (deltas, errors)
    })
    .await;
    let elapsed = started.elapsed();
    let (deltas, errors) = match collected {
        Ok(collected) => collected,
        Err(_) => panic!(
            "{what}: cancel waited on a silent stream, no end after {elapsed:?} \
(only the between-events check exists)"
        ),
    };
    assert!(errors.is_empty(), "{what}: {errors:?}");
    assert_eq!(
        deltas.last(),
        Some(&ModelDelta::Done { finish_reason: Some("stopped".into()) }),
        "{what}: the cancel path must end with the stopped Done, got {deltas:?}"
    );
    assert!(elapsed < Duration::from_secs(1), "{what}: ended after {elapsed:?}");
}

/// The response is dropped with the stream, so the server must see the
/// socket go rather than keep holding a request nobody reads.
async fn expect_the_connection_closed(server: &SilentServer, what: &str) {
    for _ in 0..50 {
        if server.seen_close() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("{what}: the server never saw the connection close");
}

#[tokio::test]
async fn an_openai_request_with_no_answer_ends_on_cancel() {
    // The hung-server case: no headers, so the wait is on the send, not on
    // a body. Cancel has to reach that wait too, or it sits on reqwest's
    // ten-minute response timeout.
    let server = SilentServer::start_in(Mode::NothingAtAll).await;
    let client = OpenAiCompat::local(reqwest::Client::new(), server.base_url(), "silent-model");
    expect_a_stopped_end(&client, "openai (no headers)").await;
    expect_the_connection_closed(&server, "openai (no headers)").await;
}

#[tokio::test]
async fn an_openai_stream_that_goes_silent_ends_on_cancel() {
    let server = SilentServer::start().await;
    let client = OpenAiCompat::local(reqwest::Client::new(), server.base_url(), "silent-model");
    expect_a_stopped_end(&client, "openai").await;
    expect_the_connection_closed(&server, "openai").await;
}

#[tokio::test]
async fn an_anthropic_stream_that_goes_silent_ends_on_cancel() {
    let server = SilentServer::start().await;
    let client = Anthropic::new(
        reqwest::Client::new(),
        endpoint(&server.base_url(), "anthropic", Api::Anthropic),
        "claude-3",
        &Secrets::environment_only(),
    )
    .unwrap();
    expect_a_stopped_end(&client, "anthropic").await;
    expect_the_connection_closed(&server, "anthropic").await;
}

#[tokio::test]
async fn a_gemini_stream_that_goes_silent_ends_on_cancel() {
    let server = SilentServer::start().await;
    let client = Gemini::new(
        reqwest::Client::new(),
        endpoint(&server.base_url(), "gemini", Api::Gemini),
        "gemini-2.0-flash",
        &Secrets::environment_only(),
    )
    .unwrap();
    expect_a_stopped_end(&client, "gemini").await;
    expect_the_connection_closed(&server, "gemini").await;
}

#[tokio::test]
async fn an_ollama_stream_that_goes_silent_ends_on_cancel() {
    let server = SilentServer::start().await;
    let client = Ollama::new(
        reqwest::Client::new(),
        endpoint(&server.base_url(), "ollama", Api::Ollama),
        "llama3",
        &Secrets::environment_only(),
    )
    .unwrap();
    expect_a_stopped_end(&client, "ollama").await;
    expect_the_connection_closed(&server, "ollama").await;
}
