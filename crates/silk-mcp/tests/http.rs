// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Streamable HTTP against a server on this machine (§13, §19.6).
//!
//! The route below is a second implementation of the transport's half — a
//! POST that answers `initialize` as an event stream and everything else as
//! JSON, and a `Mcp-Session-Id` it refuses to accept back wrongly. It is
//! what proves Silk's HTTP client (not rmcp's, which pins another reqwest)
//! speaks the protocol.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::Router;
use serde_json::{json, Value};
use silk_core::secrets::Secrets;
use silk_mcp::{McpError, McpServerSpec, McpSession};

const SESSION: &str = "silk-test-session";

#[derive(Default)]
struct Counters {
    initialized: AtomicUsize,
    calls: AtomicUsize,
    sessions_checked: AtomicUsize,
}

fn tool(name: &str, annotations: Value) -> Value {
    json!({
        "name": name,
        "description": format!("The {name} tool."),
        "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
        "annotations": annotations
    })
}

async fn handle(State(counters): State<Arc<Counters>>, headers: HeaderMap, body: Bytes) -> Response {
    let message: Value = match serde_json::from_slice(&body) {
        Ok(message) => message,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, format!("not JSON: {e}")).into_response();
        }
    };
    // A notification has no id: 202 and nothing else.
    let Some(id) = message.get("id").cloned() else {
        return StatusCode::ACCEPTED.into_response();
    };
    let method = message.get("method").and_then(Value::as_str).unwrap_or("");
    let result = match method {
        "initialize" => {
            counters.initialized.fetch_add(1, Ordering::SeqCst);
            let result = json!({
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "axum-http", "version": "2.0.0"}
            });
            // The handshake is answered as an event stream: the transport's
            // SSE half, exercised for real.
            let event = json!({"jsonrpc": "2.0", "id": id, "result": result});
            return Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .header("mcp-session-id", SESSION)
                .body(Body::from(format!("event: message\ndata: {event}\n\n")))
                .expect("a valid response");
        }
        "tools/list" => json!({"tools": [
            tool("echo", json!({"readOnlyHint": true, "openWorldHint": false})),
            tool("write_file", json!({"readOnlyHint": false, "destructiveHint": true, "openWorldHint": false})),
            tool("web_search", json!({"readOnlyHint": true, "openWorldHint": true})),
            tool("bare", Value::Null)
        ]}),
        "tools/call" => {
            counters.calls.fetch_add(1, Ordering::SeqCst);
            let name = message["params"]["name"].as_str().unwrap_or("");
            let text = message["params"]["arguments"]["text"].as_str().unwrap_or("");
            json!({"content": [{"type": "text", "text": format!("{name}:{text}")}], "isError": false})
        }
        other => {
            return Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "application/json")
                .header("mcp-session-id", SESSION)
                .body(Body::from(
                    json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": format!("no {other}")}})
                        .to_string(),
                ))
                .expect("a valid response");
        }
    };
    // Every request after the handshake must carry the session id back;
    // answering 400 is how this server notices a client that dropped it.
    if headers.get("mcp-session-id").and_then(|v| v.to_str().ok()) != Some(SESSION) {
        return (StatusCode::BAD_REQUEST, "the session id was not echoed").into_response();
    }
    counters.sessions_checked.fetch_add(1, Ordering::SeqCst);
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "application/json")
        .header("mcp-session-id", SESSION)
        .body(Body::from(json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string()))
        .expect("a valid response")
}

async fn stream() -> Response {
    // No server-initiated messages: 405 is the protocol's way of saying so,
    // and the transport carries on (it only uses this for server pushes).
    (StatusCode::METHOD_NOT_ALLOWED, "no stream").into_response()
}

async fn end_session() -> Response {
    StatusCode::OK.into_response()
}

/// Start the route on a free port; the returned URL is what a spec uses.
async fn serve() -> (String, Arc<Counters>) {
    let counters = Arc::new(Counters::default());
    let app = Router::new()
        .route("/mcp", post(handle))
        .route("/mcp", get(stream))
        .route("/mcp", delete(end_session))
        .with_state(counters.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("a free port");
    let address = listener.local_addr().expect("an address");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{address}/mcp"), counters)
}

#[tokio::test]
async fn an_http_session_lists_and_calls_over_streamable_http() {
    let (url, counters) = serve().await;
    let spec = McpServerSpec::http("local", &url);
    let session = McpSession::connect(spec, &Secrets::environment_only()).await.unwrap();
    assert_eq!(session.server().name, "axum-http");
    assert_eq!(session.server().version, "2.0.0");
    assert_eq!(session.server().protocol_version, "2025-06-18");
    assert_eq!(session.tools().len(), 4);
    let floors: Vec<(&str, silk_core::Floor)> =
        session.tools().iter().map(|t| (t.name.as_str(), t.floor)).collect();
    assert!(floors.contains(&("echo", silk_core::Floor::ReadOnly)));
    assert!(floors.contains(&("write_file", silk_core::Floor::Mutating)));
    assert!(floors.contains(&("web_search", silk_core::Floor::External)));
    assert!(floors.contains(&("bare", silk_core::Floor::External)));

    let echoed =
        session.call("local__echo", json!({"text": "hi"}).as_object().cloned().unwrap()).await.unwrap();
    assert_eq!(echoed.text, "echo:hi");
    // The session id went back on every request after the handshake, or the
    // route would have answered 400 and this would have failed.
    assert_eq!(counters.initialized.load(Ordering::SeqCst), 1);
    assert!(counters.calls.load(Ordering::SeqCst) >= 1);
    assert!(counters.sessions_checked.load(Ordering::SeqCst) >= 2);
    session.close().await;
}

#[tokio::test]
async fn an_http_server_that_refuses_is_reported_with_its_status() {
    let app = Router::new()
        .route("/mcp", post(|| async { (StatusCode::UNAUTHORIZED, "no token for you").into_response() }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("a free port");
    let address = listener.local_addr().expect("an address");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let spec = McpServerSpec::http("refusing", &format!("http://{address}/mcp"));
    let error = McpSession::connect(spec, &Secrets::environment_only()).await.unwrap_err();
    let said = error.to_string();
    assert!(said.contains("refusing"), "{said}");
    // The status and the server's own words are both in the message.
    assert!(said.contains("401"), "{said}");
    assert!(said.contains("no token for you"), "{said}");
}

#[tokio::test]
async fn a_header_that_cannot_be_sent_is_refused_before_the_connection() {
    let spec = McpServerSpec {
        headers: [("X-Bad\nHeader".to_string(), "x".to_string())].into(),
        ..McpServerSpec::http("bad", "http://127.0.0.1:9/mcp")
    };
    let error = McpSession::connect(spec, &Secrets::environment_only()).await.unwrap_err();
    assert!(matches!(error, McpError::Config(_)), "{error}");
}
