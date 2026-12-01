// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Streamable HTTP, over the HTTP client Silk already has (§13).
//!
//! rmcp ships a reqwest client for this transport, but it pins reqwest
//! 0.13 while Silk's whole HTTP stack (model clients, Hugging Face, the
//! sidecars) is reqwest 0.12: taking it would put two TLS stacks and two
//! hyper trees in `weave-gpui.exe` for one protocol method. So this module
//! implements rmcp's [`StreamableHttpClient`] trait over the workspace's
//! client instead — the transport's own machinery (session ids, legacy SSE
//! startup, reconnects, cancellation POSTs) is untouched and still rmcp's.
//!
//! Older servers are not a second code path: rmcp's streamable-HTTP worker
//! falls back to the old `GET /sse` + `POST /messages` handshake when the
//! server answers the way a 2024 server does, which is why
//! [`crate::spec::Transport::Sse`] is a spelling in a graph, not a module
//! here.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use futures::stream::BoxStream;
use http::{HeaderName, HeaderValue, StatusCode};
use rmcp::model::{ClientJsonRpcMessage, ServerJsonRpcMessage};
use rmcp::transport::streamable_http_client::{
    SseError, StreamableHttpClient, StreamableHttpClientTransport, StreamableHttpClientTransportConfig,
    StreamableHttpError, StreamableHttpPostResponse, StreamableHttpResponseLimits,
};
use sse_stream::{Sse, SseStream};

use crate::error::McpError;
use crate::spec::McpServerSpec;

/// The session header of the streamable transport.
const SESSION_ID: &str = "mcp-session-id";

/// How much of a failed response's body is quoted back. A server that
/// answers 500 with a page of HTML must not fill the transcript.
const MAX_ERROR_BODY: usize = 8 * 1024;

/// One HTTP failure, as a message.
#[derive(Debug)]
pub struct HttpError(String);

impl std::fmt::Display for HttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for HttpError {}

/// The client half of the transport: rmcp's worker with Silk's HTTP client
/// underneath.
#[derive(Clone)]
pub struct SilkHttp {
    client: reqwest::Client,
}

/// Build the transport a spec describes, with its headers already resolved
/// (the credential went in at connect time, D22).
pub fn transport(
    spec: &McpServerSpec,
    headers: &BTreeMap<String, String>,
) -> Result<StreamableHttpClientTransport<SilkHttp>, McpError> {
    let client = reqwest::Client::builder()
        .build()
        .map_err(|e| McpError::Connect { server: spec.id.clone(), message: e.to_string() })?;
    let mut custom = HashMap::with_capacity(headers.len());
    for (name, value) in headers {
        let header = HeaderName::from_bytes(name.as_bytes()).map_err(|_| {
            McpError::Config(format!("'{name}' is not a header name an MCP server can take."))
        })?;
        let value = HeaderValue::from_str(value).map_err(|_| {
            McpError::Config(format!(
                "The value of header '{name}' cannot be sent: it has characters a header may not carry."
            ))
        })?;
        custom.insert(header, value);
    }
    let config = StreamableHttpClientTransportConfig::with_uri(spec.url.clone()).custom_headers(custom);
    Ok(StreamableHttpClientTransport::with_client(SilkHttp { client }, config))
}

impl SilkHttp {
    /// POST one message, reading the answer as JSON or as an event stream,
    /// whichever the server chose.
    async fn post(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        limits: StreamableHttpResponseLimits,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<HttpError>> {
        let body = serde_json::to_vec(&message)
            .map_err(|e| StreamableHttpError::Client(HttpError(e.to_string())))?;
        let mut request = self
            .client
            .post(uri.as_ref())
            .header(http::header::CONTENT_TYPE, "application/json")
            .header(http::header::ACCEPT, "application/json, text/event-stream")
            .body(body);
        if let Some(session_id) = &session_id {
            request = request.header(SESSION_ID, session_id.as_ref());
        }
        if let Some(token) = &auth_header {
            request = request.bearer_auth(token);
        }
        for (name, value) in custom_headers {
            request = request.header(name, value);
        }
        let response = request.send().await.map_err(client_error)?;
        let status = response.status();
        let session = header_text(response.headers(), SESSION_ID);
        if status == StatusCode::ACCEPTED || status == StatusCode::NO_CONTENT {
            return Ok(StreamableHttpPostResponse::Accepted);
        }
        if !status.is_success() {
            let text = read_bounded(response, limits.max_error_response_size).await;
            // A server may answer a failed call *inside* the JSON-RPC
            // envelope; that is a protocol answer, not an HTTP failure.
            if let Some(message) = parse_rpc_error(&text) {
                return Ok(StreamableHttpPostResponse::Json(message, session));
            }
            if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
                return Err(StreamableHttpError::UnexpectedServerResponse(
                    format!("HTTP {status}: {}", snippet(&text)).into(),
                ));
            }
            return Err(StreamableHttpError::HttpStatus(
                rmcp::transport::streamable_http_client::HttpStatusError::new(status.as_u16(), None),
            ));
        }
        let content_type = response
            .headers()
            .get(http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        if content_type.starts_with("text/event-stream") {
            let stream = SseStream::from_bytes_stream(response.bytes_stream());
            return Ok(StreamableHttpPostResponse::Sse(Box::pin(stream), session));
        }
        let text = read_bounded(response, limits.max_json_response_size.max(1)).await;
        let message: ServerJsonRpcMessage = serde_json::from_str(&text).map_err(|e| {
            StreamableHttpError::Client(HttpError(format!(
                "the server's answer is not JSON-RPC ({e}): {}",
                snippet(&text)
            )))
        })?;
        Ok(StreamableHttpPostResponse::Json(message, session))
    }
}

impl StreamableHttpClient for SilkHttp {
    type Error = HttpError;

    async fn post_message(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<Self::Error>> {
        self.post(
            uri,
            message,
            session_id,
            auth_header,
            custom_headers,
            StreamableHttpResponseLimits::default(),
        )
        .await
    }

    async fn post_message_with_response_limits(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        limits: StreamableHttpResponseLimits,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<Self::Error>> {
        self.post(uri, message, session_id, auth_header, custom_headers, limits).await
    }

    async fn delete_session(
        &self,
        uri: Arc<str>,
        session_id: Arc<str>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<(), StreamableHttpError<Self::Error>> {
        let mut request = self.client.delete(uri.as_ref()).header(SESSION_ID, session_id.as_ref());
        if let Some(token) = &auth_header {
            request = request.bearer_auth(token);
        }
        for (name, value) in custom_headers {
            request = request.header(name, value);
        }
        let response = request.send().await.map_err(client_error)?;
        if response.status() == StatusCode::METHOD_NOT_ALLOWED {
            return Err(StreamableHttpError::ServerDoesNotSupportDeleteSession);
        }
        Ok(())
    }

    async fn get_stream(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<BoxStream<'static, Result<Sse, SseError>>, StreamableHttpError<Self::Error>> {
        let mut request = self.client.get(uri.as_ref()).header(http::header::ACCEPT, "text/event-stream");
        if let Some(session_id) = &session_id {
            request = request.header(SESSION_ID, session_id.as_ref());
        }
        if let Some(last_event_id) = &last_event_id {
            request = request.header("last-event-id", last_event_id);
        }
        if let Some(token) = &auth_header {
            request = request.bearer_auth(token);
        }
        for (name, value) in custom_headers {
            request = request.header(name, value);
        }
        let response = request.send().await.map_err(client_error)?;
        if response.status() == StatusCode::METHOD_NOT_ALLOWED {
            return Err(StreamableHttpError::ServerDoesNotSupportSse);
        }
        if !response.status().is_success() {
            return Err(StreamableHttpError::UnexpectedServerResponse(
                format!("HTTP {} on the event stream", response.status()).into(),
            ));
        }
        let stream = SseStream::from_bytes_stream(response.bytes_stream());
        Ok(Box::pin(stream))
    }
}

fn client_error(error: reqwest::Error) -> StreamableHttpError<HttpError> {
    StreamableHttpError::Client(HttpError(format!(
        "{}",
        // The error's Display can carry the URL; the URL is not a secret
        // (the credential is in a header), so it stays.
        error
    )))
}

fn header_text(headers: &reqwest::header::HeaderMap, name: &str) -> Option<String> {
    headers.get(name).and_then(|v| v.to_str().ok()).map(str::to_string)
}

fn parse_rpc_error(text: &str) -> Option<ServerJsonRpcMessage> {
    match serde_json::from_str::<ServerJsonRpcMessage>(text) {
        Ok(message @ rmcp::model::JsonRpcMessage::Error(_)) => Some(message),
        _ => None,
    }
}

/// Read at most `cap` bytes of a body. The rest is dropped, so a wrong URL
/// answering with a large HTML page cannot fill memory.
async fn read_bounded(response: reqwest::Response, cap: usize) -> String {
    use futures::StreamExt;
    let mut out: Vec<u8> = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let Ok(chunk) = chunk else { break };
        let room = cap.saturating_sub(out.len());
        if room == 0 {
            break;
        }
        out.extend_from_slice(&chunk[..chunk.len().min(room)]);
        if chunk.len() >= room {
            break;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn snippet(text: &str) -> String {
    let cut = text.len().min(MAX_ERROR_BODY);
    let mut end = cut;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_that_cannot_be_sent_is_a_config_error_that_names_it() {
        let mut headers = BTreeMap::new();
        headers.insert("Bad Header".to_string(), "x".to_string());
        let spec = McpServerSpec::http("x", "http://127.0.0.1:1/mcp");
        let Err(error) = transport(&spec, &headers) else { panic!("a bad header name is refused") };
        assert!(error.to_string().contains("Bad Header"), "{error}");
        let mut value = BTreeMap::new();
        value.insert("X-Key".to_string(), "a\nb".to_string());
        let Err(error) = transport(&spec, &value) else { panic!("a bad header value is refused") };
        assert!(error.to_string().contains("X-Key"), "{error}");
    }

    #[tokio::test]
    async fn a_url_nothing_listens_on_fails_without_hanging() {
        // Port 9 (discard) is closed on every platform this runs on.
        let spec =
            McpServerSpec { connect_timeout: 3.0, ..McpServerSpec::http("nobody", "http://127.0.0.1:9/mcp") };
        let transport = transport(&spec, &BTreeMap::new()).unwrap();
        let error = crate::McpSession::adopt(spec, transport).await.unwrap_err();
        let said = error.to_string();
        assert!(said.contains("nobody"), "{said}");
    }

    #[test]
    fn an_error_body_is_quoted_only_up_to_the_cap() {
        let long = "x".repeat(MAX_ERROR_BODY * 2);
        assert_eq!(snippet(&long).len(), MAX_ERROR_BODY);
    }
}
