// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! An MCP server **inside the test process** (§19.6).
//!
//! rmcp's server half and a `tokio::io::duplex` pipe: no child process, no
//! port, no sleep, and a crash is `JoinHandle::abort`. Everything the
//! supervisor, the aggregator and the tools do above the transport is
//! therefore tested deterministically.
//!
//! The wire-level half — the real stdio child, the real HTTP round-trip —
//! is covered by `tests/stdio.rs` and `tests/http.rs`, which use a
//! hand-written server (a second implementation, on purpose: a server built
//! from the same library would agree with it about every mistake).

#![allow(dead_code)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use rmcp::handler::server::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, GetPromptRequestParams,
    GetPromptResponse, GetPromptResult, Implementation, ListPromptsResult, ListResourcesResult,
    ListToolsResult, PaginatedRequestParams, Prompt, PromptArgument, PromptMessage,
    ReadResourceRequestParams, ReadResourceResponse, ReadResourceResult, Resource, ResourceContents, Role,
    ServerCapabilities, ServerConfig, TextContent, Tool, ToolAnnotations,
};
use rmcp::service::{RequestContext, RoleServer};
use rmcp::{serve_server, ErrorData as McpError};
use silk_core::Floor;
use silk_mcp::{Connector, McpError as SilkMcpError, McpServerSpec, McpSession};
use tokio::task::JoinHandle;

/// Annotations, built the one way a non-exhaustive struct allows.
pub fn annotations(read_only: bool, destructive: bool, open_world: bool) -> ToolAnnotations {
    ToolAnnotations::from_raw(None, Some(read_only), Some(destructive), None, Some(open_world))
}

fn tool(name: &str, annotations: Option<ToolAnnotations>) -> Tool {
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": []
    })
    .as_object()
    .cloned()
    .unwrap_or_default();
    let mut tool = Tool::new(name.to_string(), format!("The {name} tool."), schema);
    if let Some(annotations) = annotations {
        tool = tool.with_annotations(annotations);
    }
    tool
}

/// One tool per reach floor, plus one that says nothing and one that fails.
pub fn tools() -> Vec<Tool> {
    vec![
        tool("read_file", Some(annotations(true, false, false))),
        tool("write_file", Some(annotations(false, true, false))),
        tool("web_search", Some(annotations(true, false, true))),
        tool("bare", None),
        tool("boom", None),
    ]
}

/// The floor each tool of [`tools`] earns.
pub fn expected_floors() -> Vec<(&'static str, Floor)> {
    vec![
        ("read_file", Floor::ReadOnly),
        ("write_file", Floor::Mutating),
        ("web_search", Floor::External),
        ("bare", Floor::External),
        ("boom", Floor::External),
    ]
}

/// An MCP server speaking over a duplex pipe.
pub struct InProcServer {
    calls: Arc<AtomicUsize>,
}

impl ServerHandler for InProcServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(
            ServerCapabilities::builder().enable_tools().enable_resources().enable_prompts().build(),
        )
        .with_server_info(Implementation::new("in-proc", "1.0.0"))
        .with_instructions("An MCP server inside the test process.")
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        Ok(ListToolsResult::with_all_items(tools()))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let name = request.name.to_string();
        let args = request.arguments.unwrap_or_default();
        if name == "boom" {
            // A tool that ran and failed: the model must read the server's
            // own words, not a protocol error.
            return Ok(CallToolResponse::Complete(CallToolResult::error(vec![ContentBlock::Text(
                TextContent::new("the row does not exist"),
            )])));
        }
        let text = match name.as_str() {
            "read_file" => {
                format!("read {}", args.get("path").and_then(|v| v.as_str()).unwrap_or(""))
            }
            "write_file" => "wrote it".to_string(),
            "web_search" => "results".to_string(),
            "bare" => "nothing said".to_string(),
            other => {
                return Err(McpError::invalid_params(format!("no such tool: {other}"), None));
            }
        };
        Ok(CallToolResponse::Complete(CallToolResult::success(vec![ContentBlock::Text(TextContent::new(
            text,
        ))])))
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, McpError> {
        Ok(ListResourcesResult::with_all_items(vec![Resource::new("file:///hello.txt", "hello.txt")]))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, McpError> {
        Ok(ReadResourceResponse::Complete(ReadResourceResult::new(vec![ResourceContents::text(
            "hello",
            request.uri,
        )])))
    }

    async fn get_prompt(
        &self,
        request: GetPromptRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<GetPromptResponse, McpError> {
        let who = request
            .arguments
            .as_ref()
            .and_then(|a| a.get("who"))
            .and_then(|v| v.as_str())
            .unwrap_or("world")
            .to_string();
        Ok(GetPromptResponse::Complete(GetPromptResult::new(vec![PromptMessage::new_text(
            Role::User,
            format!("Hello {who}"),
        )])))
    }

    async fn list_prompts(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListPromptsResult, McpError> {
        Ok(ListPromptsResult::with_all_items(vec![Prompt::new(
            "greet",
            Some("Say hello to someone."),
            Some(vec![PromptArgument::new("who")]),
        )]))
    }
}

/// A server that is running: how to crash it, and what it answered.
#[derive(Clone)]
pub struct Handle {
    task: Arc<Mutex<Option<JoinHandle<()>>>>,
    calls: Arc<AtomicUsize>,
}

impl Handle {
    /// Stop the server the way a crash would: the pipe closes and the
    /// session's transport notices. This is what the supervisor must
    /// survive.
    pub fn crash(&self) {
        if let Some(task) = self.task.lock().unwrap().take() {
            task.abort();
        }
    }

    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

/// Start one in-process server and connect a session to it.
pub async fn start(spec: McpServerSpec) -> Result<(McpSession, Handle), SilkMcpError> {
    let calls = Arc::new(AtomicUsize::new(0));
    let (client, server) = tokio::io::duplex(64 * 1024);
    let handler = InProcServer { calls: calls.clone() };
    // The server task has to start *before* the client connects:
    // `serve_server` answers the handshake, so awaiting it here would wait
    // for a client that is waiting for it.
    let task = tokio::spawn(async move {
        if let Ok(service) = serve_server(handler, server).await {
            let _ = service.waiting().await;
        }
    });
    let handle = Handle { task: Arc::new(Mutex::new(Some(task))), calls };
    let session = McpSession::adopt(spec, client).await?;
    Ok((session, handle))
}

/// The connector a supervisor test uses: in-process servers, with a knob
/// for "the next connect fails" so the retry policy can be watched.
#[derive(Default)]
pub struct InProcConnector {
    connects: AtomicUsize,
    fail_next: AtomicUsize,
    handles: Mutex<Vec<Handle>>,
}

impl InProcConnector {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// How many connects were attempted, failed ones included.
    pub fn connects(&self) -> usize {
        self.connects.load(Ordering::SeqCst)
    }

    /// Fail the next `count` connects with a transport error.
    pub fn fail(&self, count: usize) {
        self.fail_next.store(count, Ordering::SeqCst);
    }

    /// Crash the most recently started server.
    pub fn crash_last(&self) {
        if let Some(handle) = self.handles.lock().unwrap().last() {
            handle.crash();
        }
    }

    /// How many calls every server of this connector answered, together.
    pub fn calls(&self) -> usize {
        self.handles.lock().unwrap().iter().map(Handle::calls).sum()
    }

    pub fn servers(&self) -> usize {
        self.handles.lock().unwrap().len()
    }
}

impl Connector for InProcConnector {
    fn connect<'a>(&'a self, spec: McpServerSpec) -> BoxFuture<'a, Result<McpSession, SilkMcpError>> {
        self.connects.fetch_add(1, Ordering::SeqCst);
        if self.fail_next.load(Ordering::SeqCst) > 0 {
            self.fail_next.fetch_sub(1, Ordering::SeqCst);
            return Box::pin(async move {
                Err(SilkMcpError::Transport("the server died during initialize".into()))
            });
        }
        let handles = &self.handles;
        Box::pin(async move {
            let (session, handle) = start(spec).await?;
            handles.lock().unwrap().push(handle);
            Ok(session)
        })
    }
}
