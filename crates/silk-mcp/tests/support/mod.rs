// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! An MCP server **inside the test process** (§19.6).
//!
//! rmcp's server half and a `tokio::io::duplex` pipe: no child process, no
//! port, no sleep, and a crash is `JoinHandle::abort`. Everything the
//! supervisor, the aggregator and the tools do above the transport is
//! therefore tested deterministically.
//!
//! Every listing pages — one entry per page — because a server that answers
//! everything at once never exercises the cursor loop, and the M-S10 rosters
//! are exactly what a real server pages. [`Caps`] chooses whether this
//! server claims resources and prompts at all, so "a server that never
//! advertised them" is testable.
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
    GetPromptResponse, GetPromptResult, Implementation, ListPromptsResult, ListResourceTemplatesResult,
    ListResourcesResult, ListToolsResult, PaginatedRequestParams, Prompt, PromptArgument, PromptMessage,
    ReadResourceRequestParams, ReadResourceResponse, ReadResourceResult, Resource, ResourceContents,
    ResourceTemplate, Role, ServerCapabilities, ServerConfig, TextContent, Tool, ToolAnnotations,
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

/// A text resource, page one of the roster.
pub const HELLO_URI: &str = "file:///hello.txt";

/// The blob resource, page two of the roster: what a read must describe
/// rather than inline.
pub const LOGO_URI: &str = "file:///logo.png";

/// A URI no resource or template covers: the read error a test wants.
pub const MISSING_URI: &str = "file:///nowhere.txt";

fn hello() -> Resource {
    Resource::new(HELLO_URI, "hello.txt")
        .with_description("one line, for a resource listing test")
        .with_mime_type("text/plain")
        .with_size(6)
}

fn logo() -> Resource {
    Resource::new(LOGO_URI, "logo.png").with_description("a blob").with_mime_type("image/png")
}

fn notes_template() -> ResourceTemplate {
    ResourceTemplate::new("file:///notes/{path}", "notes")
        .with_description("a note by path")
        .with_mime_type("text/markdown")
}

fn logs_template() -> ResourceTemplate {
    ResourceTemplate::new("file:///logs/{date}", "logs").with_mime_type("text/plain")
}

/// The prompts served, page one and page two: one with arguments, one with
/// two messages so a transcript has roles to show.
pub fn greet_prompt() -> Prompt {
    Prompt::new(
        "greet",
        Some("Say hello to someone."),
        Some(vec![
            PromptArgument::new("who").with_description("who to greet").with_required(true),
            PromptArgument::new("style").with_required(false),
        ]),
    )
}

pub fn pair_prompt() -> Prompt {
    Prompt::new("pair", Some("Two messages, so a transcript has roles."), None)
}

/// A prompt name the server does not have.
pub const MISSING_PROMPT: &str = "explode";

/// What an in-process server claims to support (M-S10).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Caps {
    /// Tools, resources and prompts.
    #[default]
    Everything,
    /// Tools only: a server that has never heard of resources or prompts.
    ToolsOnly,
    /// Tools, resources and prompts, plus a tool *called* `read_resource`:
    /// the name Silk generates, so a collision can be tested.
    Shadowing,
}

/// An MCP server speaking over a duplex pipe.
pub struct InProcServer {
    calls: Arc<AtomicUsize>,
    caps: Caps,
}

impl InProcServer {
    fn resources_offered(&self) -> bool {
        self.caps != Caps::ToolsOnly
    }

    fn prompts_offered(&self) -> bool {
        self.caps != Caps::ToolsOnly
    }
}

impl ServerHandler for InProcServer {
    fn get_info(&self) -> ServerConfig {
        let capabilities = match self.caps {
            Caps::Everything | Caps::Shadowing => {
                ServerCapabilities::builder().enable_tools().enable_resources().enable_prompts().build()
            }
            Caps::ToolsOnly => ServerCapabilities::builder().enable_tools().build(),
        };
        ServerConfig::new(capabilities)
            .with_server_info(Implementation::new("in-proc", "1.0.0"))
            .with_instructions("An MCP server inside the test process.")
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        Ok(ListToolsResult::with_all_items(match self.caps {
            Caps::Shadowing => {
                let mut list = tools();
                list.push(tool("read_resource", None));
                list
            }
            _ => tools(),
        }))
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
            "read_resource" => "the server's own read_resource".to_string(),
            other => {
                return Err(McpError::invalid_params(format!("no such tool: {other}"), None));
            }
        };
        Ok(CallToolResponse::Complete(CallToolResult::success(vec![ContentBlock::Text(TextContent::new(
            text,
        ))])))
    }

    /// Two resources in two pages: the cursor loop is what is under test.
    async fn list_resources(
        &self,
        request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, McpError> {
        if !self.resources_offered() {
            return Err(McpError::method_not_found::<rmcp::model::ListResourcesRequestMethod>());
        }
        let cursor = request.and_then(|params| params.cursor);
        Ok(match cursor.as_deref() {
            None => ListResourcesResult {
                next_cursor: Some(RESOURCE_CURSOR.to_string()),
                ..ListResourcesResult::with_all_items(vec![hello()])
            },
            Some(RESOURCE_CURSOR) => ListResourcesResult::with_all_items(vec![logo()]),
            Some(other) => return Err(McpError::invalid_params(format!("no such cursor: {other}"), None)),
        })
    }

    /// Two templates in two pages.
    async fn list_resource_templates(
        &self,
        request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourceTemplatesResult, McpError> {
        if !self.resources_offered() {
            return Err(McpError::method_not_found::<rmcp::model::ListResourceTemplatesRequestMethod>());
        }
        let cursor = request.and_then(|params| params.cursor);
        Ok(match cursor.as_deref() {
            None => ListResourceTemplatesResult {
                next_cursor: Some(TEMPLATE_CURSOR.to_string()),
                ..ListResourceTemplatesResult::with_all_items(vec![notes_template()])
            },
            Some(TEMPLATE_CURSOR) => ListResourceTemplatesResult::with_all_items(vec![logs_template()]),
            Some(other) => return Err(McpError::invalid_params(format!("no such cursor: {other}"), None)),
        })
    }

    /// A text resource, a blob, a template instance, and an error for
    /// anything else.
    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, McpError> {
        let uri = request.uri;
        let contents = match uri.as_str() {
            HELLO_URI => ResourceContents::text("hello", HELLO_URI),
            LOGO_URI => ResourceContents::BlobResourceContents {
                uri: LOGO_URI.to_string(),
                mime_type: Some("image/png".to_string()),
                // Four base64 characters are three bytes.
                blob: "AAAA".to_string(),
                meta: None,
            },
            other if other.starts_with("file:///notes/") => ResourceContents::text("today's notes", other),
            other => return Err(McpError::invalid_params(format!("no such resource: {other}"), None)),
        };
        Ok(ReadResourceResponse::Complete(ReadResourceResult::new(vec![contents])))
    }

    /// Two prompts in two pages.
    async fn list_prompts(
        &self,
        request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListPromptsResult, McpError> {
        if !self.prompts_offered() {
            return Err(McpError::method_not_found::<rmcp::model::ListPromptsRequestMethod>());
        }
        let cursor = request.and_then(|params| params.cursor);
        Ok(match cursor.as_deref() {
            None => ListPromptsResult {
                next_cursor: Some(PROMPT_CURSOR.to_string()),
                ..ListPromptsResult::with_all_items(vec![greet_prompt()])
            },
            Some(PROMPT_CURSOR) => ListPromptsResult::with_all_items(vec![pair_prompt()]),
            Some(other) => return Err(McpError::invalid_params(format!("no such cursor: {other}"), None)),
        })
    }

    /// A parameterized prompt, a two-message prompt, and an error for a name
    /// the server does not have.
    async fn get_prompt(
        &self,
        request: GetPromptRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<GetPromptResponse, McpError> {
        let result = match request.name.as_str() {
            "greet" => {
                let who = request
                    .arguments
                    .as_ref()
                    .and_then(|a| a.get("who"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("world");
                GetPromptResult::new(vec![PromptMessage::new_text(Role::User, format!("Hello {who}"))])
                    .with_description("A greeting")
            }
            "pair" => GetPromptResult::new(vec![
                PromptMessage::new_text(Role::User, "Show two lines."),
                PromptMessage::new_text(Role::Assistant, "line one"),
            ])
            .with_description("Two messages"),
            other => return Err(McpError::invalid_params(format!("no such prompt: {other}"), None)),
        };
        Ok(GetPromptResponse::Complete(result))
    }
}

const RESOURCE_CURSOR: &str = "resources-2";
const TEMPLATE_CURSOR: &str = "templates-2";
const PROMPT_CURSOR: &str = "prompts-2";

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
    start_with(spec, Caps::Everything).await
}

/// [`start`], with a say over what the server claims (M-S10).
pub async fn start_with(spec: McpServerSpec, caps: Caps) -> Result<(McpSession, Handle), SilkMcpError> {
    let calls = Arc::new(AtomicUsize::new(0));
    let (client, server) = tokio::io::duplex(64 * 1024);
    let handler = InProcServer { calls: calls.clone(), caps };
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
    caps: Mutex<Caps>,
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

    /// What every server this connector starts will claim (M-S10).
    pub fn set_caps(&self, caps: Caps) {
        *self.caps.lock().unwrap() = caps;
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
        let caps = *self.caps.lock().unwrap();
        let handles = &self.handles;
        Box::pin(async move {
            let (session, handle) = start_with(spec, caps).await?;
            handles.lock().unwrap().push(handle);
            Ok(session)
        })
    }
}
