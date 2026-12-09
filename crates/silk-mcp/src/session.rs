// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! One live session with one server (D19; Python `mcp_session.py`).
//!
//! A session is **not** a toolset. ToolSets are rebuilt per agent and per
//! graph evaluation, so a session attached that way would re-handshake —
//! start a child, initialize, list tools, tear it down — for every batch of
//! calls. What this module holds instead is a connection that outlives the
//! run that opened it; the tools it advertises are registered on an
//! ordinary `ToolBox` as ordinary tools whose executables call into it, so
//! MCP tools get the role gate, the approval floor, spill and search for
//! free.
//!
//! Python needed a thread per session because its sessions belong to the
//! event loop that opened them and its agent dispatched each batch in a
//! fresh `asyncio.run`. Here there is one runtime and `Peer` is `Clone` and
//! `Send`, so a session is just a value: no thread, no loop ownership
//! question.
//!
//! What it lists is three different things. Tools are why the session
//! exists. Resources (with their URI templates) and prompts are what the
//! server can hand over without being called (M-S10): a roster each, read
//! under the same budget as a call, and rendered by
//! [`crate::content`]'s rules — text as text, a blob as a line saying what
//! it is, a prompt message by message.

use std::future::Future;
use std::sync::Mutex;
use std::time::Duration;

use rmcp::model::{
    CallToolRequestParams, CallToolResult, ClientCapabilities, ClientConfig, GetPromptResult, Implementation,
    PaginatedRequestParams, Prompt, ReadResourceRequestParams, ReadResourceResult, Resource,
    ResourceContents, ResourceTemplate, ToolAnnotations,
};
use rmcp::service::{Peer, RoleClient, RunningService, ServiceError};
use rmcp::transport::IntoTransport;
use rmcp::ServiceExt;
use serde_json::{Map as JsonMap, Value as J};
use silk_core::Floor;

use crate::content::{self, Rendered};
use crate::error::McpError;
use crate::reach::{floor_for, ReachReport};
use crate::spec::McpServerSpec;

/// How long closing a session may take (§4.1's MCP budget).
pub const CLOSE_TIMEOUT: Duration = Duration::from_secs(2);

/// How many pages of one listing a session will read before giving up. A
/// server that never stops paging is a server with a bug, not a reason to
/// loop forever.
pub const MAX_PAGES: usize = 64;

/// The client half of the protocol as rmcp names it.
pub type Client = RunningService<RoleClient, ClientConfig>;

/// One advertised tool, with the floor its annotations earn.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolEntry {
    /// The server's own name (`search`).
    pub name: String,
    /// The name on the ToolBox (`github__search`), D21.
    pub namespaced: String,
    pub description: String,
    pub parameters: J,
    pub annotations: Option<ToolAnnotations>,
    pub floor: Floor,
}

impl ToolEntry {
    /// The schema the model sees.
    pub fn schema(&self) -> silk_core::ToolSchema {
        silk_core::ToolSchema {
            name: self.namespaced.clone(),
            description: self.description.clone(),
            parameters: self.parameters.clone(),
        }
    }
}

/// One `resources/read` answer, ready for the model (M-S10).
///
/// A resource is bytes plus a MIME type, and the model reads text. The
/// rendering rule is the one [`crate::content`] already applies to an
/// embedded resource: text is its text, a blob is a line saying what it is
/// (`[application/octet-stream resource file:///a.bin: 4 bytes of base64]`),
/// never a hundred kilobytes of base64 in the transcript.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderedResource {
    /// The URI that was read: the server's own echo when it sent one.
    pub uri: String,
    /// The MIME type the server declared, when it declared one.
    pub mime_type: Option<String>,
    /// One entry per content block, already rendered.
    pub parts: Vec<String>,
    /// At least one block was a blob, so what the model reads describes the
    /// bytes rather than carrying them.
    pub has_blob: bool,
    /// The parts joined by a blank line: what the model reads.
    pub text: String,
    /// The rendering was cut at [`crate::content::CONTENT_CAP`].
    pub truncated: bool,
}

impl RenderedResource {
    /// Render one `resources/read` result.
    pub fn render(result: &ReadResourceResult, requested: &str) -> RenderedResource {
        let mut parts: Vec<String> = Vec::with_capacity(result.contents.len());
        let mut has_blob = false;
        for contents in &result.contents {
            if matches!(contents, ResourceContents::BlobResourceContents { .. }) {
                has_blob = true;
            }
            parts.push(content::resource_text(contents));
        }
        // The server's echo wins: it may have served a template, so the URI
        // it read is not always the one that was asked for.
        let uri = result.contents.first().map(contents_uri).unwrap_or(requested).to_string();
        let mime_type = result.contents.first().and_then(contents_mime).map(str::to_string);
        let joined = parts.join("\n\n");
        let (text, truncated) = content::capped(joined);
        RenderedResource { uri, mime_type, parts, has_blob, text, truncated }
    }

    /// Whether the server answered with nothing at all.
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }
}

fn contents_uri(contents: &ResourceContents) -> &str {
    match contents {
        ResourceContents::TextResourceContents { uri, .. }
        | ResourceContents::BlobResourceContents { uri, .. } => uri,
        _ => "",
    }
}

fn contents_mime(contents: &ResourceContents) -> Option<&str> {
    match contents {
        ResourceContents::TextResourceContents { mime_type, .. }
        | ResourceContents::BlobResourceContents { mime_type, .. } => mime_type.as_deref(),
        _ => None,
    }
}

/// One message of a rendered prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedMessage {
    /// `user` or `assistant`: the role the server gave the message.
    pub role: String,
    /// The message's content, block by block.
    pub text: String,
}

/// One `prompts/get` answer, ready for the model (M-S10).
///
/// A prompt is a sequence of messages, not a result: the roles are kept so a
/// caller can tell an instruction from an example answer, and the messages
/// are joined into the text a person would paste.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderedPrompt {
    /// The prompt's name, as the server spells it.
    pub name: String,
    pub description: Option<String>,
    /// Every message, in the order the server sent them.
    pub messages: Vec<RenderedMessage>,
    /// The messages joined by a blank line; a server that sent none but
    /// described itself gets its description here.
    pub text: String,
}

impl RenderedPrompt {
    /// Render one `prompts/get` result.
    pub fn render(result: &GetPromptResult, name: &str) -> RenderedPrompt {
        let messages: Vec<RenderedMessage> = result
            .messages
            .iter()
            .map(|message| RenderedMessage {
                role: role_name(&message.role).to_string(),
                text: content::render_prompt_content(&message.content),
            })
            .collect();
        let joined = messages.iter().map(|m| m.text.clone()).collect::<Vec<_>>().join("\n\n");
        let text =
            if joined.trim().is_empty() { result.description.clone().unwrap_or_default() } else { joined };
        RenderedPrompt { name: name.to_string(), description: result.description.clone(), messages, text }
    }
}

fn role_name(role: &rmcp::model::Role) -> &'static str {
    match role {
        rmcp::model::Role::User => "user",
        rmcp::model::Role::Assistant => "assistant",
    }
}

/// What a server said about itself in the handshake.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ServerView {
    pub name: String,
    pub version: String,
    pub title: Option<String>,
    pub protocol_version: String,
    pub instructions: Option<String>,
    pub has_tools: bool,
    pub has_resources: bool,
    pub has_prompts: bool,
    pub has_logging: bool,
}

/// One connection to one server, alive as long as the node that owns it.
pub struct McpSession {
    spec: McpServerSpec,
    peer: Peer<RoleClient>,
    /// Held only so closing can await the service loop. Calls go through
    /// [`Peer`], which is a cheap clone, so a hung call never holds this.
    running: Mutex<Option<Client>>,
    server: ServerView,
    tools: Vec<ToolEntry>,
    resources: Vec<Resource>,
    /// The URI templates the server offers (M-S10): what can be read but is
    /// not enumerable. Listed with [`McpSession::resources`].
    resource_templates: Vec<ResourceTemplate>,
    prompts: Vec<Prompt>,
    /// What the last [`McpSession::refresh`] could not list, said once: an
    /// empty roster is not the same as a server that has none (M-S10).
    listing_notes: Vec<String>,
    /// What a stdio child wrote on stderr, for `mcp-check` and for the
    /// message a person reads when it died before `initialize`.
    stderr: Option<crate::transports::StderrTail>,
}

impl std::fmt::Debug for McpSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpSession")
            .field("server", &self.spec.id)
            .field("tools", &self.tools.len())
            .field("closed", &self.is_closed())
            .finish()
    }
}

impl McpSession {
    /// Connect to the server this spec describes, resolving its credential
    /// now (D22) and never storing the value.
    pub async fn connect(
        spec: McpServerSpec,
        secrets: &dyn silk_core::secrets::SecretResolver,
    ) -> Result<McpSession, McpError> {
        if let Some(why) = spec.incomplete() {
            return Err(McpError::Config(why));
        }
        let headers = spec.resolved_headers(secrets)?;
        match spec.transport {
            crate::spec::Transport::Stdio => {
                let (transport, tail) = crate::transports::stdio_child(&spec, secrets)?;
                let mut session = McpSession::adopt(spec, transport).await?;
                session.stderr = Some(tail);
                Ok(session)
            }
            crate::spec::Transport::Http | crate::spec::Transport::Sse => {
                let transport = crate::transports::http_transport(&spec, &headers)?;
                McpSession::adopt(spec, transport).await
            }
        }
    }

    /// Handshake over a transport someone else built.
    ///
    /// This is the seam a test uses to put a server in this process
    /// (`tokio::io::duplex` and rmcp's server side), and the seam an
    /// embedding host would use to supply a transport Silk cannot name in
    /// a graph — an SSH tunnel, a socket handed over by a parent process.
    pub async fn adopt<T, E, A>(spec: McpServerSpec, transport: T) -> Result<McpSession, McpError>
    where
        T: IntoTransport<RoleClient, E, A>,
        E: std::error::Error + Send + Sync + 'static,
    {
        let server = spec.id.clone();
        let budget = spec.connect_timeout();
        let handshake = async {
            let client = client_config()
                .serve(transport)
                .await
                .map_err(|e| McpError::Connect { server: server.clone(), message: e.to_string() })?;
            Ok::<Client, McpError>(client)
        };
        let client = match tokio::time::timeout(budget, handshake).await {
            Ok(result) => result?,
            Err(_) => {
                return Err(McpError::Timeout {
                    what: format!("Connecting to MCP server '{}'", spec.id),
                    seconds: budget.as_secs_f64(),
                })
            }
        };
        let peer = client.peer().clone();
        let server_view = view_of(&peer);
        let mut session = McpSession {
            spec,
            peer,
            running: Mutex::new(Some(client)),
            server: server_view,
            tools: Vec::new(),
            resources: Vec::new(),
            resource_templates: Vec::new(),
            prompts: Vec::new(),
            listing_notes: Vec::new(),
            stderr: None,
        };
        session.refresh().await?;
        Ok(session)
    }

    /// The spec this session was opened from.
    pub fn spec(&self) -> &McpServerSpec {
        &self.spec
    }

    /// The server id, the namespace prefix's stem.
    pub fn server_id(&self) -> &str {
        &self.spec.id
    }

    pub fn server(&self) -> &ServerView {
        &self.server
    }

    pub fn tools(&self) -> &[ToolEntry] {
        &self.tools
    }

    pub fn resources(&self) -> &[Resource] {
        &self.resources
    }

    /// The URI templates this server offers, listed when it advertises
    /// `resources` (M-S10). A template is a resource that cannot be
    /// enumerated, only constructed: `file:///notes/{path}`.
    pub fn resource_templates(&self) -> &[ResourceTemplate] {
        &self.resource_templates
    }

    pub fn prompts(&self) -> &[Prompt] {
        &self.prompts
    }

    /// What the last refresh could not list, one sentence each. Empty when
    /// every roster was read.
    pub fn listing_notes(&self) -> &[String] {
        &self.listing_notes
    }

    /// What the child wrote on stderr, when it is a child and it wrote
    /// anything. Empty for a remote server.
    pub fn stderr(&self) -> Vec<String> {
        self.stderr.as_ref().map(|tail| tail.lines()).unwrap_or_default()
    }

    /// Whether the connection is gone: a crashed child, a closed socket, a
    /// service that stopped. The supervisor reads this every tick.
    pub fn is_closed(&self) -> bool {
        self.peer.is_transport_closed()
    }

    /// One line for a node's status panel, as Python's `status` writes it.
    pub fn status(&self) -> String {
        if self.is_closed() {
            return format!("{}: closed", self.spec.id);
        }
        format!("{}: connected, {} tool(s)", self.spec.id, self.tools.len())
    }

    /// What this session can reach, as a report (G21, D84).
    pub fn reach(&self) -> ReachReport {
        ReachReport::new(
            self.spec.id.clone(),
            self.tools.iter().map(|t| (t.name.clone(), t.annotations.clone())),
        )
    }

    /// Re-read the tool, resource, template and prompt lists. A server that
    /// changed its roster under us is not an error: the next round sees the
    /// new one.
    ///
    /// What a listing failure means depends on which list it was. Tools are
    /// the reason the session exists, so a server that claimed them and
    /// cannot list them is reported. Resources, templates and prompts are
    /// listed for the model (M-S10): a server that fails to list them, or
    /// takes longer than its call budget to, keeps an empty roster and an
    /// otherwise working session.
    pub async fn refresh(&mut self) -> Result<(), McpError> {
        // A tools-less server (resources or prompts only) is a normal
        // server: asking a capability it never claimed is what turns a
        // working session into a method-not-found.
        if !self.server.has_tools {
            self.tools = Vec::new();
        } else {
            let budget = self.spec.call_timeout();
            let tools = tokio::time::timeout(budget, self.list_tools()).await;
            self.tools = match tools {
                Ok(result) => result?,
                Err(_) => {
                    return Err(McpError::Timeout {
                        what: format!("Listing the tools of '{}'", self.spec.id),
                        seconds: budget.as_secs_f64(),
                    })
                }
            };
        }
        let mut notes: Vec<String> = Vec::new();
        let budget = self.spec.call_timeout();
        let resources = if self.server.has_resources {
            rosters(budget, "resources", self.list_resources(), &mut notes).await
        } else {
            Vec::new()
        };
        let templates = if self.server.has_resources {
            rosters(budget, "resource templates", self.list_resource_templates(), &mut notes).await
        } else {
            Vec::new()
        };
        let prompts = if self.server.has_prompts {
            rosters(budget, "prompts", self.list_prompts(), &mut notes).await
        } else {
            Vec::new()
        };
        self.resources = resources;
        self.resource_templates = templates;
        self.prompts = prompts;
        self.listing_notes = notes;
        Ok(())
    }

    /// Read one roster, page by page, and join the pages.
    ///
    /// Every listing this session does is the same loop — a cursor, a page, the
    /// page's items, the next cursor until the server offers none — and the
    /// only thing that differs is which `*/list` method supplies the page. A
    /// server that never stops paging is a server with a bug, not a reason to
    /// loop forever, so [`MAX_PAGES`] bounds it. *list* is handed the page's
    /// request parameters (`None` for the first page) and answers the items it
    /// keeps, in the page's order, with the cursor to continue from.
    async fn paged_list<T, F, Fut>(&self, mut list: F) -> Result<Vec<T>, McpError>
    where
        F: FnMut(Option<PaginatedRequestParams>) -> Fut,
        Fut: Future<Output = Result<(Vec<T>, Option<String>), McpError>>,
    {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_PAGES {
            let params = cursor.clone().map(|c| PaginatedRequestParams::default().with_cursor(Some(c)));
            let (items, next) = list(params).await?;
            out.extend(items);
            cursor = next;
            if cursor.is_none() {
                break;
            }
        }
        Ok(out)
    }

    async fn list_tools(&self) -> Result<Vec<ToolEntry>, McpError> {
        let mut out = self
            .paged_list(|params| async move {
                let page = self.peer.list_tools(params).await.map_err(protocol(&self.spec.id))?;
                let mut kept = Vec::new();
                for tool in page.tools {
                    let name = tool.name.to_string();
                    if !self.spec.allows(&name) {
                        continue;
                    }
                    let annotations = tool.annotations.clone();
                    let parameters = J::Object((*tool.input_schema).clone());
                    kept.push(ToolEntry {
                        namespaced: self.spec.namespaced(&name),
                        description: tool.description.map(|d| d.to_string()).unwrap_or_default(),
                        floor: floor_for(annotations.as_ref()),
                        annotations,
                        parameters,
                        name,
                    });
                }
                Ok((kept, page.next_cursor))
            })
            .await?;
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    async fn list_resources(&self) -> Result<Vec<Resource>, McpError> {
        self.paged_list(|params| async move {
            let page = self.peer.list_resources(params).await.map_err(protocol(&self.spec.id))?;
            Ok((page.resources, page.next_cursor))
        })
        .await
    }

    /// The URI templates, page by page, the same way every other roster is
    /// read (M-S10). A server that does not implement
    /// `resources/templates/list` is a server with no templates, not a
    /// broken session.
    async fn list_resource_templates(&self) -> Result<Vec<ResourceTemplate>, McpError> {
        self.paged_list(|params| async move {
            let page = self.peer.list_resource_templates(params).await.map_err(protocol(&self.spec.id))?;
            Ok((page.resource_templates, page.next_cursor))
        })
        .await
    }

    async fn list_prompts(&self) -> Result<Vec<Prompt>, McpError> {
        self.paged_list(|params| async move {
            let page = self.peer.list_prompts(params).await.map_err(protocol(&self.spec.id))?;
            Ok((page.prompts, page.next_cursor))
        })
        .await
    }

    /// Call one tool. The name may be namespaced (`github__search`, what
    /// the model sees) or bare (`search`, what a probe uses).
    ///
    /// A transport failure is an [`McpError::Transport`] — the supervisor
    /// reconnects on it. A tool that ran and failed is `Ok(Rendered)` with
    /// `is_error`, so the model reads the server's own words.
    pub async fn call(&self, name: &str, args: JsonMap<String, J>) -> Result<Rendered, McpError> {
        let bare = self.spec.strip_namespace(name).unwrap_or(name);
        if !self.spec.allows(bare) {
            return Err(McpError::Config(format!(
                "MCP server '{}' does not offer '{bare}': its allowed_tools list has no such tool.",
                self.spec.id
            )));
        }
        let params = CallToolRequestParams::new(bare.to_string()).with_arguments(args);
        let budget = self.spec.call_timeout();
        let call = self.peer.call_tool(params);
        let result: CallToolResult = match tokio::time::timeout(budget, call).await {
            Ok(Ok(result)) => result,
            Ok(Err(error)) => return Err(map_service_error(&self.spec.id, name, error)),
            Err(_) => {
                return Err(McpError::Timeout {
                    what: format!("MCP tool '{name}' on '{}'", self.spec.id),
                    seconds: budget.as_secs_f64(),
                })
            }
        };
        Ok(content::render(&result))
    }

    /// Read one resource (read-only; M-S10 gives the model a tool for it).
    ///
    /// A server that never claimed `resources` is answered here rather than
    /// with a method-not-found: the person reading the error wants to know
    /// the server does not offer resources, not which JSON-RPC code it uses
    /// for that.
    pub async fn read_resource(&self, uri: &str) -> Result<RenderedResource, McpError> {
        if !self.server.has_resources {
            return Err(McpError::Resource {
                uri: uri.to_string(),
                message: format!(
                    "'{}' does not advertise the resources capability, so there is nothing to read.",
                    self.spec.id
                ),
            });
        }
        let params = ReadResourceRequestParams::new(uri.to_string());
        let result = self.request(Subject::Resource(uri), self.peer.read_resource(params)).await?;
        Ok(RenderedResource::render(&result, uri))
    }

    /// Render one prompt, with the arguments the server declared.
    ///
    /// `arguments` is optional because most prompts take none: sending `{}`
    /// to such a server is harmless, but sending nothing says what the
    /// caller meant.
    pub async fn get_prompt(
        &self,
        name: &str,
        arguments: Option<JsonMap<String, J>>,
    ) -> Result<RenderedPrompt, McpError> {
        if !self.server.has_prompts {
            return Err(McpError::Prompt {
                name: name.to_string(),
                message: format!(
                    "'{}' does not advertise the prompts capability, so it has no prompts to render.",
                    self.spec.id
                ),
            });
        }
        let params = match arguments {
            Some(arguments) => {
                rmcp::model::GetPromptRequestParams::new(name.to_string()).with_arguments(arguments)
            }
            None => rmcp::model::GetPromptRequestParams::new(name.to_string()),
        };
        let result = self.request(Subject::Prompt(name), self.peer.get_prompt(params)).await?;
        Ok(RenderedPrompt::render(&result, name))
    }

    /// One request, bounded by the spec's call timeout, with a failure mapped
    /// for the person who asked.
    ///
    /// The three outcomes are the same for every read-only request here — the
    /// answer, the server's own refusal, or a budget that ran out — so they are
    /// matched once and [`Subject`] supplies the wording.
    async fn request<T, Fut>(&self, subject: Subject<'_>, call: Fut) -> Result<T, McpError>
    where
        Fut: std::future::Future<Output = Result<T, ServiceError>>,
    {
        let budget = self.spec.call_timeout();
        match tokio::time::timeout(budget, call).await {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(error)) => Err(subject.failed(&self.spec.id, error)),
            Err(_) => Err(subject.timed_out(&self.spec.id, budget.as_secs_f64())),
        }
    }

    /// Close the session, whether or not it is still healthy. Safe to call
    /// twice and safe to call from a drop guard.
    pub async fn close(&self) {
        let client = {
            let mut guard = self.running.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        if let Some(mut client) = client {
            let _ = client.close_with_timeout(CLOSE_TIMEOUT).await;
        }
    }
}

impl Drop for McpSession {
    fn drop(&mut self) {
        // The `RunningService` drop guard cancels the service loop; for a
        // stdio child the transport's own guard then kills the process
        // (Job Object on Windows, process group on Unix). Nothing here
        // waits: a dropped session must not block a runtime thread.
        let taken = self.running.get_mut().unwrap_or_else(|e| e.into_inner()).take();
        drop(taken);
    }
}

/// The client identity a server sees in its logs.
fn client_config() -> ClientConfig {
    ClientConfig::new(
        ClientCapabilities::default(),
        Implementation::new("silk-mcp", env!("CARGO_PKG_VERSION")).with_title("Silk"),
    )
}

fn view_of(peer: &Peer<RoleClient>) -> ServerView {
    let Some(info) = peer.peer_info() else {
        return ServerView::default();
    };
    let server = info.server_info.clone().unwrap_or_default();
    ServerView {
        name: server.name.clone(),
        version: server.version.clone(),
        title: server.title.clone(),
        protocol_version: info.protocol_version.as_str().to_string(),
        instructions: info.instructions.clone(),
        has_tools: info.capabilities.tools.is_some(),
        has_resources: info.capabilities.resources.is_some(),
        has_prompts: info.capabilities.prompts.is_some(),
        has_logging: info.capabilities.logging.is_some(),
    }
}

/// The mapper every request uses: a closed transport is a reconnect
/// trigger, everything else is the server's own refusal.
fn protocol(server: &str) -> impl Fn(ServiceError) -> McpError + '_ {
    move |error| match &error {
        ServiceError::TransportClosed | ServiceError::TransportSend(_) => {
            McpError::Transport(format!("MCP server '{server}' closed the connection: {error}"))
        }
        _ => McpError::Protocol(error.to_string()),
    }
}

/// What one read-only request is about, so a failure names it the way the
/// person who asked would: the URI they typed, or the prompt they chose.
///
/// The three failure arms are the same for every request of this shape
/// ([`Subject::failed`]); only the wording differs.
enum Subject<'a> {
    /// One resource, by URI.
    Resource(&'a str),
    /// One prompt, by name.
    Prompt(&'a str),
}

impl Subject<'_> {
    /// The request as a timeout line opens: `Reading '<uri>'`.
    fn doing(&self) -> String {
        match self {
            Subject::Resource(uri) => format!("Reading '{uri}'"),
            Subject::Prompt(name) => format!("Getting prompt '{name}'"),
        }
    }

    /// The request as a closed transport spells it: `reading '<uri>'`.
    fn while_doing(&self) -> String {
        match self {
            Subject::Resource(uri) => format!("reading '{uri}'"),
            Subject::Prompt(name) => format!("rendering prompt '{name}'"),
        }
    }

    /// The budget ran out: what was being done, and on which server.
    fn timed_out(&self, server: &str, seconds: f64) -> McpError {
        McpError::Timeout { what: format!("{} from '{server}'", self.doing()), seconds }
    }

    /// A failed request: a closed transport is a reconnect trigger, a timeout
    /// names what was being done, and everything else is this subject's own
    /// error.
    fn failed(&self, server: &str, error: ServiceError) -> McpError {
        match error {
            ServiceError::TransportClosed | ServiceError::TransportSend(_) => McpError::Transport(format!(
                "MCP server '{server}' closed the connection while {}",
                self.while_doing()
            )),
            ServiceError::Timeout { timeout } => self.timed_out(server, timeout.as_secs_f64()),
            other => match self {
                Subject::Resource(uri) => {
                    McpError::Resource { uri: uri.to_string(), message: other.to_string() }
                }
                Subject::Prompt(name) => {
                    McpError::Prompt { name: name.to_string(), message: other.to_string() }
                }
            },
        }
    }
}

fn map_service_error(server: &str, what: &str, error: ServiceError) -> McpError {
    match error {
        ServiceError::TransportClosed | ServiceError::TransportSend(_) => {
            McpError::Transport(format!("MCP server '{server}' closed the connection while running '{what}'"))
        }
        ServiceError::Timeout { timeout } => {
            McpError::Timeout { what: what.to_string(), seconds: timeout.as_secs_f64() }
        }
        other => McpError::Tool { tool: what.to_string(), message: other.to_string() },
    }
}

/// Read one roster under the call budget.
///
/// A listing that fails or times out keeps an empty roster and is recorded
/// in the session's notes: a server that cannot list its prompts is still a
/// server whose tools work, but it must not read as a server that has none
/// (M-S10).
async fn rosters<T, F>(budget: Duration, what: &str, listing: F, notes: &mut Vec<String>) -> Vec<T>
where
    F: std::future::Future<Output = Result<Vec<T>, McpError>>,
{
    match tokio::time::timeout(budget, listing).await {
        Ok(Ok(list)) => list,
        Ok(Err(error)) => {
            notes.push(format!("Listing the {what} of this server failed: {error}"));
            Vec::new()
        }
        Err(_) => {
            notes.push(format!(
                "Listing the {what} of this server did not answer within {:.1}s.",
                budget.as_secs_f64()
            ));
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::Transport;

    #[test]
    fn the_client_identity_names_silk() {
        let config = client_config();
        assert_eq!(config.client_info.name, "silk-mcp");
        assert_eq!(config.client_info.version, env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn a_tool_entry_carries_the_namespaced_schema() {
        let entry = ToolEntry {
            name: "search".into(),
            namespaced: "github__search".into(),
            description: "Find things".into(),
            parameters: serde_json::json!({"type": "object"}),
            annotations: None,
            floor: Floor::External,
        };
        let schema = entry.schema();
        assert_eq!(schema.name, "github__search");
        assert_eq!(schema.parameters["type"], "object");
        assert_eq!(entry.floor, Floor::External);
    }

    #[tokio::test]
    async fn a_spec_that_cannot_connect_says_so_before_anything_starts() {
        let secrets = silk_core::secrets::Secrets::environment_only();
        let spec = McpServerSpec { transport: Transport::Stdio, ..Default::default() };
        let error = McpSession::connect(spec, &secrets).await.unwrap_err();
        assert!(matches!(error, McpError::Config(_)), "{error}");
    }

    #[tokio::test]
    async fn a_missing_credential_stops_a_remote_session_at_the_door() {
        let secrets = silk_core::secrets::Secrets::environment_only();
        let spec = McpServerSpec {
            credential: "SILK_MCP_SURELY_UNSET_TOKEN".into(),
            ..McpServerSpec::http("x", "http://127.0.0.1:9/mcp")
        };
        let error = McpSession::connect(spec, &secrets).await.unwrap_err();
        let said = error.to_string();
        assert!(said.contains("SILK_MCP_SURELY_UNSET_TOKEN"), "{said}");
        assert!(said.contains("secrets.json"), "{said}");
    }
}
