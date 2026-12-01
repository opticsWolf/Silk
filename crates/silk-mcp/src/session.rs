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

use std::sync::Mutex;
use std::time::Duration;

use rmcp::model::{
    CallToolRequestParams, CallToolResult, ClientCapabilities, ClientConfig, Implementation,
    PaginatedRequestParams, Prompt, Resource, ResourceContents, ToolAnnotations,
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
    prompts: Vec<Prompt>,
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
            prompts: Vec::new(),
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

    pub fn prompts(&self) -> &[Prompt] {
        &self.prompts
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

    /// Re-read the tool, resource and prompt lists. A server that changed
    /// its tools under us is not an error: the next round sees the new
    /// roster.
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
        // Resources and prompts are listed read-only, for the node's
        // display (M-S10 exposes them to the model). A server that does not
        // offer them is a normal server, not a failure.
        self.resources = if self.server.has_resources {
            self.list_resources().await.unwrap_or_default()
        } else {
            Vec::new()
        };
        self.prompts =
            if self.server.has_prompts { self.list_prompts().await.unwrap_or_default() } else { Vec::new() };
        Ok(())
    }

    async fn list_tools(&self) -> Result<Vec<ToolEntry>, McpError> {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_PAGES {
            let params = cursor.clone().map(|c| PaginatedRequestParams::default().with_cursor(Some(c)));
            let page = self.peer.list_tools(params).await.map_err(protocol(&self.spec.id))?;
            for tool in page.tools {
                let name = tool.name.to_string();
                if !self.spec.allows(&name) {
                    continue;
                }
                let annotations = tool.annotations.clone();
                let parameters = J::Object((*tool.input_schema).clone());
                out.push(ToolEntry {
                    namespaced: self.spec.namespaced(&name),
                    description: tool.description.map(|d| d.to_string()).unwrap_or_default(),
                    floor: floor_for(annotations.as_ref()),
                    annotations,
                    parameters,
                    name,
                });
            }
            cursor = page.next_cursor;
            if cursor.is_none() {
                break;
            }
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    async fn list_resources(&self) -> Result<Vec<Resource>, McpError> {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_PAGES {
            let params = cursor.clone().map(|c| PaginatedRequestParams::default().with_cursor(Some(c)));
            let page = self.peer.list_resources(params).await.map_err(protocol(&self.spec.id))?;
            out.extend(page.resources);
            cursor = page.next_cursor;
            if cursor.is_none() {
                break;
            }
        }
        Ok(out)
    }

    async fn list_prompts(&self) -> Result<Vec<Prompt>, McpError> {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_PAGES {
            let params = cursor.clone().map(|c| PaginatedRequestParams::default().with_cursor(Some(c)));
            let page = self.peer.list_prompts(params).await.map_err(protocol(&self.spec.id))?;
            out.extend(page.prompts);
            cursor = page.next_cursor;
            if cursor.is_none() {
                break;
            }
        }
        Ok(out)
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
    pub async fn read_resource(&self, uri: &str) -> Result<String, McpError> {
        let params = rmcp::model::ReadResourceRequestParams::new(uri.to_string());
        let budget = self.spec.call_timeout();
        match tokio::time::timeout(budget, self.peer.read_resource(params)).await {
            Ok(Ok(result)) => Ok(result
                .contents
                .iter()
                .map(|c: &ResourceContents| content::resource_text(c))
                .collect::<Vec<_>>()
                .join("\n\n")),
            Ok(Err(error)) => Err(map_service_error(&self.spec.id, uri, error)),
            Err(_) => Err(McpError::Timeout {
                what: format!("Reading '{uri}' from '{}'", self.spec.id),
                seconds: budget.as_secs_f64(),
            }),
        }
    }

    /// Get one prompt, as the text a person would paste.
    pub async fn get_prompt(&self, name: &str, arguments: JsonMap<String, J>) -> Result<String, McpError> {
        let params = rmcp::model::GetPromptRequestParams::new(name.to_string()).with_arguments(arguments);
        let budget = self.spec.call_timeout();
        match tokio::time::timeout(budget, self.peer.get_prompt(params)).await {
            Ok(Ok(result)) => {
                let text = result
                    .messages
                    .iter()
                    .map(|m| content::render_prompt_content(&m.content))
                    .collect::<Vec<_>>()
                    .join("\n\n");
                Ok(if text.trim().is_empty() { result.description.unwrap_or_default() } else { text })
            }
            Ok(Err(error)) => Err(map_service_error(&self.spec.id, name, error)),
            Err(_) => Err(McpError::Timeout {
                what: format!("Getting prompt '{name}' from '{}'", self.spec.id),
                seconds: budget.as_secs_f64(),
            }),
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
