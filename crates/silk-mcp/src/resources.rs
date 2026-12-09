// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! MCP resources as ordinary Silk tools (M-S10, §13).
//!
//! A server that advertises `resources` offers two things the model can use
//! without changing anything: a roster of what can be read, and the reading
//! itself. Both become read-only tools on the ToolBox —
//! `<server>__list_resources` and `<server>__read_resource` — so the role
//! gate, the approval floor, spill and tool search apply to them exactly as
//! they do to a server's own tools (§9.5, D20).
//!
//! Three rules keep them honest:
//!
//! * **Read-only, always.** A resource read is [`Floor::ReadOnly`]. Nothing
//!   here can raise a floor, and nothing here is a way around the gate a
//!   call goes through.
//! * **The roster is what the server said.** `list_resources` prints the
//!   lists from the handshake (or the last refresh), never a guess, and it
//!   says when a listing failed rather than showing an empty list that
//!   looks like "none".
//! * **Bytes are described, not inlined.** [`crate::content::resource_text`]
//!   turns a blob into one line saying what it is, and
//!   [`crate::content::CONTENT_CAP`] bounds what one read may add to the
//!   context.

use std::sync::Arc;

use async_trait::async_trait;
use rmcp::model::{Resource, ResourceTemplate};
use serde_json::{Map as JsonMap, Value as J};
use silk_core::{Floor, Tool, ToolCtx};

use crate::session::{McpSession, RenderedPrompt, RenderedResource};
use crate::spec::McpServerSpec;
use crate::supervisor::{McpSupervisor, SessionKey};

/// The tool suffix a server's resource roster becomes.
pub const LIST: &str = "list_resources";

/// The tool suffix one resource read becomes.
pub const READ: &str = "read_resource";

/// A read-only tool that answers from one server's live session.
///
/// Every catalogue tool is the same three facts — a `<server>__<suffix>` name,
/// the sentence the model reads, and the session to ask — so they are kept
/// here once and the catalogue modules differ only in what they print.
pub(crate) struct SessionTool {
    name: String,
    description: String,
    supervisor: McpSupervisor,
    key: SessionKey,
}

impl SessionTool {
    /// The tool `<server>__<suffix>`, described by *description*: one sentence
    /// naming the server, which is the id the caller already writes it from.
    pub(crate) fn new(
        suffix: &str,
        description: String,
        supervisor: McpSupervisor,
        spec: &McpServerSpec,
        key: SessionKey,
    ) -> Self {
        Self { name: spec.namespaced(suffix), description, supervisor, key }
    }

    /// The tool's namespaced name.
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// The sentence the model reads.
    pub(crate) fn description(&self) -> &str {
        &self.description
    }

    /// The live session, or the line a model reads while a reconnect is still
    /// pending — the answer every one of these tools gives.
    pub(crate) async fn session(&self) -> Result<Arc<McpSession>, String> {
        self.supervisor.session(&self.key).await.ok_or_else(|| not_connected(&self.key))
    }

    /// Read one resource through the supervisor, so a reconnect is invisible,
    /// with a failure as the text the model reads.
    pub(crate) async fn read_resource(&self, uri: &str) -> Result<RenderedResource, String> {
        self.supervisor.read_resource(&self.key, uri).await.map_err(|error| error.to_string())
    }

    /// Render one prompt through the supervisor, with a failure as the text the
    /// model reads.
    pub(crate) async fn get_prompt(
        &self,
        name: &str,
        arguments: Option<JsonMap<String, J>>,
    ) -> Result<RenderedPrompt, String> {
        self.supervisor.get_prompt(&self.key, name, arguments).await.map_err(|error| error.to_string())
    }

    /// The `Debug` each wrapper prints: its own type name, the name the model
    /// sees and the session it asks — never the supervisor.
    pub(crate) fn debug(&self, type_name: &str, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct(type_name).field("name", &self.name).field("key", &self.key).finish()
    }
}

/// `<server>__list_resources`: the roster, read-only.
pub struct ResourceList {
    tool: SessionTool,
}

impl ResourceList {
    pub fn new(supervisor: McpSupervisor, spec: &McpServerSpec, key: SessionKey) -> Self {
        let description = format!(
            "List the MCP resources and URI templates '{}' offers: what this server can hand \
             over without being called. Read-only.",
            spec.id
        );
        ResourceList { tool: SessionTool::new(LIST, description, supervisor, spec, key) }
    }
}

impl std::fmt::Debug for ResourceList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.tool.debug("ResourceList", f)
    }
}

#[async_trait]
impl Tool for ResourceList {
    fn name(&self) -> &str {
        self.tool.name()
    }

    fn description(&self) -> &str {
        self.tool.description()
    }

    fn parameters(&self) -> J {
        takes_nothing()
    }

    fn floor(&self) -> Floor {
        Floor::ReadOnly
    }

    async fn call(&self, _args: JsonMap<String, J>, _ctx: &ToolCtx) -> Result<String, String> {
        let session = self.tool.session().await?;
        Ok(listing(&session))
    }
}

/// `<server>__read_resource`: one resource by URI, read-only.
pub struct ResourceRead {
    tool: SessionTool,
}

impl ResourceRead {
    pub fn new(supervisor: McpSupervisor, spec: &McpServerSpec, key: SessionKey) -> Self {
        let description = format!(
            "Read one MCP resource of '{}' by URI, read-only. A text resource is its text; a \
             binary one is described, not inlined.",
            spec.id
        );
        ResourceRead { tool: SessionTool::new(READ, description, supervisor, spec, key) }
    }
}

impl std::fmt::Debug for ResourceRead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.tool.debug("ResourceRead", f)
    }
}

#[async_trait]
impl Tool for ResourceRead {
    fn name(&self) -> &str {
        self.tool.name()
    }

    fn description(&self) -> &str {
        self.tool.description()
    }

    fn parameters(&self) -> J {
        serde_json::json!({
            "type": "object",
            "properties": {
                "uri": {
                    "type": "string",
                    "description": "The resource's URI, as the server spells it (a template's \
                                    URI has its variables filled in)."
                }
            },
            "required": ["uri"]
        })
    }

    fn floor(&self) -> Floor {
        Floor::ReadOnly
    }

    async fn call(&self, args: JsonMap<String, J>, _ctx: &ToolCtx) -> Result<String, String> {
        let uri = args
            .get("uri")
            .and_then(|value| value.as_str())
            .map(str::trim)
            .filter(|uri| !uri.is_empty())
            .ok_or_else(|| {
                format!(
                    "'{}' needs a 'uri' argument: the resource to read, as the server's own \
                     list_resources tool prints it.",
                    self.tool.name()
                )
            })?;
        let rendered = self.tool.read_resource(uri).await?;
        if rendered.is_empty() {
            return Ok(format!("'{uri}' came back with no content."));
        }
        Ok(rendered.text)
    }
}

/// What `<server>__list_resources` prints for a live session.
pub fn listing(session: &McpSession) -> String {
    render(session.spec().id.as_str(), session.resources(), session.resource_templates())
}

/// The roster as text: one line per resource, then one per template.
pub fn render(server: &str, resources: &[Resource], templates: &[ResourceTemplate]) -> String {
    if resources.is_empty() && templates.is_empty() {
        return format!("'{server}' lists no resources and no resource templates.");
    }
    let mut lines = vec![format!(
        "'{server}' offers {} resource(s) and {} URI template(s):",
        resources.len(),
        templates.len()
    )];
    for resource in resources {
        lines.push(format!(
            "  {}",
            entry(
                &resource.uri,
                &resource.name,
                resource.mime_type.as_deref(),
                resource.description.as_deref()
            )
        ));
    }
    for template in templates {
        // The marker goes first: a template's URI is not readable as written,
        // and that matters more than its MIME type.
        lines.push(format!(
            "  {}",
            entry(
                &template.uri_template,
                &format!("{} (template)", template.name),
                template.mime_type.as_deref(),
                template.description.as_deref()
            )
        ));
    }
    lines.join("\n")
}

/// One roster line: `uri — name (mime) — description`, with the parts the
/// server did not send left out rather than invented.
fn entry(uri: &str, name: &str, mime_type: Option<&str>, description: Option<&str>) -> String {
    let mut line = format!("{uri} — {name}");
    if let Some(mime_type) = mime_type {
        line.push_str(&format!(" ({mime_type})"));
    }
    if let Some(description) = description {
        line.push_str(&format!(" — {description}"));
    }
    line
}

/// The schema of a tool that takes no arguments. `{}` is the whole schema:
/// a tool with no properties is what the model sees for a listing.
fn takes_nothing() -> J {
    serde_json::json!({"type": "object", "properties": {}})
}

/// What a tool says when its server has no live session: a reconnect is
/// still pending, and the model should read that rather than a panic.
pub(crate) fn not_connected(key: &SessionKey) -> String {
    format!("MCP server '{}' is not connected, so there is nothing to answer from.", key.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_roster_names_the_uri_the_mime_type_and_the_description() {
        let resource = Resource::new("file:///hello.txt", "hello.txt")
            .with_description("one line")
            .with_mime_type("text/plain");
        let template = ResourceTemplate::new("file:///notes/{path}", "notes").with_mime_type("text/markdown");
        let text = render("in-proc", &[resource], &[template]);
        assert!(text.contains("'in-proc' offers 1 resource(s) and 1 URI template(s):"), "{text}");
        assert!(text.contains("file:///hello.txt — hello.txt (text/plain) — one line"), "{text}");
        assert!(text.contains("file:///notes/{path} — notes (template) (text/markdown)"), "{text}");
    }

    #[test]
    fn an_empty_roster_says_it_is_empty_rather_than_printing_nothing() {
        assert_eq!(render("in-proc", &[], &[]), "'in-proc' lists no resources and no resource templates.");
    }

    #[test]
    fn a_tool_with_no_arguments_still_presents_an_object_schema() {
        assert_eq!(takes_nothing()["type"], "object");
        assert!(takes_nothing()["properties"].as_object().unwrap().is_empty());
    }
}
