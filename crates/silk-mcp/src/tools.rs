// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! MCP tools as ordinary Silk tools (§9.5, D20–D21).
//!
//! They are never re-wrapped and never sit behind a second registry: a tool
//! a server advertises becomes a [`silk_core::Tool`] under
//! `<server_id>__<tool>`, and from there the role gate, the approval floor,
//! spill and tool search apply to it without knowing what MCP is (Python's
//! `attach_mcp_tools` makes the same argument).
//!
//! The tool holds a **supervisor handle and a key**, not a session: a
//! crashed server is reconnected by the supervisor, and the tools the model
//! was given before the crash keep working after it. Holding an `Arc` of one
//! session here would pin a dead connection for the life of the run.
//!
//! Attaching is always filtered by the bundle's own exclusions and optionally
//! by a `keep` predicate from the run's selection (`mcp:*` or saved names). A
//! missing server contributes a note naming the server and its state instead
//! of failing the build, and an MCP tool whose name Silk already uses is
//! skipped with a note rather than replacing the existing tool.

use async_trait::async_trait;
use serde_json::{Map as JsonMap, Value as J};
use silk_core::{Floor, Tool, ToolBox, ToolCtx, ToolSchema};

use crate::aggregator::Catalog;
use crate::error::McpError;
use crate::spec::{McpBundle, McpSessionRef};
use crate::supervisor::{McpSupervisor, SessionKey};

/// One MCP tool, as the ToolBox sees it.
pub struct McpTool {
    name: String,
    description: String,
    parameters: J,
    floor: Floor,
    supervisor: McpSupervisor,
    key: SessionKey,
}

impl McpTool {
    /// The tool an entry of a live session becomes.
    pub fn new(supervisor: McpSupervisor, key: SessionKey, entry: &crate::session::ToolEntry) -> Self {
        McpTool {
            name: entry.namespaced.clone(),
            description: entry.description.clone(),
            parameters: entry.parameters.clone(),
            floor: entry.floor,
            supervisor,
            key,
        }
    }

    /// Which server this tool calls through.
    pub fn key(&self) -> &SessionKey {
        &self.key
    }
}

impl std::fmt::Debug for McpTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpTool")
            .field("name", &self.name)
            .field("floor", &self.floor)
            .field("key", &self.key)
            .finish()
    }
}

#[async_trait]
impl Tool for McpTool {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters(&self) -> J {
        self.parameters.clone()
    }

    /// D77: the floor the server's annotations earned it. A server that says
    /// nothing gets `External`, so it is asked about rather than trusted.
    fn floor(&self) -> Floor {
        self.floor
    }

    async fn call(&self, args: JsonMap<String, J>, _ctx: &ToolCtx) -> Result<String, String> {
        let rendered =
            self.supervisor.call(&self.key, &self.name, args).await.map_err(|error| error.to_string())?;
        rendered.into_result(&self.name)
    }
}

/// Which of a server's read-only surfaces become tools (M-S10).
///
/// A server that advertises `resources` can hand over documents, and one
/// that advertises `prompts` can hand over conversation starters. Both are
/// worth giving the model — and both are worth being able to switch off,
/// because a prompt roster is someone else's prompt catalogue appearing in
/// an agent's tool list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Expose {
    /// Register `<server>__list_resources` / `<server>__read_resource` for a
    /// server that advertises resources.
    pub resources: bool,
    /// Register `<server>__list_prompts` / `<server>__get_prompt` for a
    /// server that advertises prompts.
    pub prompts: bool,
}

impl Default for Expose {
    fn default() -> Self {
        // On: a server that offers resources is offering them to whoever
        // attached it, and M-S10's point is that the model can read them.
        Expose { resources: true, prompts: true }
    }
}

impl Expose {
    /// Neither: the server's own tools only.
    pub fn none() -> Self {
        Expose { resources: false, prompts: false }
    }
}

/// What attaching one bundle did.
#[derive(Clone, Debug, Default)]
pub struct Attached {
    /// The names registered, in the order they were added.
    pub names: Vec<String>,
    /// The catalog the Aggregator's tree renders.
    pub catalog: Catalog,
    /// Things a person should know but a call should not fail over: two
    /// nodes claiming one server id, a server that is not up (yet).
    pub notes: Vec<String>,
}

impl Attached {
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
}

/// Register every enabled MCP tool of a bundle on a ToolBox (D20), and the
/// resources and prompts their servers offer (M-S10).
///
/// * A server that is not connected contributes nothing and a note; it does
///   not fail the build.
/// * Two nodes claiming one server id is a real problem (their tools would
///   collide by construction), so the second is skipped and said out loud.
/// * Excluded tools keep their session (D20): the supervisor is not told
///   anything, this function simply does not register them.
/// * A tool whose name Silk already uses is not registered over it; the
///   collision is said out loud instead.
pub async fn attach(toolbox: &mut ToolBox, supervisor: &McpSupervisor, bundle: &McpBundle) -> Attached {
    attach_with(toolbox, supervisor, bundle, Expose::default()).await
}

/// [`attach`], with a say over which generated read-only tools a server
/// contributes (M-S10).
pub async fn attach_with(
    toolbox: &mut ToolBox,
    supervisor: &McpSupervisor,
    bundle: &McpBundle,
    expose: Expose,
) -> Attached {
    attach_filtered(toolbox, supervisor, bundle, expose, |_| true).await
}

/// [`attach_with`], keeping only the MCP tools *keep* names.
///
/// The filter is asked about every namespaced name a server offers — its own
/// tools and the generated resource/prompt tools — before anything is
/// registered. Excluded tools still leave their server's session untouched.
pub async fn attach_filtered<F>(
    toolbox: &mut ToolBox,
    supervisor: &McpSupervisor,
    bundle: &McpBundle,
    expose: Expose,
    keep: F,
) -> Attached
where
    F: Fn(&str) -> bool,
{
    let mut attached = Attached::default();
    let mut claimed: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    let mut statuses: Option<Vec<crate::supervisor::ServerStatus>> = None;
    for reference in bundle.enabled() {
        if let Some(owner) = claimed.get(&reference.server_id) {
            attached.notes.push(format!(
                "'{}' is claimed by two MCP nodes ('{}' and '{}'); their tools would collide, so \
                 the second node's are not registered. Give one of them a different server id.",
                reference.server_id, owner, reference.node_uid
            ));
            continue;
        }
        claimed.insert(reference.server_id.clone(), reference.node_uid.clone());
        let key = key_of(reference);
        let Some(session) = supervisor.session(&key).await else {
            let status = match &mut statuses {
                Some(statuses) => statuses,
                None => {
                    statuses = Some(supervisor.status(None).await);
                    statuses.as_mut().expect("just filled")
                }
            }
            .iter()
            .find(|status| status.node_uid == reference.node_uid && status.server_id == reference.server_id);
            match status {
                Some(status) => attached.notes.push(format!(
                    "MCP server '{}' is not connected ({}), so its tools are not registered.",
                    reference.server_id,
                    status.state.label()
                )),
                None => attached.notes.push(format!(
                    "MCP server '{}' is not connected, so its tools are not registered.",
                    reference.server_id
                )),
            }
            continue;
        };
        let live = session.reach();
        if !live.notice().is_empty() {
            // Said once per server, at the moment its tools become callable.
            attached.notes.push(live.notice());
        }
        for entry in session.tools() {
            if !bundle.permits(&reference.server_id, &entry.namespaced) || !keep(&entry.namespaced) {
                continue;
            }
            attached.catalog.push(reference, entry);
            if toolbox.get(&entry.namespaced).is_some() {
                attached.notes.push(format!(
                    "MCP server '{}' offers a tool named '{}', which Silk already uses; it is not \
                     registered in its place.",
                    reference.server_id, entry.namespaced
                ));
                continue;
            }
            let tool = McpTool::new(supervisor.clone(), key.clone(), entry);
            attached.names.push(entry.namespaced.clone());
            toolbox.add(std::sync::Arc::new(tool));
        }
        // M-S10: what the server can hand over without being called. The
        // catalog gets them whatever `expose` says — it is a report of what
        // is on the wire — while the tools are what a host opts into.
        catalog_surfaces(&mut attached, reference, &session);
        if expose.resources && session.server().has_resources {
            let generated: Vec<std::sync::Arc<dyn Tool>> = vec![
                std::sync::Arc::new(crate::resources::ResourceList::new(
                    supervisor.clone(),
                    session.spec(),
                    key.clone(),
                )),
                std::sync::Arc::new(crate::resources::ResourceRead::new(
                    supervisor.clone(),
                    session.spec(),
                    key.clone(),
                )),
            ];
            register(toolbox, bundle, reference, &session, generated, &mut attached, &keep);
        }
        if expose.prompts && session.server().has_prompts {
            let generated: Vec<std::sync::Arc<dyn Tool>> = vec![
                std::sync::Arc::new(crate::prompts::PromptList::new(
                    supervisor.clone(),
                    session.spec(),
                    key.clone(),
                )),
                std::sync::Arc::new(crate::prompts::PromptGet::new(
                    supervisor.clone(),
                    session.spec(),
                    key.clone(),
                )),
            ];
            register(toolbox, bundle, reference, &session, generated, &mut attached, &keep);
        }
    }
    attached
}

/// The MCP tools a bundle would register if everything in it were kept: each
/// connected server's permitted tools and the generated resource/prompt tools
/// `expose` asks for. Collisions are not filtered out here; it is the list a
/// status line counts, not a box.
pub async fn mountable_names(supervisor: &McpSupervisor, bundle: &McpBundle, expose: Expose) -> Vec<String> {
    let mut names = Vec::new();
    let mut claimed = std::collections::BTreeSet::new();
    for reference in bundle.enabled() {
        if !claimed.insert(reference.server_id.clone()) {
            continue;
        }
        let key = key_of(reference);
        let Some(session) = supervisor.session(&key).await else {
            continue;
        };
        for entry in session.tools() {
            if bundle.permits(&reference.server_id, &entry.namespaced) {
                names.push(entry.namespaced.clone());
            }
        }
        let prefix = format!("{}__", reference.server_id);
        if expose.resources && session.server().has_resources {
            for name in ["list_resources", "read_resource"] {
                let full = format!("{prefix}{name}");
                if bundle.permits(&reference.server_id, &full) {
                    names.push(full);
                }
            }
        }
        if expose.prompts && session.server().has_prompts {
            for name in ["list_prompts", "get_prompt"] {
                let full = format!("{prefix}{name}");
                if bundle.permits(&reference.server_id, &full) {
                    names.push(full);
                }
            }
        }
    }
    names
}

/// Catalogue the resources, templates and prompts one server offers.
fn catalog_surfaces(
    attached: &mut Attached,
    reference: &McpSessionRef,
    session: &crate::session::McpSession,
) {
    for resource in session.resources() {
        attached.catalog.push_resource(reference, resource);
    }
    for template in session.resource_templates() {
        attached.catalog.push_resource_template(reference, template);
    }
    for prompt in session.prompts() {
        attached.catalog.push_prompt(reference, prompt);
    }
}

/// Put generated tools on the ToolBox, unless this server already uses one
/// of the names, Silk already has it, the selection left it out, or the bundle
/// switched it off.
fn register<F>(
    toolbox: &mut ToolBox,
    bundle: &McpBundle,
    reference: &McpSessionRef,
    session: &crate::session::McpSession,
    generated: Vec<std::sync::Arc<dyn Tool>>,
    attached: &mut Attached,
    keep: &F,
) where
    F: Fn(&str) -> bool,
{
    // Every name the server claims, listed or not: an unticked
    // `mcp__read_resource` means "not that name", not "something else of
    // that name instead".
    let claimed: std::collections::BTreeSet<&str> =
        session.tools().iter().map(|entry| entry.namespaced.as_str()).collect();
    for tool in generated {
        if claimed.contains(tool.name()) {
            attached.notes.push(format!(
                "MCP server '{}' already offers a tool called '{}', so Silk's generated one is \
                 not registered.",
                reference.server_id,
                tool.name()
            ));
            continue;
        }
        if !bundle.permits(&reference.server_id, tool.name()) || !keep(tool.name()) {
            continue;
        }
        if toolbox.get(tool.name()).is_some() {
            attached.notes.push(format!(
                "MCP server '{}' generated '{}', which Silk already uses; it is not registered in \
                 its place.",
                reference.server_id,
                tool.name()
            ));
            continue;
        }
        attached.names.push(tool.name().to_string());
        toolbox.add(tool);
    }
}

fn key_of(reference: &McpSessionRef) -> SessionKey {
    (reference.node_uid.clone(), reference.server_id.clone())
}

/// The schema one tool will present, for a node that wants to show it
/// before anything is attached.
pub fn schema_of(entry: &crate::session::ToolEntry) -> ToolSchema {
    entry.schema()
}

/// An error as the model should read it: the one place where an
/// [`McpError`] becomes a tool result.
pub fn error_text(error: &McpError) -> String {
    error.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::ToolEntry;

    #[tokio::test]
    async fn a_tool_carries_the_namespaced_name_and_its_floor() {
        let supervisor = {
            let config = crate::supervisor::SupervisorConfig::default();
            // No actor is started: constructing the handle is enough here.
            crate::supervisor::McpSupervisor::start(config)
        };
        let entry = ToolEntry {
            name: "search".into(),
            namespaced: "github__search".into(),
            description: "Find things".into(),
            parameters: serde_json::json!({"type": "object", "properties": {}}),
            annotations: None,
            floor: Floor::External,
        };
        let tool = McpTool::new(supervisor, ("node1".into(), "github".into()), &entry);
        assert_eq!(tool.name(), "github__search");
        assert_eq!(tool.description(), "Find things");
        assert_eq!(tool.floor(), Floor::External);
        assert_eq!(tool.key(), &("node1".to_string(), "github".to_string()));
        assert_eq!(schema_of(&entry).name, "github__search");
    }
}
