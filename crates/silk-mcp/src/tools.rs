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

/// Register every enabled MCP tool of a bundle on a ToolBox (D20).
///
/// * A server that is not connected contributes nothing and a note; it does
///   not fail the build.
/// * Two nodes claiming one server id is a real problem (their tools would
///   collide by construction), so the second is skipped and said out loud.
/// * Excluded tools keep their session (D20): the supervisor is not told
///   anything, this function simply does not register them.
pub async fn attach(toolbox: &mut ToolBox, supervisor: &McpSupervisor, bundle: &McpBundle) -> Attached {
    let mut attached = Attached::default();
    let mut claimed: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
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
            attached.notes.push(format!(
                "MCP server '{}' is not connected, so its tools are not registered.",
                reference.server_id
            ));
            continue;
        };
        let live = session.reach();
        if !live.notice().is_empty() {
            // Said once per server, at the moment its tools become callable.
            attached.notes.push(live.notice());
        }
        for entry in session.tools() {
            if !bundle.permits(&reference.server_id, &entry.namespaced) {
                continue;
            }
            let tool = McpTool::new(supervisor.clone(), key.clone(), entry);
            attached.catalog.push(reference, entry);
            attached.names.push(entry.namespaced.clone());
            toolbox.add(std::sync::Arc::new(tool));
        }
    }
    attached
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
