// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Merging several servers onto one wire, and switching parts off (D20;
//! Python's `mcp_aggregator.py`).
//!
//! The Aggregator node is a checkbox tree over whatever arrived on its
//! `mcp_servers` input: a server is a category row, a tool is a leaf.
//! Unticking a row switches the whole server off, unticking a leaf drops one
//! tool. **Unchecking never closes a session** — the sessions belong to the
//! MCP nodes (D19) and a tool being toggled should not cost a handshake
//! each time; what travels on is the same bundle with the exclusions
//! recorded on it.
//!
//! The downselection here is a *convenience*, not a boundary: it decides
//! what is attached to a ToolBox. What one agent may then call is the role's
//! business, and the role gate is what actually refuses a call.
//!
//! [`live_catalog`] reads the tools, resources and prompts of the sessions a
//! bundle names that are connected right now. The node shows those live names
//! and keeps saved ticks no connected server has, so an older graph never
//! loses a tick while its server is down.

use std::collections::BTreeSet;

use serde_json::Value as J;
use silk_core::Floor;

use crate::session::ToolEntry;
use crate::spec::{McpBundle, McpSessionRef};
use crate::supervisor::McpSupervisor;

/// One tool, as the tree shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct CatalogRow {
    /// The namespaced name the model sees (D21).
    pub name: String,
    /// The server's own name for it.
    pub server_name: String,
    pub server_id: String,
    pub node_uid: String,
    pub description: String,
    pub parameters: J,
    pub floor: Floor,
    /// `mcp:<server_id>`: the tree's category key, as Python writes it.
    pub category: String,
    pub tags: Vec<String>,
    /// The risk band the approval gate shows. A server is someone else's
    /// code over a wire, so `medium` unless a floor says otherwise.
    pub risk: &'static str,
}

impl CatalogRow {
    fn risk_for(floor: Floor) -> &'static str {
        match floor {
            Floor::ReadOnly => "low",
            Floor::Mutating => "medium",
            Floor::External => "medium",
            Floor::Process => "high",
            Floor::Load => "high",
        }
    }
}

/// Every tool on one wire, grouped by server for the tree, plus the
/// resources and prompts the servers offer (M-S10).
///
/// The resources and prompts are **not** tools and are not checkable: a
/// person can switch a whole server off, and unticking a tool drops that
/// tool, but a resource is a thing a model reads rather than a surface it
/// calls. They are catalogued so the Aggregator's tree can show what each
/// server hands over, in a stable order that does not depend on the order
/// the nodes happened to evaluate in.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Catalog {
    rows: Vec<CatalogRow>,
    resources: Vec<ResourceRow>,
    prompts: Vec<PromptRow>,
}

impl Catalog {
    /// Add one tool of one server.
    pub fn push(&mut self, reference: &McpSessionRef, entry: &ToolEntry) {
        self.rows.push(CatalogRow {
            name: entry.namespaced.clone(),
            server_name: entry.name.clone(),
            server_id: reference.server_id.clone(),
            node_uid: reference.node_uid.clone(),
            description: entry.description.clone(),
            parameters: entry.parameters.clone(),
            floor: entry.floor,
            category: format!("mcp:{}", reference.server_id),
            tags: vec!["mcp".to_string(), reference.server_id.clone()],
            risk: CatalogRow::risk_for(entry.floor),
        });
    }

    /// Add one resource of one server, in `(server, uri)` order (D20's
    /// stable tree, M-S10's roster).
    pub fn push_resource(&mut self, reference: &McpSessionRef, resource: &rmcp::model::Resource) {
        self.insert_resource(ResourceRow {
            uri: resource.uri.clone(),
            name: resource.name.clone(),
            server_id: reference.server_id.clone(),
            node_uid: reference.node_uid.clone(),
            description: resource.description.clone().unwrap_or_default(),
            mime_type: resource.mime_type.clone(),
            is_template: false,
            category: format!("mcp:{}", reference.server_id),
        });
    }

    /// Add one URI template of one server.
    pub fn push_resource_template(
        &mut self,
        reference: &McpSessionRef,
        template: &rmcp::model::ResourceTemplate,
    ) {
        self.insert_resource(ResourceRow {
            uri: template.uri_template.clone(),
            name: template.name.clone(),
            server_id: reference.server_id.clone(),
            node_uid: reference.node_uid.clone(),
            description: template.description.clone().unwrap_or_default(),
            mime_type: template.mime_type.clone(),
            is_template: true,
            category: format!("mcp:{}", reference.server_id),
        });
    }

    /// Add one prompt of one server, in `(server, name)` order.
    pub fn push_prompt(&mut self, reference: &McpSessionRef, prompt: &rmcp::model::Prompt) {
        let arguments = prompt
            .arguments
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(|argument| (argument.name.clone(), argument.required.unwrap_or(true)))
            .collect();
        let row = PromptRow {
            name: prompt.name.clone(),
            server_id: reference.server_id.clone(),
            node_uid: reference.node_uid.clone(),
            description: prompt.description.clone().unwrap_or_default(),
            arguments,
            category: format!("mcp:{}", reference.server_id),
        };
        let at = self.prompts.partition_point(|existing| {
            (existing.server_id.as_str(), existing.name.as_str())
                <= (row.server_id.as_str(), row.name.as_str())
        });
        self.prompts.insert(at, row);
    }

    /// Every resource on the wire, sorted by server and URI.
    pub fn resources(&self) -> &[ResourceRow] {
        &self.resources
    }

    /// Every prompt on the wire, sorted by server and name.
    pub fn prompts(&self) -> &[PromptRow] {
        &self.prompts
    }

    fn insert_resource(&mut self, row: ResourceRow) {
        // Insertion keeps the order, so `resources()` is sorted however the
        // servers arrived: a tree that reshuffles on every evaluation is a
        // tree nobody can click twice in the same place.
        let at = self.resources.partition_point(|existing| {
            (existing.server_id.as_str(), existing.uri.as_str()) <= (row.server_id.as_str(), row.uri.as_str())
        });
        self.resources.insert(at, row);
    }

    pub fn rows(&self) -> &[CatalogRow] {
        &self.rows
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Every name, in catalog order: what "everything ticked" means.
    pub fn names(&self) -> BTreeSet<String> {
        self.rows.iter().map(|row| row.name.clone()).collect()
    }

    /// The tools of one server.
    pub fn server(&self, server_id: &str) -> Vec<&CatalogRow> {
        self.rows.iter().filter(|row| row.server_id == server_id).collect()
    }

    /// The tree: one group per server, in the order the servers arrived.
    pub fn groups(&self, bundle: &McpBundle) -> Vec<Group> {
        let mut groups: Vec<Group> = Vec::new();
        for row in &self.rows {
            let enabled = bundle.permits(&row.server_id, &row.name);
            match groups.iter_mut().find(|group| group.server_id == row.server_id) {
                Some(group) => {
                    group.tools.push(row.name.clone());
                    group.enabled |= enabled;
                    group.checked += usize::from(enabled);
                }
                None => {
                    groups.push(Group {
                        server_id: row.server_id.clone(),
                        node_uid: row.node_uid.clone(),
                        label: format!("mcp:{}", row.server_id),
                        tools: vec![row.name.clone()],
                        enabled,
                        checked: usize::from(enabled),
                    });
                }
            }
        }
        groups
    }

    /// What stays ticked, given the names the tree reports.
    pub fn checked(&self, bundle: &McpBundle) -> BTreeSet<String> {
        self.rows
            .iter()
            .filter(|row| bundle.permits(&row.server_id, &row.name))
            .map(|row| row.name.clone())
            .collect()
    }
}

/// One category row of the tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    pub server_id: String,
    pub node_uid: String,
    pub label: String,
    pub tools: Vec<String>,
    /// At least one tool of it is on.
    pub enabled: bool,
    /// How many of its tools are on.
    pub checked: usize,
}

impl Group {
    /// `github (3/5)`, as a category row renders.
    pub fn line(&self) -> String {
        format!("{} ({}/{})", self.label, self.checked, self.tools.len())
    }
}

/// One resource — or one URI template — as the tree shows it (M-S10).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceRow {
    /// The resource's URI, or the template when [`Self::is_template`].
    pub uri: String,
    pub name: String,
    pub server_id: String,
    pub node_uid: String,
    pub description: String,
    pub mime_type: Option<String>,
    /// The row came from `resources/templates/list`: [`Self::uri`] has
    /// variables in it and is not itself readable.
    pub is_template: bool,
    /// `mcp:<server_id>`: the tree's category key.
    pub category: String,
}

impl ResourceRow {
    /// `notes/{path} (template)`, or `hello.txt`, as a leaf renders.
    pub fn label(&self) -> String {
        if self.is_template {
            format!("{} (template)", self.name)
        } else {
            self.name.clone()
        }
    }
}

/// One prompt, as the tree shows it (M-S10).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptRow {
    pub name: String,
    pub server_id: String,
    pub node_uid: String,
    pub description: String,
    /// `(name, required)`, in the order the server declared them.
    pub arguments: Vec<(String, bool)>,
    /// `mcp:<server_id>`: the tree's category key.
    pub category: String,
}

impl PromptRow {
    /// `greet(who)`: the row's leaf label, an optional argument marked `?`,
    /// spelled the way a prompt tool spells it.
    pub fn signature(&self) -> String {
        crate::prompts::signature(&self.name, &self.arguments)
    }
}

/// The bundle the Aggregator emits from the names the tree reports
/// (Python's `select`).
///
/// An empty selection means "nothing has been unticked yet", not
/// "everything off": a freshly placed node has no tree state, and silently
/// disabling every server would look like the servers failed.
pub fn select(bundle: &McpBundle, catalog: &Catalog, checked: &[String]) -> McpBundle {
    let names: BTreeSet<&String> = checked.iter().collect();
    if names.is_empty() {
        return bundle.clone();
    }
    let mut disabled_tools = bundle.disabled_tools.clone();
    for row in catalog.rows() {
        if !names.contains(&row.name) {
            disabled_tools.insert(row.name.clone());
        } else {
            disabled_tools.remove(&row.name);
        }
    }
    let mut disabled_servers = bundle.disabled_servers.clone();
    for (server_id, tools) in per_server(catalog) {
        let all_off = !tools.is_empty() && tools.iter().all(|name| disabled_tools.contains(name));
        if all_off {
            disabled_servers.insert(server_id);
        } else {
            disabled_servers.remove(&server_id);
        }
    }
    McpBundle { servers: bundle.servers.clone(), disabled_servers, disabled_tools }
}

fn per_server(catalog: &Catalog) -> Vec<(String, Vec<String>)> {
    let mut out: Vec<(String, Vec<String>)> = Vec::new();
    for row in catalog.rows() {
        match out.iter_mut().find(|(id, _)| id == &row.server_id) {
            Some((_, names)) => names.push(row.name.clone()),
            None => out.push((row.server_id.clone(), vec![row.name.clone()])),
        }
    }
    out
}

/// The catalog of the sessions this bundle names that are live right now.
///
/// Rows are the servers' own tools, in the order the bundle lists the servers
/// and the servers list their tools. A server without a live session
/// contributes nothing; the nodes' own statuses say why it is missing.
pub async fn live_catalog(supervisor: &McpSupervisor, bundle: &McpBundle) -> Catalog {
    let mut catalog = Catalog::default();
    for reference in &bundle.servers {
        let key = (reference.node_uid.clone(), reference.server_id.clone());
        let Some(session) = supervisor.session(&key).await else {
            continue;
        };
        for entry in session.tools() {
            catalog.push(reference, entry);
        }
        for resource in session.resources() {
            catalog.push_resource(reference, resource);
        }
        for template in session.resource_templates() {
            catalog.push_resource_template(reference, template);
        }
        for prompt in session.prompts() {
            catalog.push_prompt(reference, prompt);
        }
    }
    catalog
}

/// The status line the Aggregator shows: how much of the catalog is on, and
/// each server's state.
pub fn status_line(catalog: &Catalog, bundle: &McpBundle, server_lines: &[String]) -> String {
    let checked = catalog.checked(bundle).len();
    let mut line = format!("{checked}/{} MCP tool(s) enabled", catalog.len());
    if !server_lines.is_empty() {
        line.push_str(" · ");
        line.push_str(&server_lines.join(" · "));
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(server: &str, tool: &str, floor: Floor) -> ToolEntry {
        ToolEntry {
            name: tool.to_string(),
            namespaced: format!("{server}__{tool}"),
            description: format!("{tool} on {server}"),
            parameters: serde_json::json!({"type": "object"}),
            annotations: None,
            floor,
        }
    }

    fn catalog() -> Catalog {
        let mut catalog = Catalog::default();
        let github = McpSessionRef::new("n1", "github");
        let gitlab = McpSessionRef::new("n2", "gitlab");
        catalog.push(&github, &entry("github", "search", Floor::External));
        catalog.push(&github, &entry("github", "read_file", Floor::ReadOnly));
        catalog.push(&gitlab, &entry("gitlab", "issues", Floor::Mutating));
        catalog
    }

    #[test]
    fn the_tree_groups_by_server_and_counts_what_is_on() {
        let catalog = catalog();
        let bundle = McpBundle::default()
            .with_server(McpSessionRef::new("n1", "github"))
            .with_server(McpSessionRef::new("n2", "gitlab"));
        let groups = catalog.groups(&bundle);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].label, "mcp:github");
        assert_eq!(groups[0].tools.len(), 2);
        assert_eq!(groups[0].line(), "mcp:github (2/2)");
        let off = McpBundle { disabled_tools: ["github__search".to_string()].into(), ..bundle.clone() };
        let groups = catalog.groups(&off);
        assert_eq!(groups[0].checked, 1);
        assert!(groups[0].enabled);
        assert_eq!(catalog.rows()[0].category, "mcp:github");
        assert_eq!(catalog.rows()[0].risk, "medium");
    }

    #[test]
    fn an_empty_selection_changes_nothing() {
        let catalog = catalog();
        let bundle = McpBundle::default().with_server(McpSessionRef::new("n1", "github"));
        assert_eq!(select(&bundle, &catalog, &[]), bundle);
    }

    #[test]
    fn unticking_a_leaf_drops_one_tool_and_unticking_a_row_switches_a_server_off() {
        let catalog = catalog();
        let bundle = McpBundle::default()
            .with_server(McpSessionRef::new("n1", "github"))
            .with_server(McpSessionRef::new("n2", "gitlab"));
        // Everything ticked but one leaf.
        let selected =
            select(&bundle, &catalog, &["github__search".to_string(), "gitlab__issues".to_string()]);
        assert!(!selected.permits("github", "github__read_file"));
        assert!(selected.permits("github", "github__search"));
        assert!(selected.permits("gitlab", "gitlab__issues"));
        // A whole server off.
        let selected = select(&bundle, &catalog, &["gitlab__issues".to_string()]);
        assert!(selected.disabled_servers.contains("github"));
        assert!(selected.enabled().count() == 1, "one server left on");
        // Ticking it back removes the exclusion: the session was never
        // closed, so nothing has to be re-handshaked.
        let back = select(&selected, &catalog, &["gitlab__issues".to_string(), "github__search".to_string()]);
        assert!(!back.disabled_tools.contains("github__search"));
    }

    #[test]
    fn the_status_line_says_how_much_of_the_catalog_is_on() {
        let catalog = catalog();
        let bundle = McpBundle::default().with_server(McpSessionRef::new("n1", "github"));
        let line = status_line(&catalog, &bundle, &["github: connected, 2 tool(s)".to_string()]);
        assert_eq!(line, "3/3 MCP tool(s) enabled · github: connected, 2 tool(s)");
        let off = McpBundle { disabled_tools: ["github__search".to_string()].into(), ..bundle };
        assert!(status_line(&catalog, &off, &[]).starts_with("2/3"));
    }
}
