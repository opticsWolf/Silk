// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.mcp_aggregator` (§15.1 row 36): `SilkMCPAggregatorNode`, form **C**.
//!
//! Several MCP servers arrive on one wire; this node decides which of their tools
//! an agent may see (D20). A server is a category row and a tool a leaf, so
//! unticking a row switches a whole server off and unticking a leaf drops one tool.
//!
//! ## Unchecking never closes a session
//!
//! The sessions belong to the MCP nodes (D19), and a tool somebody is toggling on
//! and off should not cost a handshake each time. What travels on is the same
//! bundle with **exclusions recorded on it** — `disabled_tools` and
//! `disabled_servers` — which is [`McpBundle`]'s own design, and the reason this
//! kernel never reaches the runtime.
//!
//! ## The downselection is a convenience, not a boundary
//!
//! It decides what a ToolBox attaches. What one agent may then *call* is the
//! Role's business, and the role gate is what refuses a call.
//!
//! ## What a wire cannot say, and what this does instead
//!
//! Python's `select` compared the ticks with `bundle.catalog()` — the tools the
//! live sessions had listed. A bundle on a wire carries session *references*
//! (§5.1 keeps live sessions off it), so there is no catalog to subtract from.
//! The rules that survive are the ones a selection can state by itself:
//!
//! * an **empty** selection means nothing has been unticked yet, so the bundle is
//!   handed on untouched — Python's own rule, and the reason a freshly placed node
//!   does not look like every server failed to connect;
//! * a server is **on** when the selection names a tool of it in the namespaced
//!   spelling `server__tool`, and **off** when it names none: that is what
//!   unticking a category row does;
//! * a ticked name is **never disabled**: a tick is the user putting a tool back,
//!   which also lifts an exclusion the bundle arrived with.
//!
//! The one fact that cannot be recovered is the set of tools a server *has* but
//! the user never ticked; those keep whatever the upstream bundle said, which is
//! the honest reading of a bundle whose servers are described, not listed.

use std::collections::BTreeSet;

use serde_json::json;
use silk_mcp::McpBundle;

use crate::kernel::{PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::mount;
use super::toolbox;

/// The kind's declaration (`declarations/silk.mcp_aggregator.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.mcp_aggregator.json");

/// What `compute` says with nothing on the wire, the V6 `status` default.
pub const NO_SERVERS: &str = "No MCP servers connected.";

/// `silk.mcp_aggregator`'s registry entry.
pub const ENTRY: KindEntry =
    KindEntry { id: "silk.mcp_aggregator", declaration: DECLARATION, make: new_kernel };

/// A new `silk.mcp_aggregator` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(McpAggregatorKernel)
}

/// The bundle on `mcp_in`, or an empty one.
///
/// A value that is not a bundle is no bundle rather than a failure, as in
/// `silk.mcp_server`: the port refuses a malformed wire on the canvas, and an
/// empty bundle is what a node with nothing wired carries.
pub fn upstream_of(inputs: &PortValues) -> McpBundle {
    match inputs.get("mcp_in") {
        Some(value) => serde_json::from_value(value.clone()).unwrap_or_default(),
        None => McpBundle::default(),
    }
}

/// Whether *name* is a tool of *server* in the namespaced spelling.
pub fn is_tool_of(name: &str, server_id: &str) -> bool {
    name.strip_prefix(server_id).and_then(|rest| rest.strip_prefix("__")).is_some_and(|tool| !tool.is_empty())
}

/// *bundle* with the selection applied (Python's `select`, without a catalog).
pub fn select(bundle: &McpBundle, checked: &[String]) -> McpBundle {
    if checked.is_empty() {
        // "Nothing has been unticked yet", not "everything off".
        return bundle.clone();
    }
    let names: BTreeSet<&str> = checked.iter().map(String::as_str).collect();
    // A tick puts a tool back, so an exclusion it names is lifted.
    let disabled_tools: BTreeSet<String> =
        bundle.disabled_tools.iter().filter(|tool| !names.contains(tool.as_str())).cloned().collect();
    let mut disabled_servers = bundle.disabled_servers.clone();
    for server in &bundle.servers {
        let named = checked.iter().any(|name| is_tool_of(name, &server.server_id));
        if named {
            disabled_servers.remove(&server.server_id);
        } else {
            disabled_servers.insert(server.server_id.clone());
        }
    }
    McpBundle { servers: bundle.servers.clone(), disabled_servers, disabled_tools }
}

/// How many of the bundle's servers are on.
pub fn enabled_count(bundle: &McpBundle) -> usize {
    bundle.enabled().count()
}

/// The status line: how many servers are on, how many tools were ticked.
pub fn status(bundle: &McpBundle, checked: &[String]) -> String {
    if bundle.servers.is_empty() {
        return NO_SERVERS.to_string();
    }
    format!(
        "{}/{} MCP server(s) enabled  ·  {} tool(s) ticked  ·  {} tool(s) disabled",
        enabled_count(bundle),
        bundle.servers.len(),
        checked.len(),
        bundle.disabled_tools.len(),
    )
}

descriptor_node! {
    /// The kernel.
    McpAggregatorKernel = DECLARATION, "mcp", |inputs: &PortValues, cx: &mut SilkCx<'_>| {
        let bundle = upstream_of(inputs);
        let checked = toolbox::names(inputs, "checked_tools");
        let catalog = match cx.runtime_arc() {
            Some(runtime) if !bundle.servers.is_empty() => {
                let supervisor = runtime.mcp.clone();
                let bundle_for_read = bundle.clone();
                cx.wait("reading MCP tools", mount::MCP_STATUS_WAIT, async move {
                    silk_mcp::aggregator::live_catalog(&supervisor, &bundle_for_read).await
                })
                .unwrap_or_default()
            }
            _ => silk_mcp::aggregator::Catalog::default(),
        };
        let selected = if catalog.is_empty() {
            select(&bundle, &checked)
        } else {
            silk_mcp::aggregator::select(&bundle, &catalog, &checked)
        };
        let mut line = status(&selected, &checked);
        if !catalog.is_empty() {
            let names: Vec<String> = catalog.rows().iter().map(|row| row.name.clone()).collect();
            line.push_str(&format!("\ntools: {}", names.join(", ")));
            let known = catalog.names();
            let unknown: Vec<&String> =
                checked.iter().filter(|name| !known.contains(name.as_str())).collect();
            if !unknown.is_empty() {
                let names: Vec<&str> = unknown.into_iter().map(String::as_str).collect();
                line.push_str(&format!("\nnot on a connected server: {}", names.join(", ")));
            }
        }
        Ok((line, json!(selected)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kinds::samples;
    use crate::ports;
    use serde_json::Value;

    fn compute(inputs: PortValues) -> (Value, String) {
        samples::described(&mut McpAggregatorKernel, inputs, "uid-agg", "mcp")
    }

    fn two_servers() -> Value {
        json!({
            "servers": [
                {"node_uid": "u1", "server_id": "github"},
                {"node_uid": "u2", "server_id": "fs"},
            ],
        })
    }

    #[test]
    fn nothing_wired_is_an_empty_bundle_and_the_default_sentence() {
        let (value, status) = compute(PortValues::new());
        assert_eq!(value, json!({"servers": [], "disabled_servers": [], "disabled_tools": []}));
        assert_eq!(status, NO_SERVERS);
        ports::validate("mcp_servers", &value).expect("a bundle");
    }

    #[test]
    fn an_empty_selection_hands_the_bundle_on_untouched() {
        let upstream = json!({
            "servers": [{"node_uid": "u1", "server_id": "github"}],
            "disabled_servers": ["fs"],
            "disabled_tools": ["github__write_file"],
        });
        let (value, status) = compute(PortValues::new().with("mcp_in", upstream.clone()));
        assert_eq!(value, upstream, "nothing has been unticked yet");
        assert_eq!(status, "1/1 MCP server(s) enabled  ·  0 tool(s) ticked  ·  1 tool(s) disabled");
    }

    #[test]
    fn a_server_the_selection_names_no_tool_of_is_switched_off() {
        let (value, status) = compute(
            PortValues::new().with("mcp_in", two_servers()).with("checked_tools", json!(["github__search"])),
        );
        assert_eq!(value["disabled_servers"], json!(["fs"]));
        assert_eq!(value["servers"].as_array().expect("servers").len(), 2, "a session is never closed");
        assert_eq!(status, "1/2 MCP server(s) enabled  ·  1 tool(s) ticked  ·  0 tool(s) disabled");
        ports::validate("mcp_servers", &value).expect("a bundle");
    }

    #[test]
    fn ticking_a_tool_lifts_the_exclusion_the_bundle_arrived_with() {
        let upstream = json!({
            "servers": [{"node_uid": "u1", "server_id": "github"}],
            "disabled_servers": ["github"],
            "disabled_tools": ["github__write_file", "github__search"],
        });
        let (value, _status) = compute(
            PortValues::new()
                .with("mcp_in", upstream)
                .with("checked_tools", json!(["github__write_file", "github__search"])),
        );
        assert_eq!(value["disabled_servers"], json!([]));
        assert_eq!(value["disabled_tools"], json!([]));
    }

    #[test]
    fn a_namespaced_name_belongs_to_exactly_one_server() {
        assert!(is_tool_of("github__search", "github"));
        assert!(!is_tool_of("github__", "github"));
        assert!(!is_tool_of("github__search", "git"));
        assert!(!is_tool_of("search", "github"));
        assert!(is_tool_of("my__odd__tool", "my__odd"), "a server id may contain the separator");
    }

    #[test]
    fn the_selection_of_a_bundle_that_is_not_one_is_no_selection() {
        let (value, _status) = compute(PortValues::new().with("mcp_in", json!("nonsense")));
        assert_eq!(value, json!({"servers": [], "disabled_servers": [], "disabled_tools": []}));
        // A `servers` key that is not a list of sessions is no bundle either.
        let (value, _status) = compute(PortValues::new().with("mcp_in", json!({"servers": "nonsense"})));
        assert_eq!(value["servers"], json!([]));
    }

    #[test]
    fn the_count_and_the_line_read_the_bundle_not_the_ticks() {
        let bundle = McpBundle {
            servers: vec![
                silk_mcp::McpSessionRef::new("u1", "github"),
                silk_mcp::McpSessionRef::new("u2", "fs"),
            ],
            disabled_servers: ["fs".to_string()].into_iter().collect(),
            disabled_tools: ["github__write_file".to_string()].into_iter().collect(),
        };
        assert_eq!(enabled_count(&bundle), 1);
        assert_eq!(
            status(&bundle, &["github__search".to_string()]),
            "1/2 MCP server(s) enabled  ·  1 tool(s) ticked  ·  1 tool(s) disabled"
        );
        // An empty bundle says the V6 sentence whatever was ticked.
        assert_eq!(status(&McpBundle::default(), &["a__b".to_string()]), NO_SERVERS);
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = McpAggregatorKernel::declaration();
        assert_eq!(declaration["kind"], "silk.mcp_aggregator");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "SilkMCPAggregatorNode: a v7 declaration aliases no V6 class"
        );
        assert_eq!(declaration["state"]["api"], 2);
    }
}
