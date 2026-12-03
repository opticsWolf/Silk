// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.mcp_server`'s V6 table (§18), for `SilkMCPServerNode`.
//!
//! Every one of the six kept names keeps its name: the V6 node's `widget_data`
//! *is* its six controls (`server_id`, `transport`, `command`, `args`, `url`,
//! `credential`), each registered `role: INPUT` (a text field that is also a
//! port) and `persisted: true`. `status` was a `DISPLAY` control and was never
//! saved.
//!
//! The live session is deliberately not state: V6 kept it in the instance and
//! closed it when the node went away, and here the session belongs to the
//! runtime's supervisor, keyed by `(node_uid, server_id)` (D19), so a reloaded
//! graph reconnects instead of restoring a handle to a process that is gone.
//!
//! `SilkMCPServerNode` declares `node_state_api = 1` and `node_version = 1`.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name, all six identity pairs.
pub const TABLE: WidgetTable = &[
    ("server_id", "server_id"),
    ("transport", "transport"),
    ("command", "command"),
    ("args", "args"),
    ("url", "url"),
    ("credential", "credential"),
];

/// A V6 MCP Server node's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_six_widgets_become_the_six_controls() {
        // `fixtures/v6/kinds/SilkMCPServerNode.json`, verbatim.
        let state = json!({
            "widget_data": {
                "server_id": "mcp", "transport": "stdio",
                "command": "", "args": "", "url": "", "credential": "",
            },
            "node_state": 0,
        });
        assert_eq!(
            migrate_state(1, &state),
            json!({
                "server_id": "mcp", "transport": "stdio",
                "command": "", "args": "", "url": "", "credential": "",
            })
        );
    }

    #[test]
    fn a_transport_a_user_typed_is_carried_verbatim() {
        // The declaration's `choice` is what refuses an unknown value, not the
        // migration: dropping it here would silently reset the node to stdio.
        let state = json!({"widget_data": {"transport": "http", "url": "http://host/mcp"}});
        assert_eq!(migrate_state(1, &state), json!({"transport": "http", "url": "http://host/mcp"}));
    }

    #[test]
    fn the_status_line_is_not_carried_across() {
        let state = json!({"widget_data": {"server_id": "gh", "status": "gh: connected, 4 tool(s)"}});
        assert_eq!(migrate_state(1, &state), json!({"server_id": "gh"}));
    }
}
