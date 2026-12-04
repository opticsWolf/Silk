// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.mcp_aggregator`'s V6 table (§18), for `SilkMCPAggregatorNode`.
//!
//! One widget value, still a control, still its name: `checked_tools`, the tree's
//! ticked rows. `tool_detail` and `status` are `DISPLAY` controls and were never
//! saved; `splitter_sizes` is layout.
//!
//! The exclusions the node records live on the **wire**, not in its state: a
//! bundle's `disabled_tools`/`disabled_servers` travel downstream (D20), and the
//! tree's own ticks are what a save keeps. Python's `node_version` 2 is that same
//! shape with the splitter sizes added, so nothing else is remapped.
//!
//! `SilkMCPAggregatorNode` declares `node_state_api = 1` and `node_version = 2`.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name: the one kept pair.
pub const TABLE: WidgetTable = &[("checked_tools", "checked_tools")];

/// A V6 MCP Aggregator node's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_widget_becomes_the_control() {
        // `fixtures/v6/kinds/SilkMCPAggregatorNode.json`, verbatim.
        let state = json!({"widget_data": {"checked_tools": []}, "splitter_sizes": [0, 0]});
        assert_eq!(migrate_state(2, &state), json!({"checked_tools": []}));
    }

    #[test]
    fn a_ticked_bundle_is_carried_as_it_was_ticked() {
        let state = json!({
            "widget_data": {"checked_tools": ["github__search", "fs__read_file"]},
        });
        assert_eq!(migrate_state(2, &state), json!({"checked_tools": ["github__search", "fs__read_file"]}));
    }

    #[test]
    fn the_detail_preview_and_the_status_line_are_not_carried_across() {
        let state = json!({
            "widget_data": {
                "checked_tools": ["github__search"],
                "tool_detail": "search: query the repos",
                "status": "1/2 MCP tool(s) enabled",
            },
        });
        assert_eq!(migrate_state(1, &state), json!({"checked_tools": ["github__search"]}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
