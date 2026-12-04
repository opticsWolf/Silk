// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.toolbox`'s V6 table (§18), for `SilkToolBoxNode`.
//!
//! Every name the node saved keeps its name: the V6 `widget_data` *is* its eight
//! persisted controls (`max_read_kib`, `placeable_nodes`, `knowledge_level`,
//! `node_dev_promote_root`, `context_ingest_before`, `hooks_config`,
//! `category_filter`, `enabled_tools`), so the table is eight identity pairs and
//! says so. `tool_detail` and `status` are `DISPLAY` controls and were never
//! saved.
//!
//! ## The one value outside `widget_data`
//!
//! Python kept `seen_tools` at the top of the node's state (`get_state` writes
//! `state["seen_tools"]`, `migrate_state` appends `compact_context` to it), not
//! in `widget_data`: it is the kind's own state, not a control's. §18's table
//! maps *controls*, and the fixture harness refuses a name the declaration has no
//! control for, so the migration drops it and the kernel's
//! [`get_state`](crate::kinds::toolbox::ToolboxKernel) carries it from the first
//! evaluation on. Python's own reading of an absent `seen_tools` is what a
//! freshly restored node does — "the tree has offered nothing yet" — so nothing
//! is guessed at here.
//!
//! Python also dropped seven retired group checkboxes (`enable_read`, …) and
//! `root_history`; a table that does not list a name drops it, which is the same
//! rule.
//!
//! `SilkToolBoxNode` declares `node_state_api = 7` and `node_version = 6`.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name, all eight identity pairs.
pub const TABLE: WidgetTable = &[
    ("max_read_kib", "max_read_kib"),
    ("placeable_nodes", "placeable_nodes"),
    ("knowledge_level", "knowledge_level"),
    ("node_dev_promote_root", "node_dev_promote_root"),
    ("context_ingest_before", "context_ingest_before"),
    ("hooks_config", "hooks_config"),
    ("category_filter", "category_filter"),
    ("enabled_tools", "enabled_tools"),
];

/// A V6 ToolBox node's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_eight_widgets_become_the_eight_controls() {
        // `fixtures/v6/kinds/SilkToolBoxNode.json`, verbatim.
        let state = json!({
            "widget_data": {
                "max_read_kib": 512,
                "placeable_nodes": [],
                "knowledge_level": "write",
                "node_dev_promote_root": "",
                "context_ingest_before": "ask",
                "hooks_config": {"names": ["auto_compact", "timing"], "configs": {}},
                "category_filter": "All categories",
                "enabled_tools": ["directory_tree", "read_file"],
            },
            "seen_tools": ["read_file"],
            "node_state": 0,
        });
        assert_eq!(
            migrate_state(6, &state),
            json!({
                "max_read_kib": 512,
                "placeable_nodes": [],
                "knowledge_level": "write",
                "node_dev_promote_root": "",
                "context_ingest_before": "ask",
                "hooks_config": {"names": ["auto_compact", "timing"], "configs": {}},
                "category_filter": "All categories",
                "enabled_tools": ["directory_tree", "read_file"],
            })
        );
    }

    #[test]
    fn the_retired_group_checkboxes_and_the_root_history_are_dropped() {
        let state = json!({
            "widget_data": {
                "enable_read": true, "enable_ripgrep": true, "root_history": ["C:/work"],
                "enabled_tools": ["read_file"],
            },
        });
        assert_eq!(migrate_state(2, &state), json!({"enabled_tools": ["read_file"]}));
    }

    #[test]
    fn seen_tools_is_state_not_a_control_and_is_not_produced() {
        // The harness refuses a migrated name that is no control: Python's
        // `seen_tools` rides in the kernel's own state instead.
        let state = json!({"widget_data": {"max_read_kib": 1024}, "seen_tools": ["read_file"]});
        assert_eq!(migrate_state(1, &state), json!({"max_read_kib": 1024}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
