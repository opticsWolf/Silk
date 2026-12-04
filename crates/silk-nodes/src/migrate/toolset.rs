// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.toolset`'s V6 table (§18), for `SilkToolSetNode`.
//!
//! Five widget values, all five still controls, all five keeping their names.
//! `tool_detail` and `status` are `DISPLAY` controls and were never saved, and
//! `splitter_sizes` is layout, so the table is the whole migration.
//!
//! Python's own `migrate_state` is an empty step with a note: api 1 → 2 added the
//! `preset` binding, 2 → 3 the `knowledge_level`, 3 → 4 `allow_all` and
//! `category_filter`. Every one of them is additive — an older save simply has no
//! entry, and the form's default applies — which is why nothing is remapped here.
//!
//! `SilkToolSetNode` declares `node_state_api = 4` and `node_version = 4`.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. Every kept name keeps its name.
pub const TABLE: WidgetTable = &[
    ("preset", "preset"),
    ("knowledge_level", "knowledge_level"),
    ("category_filter", "category_filter"),
    ("allow_all", "allow_all"),
    ("checked_tools", "checked_tools"),
];

/// A V6 ToolSet node's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_five_widgets_become_the_five_controls() {
        // `fixtures/v6/kinds/SilkToolSetNode.json`, verbatim.
        let state = json!({
            "widget_data": {
                "preset": "", "knowledge_level": "as ToolBox",
                "category_filter": "All categories", "allow_all": false, "checked_tools": [],
            },
            "splitter_sizes": [0, 0],
        });
        assert_eq!(
            migrate_state(4, &state),
            json!({
                "preset": "", "knowledge_level": "as ToolBox",
                "category_filter": "All categories", "allow_all": false, "checked_tools": [],
            })
        );
    }

    #[test]
    fn a_preset_built_selection_is_carried_as_it_was_ticked() {
        let state = json!({
            "widget_data": {
                "preset": "review", "allow_all": true,
                "checked_tools": ["read_file", "ripgrep_search"],
            },
        });
        let migrated = migrate_state(2, &state);
        assert_eq!(migrated["preset"], "review");
        assert_eq!(migrated["allow_all"], true);
        assert_eq!(migrated["checked_tools"], json!(["read_file", "ripgrep_search"]));
        // api 2 predates the level row: absent, so the form's "as ToolBox" holds.
        assert_eq!(migrated.get("knowledge_level"), None);
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
