// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.role`'s V6 table (§18), for `SilkRoleNode`.
//!
//! Nine widget values, all nine still controls, all nine keeping their names. The
//! V6 `Role` object itself — the selector, the built hooks, the grants — is
//! `compute`'s to make from them (§5.1: the wire carries a description, never a
//! live object), so nothing else is carried across.
//!
//! Python's `migrate_state` is an empty step with a note: api 1 → 2 added the
//! `preset` binding, 2 → 3 the `category_filter`. Both are additive, so an older
//! save has no entry and the form's default applies.
//!
//! `SilkRoleNode` declares `node_state_api = 3` and `node_version = 3`.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. Every kept name keeps its name.
pub const TABLE: WidgetTable = &[
    ("preset", "preset"),
    ("role_id", "role_id"),
    ("instructions", "instructions"),
    ("max_rounds", "max_rounds"),
    ("hooks_config", "hooks_config"),
    ("category_filter", "category_filter"),
    ("allow_all", "allow_all"),
    ("max_risk", "max_risk"),
    ("checked_tools", "checked_tools"),
];

/// A V6 Role node's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_nine_widgets_become_the_nine_controls() {
        // `fixtures/v6/kinds/SilkRoleNode.json`, verbatim.
        let state = json!({
            "widget_data": {
                "preset": "", "role_id": "", "instructions": "", "max_rounds": 16,
                "hooks_config": {"names": [], "configs": {}}, "category_filter": "All categories",
                "allow_all": false, "max_risk": "", "checked_tools": [],
            },
            "splitter_sizes": [0, 0, 0],
        });
        assert_eq!(
            migrate_state(3, &state),
            json!({
                "preset": "", "role_id": "", "instructions": "", "max_rounds": 16,
                "hooks_config": {"names": [], "configs": {}}, "category_filter": "All categories",
                "allow_all": false, "max_risk": "", "checked_tools": [],
            })
        );
    }

    #[test]
    fn a_written_role_is_carried_verbatim() {
        let state = json!({
            "widget_data": {
                "role_id": "researcher", "instructions": "# Be careful", "max_rounds": 8,
                "hooks_config": {"names": ["timing"], "configs": {"timing": {"ms": 5}}},
                "allow_all": true, "max_risk": "medium", "checked_tools": ["read_file"],
            },
        });
        let migrated = migrate_state(2, &state);
        assert_eq!(migrated["role_id"], "researcher");
        assert_eq!(migrated["instructions"], "# Be careful");
        assert_eq!(migrated["max_rounds"], 8);
        assert_eq!(migrated["hooks_config"]["configs"]["timing"]["ms"], 5);
        assert_eq!(migrated["max_risk"], "medium");
        // api 2 predates the category filter: absent, every category shows.
        assert_eq!(migrated.get("category_filter"), None);
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
