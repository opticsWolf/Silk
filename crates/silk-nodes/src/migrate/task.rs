// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.task`'s V6 table (§18), for `SilkTaskNode`.
//!
//! The worked example, and the smallest honest table there is: V6 saved four
//! widget values on a Task node and three of them are the same three controls
//! today (`plan_choice`, `plan_name`, and the `status` label, which was never
//! persisted). `SilkTaskNode` declares `node_version = 1` and
//! `node_state_api = 1`, so no version has ever changed the shape of what it
//! saves, and `migrate_state` has nothing version-specific to do. The table is
//! still explicit — an unnamed name is dropped, never carried across by
//! accident — because that is the rule the other 37 kinds will follow.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. Both kept names keep their name.
pub const TABLE: WidgetTable = &[("plan_choice", "plan_choice"), ("plan_name", "plan_name")];

/// A V6 Task node's state as this kind's state.
///
/// `_from_version` is unused on purpose: `SilkTaskNode` has one state version,
/// and inventing a branch for 0 that never existed would be dead code a reader
/// has to disprove.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_two_saved_widgets_become_the_two_controls() {
        let state = json!({
            "widget_data": {"plan_choice": "(newest under root)", "plan_name": "refactor"},
            "title": "Silk Plan",
        });
        assert_eq!(
            migrate_state(1, &state),
            json!({"plan_choice": "(newest under root)", "plan_name": "refactor"})
        );
    }

    #[test]
    fn a_name_the_table_does_not_list_is_dropped() {
        let state = json!({"widget_data": {"plan_choice": "", "preview": "x"}});
        assert_eq!(migrate_state(1, &state), json!({"plan_choice": ""}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
        assert_eq!(migrate_state(1, &json!({"widget_data": {}})), json!({}));
    }
}
