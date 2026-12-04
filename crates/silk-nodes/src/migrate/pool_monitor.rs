// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.pool_monitor`'s V6 table (§18), for `PoolMonitorNode`.
//!
//! `node_state_api = 1`, `node_version = 1`, and the class has no
//! `migrate_state` at all: it has never changed shape. What it saves is one
//! name — the Refresh button's caption — beside five `display` labels V6 never
//! persisted, because a label has nothing to restore.
//!
//! Nothing in it is state here. A `display` label is a live reading (§5.1: shown
//! through the sink, never re-evaluated), and the button is an `action`: the
//! declaration owns its text and `on_action` answers the click. So the table is
//! empty, as `silk.hook_monitor`'s is, and a restored node shows the same button
//! because the text it shows was never a value.

use serde_json::Value;

use super::WidgetTable;

/// Nothing: V6 saved one button label, and the declaration owns that text.
pub const TABLE: WidgetTable = &[];

/// A V6 Pool Monitor node's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The fixture, `fixtures/v6/kinds/PoolMonitorNode.json`, and the copy of it
    /// in `silk_test_v02.json`: one saved name, and it is the button's caption.
    #[test]
    fn the_fixtures_one_saved_name_is_dropped() {
        assert_eq!(migrate_state(1, &json!({"widget_data": {"btn_refresh": "Refresh"}})), json!({}));
    }

    #[test]
    fn a_display_label_is_not_persisted_and_not_carried() {
        let state = json!({"widget_data": {
            "btn_refresh": "Refresh",
            "display_model": "qwen3-8b",
            "display_usage": "1 bound · 1 idle",
        }});
        assert_eq!(migrate_state(1, &state), json!({}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
        assert_eq!(migrate_state(1, &Value::Null), json!({}));
    }

    #[test]
    fn the_table_is_empty_because_the_button_is_an_action() {
        use crate::kernel::SilkKernel;

        let declaration = crate::kinds::PoolMonitorKernel::declaration();
        let button = crate::declaration::control(&declaration, "btn_refresh")
            .expect("the declaration still carries the Refresh button");
        assert_eq!(button.kind, "action");
        assert!(TABLE.is_empty(), "an action control holds no value to migrate");
    }
}
