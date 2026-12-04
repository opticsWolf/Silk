// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.model`'s V6 table (§18), for `SilkModelNode`.
//!
//! Four widget values, all four still controls, all four keeping their names: the
//! picked `model`, its `context_max` ceiling, the `context_length` slider, and the
//! `supports_tools` box. `context_label`, `models_status` and `status` are
//! `DISPLAY` controls and were never saved.
//!
//! The provider, URL and credential are **not** here: they arrive on the
//! `endpoint` wire, which is the Endpoint/Model split this class made. A V6 save
//! could not carry them at all, so there is nothing to migrate.
//!
//! `SilkModelNode` declares `node_state_api = 1` and `node_version = 1`.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. Every kept name keeps its name.
pub const TABLE: WidgetTable = &[
    ("model", "model"),
    ("context_max", "context_max"),
    ("context_length", "context_length"),
    ("supports_tools", "supports_tools"),
];

/// A V6 Model node's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_four_widgets_become_the_four_controls() {
        // `fixtures/v6/kinds/SilkModelNode.json`, verbatim.
        let state = json!({
            "widget_data": {"model": "", "context_max": 0, "context_length": 0, "supports_tools": false},
        });
        assert_eq!(
            migrate_state(1, &state),
            json!({"model": "", "context_max": 0, "context_length": 0, "supports_tools": false})
        );
    }

    #[test]
    fn a_picked_model_keeps_its_window_and_its_tool_answer() {
        let state = json!({
            "widget_data": {
                "model": "openai/gpt-4o", "context_max": 128000,
                "context_length": 65536, "supports_tools": true,
            },
        });
        assert_eq!(
            migrate_state(1, &state),
            json!({
                "model": "openai/gpt-4o", "context_max": 128000,
                "context_length": 65536, "supports_tools": true,
            })
        );
    }

    #[test]
    fn the_display_rows_are_not_carried_across() {
        let state = json!({
            "widget_data": {"model": "m", "context_label": "128,000", "status": "Connected"},
        });
        assert_eq!(migrate_state(1, &state), json!({"model": "m"}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
