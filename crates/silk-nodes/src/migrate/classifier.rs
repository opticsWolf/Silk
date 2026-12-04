// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.classifier`'s V6 table (§18), for `SilkClassifierNode`.
//!
//! Five widget values, all five still controls, all five keeping their names: the
//! `preset`, the `mode`, the `egress_allowed` switch, the `tool_calls_per_run`
//! budget and the calibration `bands`.
//!
//! Python's `migrate_state` removed four obsolete widget values on the way to api
//! 5 — `use_local` and `use_systemone` (the "Fall back to …" boxes, which wired =
//! admitted replaced) and `jev_model`/`key_name` (Jev left the node for its own
//! loader). A table that does not list a name drops it, so those four are dropped
//! by not being here; a custom credential name has to be re-entered on the Jev
//! Loader, and its default keeps working, exactly as Python's note says.
//!
//! `SilkClassifierNode` declares `node_state_api = 5` and `node_version = 1`.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. Every kept name keeps its name.
pub const TABLE: WidgetTable = &[
    ("preset", "preset"),
    ("mode", "mode"),
    ("egress_allowed", "egress_allowed"),
    ("tool_calls_per_run", "tool_calls_per_run"),
    ("bands", "bands"),
];

/// A V6 Classifier node's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_five_widgets_become_the_five_controls() {
        // `fixtures/v6/kinds/SilkClassifierNode.json`, verbatim.
        let state = json!({
            "widget_data": {
                "preset": "", "mode": "shadow", "egress_allowed": false,
                "tool_calls_per_run": 100, "bands": {},
            },
        });
        assert_eq!(
            migrate_state(5, &state),
            json!({
                "preset": "", "mode": "shadow", "egress_allowed": false,
                "tool_calls_per_run": 100, "bands": {},
            })
        );
    }

    #[test]
    fn a_calibrated_save_keeps_its_bands_rows() {
        let state = json!({
            "widget_data": {
                "mode": "live", "egress_allowed": true, "tool_calls_per_run": 20,
                "bands": {"local/laya-3b": {"risk": 0.9, "intent": 0.8}},
            },
        });
        let migrated = migrate_state(4, &state);
        assert_eq!(migrated["mode"], "live");
        assert_eq!(migrated["bands"]["local/laya-3b"]["risk"], json!(0.9));
        assert_eq!(migrated["tool_calls_per_run"], 20);
    }

    #[test]
    fn the_retired_fallback_boxes_and_the_jev_values_are_dropped() {
        let state = json!({
            "widget_data": {
                "use_local": true, "use_systemone": true,
                "jev_model": "jev/jev-1.13.0", "key_name": "MY_KEY",
                "mode": "shadow",
            },
        });
        assert_eq!(migrate_state(2, &state), json!({"mode": "shadow"}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
