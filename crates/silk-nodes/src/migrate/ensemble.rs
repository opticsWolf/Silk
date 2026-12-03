// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.ensemble`'s V6 table (§18), for `SilkEnsembleNode`.
//!
//! Six widget values, all six still controls. Python's own `migrate_state` is an
//! empty step with a note: api 1 → 2 changed the *ports* (the members became
//! `classifier_model` rather than `silk_classifier`, and `judge_model` was
//! added), and api 2 → 3 added the `tool_calls_per_run` row, which is additive —
//! an older save gets the form's 100 because the table simply has nothing for
//! it. So the table is the whole migration, and it says so.
//!
//! `bands` is the one value worth a word: a dict of model id → calibration row,
//! saved by the BandsTable, carried as it was (a row that no longer validates is
//! skipped by `kinds::ensemble`'s `spec`, which is where the rule lives).

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. Every kept name keeps its name.
pub const TABLE: WidgetTable = &[
    ("preset", "preset"),
    ("policy", "policy"),
    ("agreement", "agreement"),
    ("mode", "mode"),
    ("tool_calls_per_run", "tool_calls_per_run"),
    ("bands", "bands"),
];

/// A V6 Ensemble's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_widgets_become_the_controls() {
        // `fixtures/v6/kinds/SilkEnsembleNode.json`, verbatim.
        let state = json!({
            "widget_data": {
                "agreement": 0.7, "bands": {}, "mode": "shadow", "policy": "cascade",
                "preset": "", "tool_calls_per_run": 100
            },
        });
        assert_eq!(
            migrate_state(2, &state),
            json!({
                "preset": "", "policy": "cascade", "agreement": 0.7, "mode": "shadow",
                "tool_calls_per_run": 100, "bands": {}
            })
        );
    }

    #[test]
    fn a_calibrated_save_keeps_its_bands_rows() {
        let state = json!({
            "widget_data": {
                "agreement": 0.85, "mode": "live", "policy": "first",
                "bands": {"local/laya-3b": {"low": 0.2, "high": 0.8}},
            },
        });
        let migrated = migrate_state(1, &state);
        assert_eq!(migrated["agreement"], 0.85);
        assert_eq!(migrated["bands"]["local/laya-3b"]["high"], 0.8);
        assert_eq!(
            migrated.get("tool_calls_per_run"),
            None,
            "an api 2 save has no budget row: the form's default applies"
        );
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
