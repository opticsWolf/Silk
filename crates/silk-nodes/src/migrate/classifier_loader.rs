// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.classifier_loader`'s V6 table (§18), for `ClassifierLoaderNode`.
//!
//! The loader saved six widget values and all six are controls today; the
//! seventh, `btn_load`, is the Unload button's label and is dropped.
//!
//! `ClassifierLoaderNode` has been through three state apis, and the two steps
//! that changed are both *not* widget names, which is why the table is the whole
//! of the widget migration:
//!
//! * api 1 → 2 was the identity step (the Decision Loader became the Classifier
//!   Loader and its output's *type* became `classifier_model`). Saved values land
//!   as they were; wires off the renamed output are the declaration's business,
//!   not a widget's.
//! * api 2 → 3 made the node automatic — the Load button went away, and a saved
//!   `dataflow.manual_mode = true` would keep it waiting for a click that no
//!   longer exists. Python set the flag to `false`; this kind has no manual mode
//!   at all, so the flag is simply not part of the state it produces.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. Every kept name keeps its name.
pub const TABLE: WidgetTable = &[
    ("model_path", "model_path"),
    ("device", "device"),
    ("n_ctx", "n_ctx"),
    ("n_threads", "n_threads"),
    ("n_batch", "n_batch"),
    ("use_mmap", "use_mmap"),
];

/// A V6 Classifier Loader's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_widgets_become_the_controls() {
        // `fixtures/v6/kinds/ClassifierLoaderNode.json`, verbatim.
        let state = json!({
            "widget_data": {
                "model_path": "", "device": "cpu", "n_ctx": 2048, "n_threads": 8,
                "n_batch": 512, "use_mmap": true, "btn_load": "Unload Classifier"
            },
            "dataflow": {"manual_mode": false, "disabled_behavior": "USE_NONE", "port_defaults": {}},
        });
        assert_eq!(
            migrate_state(3, &state),
            json!({"model_path": "", "device": "cpu", "n_ctx": 2048, "n_threads": 8, "n_batch": 512,
                   "use_mmap": true})
        );
    }

    #[test]
    fn an_older_manual_save_keeps_its_values_and_loses_the_button() {
        let state = json!({
            "widget_data": {"model_path": "/m/laya.gguf", "device": "gpu", "btn_load": "Load"},
            "dataflow": {"manual_mode": true},
        });
        assert_eq!(migrate_state(1, &state), json!({"model_path": "/m/laya.gguf", "device": "gpu"}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(2, &json!({"id": "x"})), json!({}));
        assert_eq!(migrate_state(1, &json!({"widget_data": {}})), json!({}));
    }
}
