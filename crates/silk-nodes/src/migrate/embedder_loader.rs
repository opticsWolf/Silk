// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.embedder_loader`'s V6 table (§18), for `EmbedderLoaderNode`.
//!
//! The loader saved six widget values and all six are controls today. The
//! seventh, `btn_load`, is the Unload button's *label* — an action control's
//! text, not state — so the table omits it and the migration drops it, which is
//! what the rule in [`super`] is for.
//!
//! `EmbedderLoaderNode` declares `node_version = 2` and `node_state_api = 2`,
//! and its own `migrate_state` has one job: api 1 was a *manual* node (a Load
//! button), so a saved scene carries `dataflow.manual_mode = true` and would
//! wait for a click that no longer exists. Python set it to `false`; this does
//! the same, and the widget values carry over untouched.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. Every kept name keeps its name.
pub const TABLE: WidgetTable = &[
    ("model_path", "model_path"),
    ("device", "device"),
    ("prefixes", "prefixes"),
    ("n_ctx", "n_ctx"),
    ("n_threads", "n_threads"),
    ("n_batch", "n_batch"),
    ("use_mmap", "use_mmap"),
];

/// A V6 Embedder Loader's state as this kind's state.
///
/// The api 1 → 2 step is a *dataflow* flag, not a widget: a manual node that
/// loaded on a button click is now a loader that hands its handle out at once.
/// The flag is not part of this kind's state (a kernel has no manual mode), so
/// the migration simply does not carry it — which is what setting it to `false`
/// achieved, spelled as the table it is.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

/// The `dataflow.manual_mode` an api 1 save carries, for the fixture harness's
/// sake and for a reader who wonders where it went.
pub fn was_manual(state: &Value) -> bool {
    state
        .get("dataflow")
        .and_then(Value::as_object)
        .and_then(|dataflow| dataflow.get("manual_mode"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Map};

    #[test]
    fn the_fixtures_widgets_become_the_controls() {
        // `fixtures/v6/kinds/EmbedderLoaderNode.json`, verbatim.
        let state = json!({
            "widget_data": {
                "model_path": "", "device": "cpu", "prefixes": "auto", "n_ctx": 2048,
                "n_threads": 8, "n_batch": 512, "use_mmap": true,
                "btn_load": "Unload Embedder"
            },
            "dataflow": {"manual_mode": false, "disabled_behavior": "USE_NONE", "port_defaults": {}},
        });
        assert_eq!(
            migrate_state(2, &state),
            json!({
                "model_path": "", "device": "cpu", "prefixes": "auto", "n_ctx": 2048,
                "n_threads": 8, "n_batch": 512, "use_mmap": true
            })
        );
    }

    #[test]
    fn the_manual_flag_is_read_and_not_carried() {
        let state = json!({
            "widget_data": {"model_path": "C:/m/x.gguf", "device": "gpu"},
            "dataflow": {"manual_mode": true},
        });
        assert!(was_manual(&state));
        assert_eq!(migrate_state(1, &state), json!({"model_path": "C:/m/x.gguf", "device": "gpu"}));
    }

    #[test]
    fn a_name_the_table_does_not_list_is_dropped() {
        let state = json!({"widget_data": {"model_path": "/m/x.gguf", "btn_load": "Load", "preview": "x"}});
        assert_eq!(migrate_state(2, &state), json!({"model_path": "/m/x.gguf"}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(2, &json!({"id": "x"})), json!({}));
        assert_eq!(migrate_state(2, &Value::Null), json!({}));
        assert!(was_manual(&Value::Null) == false);
    }

    #[test]
    fn the_table_is_every_control_that_holds_state() {
        let declaration = crate::kinds::parse_declaration(
            include_str!("../../declarations/silk.embedder_loader.json"),
        );
        let controls: Vec<String> = crate::declaration::controls(&declaration)
            .iter()
            .filter(|control| control.persisted)
            .filter_map(|control| control.name)
            .map(str::to_string)
            .collect();
        let kept: Map<String, Value> = super::super::migrate_widgets(
            &json!({"widget_data": {"model_path": "", "device": "cpu", "prefixes": "auto", "n_ctx": 2048,
                                    "n_threads": 8, "n_batch": 512, "use_mmap": true}}),
            TABLE,
        );
        for name in kept.keys() {
            assert!(controls.contains(name), "{name} is not a persisted control: {controls:?}");
        }
    }
}
