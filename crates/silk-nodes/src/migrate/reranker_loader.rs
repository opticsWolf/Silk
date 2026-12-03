// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.reranker_loader`'s V6 table (§18), for `RerankerLoaderNode`.
//!
//! The loader saved five widget values and all five are controls today; the
//! sixth, `btn_unload`, is the Unload button's label and is dropped.
//!
//! `RerankerLoaderNode` has one state version (`node_version = 1`,
//! `node_state_api = 1`) and no `migrate_state` of its own, so nothing about
//! the shape has ever changed: what the table lists is the whole migration.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. Every kept name keeps its name.
pub const TABLE: WidgetTable = &[
    ("model_path", "model_path"),
    ("device", "device"),
    ("n_ctx", "n_ctx"),
    ("n_threads", "n_threads"),
    ("use_mmap", "use_mmap"),
];

/// A V6 Reranker Loader's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_widgets_become_the_controls() {
        // `fixtures/v6/kinds/RerankerLoaderNode.json`, verbatim.
        let state = json!({
            "widget_data": {
                "model_path": "", "device": "cpu", "n_ctx": 2048, "n_threads": 8,
                "use_mmap": true, "btn_unload": "Unload Reranker"
            },
        });
        assert_eq!(
            migrate_state(1, &state),
            json!({"model_path": "", "device": "cpu", "n_ctx": 2048, "n_threads": 8, "use_mmap": true})
        );
    }

    #[test]
    fn the_unload_label_is_dropped_and_a_missing_state_is_empty() {
        let state = json!({"widget_data": {"device": "gpu", "btn_unload": "Load"}});
        assert_eq!(migrate_state(1, &state), json!({"device": "gpu"}));
        assert_eq!(migrate_state(1, &json!({})), json!({}));
    }
}
