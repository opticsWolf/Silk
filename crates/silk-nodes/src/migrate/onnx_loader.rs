// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.onnx_loader`'s V6 table (§18), for three classes at once.
//!
//! `OnnxLoaderNode`, and the two deprecated classes that load as it —
//! `SilkOnnxEmbedderNode` and `SilkOnnxRerankerNode` (§15.1 rows 27–29). The
//! registry's `ALIASES` sets `role` for the two aliases *after* this function
//! runs, so the table is only about the names they saved:
//!
//! | class | `widget_data` it saved | what happens |
//! |---|---|---|
//! | `OnnxLoaderNode` | `role`, `model_id`, `device`, `precision`, `dim`, `cache_dir`, `btn_unload` | all but the button label are controls |
//! | `SilkOnnxEmbedderNode` | `model_id`, `device`, `precision`, `cache_dir`, `image_model_id`, `image_precision` | the four shared rows are kept; the two image rows belong to the Knowledge Graph's lane, which the loader has no row for |
//! | `SilkOnnxRerankerNode` | `model_id`, `device`, `precision`, `cache_dir` | all four kept |
//!
//! The three classes' state apis moved three times between them, and every step
//! was either a *port* rename (the aliases' `onnx_embedder` → `embedder_spec`,
//! `reranker` → `reranker_spec`, recorded in the entry's `renamed_ports` and
//! `dropped_ports`) or an additive row (`image_model_id`/`image_precision` at
//! the embedder's api 2, which Python filled with `setdefault`). No step renamed
//! a `widget_data` key this kind keeps, so one table covers every version of
//! every shape — with two values held to the rows they land on, because the
//! single Precision and Width controls list the union of the roles' lists while
//! each role still refuses what it does not ship (`kinds::onnx_roles`):
//!
//! * a precision no role offers becomes `auto`, which is what Python's
//!   `_settings` did with it anyway;
//! * a width that is neither `native` nor a ladder step becomes `native`;
//! * a role no row offers becomes `embedding`, Python's own fallback.

use serde_json::{Map, Value};

use crate::kinds::onnx_loader::{dim_values, model_values};
use crate::kinds::onnx_roles::{self, ALL_PRECISIONS, NATIVE};

use super::WidgetTable;

/// V6 name → control name. Every kept name keeps its name.
pub const TABLE: WidgetTable = &[
    ("role", "role"),
    ("model_id", "model_id"),
    ("device", "device"),
    ("precision", "precision"),
    ("dim", "dim"),
    ("cache_dir", "cache_dir"),
];

/// A V6 ONNX Loader's (or either alias's) state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    let mut widgets: Map<String, Value> = super::migrate_widgets(state, TABLE);
    if let Some(role) = widgets.get("role") {
        let kept = role.as_str().map(onnx_roles::role).unwrap_or("embedding");
        widgets.insert("role".to_string(), Value::String(kept.to_string()));
    }
    if let Some(precision) = widgets.get("precision") {
        let kept = precision.as_str().filter(|value| ALL_PRECISIONS.contains(value)).unwrap_or("auto");
        widgets.insert("precision".to_string(), Value::String(kept.to_string()));
    }
    if let Some(dim) = widgets.get("dim") {
        let offered = dim_values();
        let kept = dim.as_str().filter(|value| offered.iter().any(|step| step == value));
        widgets.insert("dim".to_string(), Value::String(kept.unwrap_or(NATIVE).to_string()));
    }
    if let Some(model_id) = widgets.get("model_id") {
        // A model the row does not list is still a legal row value (the combo is
        // editable in Python); only a non-string is put back to the default.
        if !model_id.is_string() {
            let first = model_values().first().copied().unwrap_or_default().to_string();
            widgets.insert("model_id".to_string(), Value::String(first));
        }
    }
    Value::Object(widgets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_loaders_own_fixture_keeps_every_row_but_the_button() {
        // `fixtures/v6/kinds/OnnxLoaderNode.json`, verbatim.
        let state = json!({
            "widget_data": {
                "btn_unload": "Unload Model", "cache_dir": "", "device": "cpu", "dim": "native",
                "model_id": "google/embeddinggemma-2", "precision": "auto", "role": "embedding"
            },
            "cache_history": [],
        });
        assert_eq!(
            migrate_state(1, &state),
            json!({
                "role": "embedding", "model_id": "google/embeddinggemma-2", "device": "cpu",
                "precision": "auto", "dim": "native", "cache_dir": ""
            })
        );
    }

    #[test]
    fn the_embedder_alias_keeps_the_four_shared_rows_and_drops_the_image_ones() {
        // `fixtures/v6/kinds/SilkOnnxEmbedderNode.json`, verbatim.
        let state = json!({
            "widget_data": {
                "cache_dir": "", "device": "auto", "image_model_id": "auto",
                "image_precision": "auto", "model_id": "google/embeddinggemma-2",
                "precision": "auto"
            },
            "cache_history": [],
        });
        assert_eq!(
            migrate_state(3, &state),
            json!({
                "model_id": "google/embeddinggemma-2", "device": "auto", "precision": "auto",
                "cache_dir": ""
            })
        );
    }

    #[test]
    fn the_reranker_alias_keeps_its_q8_precision() {
        // `fixtures/v6/kinds/SilkOnnxRerankerNode.json` with the q8 a real save has.
        let state = json!({
            "widget_data": {
                "cache_dir": "", "device": "cuda", "precision": "q8",
                "model_id": "cross-encoder/ms-marco-MiniLM-L-6-v2"
            },
        });
        assert_eq!(
            migrate_state(2, &state),
            json!({
                "model_id": "cross-encoder/ms-marco-MiniLM-L-6-v2", "device": "cuda",
                "precision": "q8", "cache_dir": ""
            })
        );
    }

    #[test]
    fn an_older_alias_save_has_no_image_rows_and_migrates_to_the_same_four() {
        let state = json!({
            "widget_data": {"model_id": "jinaai/jina-embeddings-v5-text-nano-retrieval", "precision": "int8"},
        });
        assert_eq!(
            migrate_state(1, &state),
            json!({"model_id": "jinaai/jina-embeddings-v5-text-nano-retrieval", "precision": "int8"})
        );
    }

    #[test]
    fn a_value_the_single_row_cannot_hold_falls_back_to_the_rows_default() {
        let state = json!({
            "widget_data": {"role": "telepath", "precision": "bf16", "dim": "999", "model_id": 7},
        });
        assert_eq!(
            migrate_state(1, &state),
            json!({
                "role": "embedding", "precision": "auto", "dim": "native",
                "model_id": "google/embeddinggemma-2"
            })
        );
    }

    #[test]
    fn a_role_the_row_offers_is_kept_and_a_node_with_no_state_is_empty() {
        let state = json!({"widget_data": {"role": "decider", "dim": "512"}});
        assert_eq!(migrate_state(1, &state), json!({"role": "decider", "dim": "512"}));
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
