// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.knowledge_graph`'s V6 table (§18), for `SilkKnowledgeGraphNode`.
//!
//! The node owns a hand-written state dict (`node_state_api = 7`) and has been
//! through six versions (`node_version = 6`). Five of those steps are *not* this
//! kind's to port, and that is the whole of this module's story:
//!
//! | step | what changed | why it is not here |
//! |---|---|---|
//! | 2, 3 | the pickers became file/folder pickers and kept histories | the values persist the same way; `db_history`/`bundle_history` are a picker's memory, not a control |
//! | 4 | the model inputs were added | additive: nothing to rename |
//! | 5 | the Device, Model, Backend and Lane rows went; `embed_source` (`auto`/`onnx`/`gguf`) picks the wire | `embed_source` **is** here — see below |
//! | 6 | no `auto`: a wired reranker reranks, none wired reranks none | a row removed, so a saved value is dropped |
//! | 7 | `applied` remembers the image lane | `applied` is the daemon's record of a *served* graph, not a control |
//!
//! The one step that decides a kept value is 5 → 6: a scene saved before
//! `embed_source` existed stays on the lane its graph was embedded on —
//! `gguf` when the old `backend` row (or what `applied` last served) was
//! `external`, `onnx` otherwise. That is Python's own rule, ported here because
//! it is about which lane the vectors came from, and getting it wrong would
//! re-embed a graph.

use serde_json::{Map, Value};

use super::WidgetTable;

/// V6 name → control name. Every kept name keeps its name.
pub const TABLE: WidgetTable = &[
    ("db_path", "db_path"),
    ("bundle_root", "bundle_root"),
    ("embed_source", "embed_source"),
    ("embedding_dim", "embedding_dim"),
    ("executable", "executable"),
];

/// The lanes the Embedder row offers.
pub const EMBED_SOURCES: &[&str] = &["onnx", "gguf"];

/// A V6 Knowledge Graph's state as this kind's state.
///
/// `applied` — the record of what the last served graph was embedded with — is
/// deliberately not carried: it describes a *running* graph's pins, and this
/// kind's kernel has none until the daemon serves one (§12.2).
pub fn migrate_state(from_version: u32, state: &Value) -> Value {
    let mut widgets: Map<String, Value> = super::migrate_widgets(state, TABLE);
    if from_version < 6 {
        let kept = widgets.get("embed_source").and_then(Value::as_str);
        if !kept.is_some_and(|value| EMBED_SOURCES.contains(&value)) {
            let old = state.get("widget_data").and_then(Value::as_object);
            let applied = state.get("applied").and_then(Value::as_object);
            let external = old.and_then(|widgets| widgets.get("backend")).and_then(Value::as_str)
                == Some("external")
                || applied.and_then(|applied| applied.get("backend")).and_then(Value::as_str)
                    == Some("external");
            widgets.insert(
                "embed_source".to_string(),
                Value::String(if external { "gguf" } else { "onnx" }.to_string()),
            );
        }
    }
    Value::Object(widgets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_widgets_become_the_five_controls() {
        // `fixtures/v6/kinds/SilkKnowledgeGraphNode.json`, verbatim, plus the
        // histories and the `applied` record it also saves.
        let state = json!({
            "widget_data": {
                "bundle_root": "", "db_path": "", "embed_source": "onnx",
                "embedding_dim": "512", "executable": ""
            },
            "applied": {},
            "bundle_history": [],
            "db_history": [],
        });
        assert_eq!(
            migrate_state(6, &state),
            json!({
                "db_path": "", "bundle_root": "", "embed_source": "onnx",
                "embedding_dim": "512", "executable": ""
            })
        );
    }

    #[test]
    fn a_scene_saved_before_the_embedder_row_keeps_its_lane() {
        // The old `backend` row said external: the graph was embedded through a
        // wired model, so the row becomes gguf.
        let external = json!({"widget_data": {"db_path": "C:/g/g.db", "backend": "external",
                                              "model_id": "gguf/nomic"}});
        assert_eq!(migrate_state(5, &external)["embed_source"], "gguf");
        // ... and `applied` can say the same thing when the row does not.
        let applied = json!({"widget_data": {"db_path": "C:/g/g.db"},
                             "applied": {"db_path": "C:/g/g.db", "backend": "external"}});
        assert_eq!(migrate_state(5, &applied)["embed_source"], "gguf");
        // Nothing said external: okf's own model, which is the onnx row.
        let in_process = json!({"widget_data": {"db_path": "C:/g/g.db", "backend": "embroider"}});
        assert_eq!(migrate_state(5, &in_process)["embed_source"], "onnx");
        let bare = json!({"widget_data": {"db_path": "C:/g/g.db"}});
        assert_eq!(migrate_state(1, &bare)["embed_source"], "onnx");
    }

    #[test]
    fn a_lane_the_row_already_said_is_not_second_guessed() {
        let state = json!({"widget_data": {"embed_source": "gguf", "backend": "embroider"}});
        assert_eq!(migrate_state(5, &state)["embed_source"], "gguf");
        // A later version is not re-derived: the row is the node's own word.
        let state = json!({"widget_data": {"embed_source": "onnx", "backend": "external"}});
        assert_eq!(migrate_state(6, &state)["embed_source"], "onnx");
    }

    #[test]
    fn the_dropped_model_rows_and_the_applied_record_are_not_carried() {
        let state = json!({
            "widget_data": {
                "db_path": "C:/g/g.db", "device": "cuda", "model_id": "google/embeddinggemma-2",
                "backend": "external", "endpoint_url": "http://127.0.0.1:9/v1", "precision": "fp16",
                "embed_pooling": "mean", "lanes": "auto"
            },
            "applied": {"db_path": "C:/g/g.db", "backend": "external", "model_id": "x"},
            "db_history": ["C:/g/g.db"],
        });
        assert_eq!(migrate_state(4, &state), json!({"db_path": "C:/g/g.db", "embed_source": "gguf"}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_the_default_lane() {
        assert_eq!(migrate_state(5, &json!({"id": "x"})), json!({"embed_source": "onnx"}));
        assert_eq!(migrate_state(7, &json!({"id": "x"})), json!({}));
    }
}
