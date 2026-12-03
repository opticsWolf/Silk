// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.converter_settings`'s V6 table (§18), for `SilkConverterSettingsNode`.
//!
//! Eleven widget values, eleven controls; the Check button's label is not state.
//!
//! The one version step is api 1 → 2, and it is Python's own: the rows started
//! speaking the stack words, so a saved `gpu` device becomes `cuda`, and the
//! separate `quantization` row folds into `precision` — `int8` when it was picked
//! and precision was still `fp32`, but never on a GPU save (the old worker ignored
//! int8 there and ran fp32 weights, so a GPU scene keeps its precision). The
//! quantization key is then gone.
//!
//! Both rules are also `converters::clean_settings`'s, at run time, because a
//! graph may arrive from a hand-edited file as easily as from a V6 save. The
//! migration applies them so the *stored* state is already in the new words —
//! which is what makes a diff of a scene meaningful.

use serde_json::{Map, Value};

use crate::kinds::converters::clean_settings;

use super::WidgetTable;

/// V6 name → control name. Every kept name keeps its name.
pub const TABLE: WidgetTable = &[
    ("routing", "routing"),
    ("device", "device"),
    ("precision", "precision"),
    ("table_backend", "table_backend"),
    ("image_mode", "image_mode"),
    ("extract_images", "extract_images"),
    ("detect_headings", "detect_headings"),
    ("formula_dpi", "formula_dpi"),
    ("render_dpi", "render_dpi"),
    ("ocr_lang", "ocr_lang"),
    ("cache_dir", "cache_dir"),
];

/// A V6 Converter Settings node's state as this kind's state.
pub fn migrate_state(from_version: u32, state: &Value) -> Value {
    let mut widgets: Map<String, Value> = super::migrate_widgets(state, TABLE);
    if from_version < 2 {
        // One place holds the two pre-0.9 rules (`converters::clean_settings`),
        // applied to the *saved* widget_data — not to the table's survivors,
        // because the rule reads a `quantization` row this kind no longer has —
        // and folded back over the rows the node did save, so a row it did not
        // save stays absent and the form's default applies to it, as always.
        let saved = state.get("widget_data").cloned().unwrap_or(Value::Null);
        let cleaned = clean_settings(Some(&saved));
        if let Some(cleaned) = cleaned.as_object() {
            for (key, value) in cleaned {
                if widgets.contains_key(key) {
                    widgets.insert(key.clone(), value.clone());
                }
            }
        }
    }
    Value::Object(widgets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_widgets_become_the_eleven_controls() {
        // `fixtures/v6/kinds/SilkConverterSettingsNode.json`, verbatim (its
        // `routing` row saved one word the row no longer offers).
        let state = json!({
            "widget_data": {
                "btn_check": "Check models", "cache_dir": "", "detect_headings": true,
                "device": "auto", "extract_images": true, "formula_dpi": 200,
                "image_mode": "link", "ocr_lang": "en", "precision": "auto",
                "render_dpi": 300, "routing": "never", "table_backend": "slanet"
            },
            "path_history": {"cache_dir": []},
        });
        assert_eq!(
            migrate_state(2, &state),
            json!({
                "routing": "never", "device": "auto", "precision": "auto",
                "table_backend": "slanet", "image_mode": "link", "extract_images": true,
                "detect_headings": true, "formula_dpi": 200, "render_dpi": 300,
                "ocr_lang": "en", "cache_dir": ""
            })
        );
    }

    #[test]
    fn an_api_one_gpu_scene_becomes_cuda_and_keeps_its_precision() {
        let state = json!({
            "widget_data": {"device": "gpu", "precision": "fp32", "quantization": "int8"},
        });
        let migrated = migrate_state(1, &state);
        assert_eq!(migrated["device"], "cuda");
        assert_eq!(migrated["precision"], "fp32", "a GPU save ran fp32 weights");
        assert!(migrated.get("quantization").is_none(), "the row is gone");
    }

    #[test]
    fn an_api_one_int8_row_folds_into_precision_on_the_cpu() {
        let state = json!({"widget_data": {"device": "cpu", "precision": "fp32", "quantization": "int8"}});
        assert_eq!(migrate_state(1, &state)["precision"], "int8");
        // A later version is not re-derived: it already speaks the words.
        let state = json!({"widget_data": {"device": "gpu", "precision": "fp32"}});
        assert_eq!(migrate_state(2, &state)["device"], "gpu");
    }

    #[test]
    fn the_check_button_label_and_a_missing_state_are_dropped() {
        let state = json!({"widget_data": {"routing": "auto", "btn_check": "Check models"}});
        assert_eq!(migrate_state(2, &state), json!({"routing": "auto"}));
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
