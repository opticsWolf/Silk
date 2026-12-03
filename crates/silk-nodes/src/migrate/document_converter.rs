// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.document_converter`'s V6 table (§18), for `SilkDocumentConverterNode`.
//!
//! The node saved four widget values and all four are controls: the file, the
//! folder, the subfolder flag and the output folder. The two buttons
//! (`btn_run`, `btn_cancel`) saved their labels, which are not state — a run
//! control's text is the renderer's (§16) — so the table omits them and the
//! migration drops them.
//!
//! One state version (`node_version = 1`, `node_state_api = 1`) and no
//! `migrate_state` of its own, so there is no version branch to port. The
//! pickers' recent-path histories (`path_history`) are a picker's memory, not a
//! control, and a form D kind has no picker to hand them to.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. Every kept name keeps its name.
pub const TABLE: WidgetTable =
    &[("source", "source"), ("folder", "folder"), ("recursive", "recursive"), ("out_dir", "out_dir")];

/// A V6 Document Converter's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_widgets_become_the_four_controls() {
        // `fixtures/v6/kinds/SilkDocumentConverterNode.json`, verbatim.
        let state = json!({
            "widget_data": {
                "btn_cancel": "Cancel", "btn_run": "Convert", "folder": "", "out_dir": "",
                "recursive": false, "source": ""
            },
            "path_history": {"folder": [], "out_dir": [], "source": []},
        });
        assert_eq!(
            migrate_state(1, &state),
            json!({"source": "", "folder": "", "recursive": false, "out_dir": ""})
        );
    }

    #[test]
    fn a_saved_conversion_keeps_its_paths_and_loses_the_button_labels() {
        let state = json!({
            "widget_data": {
                "source": "C:/docs/paper.pdf", "folder": "C:/docs", "recursive": true,
                "out_dir": "C:/out", "btn_run": "Convert", "btn_cancel": "Cancel"
            },
        });
        assert_eq!(
            migrate_state(1, &state),
            json!({"source": "C:/docs/paper.pdf", "folder": "C:/docs", "recursive": true,
                   "out_dir": "C:/out"})
        );
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
