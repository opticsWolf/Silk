// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.jats_converter`'s V6 table (§18), for `SilkJatsConverterNode`.
//!
//! Two saved values, both controls: the article and where its Markdown goes.
//! One state version, no `migrate_state` in Python, so no version branch.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. Both kept names keep their name.
pub const TABLE: WidgetTable = &[("source", "source"), ("out_dir", "out_dir")];

/// A V6 JATS Converter's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_widgets_become_the_two_controls() {
        // `fixtures/v6/kinds/SilkJatsConverterNode.json`, verbatim.
        let state = json!({
            "widget_data": {"out_dir": "", "source": ""},
            "path_history": {"out_dir": [], "source": []},
        });
        assert_eq!(migrate_state(1, &state), json!({"source": "", "out_dir": ""}));
    }

    #[test]
    fn a_saved_article_keeps_its_output_folder() {
        let state = json!({"widget_data": {"source": "C:/papers/a.nxml", "out_dir": "C:/out"}});
        assert_eq!(migrate_state(1, &state), json!({"source": "C:/papers/a.nxml", "out_dir": "C:/out"}));
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
