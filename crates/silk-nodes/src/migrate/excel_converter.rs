// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.excel_converter`'s V6 table (§18), for `SilkExcelConverterNode`.
//!
//! The smallest table of the four: the node saved the workbook path and nothing
//! else, so that is the whole migration. One state version, and Python's class
//! declared no `migrate_state`.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name.
pub const TABLE: WidgetTable = &[("source", "source")];

/// A V6 Excel Converter's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_widget_becomes_the_source_row() {
        // `fixtures/v6/kinds/SilkExcelConverterNode.json`, verbatim.
        let state = json!({"widget_data": {"source": ""}, "path_history": {"source": []}});
        assert_eq!(migrate_state(1, &state), json!({"source": ""}));
    }

    #[test]
    fn a_chosen_workbook_is_carried_and_a_history_is_not() {
        let state = json!({
            "widget_data": {"source": "C:/books/b.xlsx"},
            "path_history": {"source": ["C:/books/b.xlsx"]},
        });
        assert_eq!(migrate_state(1, &state), json!({"source": "C:/books/b.xlsx"}));
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
