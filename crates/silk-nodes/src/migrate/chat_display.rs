// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.chat_display`'s V6 table (§18), for `ChatDisplayNode`.
//!
//! The empty table, and honestly so: `ChatDisplayNode` declares
//! `node_state_api = 1` and `node_version = 1`, saves no state version of its
//! own, and its fixture's `widget_data` is `{}`. The only thing V6 might have
//! written here is the Clear button's label, which is not state — it is the
//! `action` control's `text` in the declaration now, and the log itself was
//! never persisted, so there is nothing to migrate *from*.
//!
//! The log a user had on screen is not lost by omission: this kind keeps its
//! log in `logic_state` (`ChatLog`), so a Rust-saved graph reopens with its
//! chat log, which V6 never did.

use serde_json::Value;

use super::WidgetTable;

/// Nothing: V6 saved no widget value this kind keeps.
pub const TABLE: WidgetTable = &[];

/// A V6 Chat Display node's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_empty_widget_data_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"widget_data": {}, "title": "Chat Display"})), json!({}));
    }

    #[test]
    fn a_button_label_the_widget_data_might_hold_is_dropped() {
        // V6 saved a QPushButton's text as widget data; the declaration's
        // `btn_clear` action carries the text, so a saved copy is dropped
        // rather than replayed under a live control's name.
        let state = json!({"widget_data": {"btn_clear": "Clear Chat Log"}});
        assert_eq!(migrate_state(1, &state), json!({}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
