// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.prompt`'s V6 table (§18), for `SilkPromptNode`.
//!
//! **The table is empty, and that is the migration.** `SilkPromptNode` saved
//! three widgets — `btn_send`, `btn_stop`, `btn_new` — whose values were the
//! buttons' own labels (`"Send"`, `"Stop"`, `"New"`). A v7 `action` control
//! carries its text in the declaration, not in the graph, and none of the three
//! is `persisted`: there is nothing a saved graph can tell this kind that the
//! declaration does not already say. Dropping them is therefore the whole of
//! `widget_data`, and [`migrate_state`] returns `{}` for any V6 Prompt node.
//!
//! Two other things are *not* a widget table, so they are handled elsewhere:
//!
//! * version 1 → 2 renamed the three exec outputs `send`, `stop` and `new_chat`
//!   into the one `chat` output. That is the registry entry's `renamed_ports`,
//!   not a table: a table only ever sees `widget_data`;
//! * `state.silk_prompt` (`{sent, history, draft}`) is the kind's own logic
//!   state, which [`migrate_logic_state`] reads.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. Nothing survives.
pub const TABLE: WidgetTable = &[];

/// Sent messages the history keeps, oldest dropped first (Python's
/// `HISTORY_MAX`).
pub const HISTORY_MAX: usize = 50;

/// A V6 Prompt node's `widget_data` as this kind's state: always `{}`.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

/// V6's `state.silk_prompt` as this kind's logic state.
///
/// Python wrote `{sent, history, draft}` under one key, because it also kept a
/// widget-layer state map beside it. Here the three *are* the state, so this
/// unwraps the wrapper — and accepts a state that is already the native shape,
/// which is what restoration after the first save hands back.
///
/// The history is capped to the newest [`HISTORY_MAX`] and blank entries are
/// dropped, as Python's `restore_state` did: a saved graph from a long session
/// would otherwise grow without bound.
pub fn migrate_logic_state(state: &Value) -> Value {
    let saved = state.get("silk_prompt").unwrap_or(state);
    let text =
        |key: &str| -> String { saved.get(key).and_then(Value::as_str).unwrap_or_default().to_string() };
    Value::Object(crate::migrate::prompt_state(
        text("sent"),
        saved.get("history"),
        text("draft"),
        HISTORY_MAX,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_three_button_labels_are_dropped() {
        let state = json!({
            "widget_data": {"btn_send": "Send", "btn_stop": "Stop", "btn_new": "New"},
            "title": "Silk Prompt",
            "silk_prompt": {"sent": "", "history": [], "draft": ""},
        });
        assert_eq!(migrate_state(2, &state), json!({}));
        assert_eq!(migrate_state(1, &state), json!({}), "version 1 saved the same three");
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(2, &json!({"id": "x"})), json!({}));
        assert_eq!(migrate_state(2, &json!({})), json!({}));
    }

    #[test]
    fn pythons_logic_state_is_unwrapped() {
        let state = json!({
            "widget_data": {"btn_send": "Send"},
            "silk_prompt": {"sent": "hello", "history": ["hi", ""], "draft": "half"},
        });
        assert_eq!(migrate_logic_state(&state), json!({"sent": "hello", "history": ["hi"], "draft": "half"}));
    }

    #[test]
    fn the_native_shape_is_read_as_it_is() {
        let state = json!({"sent": "a", "history": ["b"], "draft": ""});
        assert_eq!(migrate_logic_state(&state), json!({"sent": "a", "history": ["b"], "draft": ""}));
        assert_eq!(migrate_logic_state(&json!({})), json!({"sent": "", "history": [], "draft": ""}));
    }

    #[test]
    fn a_long_history_keeps_the_newest_fifty() {
        let long: Vec<String> = (0..80).map(|n| format!("m{n}")).collect();
        let state = json!({"silk_prompt": {"sent": "", "history": long, "draft": ""}});
        let history = migrate_logic_state(&state)["history"].as_array().cloned().unwrap_or_default();
        assert_eq!(history.len(), HISTORY_MAX);
        assert_eq!(history[0], json!("m30"), "the oldest go first");
        assert_eq!(history[HISTORY_MAX - 1], json!("m79"));
    }
}
