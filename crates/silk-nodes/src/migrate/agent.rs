// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.agent`'s V6 table (§18), for `SilkAgentNode`.
//!
//! One widget survives: `budget`. The other three `SilkAgentNode` saved are
//! deliberate losses, and each for the reason the shared helper gives:
//!
//! * `btn_run` / `btn_clear` were `SyncToolButton`s whose *label* was the saved
//!   value (`"Start"`, `"Clear"`). A v7 `action` control's text belongs to the
//!   declaration, and the click belongs to `on_action`, so there is nothing a
//!   graph can carry;
//! * `decision` was a `QWidget` with no persisted value at all (`null` in every
//!   fixture); the decision strip is a `display` control now, written by the run.
//!
//! `status` was never persisted either — V6 registered it `DISPLAY`.
//!
//! ## The history is the kind's own business
//!
//! `state.silk_agent.history` is the one V6 blob outside `widget_data` that
//! matters, and it is not a control: it is the conversation. [`migrate_history`]
//! reads it, and the kernel imports it into the run's history — the §18 note in
//! [`super`] says why that half lands with this kind rather than with the generic
//! helper: a table maps names to controls and a conversation is not one.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. Only the budget keeps its name and its value.
pub const TABLE: WidgetTable = &[("budget", "budget")];

/// V6's history key: `state["silk_agent"]["history"]`.
pub const HISTORY_KEY: &str = "silk_agent";

/// A V6 Agent node's `widget_data` as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

/// The conversation a V6 node saved, oldest turn first.
///
/// Empty when there was none — a fresh node, a node that was never recorded, or
/// one whose `silk_agent` map is something other than a map. Each turn is
/// carried as it came: V6 wrote `{role, content}` dicts, and this kernel's own
/// shape is the same `silk_core::Message` JSON, so a saved turn is a run turn.
pub fn migrate_history(state: &Value) -> Vec<Value> {
    match state.get(HISTORY_KEY).and_then(|saved| saved.get("history")) {
        Some(Value::Array(turns)) => turns.clone(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_budget_is_kept_and_the_three_widgets_are_not() {
        let state = json!({
            "widget_data": {"btn_run": "Start", "btn_clear": "Clear", "decision": null, "budget": ""},
            "title": "Silk Agent",
            "silk_agent": {"history": []},
        });
        assert_eq!(migrate_state(6, &state), json!({"budget": ""}));
    }

    #[test]
    fn a_typed_budget_survives() {
        let state = json!({"widget_data": {"btn_run": "Start", "budget": "requests=20"}});
        assert_eq!(migrate_state(6, &state), json!({"budget": "requests=20"}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(6, &json!({"id": "x"})), json!({}));
    }

    #[test]
    fn the_saved_conversation_is_read_back_in_order() {
        let state = json!({
            "silk_agent": {"history": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ]},
        });
        let history = migrate_history(&state);
        assert_eq!(history.len(), 2);
        assert_eq!(history[0]["content"], "hi");
        assert_eq!(history[1]["role"], "assistant");
        // A node with no conversation, or a malformed one, is an empty history
        // rather than a failed restore.
        assert!(migrate_history(&json!({"silk_agent": {"history": "nope"}})).is_empty());
        assert!(migrate_history(&json!({})).is_empty());
    }
}
