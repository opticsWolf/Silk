// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.orchestrator`'s V6 table (§18), for `SilkOrchestratorNode`.
//!
//! `SilkOrchestratorNode` *is* a `SilkAgentNode` in Python — it subclasses it —
//! so it saves the same four widgets plus the `max_depth` spin box its own
//! `__init__` registers. Two survive: `budget` and `max_depth`. `btn_run`,
//! `btn_clear` and `decision` are dropped for exactly the reasons
//! [`super::agent`] gives, and `status` was never persisted.
//!
//! `max_depth` is a graph-visible decision (D55), not a class constant, which is
//! why it is a control here rather than a field of the declaration's `meta`: a
//! fan-out that may itself fan out is the difference between a bounded run and a
//! tree, and the number belongs to the graph that made the choice.
//!
//! The conversation is `state.silk_agent.history`, the same blob its parent
//! wrote, so [`migrate_history`] is `super::agent`'s reader rather than a second
//! copy of it.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name.
pub const TABLE: WidgetTable = &[("budget", "budget"), ("max_depth", "max_depth")];

/// The depth a V6 node with no saved spin box gets, and this kernel's default
/// (`silk.orchestrator`'s `DEFAULT_MAX_DEPTH`).
pub const DEFAULT_MAX_DEPTH: i64 = 2;

/// A V6 Orchestrator node's `widget_data` as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

/// The conversation a V6 node saved; see [`super::agent::migrate_history`].
pub fn migrate_history(state: &Value) -> Vec<Value> {
    super::agent::migrate_history(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_budget_and_the_depth_are_kept() {
        let state = json!({
            "widget_data": {
                "btn_run": "Start",
                "btn_clear": "Clear",
                "decision": null,
                "budget": "",
                "max_depth": 3,
            },
            "title": "Silk Orchestrator",
            "silk_agent": {"history": []},
        });
        assert_eq!(migrate_state(6, &state), json!({"budget": "", "max_depth": 3}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        // `max_depth` is not invented here: the declaration's default is the
        // value a node with no saved spin box gets, so a migration that wrote
        // one would be a second place that number comes from.
        assert_eq!(migrate_state(6, &json!({"id": "x"})), json!({}));
        assert_eq!(DEFAULT_MAX_DEPTH, 2, "the declaration's default is this one");
    }

    #[test]
    fn the_conversation_is_the_agents_own_reader() {
        let state = json!({"silk_agent": {"history": [{"role": "user", "content": "go"}]}});
        assert_eq!(migrate_history(&state).len(), 1);
        assert!(migrate_history(&json!({})).is_empty());
    }
}
