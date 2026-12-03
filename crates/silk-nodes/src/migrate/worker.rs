// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.worker`'s V6 table (§18), for `SilkWorkerNode`.
//!
//! `SilkWorkerNode` declares `node_state_api = 1` and `node_version = 2`, and
//! the only thing version 2 changed was the *ports*: `SilkAgentSpecNode`'s
//! `agents_in`/`agents` became `workers_in`/`workers` (D93). The three widgets
//! it saves were already named `worker_name`, `description` and `budget` on
//! version 1, so one table covers both and `_from_version` has nothing to
//! branch on. The port half of that rename is the `KindEntry`'s
//! `renamed_ports`, not a widget table: a table only sees `widget_data`.
//!
//! `status` is not in the table because it was never persisted — V6 registered
//! it as a `DISPLAY` control, and its value is this kernel's to write.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. All three kept names keep their name.
pub const TABLE: WidgetTable =
    &[("worker_name", "worker_name"), ("description", "description"), ("budget", "budget")];

/// A V6 Worker node's state as this kind's state.
///
/// `_from_version` is unused on purpose: version 1 saved the same three names,
/// and the ports it also saved are handled by `renamed_ports`.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_three_widgets_become_the_three_controls() {
        let state = json!({
            "widget_data": {"worker_name": "", "description": "", "budget": ""},
            "title": "Silk Worker",
        });
        assert_eq!(migrate_state(2, &state), json!({"worker_name": "", "description": "", "budget": ""}));
    }

    #[test]
    fn version_one_saved_the_same_names() {
        // `SilkAgentSpecNode` (node_version 1) registered the same three
        // widgets; the rename moved ports, not state.
        let state = json!({"widget_data": {"worker_name": "researcher", "budget": "requests=5"}});
        assert_eq!(migrate_state(1, &state), json!({"worker_name": "researcher", "budget": "requests=5"}));
    }

    #[test]
    fn the_status_label_is_not_carried_across() {
        let state = json!({"widget_data": {"worker_name": "x", "status": "Worker 'x' ready."}});
        assert_eq!(migrate_state(2, &state), json!({"worker_name": "x"}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(2, &json!({"id": "x"})), json!({}));
    }
}
