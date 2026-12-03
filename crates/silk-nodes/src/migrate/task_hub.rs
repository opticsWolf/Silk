// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.task_hub`'s V6 table (§18), for `SilkTaskHubNode`.
//!
//! An empty table, for a reason worth stating: the only name V6 ever saved on
//! this node was `btn_rescan` — the Rescan button's own label, registered as a
//! `SyncButton` widget (`role: INTERNAL`, `persisted: true`). A button's label
//! is the `action` control's `text` in the declaration now, so replaying the
//! saved string would put a stale copy of the declaration's own text where a
//! live control reads it. The rest of the node's V6 state is the store's: its
//! `roots` live on a port, and the board is projected on every evaluation.
//!
//! `SilkTaskHubNode` declares `node_state_api = 1` and `node_version = 1`, so
//! there is no version to branch on either.

use serde_json::Value;

use super::WidgetTable;

/// Nothing: V6 saved one button label, and the declaration owns that text.
pub const TABLE: WidgetTable = &[];

/// A V6 Task Hub node's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_rescan_label_is_dropped() {
        // `fixtures/v6/kinds/SilkTaskHubNode.json`, verbatim.
        let state = json!({"widget_data": {"btn_rescan": "Rescan"}, "node_state": 0});
        assert_eq!(migrate_state(1, &state), json!({}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
        assert_eq!(migrate_state(1, &json!({"widget_data": {}})), json!({}));
    }
}
