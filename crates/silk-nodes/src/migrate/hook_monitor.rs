// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.hook_monitor`'s V6 table (§18), for `SilkHookMonitorNode`.
//!
//! Empty: V6 saved the Clear button's label (`btn_clear`, a `SyncButton`) and
//! nothing else. The rolling log and the counters were the instance's own
//! fields, gone when the graph closed, and they stay that way here — the log
//! is a view of a live stream, and a restored copy of somebody else's events
//! would be a monitor reporting on a run that is not running.
//!
//! `SilkHookMonitorNode` declares `node_state_api = 1` and `node_version = 1`.

use serde_json::Value;

use super::WidgetTable;

/// Nothing: V6 saved one button label, and the declaration owns that text.
pub const TABLE: WidgetTable = &[];

/// A V6 Hook Monitor node's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_clear_label_is_dropped() {
        // `fixtures/v6/kinds/SilkHookMonitorNode.json`, verbatim.
        let state = json!({"widget_data": {"btn_clear": "Clear"}, "node_state": 0});
        assert_eq!(migrate_state(1, &state), json!({}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
