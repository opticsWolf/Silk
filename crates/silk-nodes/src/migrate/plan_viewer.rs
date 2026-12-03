// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.plan_viewer`'s V6 table (§18), for `SilkPlanViewerNode`.
//!
//! Empty, and for the same reason as the Task Hub's: the one name V6 saved was
//! `btn_refresh` — the Refresh button's label. The declaration carries that
//! text on its `action` control, and the plan itself is never saved on the
//! node: V6 re-read it from the store on every evaluation, and so does this
//! kind. `SilkPlanViewerNode` declares `node_state_api = 1` and
//! `node_version = 1`, so no version changed the shape of what it saves.

use serde_json::Value;

use super::WidgetTable;

/// Nothing: V6 saved one button label, and the declaration owns that text.
pub const TABLE: WidgetTable = &[];

/// A V6 Plan Viewer node's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_refresh_label_is_dropped() {
        // `fixtures/v6/kinds/SilkPlanViewerNode.json`, verbatim.
        let state = json!({"widget_data": {"btn_refresh": "Refresh"}, "node_state": 0});
        assert_eq!(migrate_state(1, &state), json!({}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
