// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.pool_monitor`'s V6 table (§18), for `PoolMonitorNode`.
//!
//! `node_state_api = 1`, `node_version = 1`, and the class has no
//! `migrate_state` at all: it has never changed shape. What it saves is one
//! name — the Refresh button's caption — beside five `display` labels V6 never
//! persisted, because a label has nothing to restore.
//!
//! `btn_refresh` is kept for the same reason the GGUF Loader's button is: the
//! declaration carries the button as a `widget` control, so the caption is a
//! value its state can hold, and a node restored without it would draw a
//! nameless button.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name: the one persisted value, keeping its name.
pub const TABLE: WidgetTable = &[("btn_refresh", "btn_refresh")];

/// A V6 Pool Monitor node's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The fixture, `fixtures/v6/kinds/PoolMonitorNode.json`, and the copy of it
    /// in `silk_test_v02.json`: one saved name, and it is the button's caption.
    #[test]
    fn the_fixtures_one_saved_name_becomes_the_one_control() {
        assert_eq!(
            migrate_state(1, &json!({"widget_data": {"btn_refresh": "Refresh"}})),
            json!({"btn_refresh": "Refresh"})
        );
    }

    #[test]
    fn a_display_label_is_not_persisted_and_not_carried() {
        let state = json!({"widget_data": {
            "btn_refresh": "Refresh",
            "display_model": "qwen3-8b",
            "display_usage": "1 bound · 1 idle",
        }});
        assert_eq!(migrate_state(1, &state), json!({"btn_refresh": "Refresh"}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
        assert_eq!(migrate_state(1, &Value::Null), json!({}));
    }

    #[test]
    fn the_saved_name_is_the_buttons_control() {
        use crate::kernel::SilkKernel;

        let declaration = crate::kinds::PoolMonitorKernel::declaration();
        for (saved, control) in TABLE {
            let found = crate::declaration::control(&declaration, control)
                .unwrap_or_else(|| panic!("{saved} → {control}: not a control"));
            assert!(found.persisted, "{saved} → {control}: V6 persisted it");
        }
    }
}
