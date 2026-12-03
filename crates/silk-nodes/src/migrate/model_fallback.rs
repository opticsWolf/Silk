// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.model_fallback`'s V6 table (§18), for `SilkModelFallbackNode`.
//!
//! The class saves nothing. `node_state_api = 1`, `node_version = 1`, and its
//! only `widget_data` entry in a real V6 graph is empty — the two labels
//! `chain` and `status` are `persisted: false` display controls, so V6 never
//! wrote them, and the node's whole state is its two wires.
//!
//! An empty table is therefore the honest one, and it is not the same thing as
//! no module: the fixture harness still runs this migration over every
//! `SilkModelFallbackNode` in the two sessions, and a name that appears there
//! (a label Python started persisting, say) must be dropped rather than carried
//! onto a control nobody checked.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name: none. The class persists no widget value.
pub const TABLE: WidgetTable = &[];

/// A V6 Model Fallback node's state as this kind's state: nothing to carry.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_empty_widget_data_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"widget_data": {}})), json!({}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
        assert_eq!(migrate_state(1, &Value::Null), json!({}));
    }

    #[test]
    fn a_saved_name_is_dropped_rather_than_guessed_at() {
        // Nothing V6 could have saved belongs to a control of this kind, and a
        // stale label under a live control's name is worse than nothing.
        let state = json!({"widget_data": {"chain": "gguf:a → openai:b", "status": "priced"}});
        assert_eq!(migrate_state(1, &state), json!({}));
    }

    #[test]
    fn the_declaration_persists_nothing_a_migration_could_land_on() {
        use crate::kernel::SilkKernel;

        let declaration = crate::kinds::model_fallback::ModelFallbackKernel::declaration();
        for control in crate::declaration::controls(&declaration) {
            assert!(!control.persisted, "{:?} is persisted, so the table cannot be empty", control.name);
        }
    }
}
