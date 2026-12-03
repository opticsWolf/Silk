// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.inference_settings`'s V6 table (§18), for
//! `AgentInferenceSettingsNode`.
//!
//! `node_state_api = 2` and `node_version = 1`: the class saved sixteen
//! `widget_data` names and every one of them is a control of this kind, with
//! the same name. Python's `migrate_state` is `return state` for both versions
//! — api 1 → 2 added the preset bar's binding and changed nothing persisted —
//! so `migrate_state` here has no version to branch on, and the table is the
//! whole migration.
//!
//! The bar's own presets are not in `widget_data`: Python keeps them in
//! `~/.weave/silk/inference_settings_presets.json` through a `PresetStore`, so
//! there is nothing in a saved graph to carry.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. All sixteen keep their name.
pub const TABLE: WidgetTable = &[
    ("preset", "preset"),
    ("temperature", "temperature"),
    ("use_max_tokens", "use_max_tokens"),
    ("max_tokens", "max_tokens"),
    ("stop_strings", "stop_strings"),
    ("top_k", "top_k"),
    ("use_top_p", "use_top_p"),
    ("top_p", "top_p"),
    ("use_min_p", "use_min_p"),
    ("min_p", "min_p"),
    ("use_repeat_penalty", "use_repeat_penalty"),
    ("repeat_penalty", "repeat_penalty"),
    ("use_presence_penalty", "use_presence_penalty"),
    ("presence_penalty", "presence_penalty"),
    ("use_frequency_penalty", "use_frequency_penalty"),
    ("frequency_penalty", "frequency_penalty"),
];

/// A V6 Inference Settings node's state as this kind's state.
///
/// `_from_version` is unused on purpose: both versions of the class saved the
/// same sixteen names, and inventing a branch would be code a reader has to
/// disprove.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The fresh-instance fixture, `fixtures/v6/kinds/AgentInferenceSettingsNode.json`.
    fn fixture_widget_data() -> Value {
        json!({
            "preset": "",
            "temperature": 0.7,
            "use_max_tokens": false,
            "max_tokens": 1024,
            "stop_strings": "",
            "top_k": 40,
            "use_top_p": true,
            "top_p": 0.95,
            "use_min_p": false,
            "min_p": 0.0,
            "use_repeat_penalty": false,
            "repeat_penalty": 1.0,
            "use_presence_penalty": false,
            "presence_penalty": 0.0,
            "use_frequency_penalty": false,
            "frequency_penalty": 0.0
        })
    }

    #[test]
    fn the_fixture_migrates_to_the_sixteen_controls() {
        let state = json!({"widget_data": fixture_widget_data(), "title": "Inference Settings"});
        let migrated = migrate_state(2, &state);
        assert_eq!(migrated["temperature"], json!(0.7));
        assert_eq!(migrated["top_p"], json!(0.95));
        assert_eq!(migrated["use_top_p"], json!(true));
        assert_eq!(migrated.as_object().unwrap().len(), TABLE.len());
    }

    #[test]
    fn an_older_api_migrates_to_the_same_state() {
        // api 1 → 2 changed a binding, never a saved name: both versions land
        // on the same controls, which is what `assert_eq!` pins.
        let state = json!({"widget_data": fixture_widget_data()});
        assert_eq!(migrate_state(1, &state), migrate_state(2, &state));
    }

    #[test]
    fn a_name_the_table_does_not_list_is_dropped() {
        let state = json!({"widget_data": {"temperature": 0.2, "mode": "NONE", "gone": 1}});
        assert_eq!(migrate_state(2, &state), json!({"temperature": 0.2}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
        assert_eq!(migrate_state(1, &json!({"widget_data": {}})), json!({}));
    }

    #[test]
    fn every_saved_name_is_a_control_of_the_declaration() {
        use crate::kernel::SilkKernel;

        let declaration = crate::kinds::inference_settings::InferenceSettingsKernel::declaration();
        for (saved, control) in TABLE {
            let found = crate::declaration::control(&declaration, control)
                .unwrap_or_else(|| panic!("{saved} → {control}: not a control"));
            assert!(found.persisted, "{saved} → {control}: V6 persisted it");
        }
    }
}
