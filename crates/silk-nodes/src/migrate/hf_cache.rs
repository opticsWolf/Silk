// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.hf_cache`'s V6 table (§18), for `SilkHFCacheNode`.
//!
//! `node_state_api = 2`, `node_version = 2`, and the class's own `migrate_state`
//! is `return state`: the api steps changed *ports* and widget classes, never a
//! saved name. What it says they were:
//!
//! ```text
//! api 1 → 2: the weights output became `model_path` (same snapshot path,
//!            matching the loaders' input name), and `cache_path` became an
//!            INPUT dirpath behind a history picker instead of a form-only
//!            string. The second output `cache_dir` arrived ahead of `file_info`.
//! ```
//!
//! A port rename is the `KindEntry`'s `renamed_ports` business, not a widget
//! table's — and none is needed here: V6's document already recorded
//! `model_path` as the output (see the fixture), so the rename happened before
//! the version this kind supersedes. Nothing in `widget_data` was renamed
//! either, which is why every pair below is an identity.
//!
//! Two names are outside the table on purpose: `cache_history` and
//! `target_history` (the HF Download node's) are the folder pickers' remembered
//! lists, kept outside `widget_data` and outside `widget_data`'s contract. They
//! are a renderer's history (§16), and a kind that carried them would have to
//! invent a control to put them in — which is exactly the guessing the table
//! exists to prevent.
//!
//! `btn_rescan` is outside it for the other reason: V6 registered the Rescan
//! button as a `widget` whose value was the `SyncButton`'s label, and this kind's
//! button is an `action` — a text the declaration owns and a click `on_action`
//! answers, not a value a node carries. See `silk.plan_viewer`'s table.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. All four kept names keep their name.
pub const TABLE: WidgetTable =
    &[("cache_path", "cache_path"), ("search", "search"), ("model", "model"), ("file", "file")];

/// A V6 HF Cache node's state as this kind's state.
///
/// `_from_version` is unused on purpose: both versions saved the same four
/// values, and the api-1 change was to a *port*.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The fresh-instance fixture, `fixtures/v6/kinds/SilkHFCacheNode.json`.
    fn fixture() -> Value {
        json!({"widget_data": {
            "cache_path": "",
            "btn_rescan": "Rescan",
            "search": "",
            "model": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
            "file": "model.safetensors",
        }})
    }

    #[test]
    fn the_fixture_migrates_to_the_four_controls() {
        let migrated = migrate_state(2, &fixture());
        assert_eq!(migrated.as_object().unwrap().len(), TABLE.len());
        assert_eq!(migrated["model"], "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1");
        assert_eq!(migrated["file"], "model.safetensors");
        assert!(
            migrated.get("btn_rescan").is_none(),
            "a button's label is the declaration's text, not a value: {migrated:?}"
        );
    }

    #[test]
    fn both_apis_migrate_to_the_same_controls() {
        assert_eq!(migrate_state(1, &fixture()), migrate_state(2, &fixture()));
    }

    #[test]
    fn a_saved_cache_path_and_history_carry_over_as_far_as_a_control_goes() {
        let state = json!({
            "widget_data": {"cache_path": "D:/hf/hub", "search": "mmarco"},
            "cache_history": ["D:/hf/hub"],
        });
        // The path is a control; the history is the picker's, and has no control
        // to land on (§16 draws it).
        assert_eq!(migrate_state(2, &state), json!({"cache_path": "D:/hf/hub", "search": "mmarco"}));
    }

    #[test]
    fn a_display_label_is_not_a_control_value() {
        let state = json!({"widget_data": {"model": "org/name", "status": "28 repos, 36 weight files"}});
        assert_eq!(migrate_state(2, &state), json!({"model": "org/name"}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(2, &json!({"id": "x"})), json!({}));
        assert_eq!(migrate_state(2, &Value::Null), json!({}));
    }

    #[test]
    fn every_saved_name_is_a_persisted_control_of_the_declaration() {
        use crate::kernel::SilkKernel;

        let declaration = crate::kinds::HFCacheKernel::declaration();
        for (saved, control) in TABLE {
            let found = crate::declaration::control(&declaration, control)
                .unwrap_or_else(|| panic!("{saved} → {control}: not a control"));
            assert!(found.persisted, "{saved} → {control}: V6 persisted it");
        }
    }
}
