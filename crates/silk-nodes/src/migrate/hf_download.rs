// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.hf_download`'s V6 table (§18), for `SilkHFDownloadNode`.
//!
//! `node_state_api = 3` and the class has `node_version = 1` — the two numbers
//! disagree because the *state api* counts shape changes to `widget_data` while
//! `node_version` gates the graph file. Its `migrate_state` is one step:
//!
//! ```text
//! if from_version < 3:
//!     if "target_folder" not in widget_data and widget_data["target_path"]:
//!         widget_data["target_folder"] = widget_data["target_path"]
//! ```
//!
//! So `target_path` was **renamed** to `target_folder` (api 2 → 3: "same folder
//! type, clearer name"), and the rename is the one thing in this table that is
//! not an identity pair. It is a rename inside `widget_data`, not a port rename:
//! the port was called `target_folder` all along in the fixture's document, and
//! a graph that saved the widget under the old name is what carries the value.
//!
//! The rule is ported as Python wrote it, including its two guards: a state
//! that already has `target_folder` keeps it (the new name wins), and a saved
//! empty `target_path` copies nothing (an empty folder is not a folder).
//!
//! The five `btn_*` names are outside the table: V6 registered each button as a
//! `widget` whose value was the `SyncButton`'s label, and this kind's buttons are
//! `action` controls — the declaration owns the text and `on_action` answers the
//! click. `silk.plan_viewer`'s table drops its one button the same way.

use serde_json::{Map, Value};

use super::migrate_widgets;
use super::WidgetTable;

/// The names every version saves, and their controls: all identity pairs.
const COMMON: WidgetTable = &[
    ("search", "search"),
    ("sort", "sort"),
    ("kind", "kind"),
    ("repo", "repo"),
    ("revision", "revision"),
    ("file_filter", "file_filter"),
    ("file", "file"),
    ("credential", "credential"),
    ("target", "target"),
    ("target_folder", "target_folder"),
    ("download_all", "download_all"),
    ("include_config", "include_config"),
];

/// Before api 3 the folder was saved as `target_path`.
const RENAMED_FROM: &str = "target_path";

/// A V6 HF Download node's state as this kind's state.
pub fn migrate_state(from_version: u32, state: &Value) -> Value {
    let mut out = migrate_widgets(state, COMMON);
    if from_version < 3 {
        let saved = state.get("widget_data").and_then(Value::as_object);
        let already = out.contains_key("target_folder");
        let old = saved.and_then(|widgets| widgets.get(RENAMED_FROM)).cloned();
        if let (false, Some(value)) = (already, old) {
            // Python's `if values.get("target_path")`: a saved empty folder
            // copies nothing, and a state with the new name keeps it.
            if value.as_str().is_none_or(|text| !text.trim().is_empty()) {
                let mut map: Map<String, Value> = out;
                map.insert("target_folder".into(), value);
                out = map;
            }
        }
    }
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The fresh-instance fixture, `fixtures/v6/kinds/SilkHFDownloadNode.json`.
    fn fixture() -> Value {
        json!({"widget_data": {
            "search": "", "sort": "downloads", "kind": "any", "repo": "",
            "revision": "main", "file_filter": "", "file": "", "credential": "HF_TOKEN",
            "target": "hub", "target_folder": "", "download_all": false,
            "include_config": true, "btn_search": "Search", "btn_open": "Open repo",
            "btn_download": "Download", "btn_resume": "Resume", "btn_cancel": "Cancel",
        }})
    }

    #[test]
    fn the_fixture_migrates_every_saved_value() {
        let migrated = migrate_state(3, &fixture());
        assert_eq!(migrated.as_object().unwrap().len(), COMMON.len());
        assert_eq!(migrated["credential"], "HF_TOKEN");
        assert_eq!(migrated["target"], "hub");
        assert!(
            !migrated.as_object().unwrap().keys().any(|key| key.starts_with("btn_")),
            "the five buttons are actions, so their labels are not values: {migrated:?}"
        );
    }

    #[test]
    fn an_api_two_state_has_its_folder_renamed_to_the_new_name() {
        let old = json!({"widget_data": {
            "repo": "org/name",
            "target": "custom",
            "target_path": "D:/models",
        }});
        let migrated = migrate_state(2, &old);
        assert_eq!(migrated["target_folder"], "D:/models");
        assert!(migrated.get("target_path").is_none(), "the old name is not a control");
    }

    #[test]
    fn an_api_three_state_keeps_the_name_it_saved() {
        let new = json!({"widget_data": {"target_folder": "E:/hub", "target_path": "D:/old"}});
        assert_eq!(migrate_state(3, &new)["target_folder"], "E:/hub");
        // And the new name wins even when a stale old one is beside it.
        assert_eq!(migrate_state(1, &new)["target_folder"], "E:/hub");
    }

    #[test]
    fn an_empty_old_folder_copies_nothing() {
        let old = json!({"widget_data": {"target_path": ""}});
        assert_eq!(migrate_state(2, &old), json!({}));
        let blank = json!({"widget_data": {"target_path": "   "}});
        assert_eq!(migrate_state(2, &blank), json!({}), "whitespace is not a folder");
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
        assert_eq!(migrate_state(1, &Value::Null), json!({}));
    }

    #[test]
    fn every_name_the_table_keeps_is_a_control_of_the_declaration() {
        use crate::kernel::SilkKernel;

        let declaration = crate::kinds::HFDownloadKernel::declaration();
        for (saved, control) in COMMON {
            let found = crate::declaration::control(&declaration, control)
                .unwrap_or_else(|| panic!("{saved} → {control}: not a control"));
            assert!(found.persisted, "{saved} → {control}: V6 persisted it");
        }
        assert!(
            crate::declaration::control(&declaration, RENAMED_FROM).is_none(),
            "the old name is not a control; the rename is what makes it one"
        );
    }
}
