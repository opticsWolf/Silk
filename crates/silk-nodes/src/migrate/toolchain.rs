// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.toolchain`'s V6 table (§18), for `ToolchainNode`.
//!
//! Three widget values, all three still controls, all three keeping their names:
//! the picked `kind`, the picked `executable`, and the configured
//! `toolchain_entries` list the checkable table holds.
//!
//! ## The one value outside `widget_data`
//!
//! `exe_history` is the path picker's own history (`get_state` writes it beside
//! `widget_data`, `restore_state` reads it back). It is the picker's state rather
//! than a control's, so the table does not map it: the kernel keeps what it hands
//! out, and a declaration has no history row to land a list of recent paths on.
//! The declaration does state the picker's size (`history: 10`), which is the one
//! fact about the history a declaration can carry.
//!
//! `ToolchainNode` declares `node_state_api = 1` and `node_version = 1`.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. Every kept name keeps its name.
pub const TABLE: WidgetTable =
    &[("kind", "kind"), ("executable", "executable"), ("toolchain_entries", "toolchain_entries")];

/// A V6 Toolchain node's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_three_widgets_become_the_three_controls() {
        // `fixtures/v6/kinds/ToolchainNode.json`, verbatim.
        let state = json!({
            "widget_data": {"kind": "cargo", "executable": "", "toolchain_entries": []},
            "exe_history": [],
        });
        assert_eq!(
            migrate_state(1, &state),
            json!({"kind": "cargo", "executable": "", "toolchain_entries": []})
        );
    }

    #[test]
    fn configured_entries_and_their_picked_executable_are_carried() {
        let state = json!({
            "widget_data": {
                "kind": "python",
                "executable": "C:/venvs/a/Scripts/python.exe",
                "toolchain_entries": [
                    {"kind": "python", "executable": "C:/venvs/a/Scripts/python.exe", "enabled": true},
                    {"kind": "ruff", "executable": "", "enabled": false},
                ],
            },
            "exe_history": ["C:/venvs/a/Scripts/python.exe"],
        });
        let migrated = migrate_state(1, &state);
        assert_eq!(migrated["toolchain_entries"].as_array().expect("a list").len(), 2);
        assert_eq!(migrated["toolchain_entries"][1]["enabled"], false);
        assert_eq!(migrated["executable"], "C:/venvs/a/Scripts/python.exe");
    }

    #[test]
    fn the_pickers_history_is_state_not_a_control_and_is_not_produced() {
        let state = json!({"widget_data": {"kind": "cargo"}, "exe_history": ["C:/bin/cargo.exe"]});
        assert_eq!(migrate_state(1, &state), json!({"kind": "cargo"}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
    }
}
