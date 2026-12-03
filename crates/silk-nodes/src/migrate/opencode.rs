// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.opencode_zen` and `silk.opencode_go`'s V6 tables (§18), for
//! `SilkOpenCodeZenNode` and `SilkOpenCodeGoNode`.
//!
//! Both classes are one Python body with a different catalogue, and both say
//! `node_state_api = 2`, `node_version = 2`, with the same migration:
//!
//! > api 1 → 2: the native-tools box became the whole answer. Before, an
//! > unticked box was overridden whenever the catalogue said the model calls
//! > tools, so a saved `supports_tools: false` meant "nobody touched it", not
//! > "fences". It is ticked here for exactly those models.
//!
//! What the box is ticked *from* is the catalogue — `ModelCatalog(...).model(m)`
//! and its `tool_call` field — and that field is the one thing `silk-models`'
//! `CatalogModel` does not carry: it keeps the id, the window, the aliases and
//! the wire format, and never a remembered capability (§10.5's rule about stale
//! tables). So an api-1 state keeps the value it saved. That is the honest
//! answer and it is also what the saved graph says: an unticked box now means
//! fences, and nobody has told the node otherwise.
//!
//! The four controls are the same four names in both classes, so the two tables
//! are one table and the version rule is one function.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. All four keep their name, in both plans.
pub const TABLE: WidgetTable = &[
    ("model", "model"),
    ("context_length", "context_length"),
    ("credential", "credential"),
    ("supports_tools", "supports_tools"),
];

/// A V6 OpenCode node's state as its kind's state.
///
/// `provider` only picks the module doc's wording; both plans migrate the same
/// names, so it is accepted and unused rather than duplicated. `from_version` is
/// unused for the reason the module doc gives: the api-1 step changed a value
/// this side cannot re-derive, not a name.
pub fn migrate_state(_provider: &str, _from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The two fresh-instance fixtures, `fixtures/v6/kinds/SilkOpenCode{Zen,Go}Node.json`.
    fn fixture(model: &str) -> Value {
        json!({"widget_data": {
            "model": model,
            "context_length": 1_048_576,
            "credential": "OPENCODE_API_KEY",
            "supports_tools": true,
        }})
    }

    #[test]
    fn both_fixtures_migrate_to_the_same_four_controls() {
        let zen = migrate_state("opencode", 2, &fixture("beam-free"));
        assert_eq!(
            zen,
            json!({
                "model": "beam-free",
                "context_length": 1_048_576,
                "credential": "OPENCODE_API_KEY",
                "supports_tools": true,
            })
        );
        let go = migrate_state("opencode-go", 2, &fixture("muse-spark-1.3-contributor"));
        assert_eq!(go["model"], "muse-spark-1.3-contributor");
        assert_eq!(go.as_object().unwrap().len(), TABLE.len());
    }

    #[test]
    fn an_api_one_state_keeps_the_box_it_saved() {
        // No catalogue carries a remembered tool-calling answer in Rust, so
        // the saved value is the only one left to keep.
        let old = json!({"widget_data": {
            "model": "glm-5.3",
            "context_length": 0,
            "credential": "OPENCODE_API_KEY",
            "supports_tools": false,
        }});
        assert_eq!(migrate_state("opencode", 1, &old)["supports_tools"], json!(false));
    }

    #[test]
    fn a_label_is_not_a_control_value() {
        let state = json!({"widget_data": {
            "model": "m", "status": "Not connected.", "context_label": "1M (max)",
            "catalog_status": "37 models · refreshed 29 days ago · endpoint + models.dev",
        }});
        assert_eq!(migrate_state("opencode", 2, &state), json!({"model": "m"}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state("opencode", 1, &json!({"id": "x"})), json!({}));
        assert_eq!(migrate_state("opencode-go", 2, &Value::Null), json!({}));
    }

    #[test]
    fn every_saved_name_is_a_persisted_control_of_both_declarations() {
        use crate::kernel::SilkKernel;

        for declaration in [
            crate::kinds::OpenCodeZenKernel::declaration(),
            crate::kinds::OpenCodeGoKernel::declaration(),
        ] {
            for (saved, control) in TABLE {
                let found = crate::declaration::control(&declaration, control)
                    .unwrap_or_else(|| panic!("{saved} → {control}: not a control"));
                assert!(found.persisted, "{saved} → {control}: V6 persisted it");
            }
        }
    }
}
