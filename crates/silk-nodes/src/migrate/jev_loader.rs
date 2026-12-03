// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.jev_loader`'s V6 table (§18), for `JevLoaderNode`.
//!
//! The node saved one widget — the model id — and it is still a control. Two
//! more names are *why* this kind needs a table rather than a copy:
//!
//! * `url` and `key_name` were this node's own provider rows until api 2, when
//!   the Endpoint node took them over. Python's `migrate_state` popped both; the
//!   table does the same by not listing them, which is the same rule with one
//!   fewer place to state it.
//!
//! The credential's *name* cannot be carried: a name the person entered here is
//! re-entered on the Endpoint node (or resolved from the environment as before),
//! which is Python's own note on that step.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name: the model id, and nothing else.
pub const TABLE: WidgetTable = &[("model", "model")];

/// A V6 Jev Loader's state as this kind's state.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_fixtures_widget_becomes_the_model_row() {
        // `fixtures/v6/kinds/JevLoaderNode.json`, verbatim.
        let state = json!({"widget_data": {"model": "jev/jev-1.13.0"}});
        assert_eq!(migrate_state(2, &state), json!({"model": "jev/jev-1.13.0"}));
    }

    #[test]
    fn an_api_one_save_loses_its_url_and_credential_name() {
        let state = json!({
            "widget_data": {
                "model": "jev/jev-1.12.0", "url": "https://jev.example/v1",
                "key_name": "JEV_API_KEY"
            },
        });
        assert_eq!(migrate_state(1, &state), json!({"model": "jev/jev-1.12.0"}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(2, &json!({"id": "x"})), json!({}));
    }
}
