// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.model_endpoint`'s V6 table (§18), for `SilkModelEndpointNode`.
//!
//! `node_state_api = 2`, `node_version = 2`, and the class's own
//! `migrate_state` is the only versioned step in this group that is not
//! mechanical:
//!
//! ```text
//! api 1 → 2: the model line-edit became a dropdown, the context spinbox became
//!            a max spinner plus a reduce slider, and the native-tools box
//!            became the whole answer.
//! ```
//!
//! The port names never changed, so every saved value lands on its own control
//! and the table is identity. The one *value* the class rewrote on migration is
//! `supports_tools`, and what it did with it is worth restating, because it is
//! what this table does not do:
//!
//! > Before, an unticked box deferred to the gateway's listing, so a saved
//! > `supports_tools: false` meant "ask the endpoint", not "fences". It is
//! > ticked here for exactly the models the remembered listing says call tools,
//! > so an old graph keeps the transport it ran on.
//!
//! That answer came from `EndpointSettings` — a per-provider JSON file Python
//! keeps under `~/.weave/silk`, holding what each provider's `/models` said
//! about each model. Rust has no such file: `silk-models`' `ModelCatalog`
//! carries the id, the window, the aliases and the wire format, and
//! deliberately *not* a tool-calling answer (§10.5: a stale capability table
//! produces a transport nobody can explain). So an api-1 state keeps the value
//! it saved, which is the only answer left — and an unticked box in Rust means
//! fences, exactly as Python's did once the box became the whole answer.
//!
//! `context_max` and `context_length` are both controls, so the api-1 value
//! survives on the slider without a remap: that is what Python's "saved context
//! length becomes the slider's value" amounts to.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. Every kept name keeps its name.
pub const TABLE: WidgetTable = &[
    ("provider", "provider"),
    ("base_url", "base_url"),
    ("credential", "credential"),
    ("model", "model"),
    ("context_max", "context_max"),
    ("context_length", "context_length"),
    ("supports_tools", "supports_tools"),
];

/// A V6 Model Endpoint node's state as this kind's state.
///
/// Both state versions land on the same seven controls: `context_label`,
/// `models_status` and `status` were display labels the class never persisted,
/// and the picker's own settings file is not part of a graph.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The fresh-instance fixture, `fixtures/v6/kinds/SilkModelEndpointNode.json`.
    fn fixture() -> Value {
        json!({"widget_data": {
            "provider": "custom",
            "base_url": "",
            "credential": "",
            "model": "",
            "context_max": 0,
            "context_length": 0,
            "supports_tools": false,
        }})
    }

    #[test]
    fn the_fixture_migrates_to_the_seven_controls() {
        let migrated = migrate_state(2, &fixture());
        assert_eq!(migrated["provider"], "custom");
        assert_eq!(migrated["context_max"], json!(0));
        assert_eq!(migrated["supports_tools"], json!(false));
        assert_eq!(migrated.as_object().unwrap().len(), TABLE.len());
    }

    #[test]
    fn an_api_one_state_keeps_the_values_it_saved() {
        // api 1 had no `context_max`; the saved context length is the slider's
        // value either way, so the version changes nothing this table touches.
        let old = json!({"widget_data": {
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "credential": "OPENROUTER_API_KEY",
            "model": "openai/gpt-4o",
            "context_length": 65536,
            "supports_tools": false,
        }});
        let migrated = migrate_state(1, &old);
        assert_eq!(migrated["context_length"], json!(65536));
        assert_eq!(migrated["supports_tools"], json!(false), "no listing to re-answer the box");
        assert!(migrated.get("context_max").is_none(), "api 1 had no such control; default applies");
    }

    #[test]
    fn a_display_label_is_not_a_control_value() {
        let state = json!({"widget_data": {
            "provider": "custom",
            "model": "m",
            "context_label": "128k (max)",
            "models_status": "No listing yet: press Refresh.",
            "status": "Connected: m @ http://x/v1",
        }});
        assert_eq!(migrate_state(2, &state), json!({"provider": "custom", "model": "m"}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
        assert_eq!(migrate_state(1, &Value::Null), json!({}));
    }

    #[test]
    fn every_saved_name_is_a_persisted_control_of_the_declaration() {
        use crate::kernel::SilkKernel;

        let declaration = crate::kinds::ModelEndpointKernel::declaration();
        for (saved, control) in TABLE {
            let found = crate::declaration::control(&declaration, control)
                .unwrap_or_else(|| panic!("{saved} → {control}: not a control"));
            assert!(found.persisted, "{saved} → {control}: V6 persisted it");
        }
    }
}
