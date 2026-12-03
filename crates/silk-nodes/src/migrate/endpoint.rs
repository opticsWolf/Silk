// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.endpoint`'s V6 table (§18), for `SilkEndpointNode`.
//!
//! `node_state_api = 1`, `node_version = 1`, and `migrate_state` is
//! `return state`: no version has ever changed what the class saves. What it
//! saves is seven names — the three provider rows plus the per-provider memory
//! of the rows being left.
//!
//! The memory is not in `widget_data` and does not travel with a graph:
//! Python keeps it in `~/.weave/silk/endpoint_settings.json` through
//! `EndpointSettings`, keyed by provider, so a saved graph carries the rows
//! that were on screen and nothing else. `provider`, `base_url` and
//! `credential` are the three controls; `status` was a label and is not
//! persisted.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name. All three kept names keep their name.
pub const TABLE: WidgetTable =
    &[("provider", "provider"), ("base_url", "base_url"), ("credential", "credential")];

/// A V6 Endpoint node's state as this kind's state.
///
/// `_from_version` is unused on purpose: the class has one state version.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The fresh-instance fixture, `fixtures/v6/kinds/SilkEndpointNode.json`.
    fn fixture() -> Value {
        json!({
            "widget_data": {"provider": "custom", "base_url": "", "credential": ""},
            "title": "Endpoint",
        })
    }

    #[test]
    fn the_fixtures_three_rows_become_the_three_controls() {
        assert_eq!(
            migrate_state(1, &fixture()),
            json!({"provider": "custom", "base_url": "", "credential": ""})
        );
    }

    #[test]
    fn a_typed_provider_and_key_name_survive() {
        let state = json!({"widget_data": {
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "credential": "OPENROUTER_API_KEY",
            "status": "OpenRouter → …",
        }});
        assert_eq!(
            migrate_state(1, &state),
            json!({
                "provider": "openrouter",
                "base_url": "https://openrouter.ai/api/v1",
                "credential": "OPENROUTER_API_KEY",
            }),
            "the status label was never persisted, and is not a control's value"
        );
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
        assert_eq!(migrate_state(1, &Value::Null), json!({}));
    }

    #[test]
    fn every_saved_name_is_a_persisted_control_of_the_declaration() {
        use crate::kernel::SilkKernel;

        let declaration = crate::kinds::endpoint::EndpointKernel::declaration();
        for (saved, control) in TABLE {
            let found = crate::declaration::control(&declaration, control)
                .unwrap_or_else(|| panic!("{saved} → {control}: not a control"));
            assert!(found.persisted, "{saved} → {control}: V6 persisted it");
        }
    }
}
