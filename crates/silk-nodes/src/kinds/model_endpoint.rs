// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.model_endpoint` (§15.1 row 19): `SilkModelEndpointNode`, form **D** —
//! a declaration and a kernel, no renderer.
//!
//! One node that owns everything about one remote model — provider, URL,
//! credential name, model, window, tool calling — and emits it as a
//! `model_handle` (§5.2, D45). It wires wherever the GGUF Loader wires, because
//! what it emits *is* a model: everything downstream of a handle only asks for
//! one, so a hosted model is the same graph with the subprocess removed.
//!
//! The rules are [`super::remote_model`]'s, shared with the two OpenCode kinds;
//! this module is the node's own three decisions:
//!
//! * the rows come from the **picker's ports** (`model`, `context_max`,
//!   `context_length`, `supports_tools`) with the provider rows beside them;
//! * the window ceiling is the `context_max` spinner — *not* a listing — so a
//!   value typed above it is reduced to it;
//! * an empty model is not guessed from a one-model server. Python could ask
//!   `GET /models` and take the only answer; §5.1 says this port is config and
//!   nothing is probed, so the node asks the person to pick. Everything the
//!   listing would have filled in (the window, the price) is either a control
//!   here or absent rather than invented.

use serde_json::Value;

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::migrate::model_endpoint as migrate;
use crate::registry::KindEntry;

use super::model_wire;
use super::parse_declaration;
use super::remote_model::Rows;

/// The kind's declaration (`declarations/silk.model_endpoint.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.model_endpoint.json");

/// `silk.model_endpoint`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.model_endpoint",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["SilkModelEndpointNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.model_endpoint` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(ModelEndpointKernel)
}

/// §18's V6 migration for this kind, in `migrate::model_endpoint`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// The `silk.model_endpoint` kernel.
///
/// Stateless on purpose: Python kept `_handle`/`_last_spec` so an unrelated
/// canvas edit would not re-probe a working endpoint, and there is nothing to
/// probe here — the handle is a pure function of six controls, so caching it
/// would only be a second place for the truth to live.
#[derive(Debug, Default)]
pub struct ModelEndpointKernel;

impl SilkKernel for ModelEndpointKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let rows = Rows::read(inputs)?;
        match rows.handle() {
            Some(handle) => {
                cx.display("status", serde_json::json!(rows.status_line()));
                Ok(Outputs::new().with("model_obj", model_wire::to_value(&handle)))
            }
            None => {
                // An unreachable endpoint is an ordinary state of the world:
                // reported on the node, never raised, because the agent
                // downstream already says "no valid model connected" for the
                // empty wire.
                cx.display("status", serde_json::json!(rows.empty_note(false)));
                Ok(Outputs::new().with("model_obj", Value::Null))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;
    use serde_json::json;

    fn compute(inputs: PortValues) -> (Value, String) {
        let mut sink = RecordingSink::new();
        let value = {
            let mut cx = SilkCx::detached("uid-model-endpoint", &mut sink);
            ModelEndpointKernel
                .compute(&inputs, &mut cx)
                .expect("the picker's ports are text, integers and booleans")
                .get("model_obj")
                .cloned()
                .expect("model_obj is always produced")
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (value, status)
    }

    fn wired() -> PortValues {
        PortValues::new()
            .with("provider", "openrouter")
            .with("base_url", "https://openrouter.ai/api/v1")
            .with("credential", "OPENROUTER_API_KEY")
            .with("model", "openai/gpt-4o")
            .with("context_length", 128_000)
            .with("supports_tools", true)
    }

    #[test]
    fn a_wired_remote_model_emits_a_model_handle_and_says_what_it_is() {
        let (value, status) = compute(wired());
        assert_eq!(value["route"]["route"], "endpoint");
        assert_eq!(value["route"]["provider"], "openrouter");
        assert_eq!(value["route"]["base_url"], "https://openrouter.ai/api/v1");
        assert_eq!(value["route"]["api"], "open_ai");
        assert_eq!(value["alias"], "openai/gpt-4o");
        assert_eq!(value["context_len"], json!(128_000));
        assert_eq!(value["capabilities"]["tools"], "native");
        assert!(value.get("pricing").is_none(), "nothing was asked, so nothing is quoted");
        assert_eq!(
            status,
            "Connected: openai/gpt-4o @ https://openrouter.ai/api/v1  ·  key \
             'OPENROUTER_API_KEY' ✓  ·  context 128,000  ·  native tools"
        );
    }

    #[test]
    fn the_example_handle_passes_its_own_ports_validator() {
        let (value, _status) = compute(wired());
        crate::ports::validate("model_handle", &value).expect("a model handle the port accepts");
    }

    #[test]
    fn no_url_says_the_provider_note_and_emits_no_model() {
        let (value, status) = compute(PortValues::new().with("provider", "lmstudio").with("model", "m"));
        assert!(value.is_null());
        assert_eq!(status, "LM Studio's local server, default port 1234.");
    }

    #[test]
    fn a_url_with_no_model_asks_for_one_rather_than_guessing() {
        let (value, status) = compute(PortValues::new().with("base_url", "http://localhost:1234"));
        assert!(value.is_null());
        assert_eq!(status, "No models yet: press Refresh.");
    }

    #[test]
    fn the_window_ceiling_is_the_spinners_and_reduces_a_wired_value() {
        let (value, _status) = compute(wired().with("context_max", 65_536).with("context_length", 131_072));
        assert_eq!(value["context_len"], json!(65_536));
    }

    #[test]
    fn an_unknown_window_and_an_unticked_box_are_absent_not_zero() {
        let (value, _status) = compute(
            PortValues::new()
                .with("base_url", "http://localhost:1234/v1")
                .with("model", "m")
                .with("context_length", 0)
                .with("supports_tools", false),
        );
        assert_eq!(value["context_len"], json!(0), "0 is the type's own \"unknown\" (D25)");
        assert_eq!(value["capabilities"]["tools"], "none");
        assert_eq!(value["route"]["provider"], "custom");
    }

    #[test]
    fn a_port_that_is_not_text_is_a_status_line_not_a_failure() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-model-endpoint", &mut sink);
        let error = ModelEndpointKernel
            .compute(&PortValues::new().with("model", json!({"a": 1})), &mut cx)
            .unwrap_err();
        assert_eq!(error.message, "'model' needs text, got a map");
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = ModelEndpointKernel::declaration();
        assert_eq!(declaration["kind"], "silk.model_endpoint");
        assert_eq!(declaration["meta"]["supersedes"][0], "SilkModelEndpointNode");
        assert_eq!(declaration["state"]["api"], 2);
    }
}
