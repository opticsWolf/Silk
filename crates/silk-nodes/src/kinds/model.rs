// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.model` (§15.1 row 18): `SilkModelNode`, form **C**.
//!
//! The pure model half of the Endpoint/Model split: the `endpoint` wire names the
//! provider, the URL and the credential *name*, and this node picks which model on
//! it — with the context ceiling and the tool-calling answer beside it — and emits
//! the canonical `silk_models::ModelHandle` (`model_wire::to_value`), which
//! `ports::validate("model_handle", …)` then accepts or refuses like any other
//! model.
//!
//! ## Why the handle is a `ModelHandle`
//!
//! The spec for this wave is one sentence — *`silk.model` MUST emit canonical
//! `ModelHandle` via `model_wire`* — and the reason is the wire's: everything
//! downstream of a handle only ever asks for a model, so an Endpoint-backed model
//! has to be the same value a GGUF Loader emits, or the two are two wires. The
//! rows are [`super::remote_model::Rows`], the same body of rules `silk.model_endpoint`
//! and the two OpenCode kinds read, so a window that is reduced to the ceiling and
//! a window that is *unknown* (`0`, D25) behave the same in all four.
//!
//! ## What it does not do
//!
//! It never lists `/models`. Python's `connect()` asked on every connect; §5.1's
//! rule for this port is "config only", so an empty model is a person's to pick.
//! The consequence is the status line, not a guess: the model name is read from the
//! `model` control, and nothing is invented to fill it in.

use serde_json::{json, Value};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::model_wire;
use super::parse_declaration;
use super::remote_model::{customise, Rows};
use crate::migrate::model as migrate;

/// The kind's declaration (`declarations/silk.model.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.model.json");

/// What `compute` says with nothing on `endpoint`, Python's own sentence.
pub const NO_ENDPOINT: &str = "Wire an Endpoint. The provider, URL and credential arrive on the endpoint \
                               input; this node only picks the model.";

/// What `compute` says when the endpoint is wired and no model is picked.
pub const NO_MODEL: &str = "Pick a model.";

/// `silk.model`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.model",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["SilkModelNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.model` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(ModelKernel)
}

/// §18's V6 migration for this kind, in `migrate::model`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// An `endpoint` wire as its three rows (Python's `split_endpoint`).
///
/// Lenient on purpose, exactly as Python was: the port validator refuses a
/// malformed wire on the canvas, so this only meets `None`, an empty map, and a
/// hand-built value in a test. A map with no `base_url` is **no endpoint**: there
/// is nowhere to send a request, so nothing downstream of it can be a model.
pub fn endpoint_rows(value: Option<&Value>) -> Option<Rows> {
    let map = value?.as_object()?;
    if map.is_empty() {
        return None;
    }
    let base_url = map.get("base_url").and_then(Value::as_str).unwrap_or("").trim().to_string();
    if base_url.is_empty() {
        return None;
    }
    let provider = map.get("provider").and_then(Value::as_str).unwrap_or("");
    let credential = map.get("credential").and_then(Value::as_str).unwrap_or("").to_string();
    Some(Rows {
        key: customise(provider),
        base_url,
        credential,
        model: String::new(),
        context_length: 0,
        context_max: 0,
        supports_tools: false,
    })
}

/// The rows this node's ports describe on top of a wired endpoint.
pub fn rows(inputs: &PortValues) -> Result<Option<Rows>, NodeError> {
    let Some(mut rows) = endpoint_rows(inputs.get("endpoint")) else {
        return Ok(None);
    };
    rows.model = controls::text_trimmed(inputs, "model", "")?;
    rows.context_max = controls::int(inputs, "context_max", 0)?.max(0);
    rows.context_length = controls::int(inputs, "context_length", 0)?.max(0);
    rows.supports_tools = controls::flag(inputs, "supports_tools", false)?;
    Ok(Some(rows))
}

/// The kernel.
#[derive(Debug, Default)]
pub struct ModelKernel;

impl SilkKernel for ModelKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let rows = match rows(inputs)? {
            Some(rows) => rows,
            None => {
                // Nothing to pick a model on: a node to wire, not a failed node.
                cx.display("status", json!(NO_ENDPOINT));
                return Ok(Outputs::new().with("model_obj", Value::Null));
            }
        };
        match rows.handle() {
            Some(handle) => {
                cx.display("status", json!(rows.status_line()));
                Ok(Outputs::new().with("model_obj", model_wire::to_value(&handle)))
            }
            None => {
                cx.display("status", json!(NO_MODEL));
                Ok(Outputs::new().with("model_obj", Value::Null))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports;
    use crate::sinks::RecordingSink;

    fn compute(inputs: PortValues) -> (Value, String) {
        let mut sink = RecordingSink::new();
        let value = {
            let mut cx = SilkCx::detached("uid-model", &mut sink);
            ModelKernel
                .compute(&inputs, &mut cx)
                .expect("the picker's ports are text, integers and booleans")
                .get("model_obj")
                .cloned()
                .expect("model_obj is always produced")
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (value, status)
    }

    fn endpoint() -> Value {
        json!({
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "credential": "OPENROUTER_API_KEY",
        })
    }

    fn wired() -> PortValues {
        PortValues::new()
            .with("endpoint", endpoint())
            .with("model", "openai/gpt-4o")
            .with("context_max", 128_000)
            .with("context_length", 65_536)
            .with("supports_tools", true)
    }

    #[test]
    fn a_wired_endpoint_and_a_picked_model_are_one_model_handle() {
        let (value, status) = compute(wired());
        assert_eq!(value["route"]["route"], "endpoint");
        assert_eq!(value["route"]["provider"], "openrouter");
        assert_eq!(value["route"]["base_url"], "https://openrouter.ai/api/v1");
        assert_eq!(value["alias"], "openai/gpt-4o");
        assert_eq!(value["context_len"], json!(65_536));
        assert_eq!(value["capabilities"]["tools"], "native");
        assert_eq!(
            status,
            "Connected: openai/gpt-4o @ https://openrouter.ai/api/v1  ·  key 'OPENROUTER_API_KEY' ✓  \
             ·  context 65,536  ·  native tools"
        );
        ports::validate("model_handle", &value).expect("a model handle the port accepts");
    }

    #[test]
    fn no_endpoint_says_what_to_wire_and_emits_no_model() {
        let (value, status) = compute(wired().with("endpoint", Value::Null));
        assert!(value.is_null());
        assert_eq!(status, NO_ENDPOINT);
        // An empty map is Python's absent too, and so is a map with no URL.
        let (value, status) = compute(wired().with("endpoint", json!({})));
        assert!(value.is_null());
        assert_eq!(status, NO_ENDPOINT);
        let (value, status) =
            compute(wired().with("endpoint", json!({"provider": "lmstudio", "base_url": "  "})));
        assert!(value.is_null());
        assert_eq!(status, NO_ENDPOINT);
    }

    #[test]
    fn a_wired_endpoint_with_no_model_asks_for_one_rather_than_guessing() {
        let (value, status) = compute(wired().with("model", "   "));
        assert!(value.is_null(), "nothing is invented to fill the name in");
        assert_eq!(status, NO_MODEL);
    }

    #[test]
    fn the_window_is_reduced_to_the_ceiling_and_an_unknown_one_stays_absent() {
        let (value, _status) = compute(wired().with("context_max", 32_768));
        assert_eq!(value["context_len"], json!(32_768));
        let (value, _status) = compute(wired().with("context_length", 0));
        assert_eq!(value["context_len"], json!(0), "0 is the type's own \"unknown\" (D25)");
        // A ceiling of 0 clamps nothing.
        let (value, _status) = compute(wired().with("context_max", 0).with("context_length", 131_072));
        assert_eq!(value["context_len"], json!(131_072));
    }

    #[test]
    fn an_unticked_tools_box_is_no_tool_support_and_an_unknown_provider_is_custom() {
        let (value, _status) = compute(
            PortValues::new()
                .with("endpoint", json!({"base_url": "http://localhost:1234"}))
                .with("model", "m")
                .with("supports_tools", false),
        );
        assert_eq!(value["route"]["provider"], "custom");
        assert_eq!(value["route"]["api"], "open_ai");
        assert_eq!(value["capabilities"]["tools"], "none");
        assert!(value.get("pricing").is_none(), "nothing was asked, so nothing is quoted");
        ports::validate("model_handle", &value).expect("a model handle the port accepts");
    }

    #[test]
    fn a_port_that_is_not_text_is_reported() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-model", &mut sink);
        let error = ModelKernel.compute(&wired().with("model", json!({"a": 1})), &mut cx).unwrap_err();
        assert_eq!(error.message, "'model' needs text, got a map");
    }

    #[test]
    fn the_endpoint_reader_takes_the_three_rows_or_nothing() {
        let rows = endpoint_rows(Some(&endpoint())).expect("a wired endpoint");
        assert_eq!(rows.key, "openrouter");
        assert_eq!(rows.base_url, "https://openrouter.ai/api/v1");
        assert_eq!(rows.credential, "OPENROUTER_API_KEY");
        assert!(rows.model.is_empty(), "the model is this node's to pick");
        assert!(endpoint_rows(Some(&Value::Null)).is_none());
        assert!(endpoint_rows(Some(&json!([1]))).is_none());
        assert!(endpoint_rows(Some(&json!({"base_url": ""}))).is_none());
        assert!(endpoint_rows(None).is_none());
        // A provider the presets do not know is `custom`, not an error.
        let rows = endpoint_rows(Some(&json!({"base_url": "http://x", "provider": "Nowhere"})))
            .expect("a wired endpoint");
        assert_eq!(rows.key, "nowhere");
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = ModelKernel::declaration();
        assert_eq!(declaration["kind"], "silk.model");
        assert_eq!(declaration["meta"]["supersedes"][0], "SilkModelNode");
        assert_eq!(declaration["state"]["api"], 1);
    }
}
