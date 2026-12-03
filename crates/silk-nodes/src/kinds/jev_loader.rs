// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.jev_loader` (§15.1 row 31): `JevLoaderNode`, form **D**.
//!
//! A **hosted** decision model: the same typed questions and the same answers as
//! a local Classifier Loader, over an `endpoint` wire — metered, with egress.
//! Python's node named the model and let the Endpoint node carry the provider,
//! the base URL and the credential *name* (D22: a secret travels by name and is
//! resolved at answer time, never stored in the graph).
//!
//! The handle is Python's `hosted_decision_handle`, key for key:
//!
//! | key | what it is |
//! |---|---|
//! | `backend` | `systemone` |
//! | `role` | `decision` |
//! | `model` | the pinned model id |
//! | `url` | the endpoint's base URL, without a trailing `/` |
//! | `credential` | the credential's *name*, or `""` |
//! | `egress` | `true` — this one leaves the machine |
//!
//! Two of Python's rules are refusals rather than errors, because they are
//! states of the form and not failures: no endpoint wired (the status says what
//! to wire) and no model named. A model id that is blank or ends in `latest` is
//! an error — bands are calibrated per model id, so a floating model has no
//! bands — and it is Python's sentence.
//!
//! The status line's key note is the one place this differs: Python resolved the
//! credential while drawing the label. A kernel resolves it through the
//! runtime's secret resolver when it has one, and says the key is resolved at
//! answer time when it has none, rather than claiming a key is missing (§5: a
//! kernel reaches a service through `cx.runtime()` and holds nothing itself).

use serde_json::{json, Value};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::parse_declaration;
use crate::migrate::jev_loader as migrate;

/// The kind's declaration (`declarations/silk.jev_loader.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.jev_loader.json");

/// The model a fresh node names: a pinned version, because bands are per model.
pub const DEFAULT_MODEL: &str = "jev/jev-1.13.0";

/// The status a fresh node shows (Python's label default).
pub const IDLE_STATUS: &str = "Not configured.";

/// What the status says when no endpoint is wired.
pub const NO_ENDPOINT: &str = "Wire an Endpoint. The provider, URL and credential arrive on the endpoint \
                               input; this node only names the hosted model.";

/// `silk.jev_loader`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.jev_loader",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["JevLoaderNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.jev_loader` kernel.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(JevLoaderKernel)
}

/// §18's V6 migration for this kind, in `migrate::jev_loader`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// An `endpoint` wire as `(provider, base_url, credential)`, or `None` when it
/// carries no base URL (Python's `split_endpoint`).
///
/// Lenient on purpose: the port validator already refuses a malformed wire on
/// the canvas, so this only meets the unwired and a hand-built map.
pub fn split_endpoint(value: Option<&Value>) -> Option<(String, String, String)> {
    let map = value?.as_object()?;
    if map.is_empty() {
        return None;
    }
    let base_url = map.get("base_url").and_then(Value::as_str).unwrap_or("").trim().to_string();
    if base_url.is_empty() {
        return None;
    }
    let provider = map.get("provider").and_then(Value::as_str).unwrap_or("").trim().to_lowercase();
    let credential = map.get("credential").and_then(Value::as_str).unwrap_or("").trim().to_string();
    Some((if provider.is_empty() { "custom".to_string() } else { provider }, base_url, credential))
}

/// The `classifier_model` handle for a hosted `/v1/systemone` endpoint.
///
/// Python's `hosted_decision_handle`: the model must be pinned, and the trailing
/// `/` comes off the URL so a client can append `/v1/systemone` to it.
pub fn handle(model: &str, url: &str, credential: &str) -> Result<Value, NodeError> {
    let name = model.trim();
    if name.is_empty() {
        return Err(NodeError::new("a decision model id is required (e.g. jev/jev-1.13.0)."));
    }
    if name.ends_with("latest") {
        return Err(NodeError::new("pin a model version: bands are calibrated per model."));
    }
    Ok(json!({
        "backend": "systemone",
        "role": "decision",
        "model": name,
        "url": url.trim().trim_end_matches('/'),
        "credential": credential.trim(),
        "egress": true,
    }))
}

/// The status line: what is ready, and what a call will do about its key.
fn status(cx: &SilkCx<'_>, model: &str, url: &str, credential: &str) -> String {
    let mut line = format!("Ready: {model} @ {url}");
    if credential.is_empty() {
        line.push_str("  ·  no key named -- calls will defer to the human");
        return line;
    }
    let resolved = cx.runtime().map(|runtime| runtime.models.secrets().resolve(credential).is_some());
    match resolved {
        Some(true) => {
            line.push_str(&format!("  ·  key '{credential}' ✓  ·  metered, egress gated by the classifier"))
        }
        Some(false) => line.push_str(&format!(
            "  ·  key '{credential}' missing (env or ~/.weave/silk/secrets.json) -- calls will defer \
             to the human"
        )),
        None => line.push_str(&format!("  ·  key '{credential}' resolved at answer time")),
    }
    line
}

/// The `silk.jev_loader` kernel.
#[derive(Debug, Default)]
pub struct JevLoaderKernel;

impl SilkKernel for JevLoaderKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let (_, url, credential) = match split_endpoint(inputs.get("endpoint")) {
            Some(endpoint) => endpoint,
            None => {
                cx.display("status", json!(NO_ENDPOINT));
                return Ok(Outputs::new().with("model_obj", Value::Null));
            }
        };
        let mut model = inputs.text("model")?;
        if model.is_empty() {
            model = DEFAULT_MODEL.to_string();
        }
        let handle = match handle(&model, &url, &credential) {
            Ok(handle) => handle,
            Err(error) => {
                // Python showed the refusal in the label and emitted nothing.
                cx.display("status", json!(error.message));
                return Ok(Outputs::new().with("model_obj", Value::Null));
            }
        };
        cx.display("status", json!(status(cx, &model, &url, &credential)));
        Ok(Outputs::new().with("model_obj", handle))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports;
    use crate::sinks::RecordingSink;

    fn endpoint(provider: &str, url: &str, credential: &str) -> Value {
        json!({"provider": provider, "base_url": url, "credential": credential})
    }

    fn compute(inputs: PortValues) -> (Outputs, String) {
        let mut sink = RecordingSink::new();
        let outputs = {
            let mut cx = SilkCx::detached("uid-jev", &mut sink);
            JevLoaderKernel.compute(&inputs, &mut cx).expect("a form that is not an error")
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (outputs, status)
    }

    #[test]
    fn a_wired_endpoint_gives_the_hosted_handle() {
        let inputs = PortValues::new()
            .with("endpoint", endpoint("Jev", "https://jev.example/v1/", "JEV_API_KEY"))
            .with("model", "jev/jev-1.14.0");
        let (outputs, status) = compute(inputs);
        let handle = outputs.get("model_obj").expect("model_obj");
        assert_eq!(handle["backend"], "systemone");
        assert_eq!(handle["role"], "decision");
        assert_eq!(handle["model"], "jev/jev-1.14.0");
        assert_eq!(handle["url"], "https://jev.example/v1", "the trailing slash is gone");
        assert_eq!(handle["credential"], "JEV_API_KEY");
        assert_eq!(handle["egress"], true);
        ports::validate("classifier_model", handle).expect("a classifier_model");
        assert_eq!(
            status,
            "Ready: jev/jev-1.14.0 @ https://jev.example/v1/  ·  key 'JEV_API_KEY' resolved at \
             answer time"
        );
    }

    #[test]
    fn no_endpoint_is_a_status_line_and_no_value() {
        let (outputs, status) = compute(PortValues::new());
        assert!(outputs.get("model_obj").unwrap().is_null());
        assert_eq!(status, NO_ENDPOINT);
        // An endpoint map with no base URL is not one.
        assert!(split_endpoint(Some(&json!({"provider": "jev"}))).is_none());
        assert!(split_endpoint(Some(&json!({}))).is_none());
        assert!(split_endpoint(None).is_none());
    }

    #[test]
    fn an_empty_model_row_is_the_pinned_default() {
        let inputs = PortValues::new().with("endpoint", endpoint("jev", "https://jev.example", ""));
        let (outputs, status) = compute(inputs);
        assert_eq!(outputs.get("model_obj").unwrap()["model"], DEFAULT_MODEL);
        assert_eq!(
            status,
            "Ready: jev/jev-1.13.0 @ https://jev.example  ·  no key named -- calls will defer to the \
             human"
        );
    }

    #[test]
    fn a_floating_or_missing_model_is_refused_in_pythons_words() {
        let latest = handle("jev/jev-latest", "https://x", "").unwrap_err();
        assert_eq!(latest.message, "pin a model version: bands are calibrated per model.");
        let blank = handle("  ", "https://x", "").unwrap_err();
        assert_eq!(blank.message, "a decision model id is required (e.g. jev/jev-1.13.0).");
        // The kernel shows the refusal and emits nothing, as Python did.
        let inputs = PortValues::new()
            .with("endpoint", endpoint("jev", "https://x", ""))
            .with("model", "jev/jev-latest");
        let (outputs, status) = compute(inputs);
        assert!(outputs.get("model_obj").unwrap().is_null());
        assert_eq!(status, "pin a model version: bands are calibrated per model.");
    }

    #[test]
    fn a_provider_the_wire_does_not_name_is_custom() {
        let map = json!({"base_url": " https://x ", "credential": " K "});
        assert_eq!(
            split_endpoint(Some(&map)),
            Some(("custom".to_string(), "https://x".to_string(), "K".to_string()))
        );
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = JevLoaderKernel::declaration();
        assert_eq!(declaration["kind"], "silk.jev_loader");
        assert_eq!(declaration["meta"]["supersedes"][0], "JevLoaderNode");
        assert_eq!(declaration["state"]["api"], 2);
    }
}
