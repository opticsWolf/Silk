// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.endpoint` (§15.1 row 17): `SilkEndpointNode`, form **D** — a
//! declaration and a kernel, no renderer.
//!
//! The provider half of the Endpoint/Model split: one node owns a provider's
//! rows (preset, base URL, credential *name*) and forwards them as an
//! `endpoint` value, so several Model nodes sharing one gateway cannot hold
//! three copies of the same URL that disagree.
//!
//! Nothing is probed. Python's docstring is the rule and §5.1 keeps it: an
//! endpoint is *config*, and the first request happens when a Model node asks.
//! A graph full of unwired endpoints therefore costs nothing, and a node whose
//! URL is empty is a status line, not a failure.
//!
//! ## The value
//!
//! Three keys, exactly Python's `endpoint_dict`: `provider` (a preset key,
//! lower-cased, `custom` for anything unknown), `base_url` (trimmed) and
//! `credential`. The credential rides by **name** (D22) — `OPENROUTER_API_KEY`
//! — never by value, so a saved graph stays shareable. `provider` and
//! `base_url` are what the port's validator wants; the URL is *not* normalised
//! here (no `/v1` appended), because the downstream Model node is what turns a
//! preset plus a typed URL into a client, and normalising twice would hide a
//! typo in a status line that says it is fine.
//!
//! ## Status
//!
//! `<preset label> → <url>  ·  <key note>`, Python's line. The note says
//! whether the name resolved, never what it resolved to. Resolution is the
//! runtime's (`cx.runtime().secrets`), so a context with no runtime says the
//! name *was not looked up* rather than calling a key that nobody read
//! "missing".

use serde_json::{json, Map, Value};

use silk_models::endpoint::provider_for;

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::migrate::endpoint as migrate;
use crate::registry::KindEntry;

use super::controls;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.endpoint.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.endpoint.json");

/// What a node with no URL says instead of a provider's own note.
pub const NO_URL: &str = "No URL yet. Pick a provider, or type an endpoint's base URL.";

/// *note*, or the line that names the fix when a preset has no note.
pub fn note_or_no_url(note: &str) -> String {
    if note.trim().is_empty() {
        NO_URL.to_string()
    } else {
        note.to_string()
    }
}

/// `silk.endpoint`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.endpoint",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["SilkEndpointNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.endpoint` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(EndpointKernel)
}

/// §18's V6 migration for this kind, in `migrate::endpoint`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// The `silk.endpoint` kernel.
///
/// Stateless: Python cached the last handle so an unrelated canvas edit would
/// not re-resolve the key, and this composes the value from three strings on
/// every evaluation instead — the same answer, with nothing to go stale. The
/// key is still only *looked up* for the status line, never carried.
#[derive(Debug, Default)]
pub struct EndpointKernel;

impl SilkKernel for EndpointKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let spec = EndpointSpec::read(inputs)?;
        let Some(value) = spec.value() else {
            cx.display("status", json!(spec.missing_url_note()));
            return Ok(Outputs::new().with("endpoint", Value::Null));
        };
        cx.display("status", json!(spec.status_line(cx)));
        Ok(Outputs::new().with("endpoint", value))
    }
}

/// The provider rows, as the node read them.
#[derive(Clone, Debug, PartialEq)]
pub struct EndpointSpec {
    /// The preset key, lower-cased; `custom` for anything unknown.
    pub provider: String,
    /// The typed URL, trimmed and otherwise untouched.
    pub base_url: String,
    /// The credential's *name*, never its value (D22).
    pub credential: String,
}

impl EndpointSpec {
    /// The three rows off the ports (Python's `provider_spec_from`).
    fn read(inputs: &PortValues) -> Result<Self, NodeError> {
        let provider = controls::text_trimmed(inputs, "provider", "custom")?;
        let provider = if provider.is_empty() {
            "custom".to_string()
        } else {
            provider.to_ascii_lowercase()
        };
        Ok(EndpointSpec {
            provider,
            base_url: controls::text_trimmed(inputs, "base_url", "")?,
            credential: controls::text_trimmed(inputs, "credential", "")?,
        })
    }

    /// The `endpoint` wire value, or `None` when there is no URL to forward.
    pub fn value(&self) -> Option<Value> {
        if self.base_url.is_empty() {
            return None;
        }
        let mut map = Map::new();
        map.insert("provider".into(), json!(provider_for(&self.provider).key));
        map.insert("base_url".into(), json!(self.base_url));
        map.insert("credential".into(), json!(self.credential));
        Some(Value::Object(map))
    }

    /// What a node with no URL says: its provider's own note when the preset
    /// has one, else the line that names the fix.
    ///
    /// Python's `note or "No URL yet. …"`. Every preset in `PROVIDERS` has a
    /// note, so the fallback is Python's too — reachable only by a saved graph
    /// naming a preset a later version adds without one, which is why the rule
    /// is kept rather than assumed away.
    pub fn missing_url_note(&self) -> String {
        note_or_no_url(provider_for(&self.provider).note)
    }

    /// `<preset label> → <url>  ·  <key note>` — Python's status line.
    pub fn status_line(&self, cx: &SilkCx<'_>) -> String {
        format!(
            "{} → {}  ·  {}",
            provider_for(&self.provider).label,
            self.base_url,
            self.key_note(cx)
        )
    }

    /// Whether the credential's name resolves, said without the value (D22).
    fn key_note(&self, cx: &SilkCx<'_>) -> String {
        if self.credential.is_empty() {
            return "no key (a local server needs none)".to_string();
        }
        match cx.runtime() {
            Some(runtime) if runtime.secrets.resolve(&self.credential).is_some() => {
                format!("key '{}' ✓", self.credential)
            }
            Some(_) => {
                format!("key '{}' missing (env or ~/.weave/silk/secrets.json)", self.credential)
            }
            // No runtime, so nobody read the environment or the secrets file:
            // calling the key "missing" would blame a person for a lookup that
            // never happened.
            None => format!("key '{}' not looked up (no runtime)", self.credential),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn compute(inputs: PortValues) -> (Value, String) {
        let mut sink = RecordingSink::new();
        let value = {
            let mut cx = SilkCx::detached("uid-endpoint", &mut sink);
            EndpointKernel
                .compute(&inputs, &mut cx)
                .expect("three text ports are readable")
                .get("endpoint")
                .cloned()
                .expect("endpoint is always produced")
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (value, status)
    }

    #[test]
    fn a_url_forwards_the_provider_the_url_and_the_keys_name() {
        let (value, status) = compute(
            PortValues::new()
                .with("provider", "openrouter")
                .with("base_url", "  https://openrouter.ai/api/v1  ")
                .with("credential", "OPENROUTER_API_KEY"),
        );
        assert_eq!(value["provider"], "openrouter");
        assert_eq!(value["base_url"], "https://openrouter.ai/api/v1");
        assert_eq!(value["credential"], "OPENROUTER_API_KEY", "the name, never the value");
        assert_eq!(
            status,
            "OpenRouter → https://openrouter.ai/api/v1  ·  key 'OPENROUTER_API_KEY' not looked \
             up (no runtime)"
        );
    }

    #[test]
    fn no_url_is_an_empty_output_and_the_providers_own_note() {
        let (value, status) = compute(PortValues::new().with("provider", "lmstudio"));
        assert!(value.is_null());
        assert_eq!(status, "LM Studio's local server, default port 1234.");
    }

    #[test]
    fn a_custom_provider_with_no_url_says_what_to_do() {
        let (value, status) = compute(PortValues::new());
        assert!(value.is_null());
        assert_eq!(
            status,
            "Anything that serves /v1/chat/completions -- a hosted gateway, a colleague's box, \
             your own proxy."
        );
        // A preset with no note falls back to the line that names the fix.
        assert_eq!(note_or_no_url(""), NO_URL);
        assert_eq!(note_or_no_url("  "), NO_URL);
        assert_eq!(note_or_no_url("a note"), "a note");
    }

    #[test]
    fn an_unknown_provider_is_custom_rather_than_an_error() {
        let (value, _status) = compute(
            PortValues::new().with("provider", "SomeFutureGateway").with("base_url", "http://x/v1"),
        );
        assert_eq!(value["provider"], "custom");
    }

    #[test]
    fn a_local_server_needs_no_key_and_says_so() {
        let (_value, status) = compute(
            PortValues::new().with("provider", "lmstudio").with("base_url", "http://localhost:1234/v1"),
        );
        assert!(status.ends_with("no key (a local server needs none)"), "{status}");
    }

    #[test]
    fn a_port_that_is_not_text_is_reported() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-endpoint", &mut sink);
        let error = EndpointKernel
            .compute(&PortValues::new().with("provider", json!([1])), &mut cx)
            .unwrap_err();
        assert_eq!(error.message, "'provider' needs text, got a list");
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = EndpointKernel::declaration();
        assert_eq!(declaration["kind"], "silk.endpoint");
        assert_eq!(declaration["meta"]["supersedes"][0], "SilkEndpointNode");
        assert_eq!(declaration["outputs"][0]["datatype"], "endpoint");
    }
}
