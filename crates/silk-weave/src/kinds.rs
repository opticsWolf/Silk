// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Every bundled Silk kind as a weave-node 2.0 kind (OKFGRAPH plan §8.1).
//!
//! `silk-nodes` owns the kinds: each [`silk_nodes::KindEntry`] carries its
//! `weave-declaration-2` text and a constructor. This module is the adapter:
//!
//! * a declaration is served as `silk-nodes` wrote it, with its
//!   `state.signature` computed by [`weave_node::finalize_declaration`], so the
//!   host checks the same shape it will receive values for;
//! * an agent kind ([`AGENTS`]) gains the weave-agent-ui
//!   `transcript` output, which carries [`TranscriptDelta`] stream frames
//!   (plan §9.3) — text as it streams, and one entry per tool call and result;
//! * values cross as JSON: a `weave_node::Value` becomes a `serde_json::Value`
//!   for Silk, and back.
//!
//! [`TranscriptDelta`]: weave_contracts::agent_ui::TranscriptDelta

use serde_json::{json, Value as J};
use silk_nodes::{KindEntry, Outputs, PortValues, SilkKernel};
use weave_contracts::agent_ui::TRANSCRIPT_PORT;
use weave_node::Value;

/// The module every Silk declaration names.
pub const MODULE: &str = "silk";

/// Every bundled kind, in `silk-nodes`' §15.1 order.
pub fn entries() -> &'static [KindEntry] {
    silk_nodes::catalog()
}

/// The entry for *kind*.
pub fn entry(kind: &str) -> Option<&'static KindEntry> {
    silk_nodes::kind(kind)
}

/// A fresh kernel for *kind*.
pub fn make(kind: &str) -> Option<Box<dyn SilkKernel>> {
    entry(kind).map(|entry| (entry.make)())
}

/// The kinds that run an agent for a person: they stream a transcript and raise
/// decisions, so they get the weave-agent-ui surfaces.
const AGENTS: &[&str] = &["silk.acp_agent", "silk.agent", "silk.orchestrator"];

/// Whether *kind* is an agent kind.
pub fn is_agent_kind(kind: &str) -> bool {
    AGENTS.contains(&kind)
}

/// Whether *kind*'s detached frames go through [`crate::agent_ui::AgentUiView`].
/// The agent kinds stream a transcript; `silk.sub_agent` has a transcript
/// output and its own decisions surface, so it clears them when it finishes.
pub fn has_agent_view(kind: &str) -> bool {
    is_agent_kind(kind) || kind == "silk.sub_agent"
}

/// The kinds that wait for a person, a model, a download or another program,
/// and answer in `compute`. The host sends one ordinary request at a time and
/// some of them from its window's thread, so such a compute must not hold the
/// line: the service runs these beside it and reports them as detached runs.
/// (The agent kinds and `silk.sub_agent` detach by themselves when they can.)
const SLOW: &[&str] = &[
    "silk.classifier",
    "silk.contract_net",
    "silk.converter_settings",
    "silk.debate",
    "silk.document_converter",
    "silk.excel_converter",
    "silk.gguf_loader",
    "silk.graph_invoke",
    "silk.hf_download",
    "silk.human_gate",
    "silk.jats_converter",
    "silk.map",
    "silk.mcp_server",
    "silk.toolchain",
    "silk.verify_gate",
    "silk.vram_manager",
];

/// Whether *kind* may take long enough that it must not hold the line.
pub fn is_slow_kind(kind: &str) -> bool {
    SLOW.contains(&kind)
}

/// *entry*'s declaration as this plugin serves it.
pub fn declaration(entry: &KindEntry) -> J {
    let mut decl = entry.declaration();
    if is_agent_kind(entry.id) {
        if let Some(outputs) = decl.pointer_mut("/ports/outputs").and_then(J::as_array_mut) {
            if !outputs.iter().any(|p| p.get("name").and_then(J::as_str) == Some(TRANSCRIPT_PORT)) {
                outputs.push(json!({
                    "name": TRANSCRIPT_PORT,
                    "type": "any",
                    "description": "weave-agent-ui/1 transcript deltas: streamed text and tool entries.",
                }));
            }
        }
    }
    weave_node::finalize_declaration(decl)
}

/// Every kind's declaration, in catalog order.
pub fn declarations() -> Vec<J> {
    entries().iter().map(declaration).collect()
}

/// A wire value as Silk reads it.
pub fn to_json(value: &Value) -> J {
    value.to_json()
}

/// Silk's JSON as a wire value.
pub fn from_json(value: &J) -> Value {
    Value::from_json(value.clone())
}

/// A compute's ports and parameters as Silk's inputs. A port wins over a
/// parameter of the same name: a wired value overrides the control.
pub fn port_values(ports: &[(String, Value)], params: &serde_json::Map<String, J>) -> PortValues {
    let mut values = PortValues::new();
    for (name, value) in params {
        if !name.starts_with('$') {
            values.insert(name.clone(), value.clone());
        }
    }
    for (name, value) in ports {
        values.insert(name.clone(), to_json(value));
    }
    values
}

/// Silk's outputs as `[(name, value)]`.
pub fn output_values(outputs: &Outputs) -> Vec<(String, Value)> {
    outputs.iter().map(|(name, value)| (name.to_string(), from_json(value))).collect()
}

/// A dynamic shape as `structure_result.structure`.
pub fn structure_json(shape: &silk_nodes::kernel::SilkShape) -> J {
    let ports = |ports: &[silk_nodes::kernel::PortShape]| -> J {
        J::Array(ports.iter().map(|p| json!({"name": p.name, "type": p.datatype})).collect())
    };
    json!({
        "inputs": ports(&shape.inputs),
        "outputs": ports(&shape.outputs),
        "controls": shape.controls,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_declares_cleanly() {
        let declarations = declarations();
        assert_eq!(declarations.len(), entries().len());
        assert!(declarations.len() >= 50, "the 50+ bundled kinds: {}", declarations.len());
        for (decl, entry) in declarations.iter().zip(entries()) {
            assert_eq!(decl["kind"], entry.id);
            assert_eq!(decl["format"], "weave-declaration-2", "{}", entry.id);
            assert_eq!(decl["provider"], "process");
            assert_eq!(decl["module"], MODULE);
            let signature = decl["state"]["signature"].as_str().unwrap_or_default();
            assert!(signature.starts_with("sha256:") && signature.len() == 71, "{}: {signature}", entry.id);
            assert!(make(entry.id).is_some());
            // What the host receives still validates against the vendored
            // weave-declaration 2.0 schema, transcript port and all.
            let violations = silk_nodes::contract::violations(decl);
            assert!(violations.is_empty(), "{}: {violations:?}", entry.id);
        }
    }

    #[test]
    fn agent_kinds_gain_the_transcript_port() {
        for kind in ["silk.acp_agent", "silk.agent", "silk.orchestrator"] {
            assert!(is_agent_kind(kind), "{kind}");
            let decl = declaration(entry(kind).unwrap());
            let outputs = decl["ports"]["outputs"].as_array().unwrap();
            assert!(outputs.iter().any(|p| p["name"] == TRANSCRIPT_PORT), "{kind}");
        }
        assert!(!is_agent_kind("silk.chat_display"));
    }

    #[test]
    fn every_slow_kind_exists_and_is_no_agent() {
        for kind in SLOW {
            assert!(entry(kind).is_some(), "{kind}");
            assert!(!is_agent_kind(kind), "{kind} detaches by itself");
        }
    }

    #[test]
    fn a_port_overrides_its_parameter() {
        let mut params = serde_json::Map::new();
        params.insert("budget".into(), json!("requests=1"));
        params.insert("$uid".into(), json!("n1"));
        let ports = vec![("budget".to_string(), Value::Text("requests=2".into()))];
        let values = port_values(&ports, &params);
        assert_eq!(values.get("budget"), Some(&json!("requests=2")));
        assert!(values.get("$uid").is_none());
    }
}
