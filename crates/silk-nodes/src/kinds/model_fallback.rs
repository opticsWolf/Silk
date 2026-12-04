// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.model_fallback` (§15.1 row 22): `SilkModelFallbackNode`, form **D** —
//! a declaration and a kernel, no renderer.
//!
//! Two model handles in, one chained handle out (D87/D89). It wires anywhere a
//! loader or an endpoint wires, because what it emits *is* a model: the Agent
//! downstream sees one model and runs the way it always has, right up to the
//! moment the primary stops answering.
//!
//! Why a node rather than a field on the endpoint: fallback is a relationship
//! between two models, and a relationship belongs on the canvas. You can see
//! which model backs which, a local GGUF behind a paid gateway is one wire, and
//! chaining two of these nodes gives three deep without a list widget nobody
//! wants to edit.
//!
//! ## `×N` inputs
//!
//! §15.1 calls these inputs *dynamic*: the node's shape is `model_handle ×N`,
//! with `primary` and `fallback` as the names the first two have always had (a
//! saved V6 graph wires exactly those two, and `#15.1`'s note "dynamic inputs"
//! is about growing past them). So the declaration declares the two — the
//! harness holds a kind to its V6 document's ports, and a graph saved yesterday
//! must keep loading — `structure.dynamic` is `true`, and [`facts`] +
//! [`shape`] are what the engine applies (R6). `compute` reads *every* `model_*`
//! port that carries a handle, in name order, so a node grown to four members
//! needs no kernel change.
//!
//! ## The shape, and why it is stable
//!
//! The two hops are `weave_core::Hooks::facts` and `Hooks::shape`, one for one:
//!
//! * [`facts`] counts the **wired** grown members — the `model_*` ports that
//!   carry a handle — and says `{"extra": n}`;
//! * [`shape`] answers `primary`, `fallback` and `model_1`..`model_{n+1}`: the
//!   members this node has, plus **one open slot** for the next one.
//!
//! That pair is a fixed point, which is the whole point: the extra empty slot
//! carries no handle, so it does not count, so the next evaluation asks for the
//! same shape. A shape that counted its own trailing slot would add a port on
//! every check, and an engine that reshapes on a change would never stop.
//!
//! ## What the status line promises
//!
//! What the chain can do is the intersection of what its members can do: native
//! tool calling only if every member has it, the smaller context window, and a
//! price only if every member quotes one. That is
//! [`model_wire::capabilities_summary`], and the wording is Python's — phrased so
//! a lost capability reads as a consequence rather than a fault, because someone
//! who wired a fence-only local model behind a native-tools gateway has not made
//! a mistake, they have made a trade.

use serde_json::{json, Value};
use silk_models::ModelHandle;

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel, SilkShape};
use crate::migrate::model_fallback as migrate;
use crate::registry::KindEntry;

use super::model_wire;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.model_fallback.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.model_fallback.json");

/// The first member's port, as V6 named it.
pub const PRIMARY: &str = "primary";

/// The second member's port, as V6 named it.
pub const FALLBACK: &str = "fallback";

/// The shape a node grows past two members with: `model_1`, `model_2`, …
///
/// A prefix rather than a number-only name so a person reading a graph file can
/// tell what the port carries; the two V6 names are kept because they are what
/// every saved graph wires.
pub const GROWTH_PREFIX: &str = "model";

/// `silk.model_fallback`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.model_fallback",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["SilkModelFallbackNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.model_fallback` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(ModelFallbackKernel)
}

/// §18's V6 migration for this kind, in `migrate::model_fallback`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// The `silk.model_fallback` kernel.
#[derive(Debug, Default)]
pub struct ModelFallbackKernel;

impl SilkKernel for ModelFallbackKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let Some(handle) = model_wire::build_chain(&chain(inputs)) else {
            cx.display("chain", json!("Nothing wired."));
            cx.display(
                "status",
                json!("Wire a model into `primary`, and the one to fall back to into `fallback`."),
            );
            return Ok(Outputs::new().with("model_obj", Value::Null));
        };

        cx.display("chain", json!(model_wire::describe_chain(&handle)));
        let status = if handle.flatten().len() < 2 {
            // One usable model, which is a working graph and not an error: the
            // fallback is unwired, or upstream failed to connect and said so on
            // its own status line. Passing the survivor through beats failing a
            // run that has a model.
            "Only one model reached this node -- it is passed through unchanged, with nothing \
             behind it."
                .to_string()
        } else {
            model_wire::capabilities_summary(&handle)
        };
        cx.display("status", json!(status));
        Ok(Outputs::new().with("model_obj", model_wire::to_value(&handle)))
    }

    /// §15.1 row 22's `×N` inputs, as the count the shape is built from.
    ///
    /// `{"extra": n}` where *n* is how many grown `model_*` ports carry a
    /// handle: a wiring change is a shape change, and nothing else is. The two
    /// V6 names (`primary`, `fallback`) are the declaration's, so they are not
    /// part of the count.
    fn facts(&self, inputs: &PortValues) -> Option<Value> {
        Some(json!({ FACTS_KEY: grown(inputs).len() }))
    }

    /// The whole shape for `facts`: the two V6 members, the grown ones, and one
    /// open slot for the next ([`shape_for`]).
    fn shape(&self, facts: &Value) -> Option<SilkShape> {
        let extra = facts.get(FACTS_KEY).and_then(Value::as_u64).unwrap_or(0) as usize;
        Some(shape_for(extra))
    }
}

/// The key [`ModelFallbackKernel::facts`] answers under: the count of grown
/// members.
pub const FACTS_KEY: &str = "extra";

/// The ways a member can be wired: the port type every member has.
pub const MEMBER_TYPE: &str = "model_handle";

/// The grown ports that carry a handle, in name order.
pub fn grown(inputs: &PortValues) -> Vec<String> {
    let mut ports: Vec<String> = inputs
        .iter()
        .filter(|(port, value)| is_grown_port(port) && model_wire::from_value(value).is_some())
        .map(|(port, _)| port.to_string())
        .collect();
    ports.sort();
    ports
}

/// The shape a node with *extra* wired grown members reports.
///
/// `primary` and `fallback` first — V6's names, and every saved graph wires
/// them — then `model_1`..`model_{extra+1}`: the members this node has plus the
/// one open slot that is how it grows. The controls are the declaration's own,
/// unchanged: this node's parameters do not depend on its facts.
pub fn shape_for(extra: usize) -> SilkShape {
    let declaration = ModelFallbackKernel::declaration();
    let mut shape = SilkShape::from_declaration(&declaration);
    // The declaration's two members are this shape's first two, and the grown
    // ones are added here: a reader must not have to know which is which.
    shape.inputs.retain(|port| port.name == PRIMARY || port.name == FALLBACK);
    for index in 1..=extra + 1 {
        shape.inputs.push(crate::kernel::PortShape::new(format!("{GROWTH_PREFIX}_{index}"), MEMBER_TYPE));
    }
    shape.outputs.retain(|port| port.name == "model_obj");
    if shape.outputs.is_empty() {
        shape.outputs.push(crate::kernel::PortShape::new("model_obj", MEMBER_TYPE));
    }
    shape
}

/// Every member this node was wired with, in the order they are tried.
///
/// The two named ports first — that is the order V6 had, and a graph drawn on
/// V6 must not change which model is primary — then any grown `model_N` port in
/// name order. A port that carries nothing usable contributes nothing, which is
/// what makes an unwired `fallback` a pass-through rather than an error.
pub fn chain(inputs: &PortValues) -> Vec<ModelHandle> {
    let mut members: Vec<ModelHandle> = Vec::new();
    for port in [PRIMARY, FALLBACK] {
        if let Some(handle) = inputs.get(port).and_then(model_wire::from_value) {
            members.push(handle);
        }
    }
    let mut grown: Vec<(&str, ModelHandle)> = inputs
        .iter()
        .filter(|(port, _)| is_grown_port(port))
        .filter_map(|(port, value)| model_wire::from_value(value).map(|handle| (port, handle)))
        .collect();
    grown.sort_by(|left, right| left.0.cmp(right.0));
    members.extend(grown.into_iter().map(|(_, handle)| handle));
    members
}

/// Whether *port* is one of the grown members (`model_1`, `model_7`).
///
/// `model_handle`-shaped names only: the prefix followed by a digit, so a kind
/// that later adds `model_note` cannot be mistaken for a member.
fn is_grown_port(port: &str) -> bool {
    port.strip_prefix(GROWTH_PREFIX)
        .and_then(|rest| rest.strip_prefix('_'))
        .is_some_and(|digits| !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    /// A remote model, as the Model Endpoint writes one.
    fn remote(name: &str) -> Value {
        model_wire::to_value(&model_wire::endpoint("openrouter", "https://openrouter.ai/api/v1", name))
    }

    /// A local pool, as the GGUF Loader writes one.
    fn local(stem: &str) -> Value {
        model_wire::to_value(&model_wire::pool(
            &format!("gguf:{stem}"),
            Some(std::path::Path::new(&format!("C:/models/{stem}.gguf"))),
        ))
    }

    fn compute(inputs: PortValues) -> (Value, String, String) {
        let mut sink = RecordingSink::new();
        let value = {
            let mut cx = SilkCx::detached("uid-fallback", &mut sink);
            ModelFallbackKernel
                .compute(&inputs, &mut cx)
                .expect("two handle ports are readable without a runtime")
                .get("model_obj")
                .cloned()
                .expect("model_obj is always produced")
        };
        let chain = sink.last_display("chain").and_then(Value::as_str).unwrap_or("").to_string();
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (value, chain, status)
    }

    #[test]
    fn nothing_wired_emits_no_model_and_names_both_ports() {
        let (value, chain, status) = compute(PortValues::new());
        assert!(value.is_null());
        assert_eq!(chain, "Nothing wired.");
        assert_eq!(status, "Wire a model into `primary`, and the one to fall back to into `fallback`.");
    }

    #[test]
    fn two_models_become_one_chained_handle() {
        let (value, chain, status) =
            compute(PortValues::new().with("primary", remote("gpt-4o")).with("fallback", local("qwen3-8b")));
        assert_eq!(value["route"]["route"], "endpoint", "the head keeps the primary's route");
        assert_eq!(value["successor"]["route"]["route"], "pool");
        assert_eq!(chain, "openrouter:gpt-4o → gguf:qwen3-8b.gguf");
        assert_eq!(
            status,
            "tool fences (not every model here takes a tools field) - context unknown - unpriced \
             -- a cost budget cannot bind on this chain"
        );
        crate::ports::validate("model_handle", &value).expect("a chain the port accepts");
    }

    #[test]
    fn one_model_passes_through_with_nothing_behind_it() {
        let (value, chain, status) = compute(PortValues::new().with("primary", remote("gpt-4o")));
        assert_eq!(value["route"]["route"], "endpoint");
        assert!(value.get("successor").is_none(), "one member is not a chain");
        assert_eq!(chain, "openrouter:gpt-4o");
        assert_eq!(
            status,
            "Only one model reached this node -- it is passed through unchanged, with nothing \
             behind it."
        );
    }

    #[test]
    fn a_third_member_grows_in_by_name_and_is_tried_last() {
        let (value, chain, _status) = compute(
            PortValues::new()
                .with("primary", remote("first"))
                .with("fallback", remote("second"))
                .with("model_1", local("third")),
        );
        let members = model_wire::from_value(&value).expect("a handle").flatten();
        assert_eq!(members.len(), 3);
        assert_eq!(chain, "openrouter:first → openrouter:second → gguf:third.gguf");
    }

    #[test]
    fn a_repeated_model_is_not_a_chain_of_two() {
        let (value, chain, status) =
            compute(PortValues::new().with("primary", remote("same")).with("fallback", remote("same")));
        assert!(value.get("successor").is_none());
        assert_eq!(chain, "openrouter:same");
        assert!(status.starts_with("Only one model reached this node"), "{status}");
    }

    #[test]
    fn a_nested_fallback_node_composes_the_way_the_canvas_reads_it() {
        // What a `silk.model_fallback` upstream emits: a head and its successors.
        let inner = model_wire::to_value(
            &model_wire::build_chain(&[
                model_wire::pool("gguf:b", Some(std::path::Path::new("C:/models/b.gguf"))),
                model_wire::pool("gguf:c", Some(std::path::Path::new("C:/models/c.gguf"))),
            ])
            .expect("two wired pools"),
        );
        let (value, chain, _status) =
            compute(PortValues::new().with("primary", remote("a")).with("fallback", inner));
        let members = model_wire::from_value(&value).expect("a handle").flatten();
        assert_eq!(members.len(), 3);
        assert_eq!(chain, "openrouter:a → gguf:b.gguf → gguf:c.gguf");
    }

    #[test]
    fn a_port_that_is_not_a_handle_contributes_nothing() {
        let (value, _chain, status) =
            compute(PortValues::new().with("primary", remote("a")).with("fallback", json!({})));
        assert_eq!(value["route"]["route"], "endpoint");
        assert!(status.starts_with("Only one model"), "an empty handle is not a member: {status}");
        // The shape Python wrote is not a handle either: it has no route.
        let (value, _chain, status) = compute(
            PortValues::new()
                .with("primary", remote("a"))
                .with("fallback", json!({"backend": "gguf", "pool": "gguf:old"})),
        );
        assert!(value.get("successor").is_none(), "{value}");
        assert!(status.starts_with("Only one model"), "{status}");
    }

    #[test]
    fn only_numbered_model_ports_are_grown_members() {
        assert!(is_grown_port("model_1"));
        assert!(is_grown_port("model_12"));
        assert!(!is_grown_port("model_"));
        assert!(!is_grown_port("model_note"));
        assert!(!is_grown_port("primary"));
    }

    /// The facts are the count of *wired* grown members, and nothing else: a
    /// node nobody grew says zero, and the two V6 names are the declaration's.
    #[test]
    fn facts_are_the_count_of_wired_grown_members() {
        let kernel = ModelFallbackKernel;
        assert_eq!(kernel.facts(&PortValues::new()).expect("this kind is dynamic"), json!({"extra": 0}));
        // The two V6 members are not grown ones.
        let v6 = PortValues::new().with(PRIMARY, remote("a")).with(FALLBACK, remote("b"));
        assert_eq!(kernel.facts(&v6).unwrap(), json!({"extra": 0}));
        // A grown port counts when it carries a handle…
        let one = v6.with("model_1", remote("c"));
        assert_eq!(kernel.facts(&one).unwrap(), json!({"extra": 1}));
        let two = one.with("model_2", local("d"));
        assert_eq!(kernel.facts(&two).unwrap(), json!({"extra": 2}));
        // …and an empty one does not, which is what keeps the shape stable.
        let open = two.with("model_3", Value::Null);
        assert_eq!(kernel.facts(&open).unwrap(), json!({"extra": 2}));
        assert_eq!(grown(&open), vec!["model_1".to_string(), "model_2".to_string()]);
        assert_eq!(ModelFallbackKernel::declaration()["structure"]["dynamic"], true);
    }

    /// The shape: V6's two members, then one port per wired member, then one
    /// open slot. It is the declaration's ports and controls otherwise.
    #[test]
    fn the_shape_is_the_members_plus_one_open_slot() {
        let kernel = ModelFallbackKernel;
        let shape = kernel.shape(&json!({"extra": 0})).expect("this kind has a shape");
        assert_eq!(shape.input_names(), vec![PRIMARY, FALLBACK, "model_1"]);
        assert!(shape.inputs.iter().all(|port| port.datatype == MEMBER_TYPE));
        assert_eq!(shape.output_names(), vec!["model_obj"]);
        // The controls are the declaration's, unchanged.
        let declaration = ModelFallbackKernel::declaration();
        assert_eq!(shape.controls, declaration["controls"].as_array().cloned().unwrap_or_default());
        assert!(!shape.controls.is_empty(), "a node with no controls is not this node");

        let shape = kernel.shape(&json!({"extra": 3})).expect("a grown node's shape");
        assert_eq!(shape.input_names(), vec![PRIMARY, FALLBACK, "model_1", "model_2", "model_3", "model_4"]);
        // Facts with no key at all are the two V6 members and one slot: a node
        // whose facts are `null` must not be a node with no ports.
        assert_eq!(kernel.shape(&Value::Null).expect("a shape").input_names().len(), 3);
    }

    /// The pair is a fixed point: applying a shape adds an *empty* slot, so the
    /// facts it produces are the ones it was built from. A shape that counted
    /// its own trailing slot would grow for ever.
    #[test]
    fn the_shape_and_the_facts_are_a_fixed_point() {
        for extra in 0..4 {
            let facts = json!({ FACTS_KEY: extra });
            let shape = ModelFallbackKernel.shape(&facts).expect("a shape");
            // The engine applies the shape: its ports, with the ones the node
            // already had left as they were and the new slot empty.
            let mut ports = PortValues::new().with(PRIMARY, remote("a")).with(FALLBACK, remote("b"));
            for index in 1..=extra {
                ports.insert(format!("model_{index}"), remote("c"));
            }
            for port in &shape.inputs {
                // The engine keeps what survives by name and adds what is new:
                // the one open slot arrives empty, and nothing already wired is
                // cleared.
                if ports.get(&port.name).is_none() {
                    ports.insert(port.name.clone(), Value::Null);
                }
            }
            let again = ModelFallbackKernel.facts(&ports).expect("dynamic");
            assert_eq!(again, facts, "extra={extra} reshaped itself");
        }
    }

    /// The shape is the JSON a graph blob or a test carries, both ways.
    #[test]
    fn a_shape_round_trips_through_json() {
        let shape = shape_for(2);
        let value = shape.to_value();
        assert_eq!(value["inputs"][0]["name"], PRIMARY);
        assert_eq!(value["outputs"][0]["name"], "model_obj");
        assert_eq!(value["controls"], json!(ModelFallbackKernel::declaration()["controls"]));
        let read: SilkShape = serde_json::from_value(value).expect("a shape reads back");
        assert_eq!(read, shape);
        // And a static declaration builds one too, ports in its order.
        let declared = SilkShape::from_declaration(&ModelFallbackKernel::declaration());
        assert_eq!(declared.input_names(), vec![PRIMARY, FALLBACK]);
        assert_eq!(declared.output_names(), vec!["model_obj"]);
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = ModelFallbackKernel::declaration();
        assert_eq!(declaration["kind"], "silk.model_fallback");
        assert_eq!(declaration["meta"]["supersedes"][0], "SilkModelFallbackNode");
        // The harness holds a kind to its V6 document's ports.
        let ports: Vec<&str> =
            declaration["inputs"].as_array().unwrap().iter().map(|p| p["name"].as_str().unwrap()).collect();
        assert_eq!(ports, vec![PRIMARY, FALLBACK]);
    }
}
