// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The rules above the seam (graph_author.py), without a Weave: the
//! whitelist, access, settability, coercion, the self-modification walk,
//! the client over an in-memory transport, and node-dev's declaration
//! lint and code generation.

use std::sync::{Arc, Mutex};

use serde_json::{json, Value as J};
use silk_core::{Floor, RunControl, ToolCtx};
use silk_tools::graph::{
    self, check_access, check_self_modification, check_settable, coerce_value, protected_nodes, Edge,
};
use silk_tools::node_dev::{lint_spec, render_lib, snake};
use silk_tools::{
    graph_tools, ControlError, GraphBinding, GraphSlot, Transport, WeaveControlClient, Whitelist,
};

fn edge(a: &str, b: &str) -> Edge {
    [a.into(), "out".into(), b.into(), "in".into()]
}

#[test]
fn the_whitelist_starts_empty_and_only_narrows() {
    let none = Whitelist::default();
    assert!(none.check("Constant").unwrap().reason.starts_with("No node classes are whitelisted"));
    let w = Whitelist::new([" Constant ", "Add", ""]);
    assert_eq!(w.names(), ["Add", "Constant"]);
    assert!(w.check("Add").is_none());
    let r = w.check("Busy").unwrap();
    assert_eq!(r.reason, "'Busy' is not on the placement whitelist. Allowed: Add, Constant.");
    assert_eq!(r.op, graph::OP_PLACE);
    assert_eq!(w.narrowed(["Add", "Busy"]).names(), ["Add"], "narrowing never adds");
    assert_eq!(w.missing(["Add"]), ["Constant"]);
}

#[test]
fn access_levels_gate_the_edits() {
    assert!(check_access(graph::OP_CONNECT, "n", "connect").is_none());
    assert!(check_access(graph::OP_DESCRIBE, "n", "none").is_none(), "reads need nothing");
    let r = check_access(graph::OP_REMOVE, "n1", "configure").unwrap();
    assert!(r
        .reason
        .starts_with("You may not remove it: node 'n1' gives you 'configure' access and this needs 'full'."));
    let r = check_access(graph::OP_SET_VALUE, "n1", "bogus").unwrap();
    assert!(r.reason.contains("gives you 'none' access"), "{}", r.reason);
}

#[test]
fn only_value_settings_are_settable() {
    let row = |role: &str, dt: &str, authority: bool, connected: bool| json!({"name": "v", "role": role, "datatype": dt, "authority": authority, "connected": connected});
    assert!(check_settable(&row("BIDIRECTIONAL", "float", true, false), "n").is_none());
    assert!(
        check_settable(&row("INTERNAL", "string", false, false), "n").is_none(),
        "a value node's text box"
    );
    let why = |r: J| check_settable(&r, "n").unwrap().reason;
    assert!(why(row("INTERNAL", "string", true, false)).contains("grants authority"));
    assert!(
        why(json!({"name": "v", "role": "INTERNAL", "datatype": "int"})).contains("grants authority"),
        "fails closed"
    );
    assert!(why(row("DISPLAY", "string", false, false)).starts_with("'v' is a display widget"));
    assert!(why(row("INPUT", "any", false, false)).contains("carries 'any'"));
    assert!(why(row("INPUT", "float", false, true)).contains("already fed by a connection"));
    assert!(why(json!({"name": "q", "exists": false})).starts_with("Node 'n' has no setting called 'q'"));
}

#[test]
fn coercion_is_strict_one_way() {
    assert_eq!(coerce_value("float", &json!(1)).unwrap(), json!(1.0));
    assert_eq!(coerce_value("int", &json!("3")).unwrap(), json!(3));
    assert_eq!(coerce_value("int", &json!(4.0)).unwrap(), json!(4));
    assert_eq!(coerce_value("string", &json!(2)).unwrap(), json!("2"));
    assert_eq!(coerce_value("bool", &json!(true)).unwrap(), json!(true));
    let e = coerce_value("int", &json!(1.7)).unwrap_err().reason;
    assert_eq!(e, "Cannot use 1.7 as a int: not a whole number. Send a int instead.");
    assert!(coerce_value("bool", &json!("yes")).unwrap_err().reason.contains("'yes'"));
    assert!(coerce_value("float", &json!(true)).unwrap_err().reason.contains("a bool is not a number"));
    assert!(coerce_value("float", &json!("lots")).is_err());
    assert!(coerce_value("ndarray", &json!(1)).is_err());
}

#[test]
fn the_agents_whole_upstream_is_protected() {
    let edges = [edge("box", "set"), edge("set", "agent"), edge("agent", "out"), edge("x", "box")];
    let p = protected_nodes("agent", &edges);
    for n in ["agent", "set", "box", "x"] {
        assert!(p.contains(n), "{n}");
    }
    assert!(!p.contains("out"));
    assert!(protected_nodes("", &edges).is_empty(), "no agent node, nothing guarded");
    let r = check_self_modification(graph::OP_CONNECT, "agent", &edges, &["box"]).unwrap();
    assert!(r.reason.starts_with("Refused: 'box' is a node upstream of this agent."));
    assert!(check_self_modification(graph::OP_CONNECT, "agent", &edges, &["agent"])
        .unwrap()
        .reason
        .contains("is this agent"));
    assert!(check_self_modification(graph::OP_CONNECT, "agent", &edges, &["out"]).is_none());
}

fn ctx() -> ToolCtx {
    ToolCtx {
        call_id: "c".into(),
        run_id: "r".into(),
        control: RunControl::new("t"),
        signals: Default::default(),
    }
}

/// A Weave that knows the handshake and records what it was asked.
fn fake(log: Arc<Mutex<Vec<String>>>) -> WeaveControlClient {
    let t = Transport::in_memory(move |m, p| {
        log.lock().unwrap().push(m.to_string());
        match m {
            "weave.handshake" => Ok(json!({"contract": "weave-control", "revision": "1.0",
                                           "methods": ["graph.describe", "graph.kinds"]})),
            "graph.describe" => Ok(json!({"nodes": [], "wires": []})),
            "graph.kinds" => Err(ControlError { code: Some(-32000), message: format!("no {p}") }),
            _ => Err(ControlError { code: None, message: "gone".into() }),
        }
    });
    WeaveControlClient::connect(t, "silk").unwrap()
}

#[tokio::test]
async fn tools_answer_with_results_never_errors() {
    let log = Arc::new(Mutex::new(vec![]));
    let slot = GraphSlot::default();
    let tools = graph_tools(Whitelist::new(["Constant"]), &slot);
    let names: Vec<&str> = tools.iter().map(|t| t.name()).collect();
    assert_eq!(names, graph::OPS);
    let floors: Vec<Floor> = tools.iter().map(|t| t.floor()).collect();
    assert_eq!(&floors[..4], &[Floor::ReadOnly; 4]);
    assert!(floors[4..].iter().all(|f| *f == Floor::Mutating));
    let by = |n: &str| tools.iter().find(|t| t.name() == n).unwrap().clone();

    let out: J =
        serde_json::from_str(&by(graph::OP_DESCRIBE).call(Default::default(), &ctx()).await.unwrap())
            .unwrap();
    assert_eq!(out["ok"], false);
    assert!(out["message"].as_str().unwrap().starts_with("This run cannot edit the graph"));
    let place = by(graph::OP_PLACE);
    let a = json!({"class_name": "Busy"}).as_object().cloned().unwrap();
    let out: J = serde_json::from_str(&place.call(a, &ctx()).await.unwrap()).unwrap();
    assert!(
        out["message"].as_str().unwrap().contains("not on the placement whitelist"),
        "the whitelist first: {out}"
    );

    slot.bind(Some(GraphBinding::new(fake(log.clone()), "")));
    let out: J =
        serde_json::from_str(&by(graph::OP_DESCRIBE).call(Default::default(), &ctx()).await.unwrap())
            .unwrap();
    assert_eq!(
        out,
        json!({"ok": true, "op": "describe_graph", "message": "",
                           "result": {"nodes": [], "edges": [], "agent_id": ""}})
    );
    let out: J =
        serde_json::from_str(&by(graph::OP_LIST).call(Default::default(), &ctx()).await.unwrap()).unwrap();
    assert_eq!(out["message"], "Refused: no {}", "a refusal from Weave");
    let a = json!({"id": "n1", "port": "x"}).as_object().cloned().unwrap();
    let out: J = serde_json::from_str(&by(graph::OP_READ).call(a, &ctx()).await.unwrap()).unwrap();
    assert_eq!(out["message"], "Refused: the request could not reach the canvas.", "a dead transport");
    assert!(!log.lock().unwrap().contains(&"history.begin".to_string()), "no macro on a server without one");
}

#[test]
fn a_declaration_lints_and_renders() {
    let spec = json!({
        "kind": "SumSquares", "description": "a*a + b*b",
        "inputs": [{"name": "a", "datatype": "float"}, {"name": "b", "datatype": "float"}],
        "params": [{"name": "gain", "datatype": "float", "default": 1.0, "minimum": 0.0}],
        "outputs": [{"name": "y", "datatype": "float", "description": "the \"sum\""}],
        "examples": [{"inputs": {"a": 3.0, "b": 4.0}, "params": {"gain": 1.0}, "outputs": {"y": 25.0}}],
    });
    assert!(lint_spec(&spec).is_empty(), "{:?}", lint_spec(&spec));
    let lib = render_lib(&spec);
    for want in [
        "kind = \"SumSquares\"",
        "#[param(default = 1.0, min = 0.0)]",
        "    gain: f64,",
        "#[output(description = \"the \\\"sum\\\"\")]",
        "example = r#\"{\"inputs\":{\"a\":3.0,\"b\":4.0}",
        "weave_node::export!(SumSquares);",
    ] {
        assert!(lib.contains(want), "{want}\n{lib}");
    }
    assert_eq!(snake("SumSquares"), "sum_squares");

    let bad = json!({"kind": "lower", "description": "", "inputs": [{"name": "A", "datatype": "quat"}],
                     "params": [{"name": "p"}], "outputs": [],
                     "examples": [{"inputs": {"z": 1}, "outputs": {}}]});
    let errs = lint_spec(&bad).join("\n");
    for want in [
        "CamelCase",
        "description is empty",
        "snake_case",
        "datatype 'quat'",
        "needs a default",
        "at least one output",
        "no expected outputs",
        "'z', which is not declared",
    ] {
        assert!(errs.contains(want), "{want}\n{errs}");
    }
}
