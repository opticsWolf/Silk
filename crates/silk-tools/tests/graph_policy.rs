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

/// A minimal `weave-declaration-2` declaration for a kind the fake serves.
fn decl(kind: &str) -> J {
    json!({
        "format": "weave-declaration-2",
        "kind": kind,
        "module": "weave.fake",
        "language": "rust",
        "provider": "native",
        "meta": {"name": kind, "title": kind, "class": "Basic", "subclass": "Math",
                 "description": "A fake kind.", "tags": ["fake"]},
        "execution": "native",
        "ports": {
            "inputs": [],
            "outputs": [{"name": "result", "type": "float", "description": ""}],
        },
        "controls": [
            {"kind": "float", "name": "value", "role": "BIDIRECTIONAL", "datatype": "float",
             "persisted": true, "default": 1.0, "description": ""},
        ],
        "structure": {"keys": [], "dynamic": false},
        "capabilities": [],
        "examples": [],
        "availability": "available",
        "trigger": "automatic",
        "reads_as": J::Null,
    })
}

fn choices() -> J {
    json!([
        {"value": "a", "label": "A"},
        {"value": "b", "label": "B"},
    ])
}

/// A declaration with a choice control.
fn choice_decl() -> J {
    let mut d = decl("ChoiceNode");
    d["controls"] = json!([
        {"kind": "choice", "name": "op", "role": "BIDIRECTIONAL", "datatype": "string",
         "persisted": true, "default": "a", "description": "What to do.",
         "options": choices()},
        {"kind": "display", "name": "status", "role": "DISPLAY", "datatype": "str",
         "persisted": false, "default": ""},
    ]);
    d
}

/// A manual kind: evaluation leaves its action unrun.
fn manual_decl() -> J {
    let mut d = decl("ManualSave");
    d["execution"] = json!("threaded_manual");
    d["trigger"] = json!("manual");
    d["trigger_action"] = json!("btn_save");
    d["trigger_actions"] = json!(["btn_save"]);
    d["trigger_note"] = json!("evaluate leaves the action unrun; call node.press with action \"btn_save\"");
    d
}

/// A display-only kind, whose result is read from a display control.
fn display_decl() -> J {
    let mut d = decl("DisplayOnly");
    d["ports"]["outputs"] = json!([]);
    d["controls"] = json!([
        {"kind": "display", "name": "display", "role": "DISPLAY", "datatype": "str",
         "persisted": false, "default": ""},
    ]);
    d["reads_as"] = json!("control:display");
    d
}

fn unavailable_decl() -> J {
    let mut d = decl("UnavailableNode");
    d["availability"] = json!("unavailable: its plugin set is unloaded; load the set again");
    d
}

fn decl_for(kind: &str) -> Option<J> {
    match kind {
        "Constant" | "Arith" => Some(decl(kind)),
        "ChoiceNode" => Some(choice_decl()),
        "ManualSave" => Some(manual_decl()),
        "DisplayOnly" => Some(display_decl()),
        "UnavailableNode" => Some(unavailable_decl()),
        _ => None,
    }
}

/// A Weave that knows the handshake and records what it was asked.
fn fake(log: Arc<Mutex<Vec<String>>>) -> WeaveControlClient {
    let t = Transport::in_memory(move |m, p| {
        log.lock().unwrap().push(m.to_string());
        match m {
            "weave.handshake" => Ok(json!({"contract": "weave-control", "revision": "1.0",
                                           "methods": ["graph.describe", "kind.describe",
                                                       "graph.kinds", "kind.preview",
                                                       "history.begin", "history.end"]})),
            "history.begin" | "history.end" => Ok(json!({})),
            "graph.describe" => Ok(json!({"nodes": [], "wires": []})),
            "kind.describe" => {
                let kind = p["kind"].as_str().unwrap_or_default();
                match decl_for(kind) {
                    Some(d) => Ok(d),
                    None => Err(ControlError {
                        code: Some(-32000),
                        message: format!("no declaration of {kind:?} (graph.kinds)"),
                        data: None,
                    }),
                }
            }
            _ => Err(ControlError { code: None, message: "gone".into(), data: None }),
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
    assert_eq!(&floors[..7], &[Floor::ReadOnly; 7]);
    assert!(floors[7..].iter().all(|f| *f == Floor::Mutating));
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
    assert_eq!(out["ok"], true, "{out}");
    assert_eq!(out["result"]["total"], 1);
    assert_eq!(out["result"]["nodes"][0]["class_name"], "Constant");
    assert_eq!(out["result"]["nodes"][0]["outputs"][0]["datatype"], "float");
    let a = json!({"kind": "NoSuchKind"}).as_object().cloned().unwrap();
    let out: J = serde_json::from_str(&by(graph::OP_DESCRIBE_KIND).call(a, &ctx()).await.unwrap()).unwrap();
    assert_eq!(out["message"], "Refused: no declaration of \"NoSuchKind\" (graph.kinds)");
    let a = json!({"id": "n1", "port": "x"}).as_object().cloned().unwrap();
    let out: J = serde_json::from_str(&by(graph::OP_READ).call(a, &ctx()).await.unwrap()).unwrap();
    assert_eq!(out["message"], "Refused: the request could not reach the canvas.", "a dead transport");
    assert!(!log.lock().unwrap().contains(&"history.begin".to_string()), "no macro on a server without one");
}

/// A fake with nodes, choice refusal data, and recording of `(method, params)`.
fn world(log: Arc<Mutex<Vec<(String, J)>>>) -> WeaveControlClient {
    let t = Transport::in_memory(move |m, p| {
        log.lock().unwrap().push((m.to_string(), p.clone()));
        match m {
            "weave.handshake" => Ok(json!({"contract": "weave-control", "revision": "1.0",
                                           "methods": ["graph.describe", "node.describe",
                                                       "kind.describe", "kind.preview", "graph.kinds",
                                                       "graph.evaluate", "param.set",
                                                       "node.add", "history.begin", "history.end"]})),
            "history.begin" | "history.end" => Ok(json!({})),
            "graph.describe" => Ok(json!({
                "nodes": [
                    {"uid": "n1", "kind": "ChoiceNode", "title": "choice"},
                    {"uid": "m1", "kind": "ManualSave", "title": "save"},
                    {"uid": "d1", "kind": "DisplayOnly", "title": "show"},
                ],
                "wires": [],
            })),
            "node.describe" => match p["uid"].as_str().unwrap_or_default() {
                "n1" => Ok(json!({
                    "uid": "n1", "kind": "ChoiceNode", "title": "choice",
                    "inputs": [], "outputs": [{"name": "result", "datatype": "float", "connected": false}],
                    "params": [
                        {"name": "op", "role": "BIDIRECTIONAL", "value": "a", "default": "a"},
                        {"name": "value", "role": "BIDIRECTIONAL", "value": 1.0, "default": 1.0},
                    ],
                })),
                "m1" => Ok(json!({
                    "uid": "m1", "kind": "ManualSave", "title": "save",
                    "inputs": [], "outputs": [{"name": "result", "datatype": "float", "connected": false}],
                    "params": [],
                })),
                "d1" => Ok(json!({
                    "uid": "d1", "kind": "DisplayOnly", "title": "show",
                    "inputs": [], "outputs": [],
                    "params": [{"name": "display", "role": "DISPLAY", "value": "hello", "default": ""}],
                })),
                uid => {
                    Err(ControlError { code: Some(-32000), message: format!("no node {uid:?}"), data: None })
                }
            },
            "kind.describe" => {
                let kind = p["kind"].as_str().unwrap_or_default();
                match decl_for(kind) {
                    Some(d) => Ok(d),
                    None => Err(ControlError {
                        code: Some(-32000),
                        message: format!("no declaration of {kind:?} (graph.kinds)"),
                        data: None,
                    }),
                }
            }
            "kind.preview" => Ok(json!({
                "kind": p["kind"], "facts": p["facts"],
                "ports": {"inputs": [{"name": "dim_0", "type": "int"}], "outputs": []},
                "controls": [{"kind": "int", "name": "dim_0", "default": 1}],
            })),
            "graph.kinds" => Ok(json!({"kinds": [{
                "kind": "ChoiceNode", "name": "ChoiceNode", "class": "Basic", "subclass": "Math",
                "summary": "A fake kind.", "ports": {"inputs": [], "outputs": ["result:float"]},
                "execution": "native", "dynamic": false, "availability": "available",
            }], "total": 1})),
            "graph.evaluate" => Ok(json!({"errors": []})),
            "param.set" => {
                let value = &p["value"];
                if p["uid"] == "n1" && p["name"] == "op" && value != "a" && value != "b" {
                    Err(ControlError {
                        code: Some(-32001),
                        message: format!(
                            "ChoiceNode.op: {value} is not a choice value; allowed: a (A), b (B)"
                        ),
                        data: Some(json!({"control": "op", "value": value, "options": choices()})),
                    })
                } else {
                    Ok(json!({"value": value}))
                }
            }
            "node.add" => Ok(json!({"uid": "new"})),
            _ => Err(ControlError { code: None, message: "gone".into(), data: None }),
        }
    });
    WeaveControlClient::connect(t, "silk").unwrap()
}

#[tokio::test]
async fn declaration_tools_read_the_compact_index_describe_and_preview() {
    let log = Arc::new(Mutex::new(vec![]));
    let slot = GraphSlot::default();
    slot.bind(Some(GraphBinding::new(world(log.clone()), "")));
    let tools = graph_tools(Whitelist::new(["ChoiceNode"]), &slot);
    let by = |n: &str| tools.iter().find(|t| t.name() == n).unwrap().clone();
    let call = |name: &'static str, a: J| {
        let t = by(name);
        async move {
            let args = a.as_object().cloned().unwrap_or_default();
            let out: J = serde_json::from_str(&t.call(args, &ctx()).await.unwrap()).unwrap();
            out
        }
    };

    let found =
        call(graph::OP_FIND, json!({"query": "choice", "class": "Basic", "only": ["ChoiceNode"]})).await;
    assert_eq!(found["ok"], true, "{found}");
    assert_eq!(found["result"]["kinds"][0]["kind"], "ChoiceNode");
    assert_eq!(found["result"]["kinds"][0]["ports"]["outputs"], json!(["result:float"]));
    let sent = log.lock().unwrap().iter().find(|(m, _)| m == "graph.kinds").unwrap().1.clone();
    assert_eq!(sent, json!({"query": "choice", "class": "Basic", "only": ["ChoiceNode"]}));

    let described = call(graph::OP_DESCRIBE_KIND, json!({"kind": "ChoiceNode"})).await;
    assert_eq!(described["ok"], true, "{described}");
    assert_eq!(described["result"]["ports"]["outputs"][0]["type"], "float");
    assert_eq!(described["result"]["controls"][0]["options"][0]["value"], "a");
    let described_again = call(graph::OP_DESCRIBE_KIND, json!({"kind": "ChoiceNode"})).await;
    assert_eq!(described_again["result"], described["result"]);
    let describes = log.lock().unwrap().iter().filter(|(m, _)| m == "kind.describe").count();
    assert_eq!(describes, 1, "kind.describe is cached per kind");

    let preview = call(graph::OP_PREVIEW_KIND, json!({"kind": "ChoiceNode", "facts": {"dims": 2}})).await;
    assert_eq!(preview["ok"], true, "{preview}");
    assert_eq!(preview["result"]["facts"]["dims"], 2);
    assert_eq!(preview["result"]["ports"]["inputs"][0]["name"], "dim_0");
}

#[tokio::test]
async fn settings_show_choice_options_and_manual_actions() {
    let log = Arc::new(Mutex::new(vec![]));
    let slot = GraphSlot::default();
    slot.bind(Some(GraphBinding::new(world(log), "")));
    let tools = graph_tools(Whitelist::new(["ChoiceNode"]), &slot);
    let by = |n: &str| tools.iter().find(|t| t.name() == n).unwrap().clone();

    let settings: J = serde_json::from_str(
        &by(graph::OP_SETTINGS)
            .call(json!({"id": "n1"}).as_object().cloned().unwrap(), &ctx())
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(settings["ok"], true, "{settings}");
    let rows = settings["result"]["settings"].as_array().unwrap();
    let op = rows.iter().find(|r| r["name"] == "op").unwrap();
    assert_eq!(op["kind"], "choice");
    assert_eq!(op["options"], choices());
    assert_eq!(op["settable"], true);

    let manual: J = serde_json::from_str(
        &by(graph::OP_SETTINGS)
            .call(json!({"id": "m1"}).as_object().cloned().unwrap(), &ctx())
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(manual["ok"], true, "{manual}");
    assert_eq!(manual["result"]["trigger"], "manual");
    assert_eq!(manual["result"]["trigger_action"], "btn_save");
    assert_eq!(manual["result"]["trigger_actions"], json!(["btn_save"]));
    assert!(manual["result"]["trigger_note"].as_str().unwrap().contains("node.press"));
}

#[tokio::test]
async fn an_unknown_choice_value_returns_the_allowed_options() {
    let log = Arc::new(Mutex::new(vec![]));
    let slot = GraphSlot::default();
    let binding = GraphBinding::new(world(log), "");
    binding.scope.lock().unwrap().placed("n1");
    slot.bind(Some(binding));
    let tools = graph_tools(Whitelist::new(["ChoiceNode"]), &slot);
    let t = tools.iter().find(|t| t.name() == graph::OP_SET_VALUE).unwrap().clone();
    let args = json!({"id": "n1", "port": "op", "value": "c"}).as_object().cloned().unwrap();
    let out: J = serde_json::from_str(&t.call(args, &ctx()).await.unwrap()).unwrap();
    assert_eq!(out["ok"], false, "{out}");
    assert!(out["message"].as_str().unwrap().contains("not a choice value"), "{out}");
    assert_eq!(out["result"]["control"], "op");
    assert_eq!(out["result"]["value"], "c");
    assert_eq!(out["result"]["options"], choices());
}

#[tokio::test]
async fn place_refuses_an_unavailable_kind() {
    let log = Arc::new(Mutex::new(vec![]));
    let slot = GraphSlot::default();
    slot.bind(Some(GraphBinding::new(world(log.clone()), "")));
    let tools = graph_tools(Whitelist::new(["UnavailableNode"]), &slot);
    let t = tools.iter().find(|t| t.name() == graph::OP_PLACE).unwrap().clone();
    let args = json!({"class_name": "UnavailableNode"}).as_object().cloned().unwrap();
    let out: J = serde_json::from_str(&t.call(args, &ctx()).await.unwrap()).unwrap();
    assert_eq!(out["ok"], false, "{out}");
    assert!(out["message"].as_str().unwrap().contains("cannot be placed"), "{out}");
    assert!(out["message"].as_str().unwrap().contains("unavailable"), "{out}");
    assert!(!log.lock().unwrap().iter().any(|(m, _)| m == "node.add"), "nothing was placed");
}

#[tokio::test]
async fn read_output_on_a_display_kind_names_the_display_control() {
    let log = Arc::new(Mutex::new(vec![]));
    let slot = GraphSlot::default();
    slot.bind(Some(GraphBinding::new(world(log), "")));
    let tools = graph_tools(Whitelist::new(["DisplayOnly"]), &slot);
    let t = tools.iter().find(|t| t.name() == graph::OP_READ).unwrap().clone();
    let args = json!({"id": "d1", "port": "display"}).as_object().cloned().unwrap();
    let out: J = serde_json::from_str(&t.call(args, &ctx()).await.unwrap()).unwrap();
    assert_eq!(out["ok"], false, "{out}");
    let message = out["message"].as_str().unwrap();
    assert!(message.contains("display control 'display'"), "{message}");
    assert!(message.contains("list_node_settings"), "{message}");
}

#[tokio::test]
async fn evaluate_reports_manual_kinds_and_their_action() {
    let log = Arc::new(Mutex::new(vec![]));
    let slot = GraphSlot::default();
    slot.bind(Some(GraphBinding::new(world(log), "")));
    let tools = graph_tools(Whitelist::new(["ManualSave"]), &slot);
    let t = tools.iter().find(|t| t.name() == graph::OP_EVALUATE).unwrap().clone();
    let out: J = serde_json::from_str(&t.call(Default::default(), &ctx()).await.unwrap()).unwrap();
    assert_eq!(out["ok"], true, "{out}");
    assert_eq!(out["result"]["errors"], json!([]));
    let manual = out["result"]["manual"].as_array().unwrap();
    let row = manual.iter().find(|r| r["id"] == "m1").expect("the manual node is reported");
    assert_eq!(row["kind"], "ManualSave");
    assert_eq!(row["trigger_action"], "btn_save");
    assert!(row["trigger_note"].as_str().unwrap().contains("node.press"));
    assert!(
        manual.iter().all(|r| r["id"] != "n1" && r["id"] != "d1"),
        "automatic kinds are not listed as manual"
    );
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
