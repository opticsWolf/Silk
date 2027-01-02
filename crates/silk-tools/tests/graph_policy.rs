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
    assert!(check_access(graph::OP_PRESS, "n1", "configure").is_none());
    let r = check_access(graph::OP_PRESS, "n1", "connect").unwrap();
    assert!(
        r.reason.starts_with(
            "You may not press its actions: node 'n1' gives you 'connect' access and this needs 'configure'."
        ),
        "{}",
        r.reason
    );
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
        decisions: Default::default(),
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

fn destructive_decl() -> J {
    let mut d = decl("DangerNode");
    d["effects"] = json!({
        "reads": [],
        "writes": ["fs"],
        "destructive": true,
        "net": false,
        "gpu": false,
        "deterministic": false,
        "cost": "expensive"
    });
    d
}

fn decl_for(kind: &str) -> Option<J> {
    match kind {
        "Constant" | "Arith" => Some(decl(kind)),
        "ChoiceNode" => Some(choice_decl()),
        "ManualSave" => Some(manual_decl()),
        "DisplayOnly" => Some(display_decl()),
        "UnavailableNode" => Some(unavailable_decl()),
        "DangerNode" => Some(destructive_decl()),
        _ => None,
    }
}

/// One compact `graph.kinds` index row for a kind the fake serves.
fn index_row(kind: &str) -> Option<J> {
    let decl = decl_for(kind)?;
    let meta = &decl["meta"];
    let ports = |side: &str| -> Vec<String> {
        decl["ports"][side]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|p| Some(format!("{}:{}", p["name"].as_str()?, p["type"].as_str()?)))
            .collect()
    };
    Some(json!({
        "kind": kind,
        "name": meta["name"],
        "class": meta["class"],
        "subclass": meta["subclass"],
        "summary": meta["description"],
        "ports": {"inputs": ports("inputs"), "outputs": ports("outputs")},
        "execution": decl["execution"],
        "dynamic": false,
        "availability": decl["availability"],
    }))
}

/// A Weave that knows the handshake and records what it was asked.
fn fake(log: Arc<Mutex<Vec<String>>>) -> WeaveControlClient {
    let t = Transport::in_memory(move |m, p| {
        log.lock().unwrap().push(m.to_string());
        match m {
            "weave.handshake" => Ok(json!({"contract": "weave-control", "revision": "1.1",
                                           "methods": ["graph.describe", "kind.describe",
                                                       "graph.kinds", "kind.preview",
                                                       "history.begin", "history.end"]})),
            "history.begin" | "history.end" => Ok(json!({})),
            "graph.describe" => Ok(json!({"nodes": [], "wires": []})),
            "graph.kinds" => {
                let only: Vec<&str> =
                    p["only"].as_array().into_iter().flatten().filter_map(J::as_str).collect();
                let kinds: Vec<J> = only.iter().filter_map(|kind| index_row(kind)).collect();
                Ok(json!({"kinds": kinds, "total": kinds.len()}))
            }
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
    assert_eq!(
        log.lock().unwrap().iter().filter(|m| m.as_str() == "graph.kinds").count(),
        1,
        "list_placeable_nodes uses one graph.kinds call"
    );
    assert!(
        !log.lock().unwrap().iter().any(|m| m == "kind.describe"),
        "and does not describe each kind separately"
    );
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
    world_with(log, false)
}

fn world_with(log: Arc<Mutex<Vec<(String, J)>>>, danger: bool) -> WeaveControlClient {
    let t = Transport::in_memory(move |m, p| {
        log.lock().unwrap().push((m.to_string(), p.clone()));
        match m {
            "weave.handshake" => Ok(json!({"contract": "weave-control", "revision": "1.1",
                                           "methods": ["graph.describe", "node.describe",
                                                       "kind.describe", "kind.preview", "graph.kinds",
                                                       "graph.evaluate", "param.set", "node.press",
                                                       "node.add", "history.begin", "history.end"]})),
            "history.begin" | "history.end" => Ok(json!({})),
            "graph.describe" => {
                let mut nodes = vec![
                    json!({"uid": "n1", "kind": "ChoiceNode", "title": "choice"}),
                    json!({"uid": "m1", "kind": "ManualSave", "title": "save"}),
                    json!({"uid": "d1", "kind": "DisplayOnly", "title": "show"}),
                    json!({"uid": "w1", "kind": "silk.workspace", "title": "workspace"}),
                ];
                if danger {
                    nodes.push(json!({"uid": "x1", "kind": "DangerNode", "title": "danger"}));
                }
                Ok(json!({
                    "nodes": nodes,
                    "wires": [["m1", "result", "n1", "in"]],
                }))
            }
            "node.describe" => match p["uid"].as_str().unwrap_or_default() {
                "n1" => Ok(json!({
                    "uid": "n1", "kind": "ChoiceNode", "title": "choice",
                    "inputs": [], "outputs": [{"name": "result", "datatype": "float", "connected": false}],
                    "params": [
                        {"name": "op", "role": "BIDIRECTIONAL", "value": "a", "default": "a"},
                        {"name": "value", "role": "BIDIRECTIONAL", "value": 1.0, "default": 1.0},
                    ],
                    "controls": [
                        {"kind": "choice", "name": "op", "description": "Dynamic description."},
                        {"kind": "float", "name": "value", "description": "Dynamic value."}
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
                "x1" => Ok(json!({
                    "uid": "x1", "kind": "DangerNode", "title": "danger",
                    "inputs": [], "outputs": [{"name": "result", "datatype": "float", "connected": false}],
                    "params": [],
                })),
                "w1" => Ok(json!({
                    "uid": "w1", "kind": "silk.workspace", "title": "workspace",
                    "inputs": [], "outputs": [],
                    "params": [],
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
            "node.cached" | "node.request" => Ok(json!({"value": 1.0, "state": "ready"})),
            "node.press" => Ok(json!({"recorded": true})),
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

    let paged = call(graph::OP_FIND, json!({"limit": 5, "offset": 2})).await;
    assert_eq!(paged["ok"], true, "{paged}");
    let sent = log.lock().unwrap().iter().rev().find(|(m, _)| m == "graph.kinds").unwrap().1.clone();
    assert_eq!(sent, json!({"limit": 5, "offset": 2}), "query is optional; limit/offset pass through");

    let find_schema = by(graph::OP_FIND).parameters();
    assert_eq!(find_schema["properties"]["detail"]["enum"], json!(["index", "full"]));
    let full = call(graph::OP_FIND, json!({"query": "choice", "detail": "full"})).await;
    assert_eq!(full["ok"], true, "{full}");
    let sent = log.lock().unwrap().iter().rev().find(|(m, _)| m == "graph.kinds").unwrap().1.clone();
    assert_eq!(sent, json!({"query": "choice", "detail": "full"}), "detail passes through to graph.kinds");

    let index = call(graph::OP_FIND, json!({"detail": "index"})).await;
    assert_eq!(index["ok"], true, "{index}");
    let sent = log.lock().unwrap().iter().rev().find(|(m, _)| m == "graph.kinds").unwrap().1.clone();
    assert_eq!(sent, json!({"detail": "index"}));

    // find_kinds is discovery across all Weave kinds, not narrowed by the placement whitelist.
    let empty_whitelist_find =
        graph_tools(Whitelist::default(), &slot).into_iter().find(|t| t.name() == graph::OP_FIND).unwrap();
    let discovered: J = serde_json::from_str(
        &empty_whitelist_find
            .call(json!({"query": "choice"}).as_object().cloned().unwrap(), &ctx())
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(discovered["ok"], true, "{discovered}");
    let sent = log.lock().unwrap().iter().rev().find(|(m, _)| m == "graph.kinds").unwrap().1.clone();
    assert_eq!(sent, json!({"query": "choice"}), "whitelist does not inject only into find_kinds");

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
    assert_eq!(op["options"], choices(), "fields the node's controls did not override stay declared");
    assert_eq!(op["description"], "Dynamic description.", "dynamic controls win field-wise");
    assert_eq!(op["settable"], true);
    let value = rows.iter().find(|r| r["name"] == "value").unwrap();
    assert_eq!(value["description"], "Dynamic value.");
    assert_eq!(value["kind"], "float");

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

#[tokio::test]
async fn evaluate_refuses_destructive_or_writing_nodes_and_read_cannot_bypass_it() {
    let log = Arc::new(Mutex::new(vec![]));
    let slot = GraphSlot::default();
    slot.bind(Some(GraphBinding::new(world_with(log.clone(), true), "")));
    let tools = graph_tools(Whitelist::new(["DangerNode"]), &slot);
    let by = |n: &str| tools.iter().find(|t| t.name() == n).unwrap().clone();

    let eval: J =
        serde_json::from_str(&by(graph::OP_EVALUATE).call(Default::default(), &ctx()).await.unwrap())
            .unwrap();
    assert_eq!(eval["ok"], false, "{eval}");
    let message = eval["message"].as_str().unwrap();
    assert!(message.contains("x1") && message.contains("DangerNode"), "{message}");
    assert!(message.contains("destructive") && message.contains("fs"), "{message}");
    assert_eq!(eval["result"]["needs_approval"][0]["id"], "x1");
    assert!(
        !log.lock().unwrap().iter().any(|(m, _)| m == "graph.evaluate"),
        "the risky nodes were never evaluated"
    );

    let read: J = serde_json::from_str(
        &by(graph::OP_READ)
            .call(json!({"id": "x1", "port": "result"}).as_object().cloned().unwrap(), &ctx())
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(read["ok"], false, "{read}");
    assert!(read["message"].as_str().unwrap().contains("DangerNode"), "{read}");
    assert!(
        !log.lock().unwrap().iter().any(|(m, _)| m == "node.request"),
        "reading did not evaluate the risky node"
    );
    let cached: J = serde_json::from_str(
        &by(graph::OP_READ)
            .call(
                json!({"id": "x1", "port": "result", "evaluate": false}).as_object().cloned().unwrap(),
                &ctx(),
            )
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(cached["ok"], true, "evaluate=false reads what is already there: {cached}");

    let eval_approved: J = serde_json::from_str(
        &by(graph::OP_EVALUATE)
            .call(json!({"approved": true}).as_object().cloned().unwrap(), &ctx())
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(eval_approved["ok"], true, "approved evaluate proceeds: {eval_approved}");
    assert!(
        log.lock().unwrap().iter().any(|(m, _)| m == "graph.evaluate"),
        "approved evaluate reached Weave"
    );

    let read_approved: J = serde_json::from_str(
        &by(graph::OP_READ)
            .call(
                json!({"id": "x1", "port": "result", "approved": true}).as_object().cloned().unwrap(),
                &ctx(),
            )
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(read_approved["ok"], true, "approved read proceeds: {read_approved}");
    assert!(
        log.lock().unwrap().iter().any(|(m, _)| m == "node.request"),
        "approved read evaluated the risky node"
    );
}

#[tokio::test]
async fn evaluate_does_not_list_an_excluded_manual_node_even_when_it_feeds_a_root() {
    let log = Arc::new(Mutex::new(vec![]));
    let slot = GraphSlot::default();
    slot.bind(Some(GraphBinding::new(world(log.clone()), "m1")));
    let tools = graph_tools(Whitelist::new(["ChoiceNode"]), &slot);
    let t = tools.iter().find(|t| t.name() == graph::OP_EVALUATE).unwrap().clone();
    let out: J = serde_json::from_str(
        &t.call(json!({"ids": ["n1"]}).as_object().cloned().unwrap(), &ctx()).await.unwrap(),
    )
    .unwrap();
    assert_eq!(out["ok"], true, "{out}");
    assert!(
        out["result"]
            .get("manual")
            .is_none_or(|manual| manual.as_array().is_some_and(|rows| rows.is_empty())),
        "the protected upstream manual node was excluded: {out}"
    );
}

#[tokio::test]
async fn pressing_a_node_action_guards_the_agent_path() {
    let log = Arc::new(Mutex::new(vec![]));
    let slot = GraphSlot::default();
    let binding = GraphBinding::new(world(log.clone()), "");
    binding.scope.lock().unwrap().placed("m1");
    slot.bind(Some(binding));
    let tools = graph_tools(Whitelist::new(["ManualSave"]), &slot);
    assert_eq!(tools.iter().find(|t| t.name() == graph::OP_PRESS).unwrap().floor(), Floor::Mutating);
    let press = tools.iter().find(|t| t.name() == graph::OP_PRESS).unwrap().clone();
    let out: J = serde_json::from_str(
        &press
            .call(json!({"uid": "m1", "action": "btn_save"}).as_object().cloned().unwrap(), &ctx())
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(out["ok"], true, "{out}");
    assert_eq!(out["result"]["recorded"], true);
    let sent = log.lock().unwrap().iter().rev().find(|(m, _)| m == "node.press").unwrap().1.clone();
    assert_eq!(sent, json!({"uid": "m1", "action": "btn_save"}));

    let calls = log.lock().unwrap().iter().filter(|(m, _)| m == "node.press").count();
    let no_access_slot = GraphSlot::default();
    no_access_slot.bind(Some(GraphBinding::new(world(log.clone()), "")));
    let no_access = graph_tools(Whitelist::new(["ManualSave"]), &no_access_slot)
        .into_iter()
        .find(|t| t.name() == graph::OP_PRESS)
        .unwrap();
    let denied: J = serde_json::from_str(
        &no_access
            .call(json!({"uid": "m1", "action": "btn_save"}).as_object().cloned().unwrap(), &ctx())
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(denied["ok"], false, "{denied}");
    assert!(denied["message"].as_str().unwrap().contains("gives you 'none' access"), "{denied}");
    assert_eq!(
        log.lock().unwrap().iter().filter(|(m, _)| m == "node.press").count(),
        calls,
        "a node with access 'none' cannot be pressed"
    );

    let guarded_slot = GraphSlot::default();
    let guarded_binding = GraphBinding::new(world(log.clone()), "m1");
    guarded_binding.scope.lock().unwrap().placed("m1");
    guarded_slot.bind(Some(guarded_binding));
    let guarded = graph_tools(Whitelist::new(["ManualSave"]), &guarded_slot)
        .into_iter()
        .find(|t| t.name() == graph::OP_PRESS)
        .unwrap();
    let refused: J = serde_json::from_str(
        &guarded
            .call(json!({"uid": "m1", "action": "btn_save"}).as_object().cloned().unwrap(), &ctx())
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(refused["ok"], false, "{refused}");
    assert!(refused["message"].as_str().unwrap().contains("this agent"), "{refused}");
    assert_eq!(
        log.lock().unwrap().iter().filter(|(m, _)| m == "node.press").count(),
        calls,
        "the guarded press never reached Weave"
    );
}

#[tokio::test]
async fn force_remove_is_only_for_the_person_at_the_window() {
    let log = Arc::new(Mutex::new(vec![]));
    let slot = GraphSlot::default();
    let binding = GraphBinding::new(world(log.clone()), "");
    binding.scope.lock().unwrap().placed("w1");
    slot.bind(Some(binding));
    let press = graph_tools(Whitelist::new(["silk.workspace"]), &slot)
        .into_iter()
        .find(|t| t.name() == graph::OP_PRESS)
        .unwrap();
    for args in [
        json!({"uid": "w1", "action": "btn_force_remove"}),
        json!({"uid": "w1", "action": "btn_force_remove", "approved": true}),
    ] {
        let out: J =
            serde_json::from_str(&press.call(args.as_object().cloned().unwrap(), &ctx()).await.unwrap())
                .unwrap();
        assert_eq!(out["ok"], false, "{out}");
        let message = out["message"].as_str().unwrap();
        assert!(message.contains("Only the person at the window"), "{message}");
        assert!(message.contains("Force remove"), "{message}");
    }
    assert!(
        !log.lock().unwrap().iter().any(|(m, _)| m == "node.press"),
        "no agent press reached Weave, approved or not"
    );
}

#[tokio::test]
async fn pressing_a_destructive_node_requires_approval_and_access() {
    let log = Arc::new(Mutex::new(vec![]));
    let slot = GraphSlot::default();
    let binding = GraphBinding::new(world_with(log.clone(), true), "");
    binding.scope.lock().unwrap().placed("x1");
    slot.bind(Some(binding));
    let press = graph_tools(Whitelist::new(["DangerNode"]), &slot)
        .into_iter()
        .find(|t| t.name() == graph::OP_PRESS)
        .unwrap();

    let refused: J = serde_json::from_str(
        &press
            .call(json!({"uid": "x1", "action": "btn_delete"}).as_object().cloned().unwrap(), &ctx())
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(refused["ok"], false, "{refused}");
    assert_eq!(refused["result"]["needs_approval"][0]["id"], "x1");
    assert!(
        refused["message"].as_str().unwrap().contains("approved=true"),
        "refusal tells how to retry once approved: {refused}"
    );
    assert!(
        !log.lock().unwrap().iter().any(|(m, _)| m == "node.press"),
        "the unapproved press never reached Weave"
    );

    let approved: J = serde_json::from_str(
        &press
            .call(
                json!({"uid": "x1", "action": "btn_delete", "approved": true}).as_object().cloned().unwrap(),
                &ctx(),
            )
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(approved["ok"], true, "{approved}");
    assert_eq!(approved["result"]["recorded"], true);
    let sent = log.lock().unwrap().iter().rev().find(|(m, _)| m == "node.press").unwrap().1.clone();
    assert_eq!(sent, json!({"uid": "x1", "action": "btn_delete"}));

    let no_access_slot = GraphSlot::default();
    no_access_slot.bind(Some(GraphBinding::new(world_with(log.clone(), true), "")));
    let no_access = graph_tools(Whitelist::new(["DangerNode"]), &no_access_slot)
        .into_iter()
        .find(|t| t.name() == graph::OP_PRESS)
        .unwrap();
    let denied: J = serde_json::from_str(
        &no_access
            .call(
                json!({"uid": "x1", "action": "btn_delete", "approved": true}).as_object().cloned().unwrap(),
                &ctx(),
            )
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(denied["ok"], false, "approval never overrides access control: {denied}");
    assert!(denied["message"].as_str().unwrap().contains("gives you 'none' access"), "{denied}");
    assert_eq!(
        log.lock().unwrap().iter().filter(|(m, _)| m == "node.press").count(),
        1,
        "denied press did not reach Weave"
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
