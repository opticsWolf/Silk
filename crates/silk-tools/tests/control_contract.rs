// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The M-S4 gate: Silk's tools against a real `weave-control` session
//! (`weave-dev serve --headless`, a child on stdio).
//!
//! * an agent builds, configures, wires, evaluates and reads a graph, and
//!   each edit is one undo step;
//! * the rules hold against that Weave: whitelist, access, the agent's own
//!   path, strict values;
//! * the suite tools list, refuse and load plugin sets;
//! * node-dev runs end to end: declare, scaffold, write, build to WASM,
//!   prove, hot-load, place the new kind, bench and promote.
//!
//! `weave-dev` is `$WEAVE_DEV`, else Weave's debug build next door; without
//! it the tests say so and pass. The node-dev test also needs the
//! wasm32-wasip2 target.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{json, Map, Value as J};
use silk_core::{Floor, RunControl, Tool, ToolCtx};
use silk_sandbox::PinStore;
use silk_tools::graph::{
    OP_CONNECT, OP_DESCRIBE, OP_EVALUATE, OP_LIST, OP_PLACE, OP_READ, OP_REMOVE, OP_SETTINGS, OP_SET_VALUE,
};
use silk_tools::weave::weave_dev_serve;
use silk_tools::{
    graph_tools, node_dev_tools, suite_tools, GraphBinding, GraphSlot, NodeDevEnv, SuiteEnv,
    WeaveControlClient, Whitelist,
};

fn weave_rust() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../../rust")
}

fn weave_dev() -> Option<PathBuf> {
    let p = std::env::var_os("WEAVE_DEV").map(PathBuf::from).unwrap_or_else(|| {
        weave_rust().join("target/debug").join(if cfg!(windows) { "weave-dev.exe" } else { "weave-dev" })
    });
    if p.is_file() {
        Some(p)
    } else {
        eprintln!("skipped: no weave-dev at {} (set WEAVE_DEV)", p.display());
        None
    }
}

struct Session {
    tmp: tempfile::TempDir,
    weave_dev: PathBuf,
    client: WeaveControlClient,
}

/// A headless Weave with no sets, its project in a temp directory.
fn session() -> Option<Session> {
    let weave_dev = weave_dev()?;
    let tmp = tempfile::tempdir().unwrap();
    let empty = tmp.path().join("no-sets");
    fs::create_dir_all(&empty).unwrap();
    let project = tmp.path().join("project");
    fs::create_dir_all(&project).unwrap();
    let t = weave_dev_serve(&weave_dev, &[&empty], Some(&project)).unwrap();
    let client = WeaveControlClient::connect(t, "silk-test").unwrap();
    assert_eq!(client.info().revision, "1.0");
    Some(Session { tmp, weave_dev, client })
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

struct Tools(Vec<Arc<dyn Tool>>);

impl Tools {
    fn get(&self, name: &str) -> &Arc<dyn Tool> {
        self.0.iter().find(|t| t.name() == name).unwrap_or_else(|| panic!("no tool {name}"))
    }
    async fn call(&self, name: &str, args: J) -> J {
        let a: Map<String, J> = args.as_object().cloned().unwrap_or_default();
        let text = self.get(name).call(a, &ctx()).await.unwrap();
        serde_json::from_str(&text).unwrap_or_else(|_| panic!("{name}: not JSON: {text}"))
    }
    /// A call that must succeed: its `result`.
    async fn ok(&self, name: &str, args: J) -> J {
        let out = self.call(name, args).await;
        assert_eq!(out["ok"], true, "{name}: {out}");
        out["result"].clone()
    }
}

const ARITH: &str = "PythonArithmeticNode";

#[tokio::test(flavor = "multi_thread")]
async fn an_agent_builds_evaluates_and_reads_a_graph() {
    let Some(s) = session() else { return };
    let slot = GraphSlot::default();
    slot.bind(Some(GraphBinding::new(s.client.clone(), "")));
    let t = Tools(graph_tools(Whitelist::new([ARITH, "Constant"]), &slot));

    let listed = t.ok(OP_LIST, json!({})).await;
    assert_eq!(listed["total"], 2);
    let arith = listed["nodes"].as_array().unwrap().iter().find(|n| n["class_name"] == ARITH).unwrap();
    assert_eq!(arith["display_name"], "Float Arithmetic");
    assert_eq!(arith["category"], "Basic/Math");
    assert_eq!(arith["inputs"][1], json!({"name": "B", "datatype": "float", "description": ""}));

    let n1 = t.ok(OP_PLACE, json!({"class_name": ARITH, "x": 0, "y": 0, "title": "first"})).await;
    let n1 = n1["id"].as_str().unwrap().to_string();
    let n2 = t.ok(OP_PLACE, json!({"class_name": ARITH, "x": 300, "y": 0})).await["id"]
        .as_str()
        .unwrap()
        .to_string();

    let settings = t.ok(OP_SETTINGS, json!({"id": n1})).await;
    assert_eq!(settings["title"], "first");
    let rows = settings["settings"].as_array().unwrap();
    let row = |n: &str| {
        rows.iter().find(|r| r["name"] == n).unwrap_or_else(|| panic!("no row {n}: {rows:?}")).clone()
    };
    assert_eq!(row("B")["settable"], true, "{:?}", row("B"));
    assert_eq!(row("op")["settable"], true, "an arithmetic node grants no authority: {:?}", row("op"));
    assert_eq!(row("status")["settable"], false);

    let set = t.ok(OP_SET_VALUE, json!({"id": n1, "port": "B", "value": 4})).await;
    assert_eq!(set["value"], 4.0);
    assert_eq!(set["previous"], 1.0);
    let bad = t.call(OP_SET_VALUE, json!({"id": n1, "port": "B", "value": "lots"})).await;
    assert_eq!(bad["ok"], false);
    assert!(bad["message"].as_str().unwrap().contains("could not convert string to float"), "{bad}");

    // A source the user placed: the agent may wire from its outputs.
    let c = s
        .client
        .call_blocking("node.add", json!({"kind": "BusyWork", "params": {"x": 3.0, "iterations": 0}}));
    let c = c.unwrap()["uid"].as_str().unwrap().to_string();
    t.ok(OP_CONNECT, json!({"src_id": c, "src_port": "result", "dst_id": n1, "dst_port": "A"})).await;
    t.ok(OP_CONNECT, json!({"src_id": n1, "src_port": "result", "dst_id": n2, "dst_port": "A"})).await;
    let taken =
        t.call(OP_CONNECT, json!({"src_id": n1, "src_port": "result", "dst_id": n2, "dst_port": "A"})).await;
    assert!(taken["message"].as_str().unwrap().contains("already connected"), "{taken}");
    let wired = t.call(OP_SET_VALUE, json!({"id": n2, "port": "B", "value": 2})).await;
    assert_eq!(wired["ok"], true, "B is still free on n2: {wired}");

    let ev = t.ok(OP_EVALUATE, json!({})).await;
    assert_eq!(ev["errors"], json!([]), "{ev}");
    let src = t.ok(OP_READ, json!({"id": c, "port": "result"})).await["value"].as_f64().unwrap();
    let read = t.ok(OP_READ, json!({"id": n2, "port": "result"})).await;
    assert_eq!(read["value"].as_f64(), Some(src + 4.0 + 2.0), "(src + 4) + 2: {read}");

    let g = t.ok(OP_DESCRIBE, json!({})).await;
    let mut edges = g["edges"].as_array().unwrap().clone();
    edges.sort_by_key(|e| e[3].to_string() + &e[2].to_string());
    assert_eq!(g["edges"].as_array().unwrap().len(), 2);
    assert!(edges.contains(&json!([n1, "result", n2, "A"])), "{edges:?}");
    let a_in = &g["nodes"].as_array().unwrap().iter().find(|n| n["id"] == n2.as_str()).unwrap()["inputs"][0];
    assert_eq!(a_in["connected"], true);

    // Each edit was one undo step: undo the last set and then the wire.
    s.client.call_blocking("history.undo", json!({})).unwrap();
    assert_eq!(
        t.ok(OP_SETTINGS, json!({"id": n2})).await["settings"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["name"] == "B")
            .unwrap()["value"],
        1.0
    );
    s.client.call_blocking("history.undo", json!({})).unwrap();
    assert_eq!(
        t.ok(OP_DESCRIBE, json!({})).await["edges"].as_array().unwrap().len(),
        1,
        "only the last wire undone"
    );

    let removed = t.ok(OP_REMOVE, json!({"id": n2})).await;
    assert_eq!(removed["id"], n2.as_str());
    assert_eq!(t.ok(OP_DESCRIBE, json!({})).await["nodes"].as_array().unwrap().len(), 2);
    let theirs = t.call(OP_REMOVE, json!({"id": c})).await;
    assert!(theirs["message"].as_str().unwrap().contains("'none' access"), "{theirs}");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_rules_hold_against_a_real_weave() {
    let Some(s) = session() else { return };
    let user = s.client.call_blocking("node.add", json!({"kind": ARITH})).unwrap()["uid"]
        .as_str()
        .unwrap()
        .to_string();
    let src = s.client.call_blocking("node.add", json!({"kind": ARITH})).unwrap()["uid"]
        .as_str()
        .unwrap()
        .to_string();
    let agent = s.client.call_blocking("node.add", json!({"kind": ARITH})).unwrap()["uid"]
        .as_str()
        .unwrap()
        .to_string();
    s.client
        .call_blocking("wire.connect", json!({"src": src, "output": "result", "dst": agent, "input": "A"}))
        .unwrap();
    let slot = GraphSlot::default();
    slot.bind(Some(GraphBinding::new(s.client.clone(), &agent)));
    let t = Tools(graph_tools(Whitelist::new([ARITH]), &slot));

    let no = t.call(OP_PLACE, json!({"class_name": "BusyWork"})).await;
    assert_eq!(no["message"], "'BusyWork' is not on the placement whitelist. Allowed: PythonArithmeticNode.");
    let empty = Tools(graph_tools(Whitelist::default(), &slot));
    assert!(empty.get(OP_PLACE).description().contains("NOTE: no node classes are whitelisted"));

    // A node the user placed is nobody's.
    let set = t.call(OP_SET_VALUE, json!({"id": user, "port": "B", "value": 3})).await;
    assert!(
        set["message"]
            .as_str()
            .unwrap()
            .starts_with(&format!("You may not change its settings: node '{user}' gives you 'none'")),
        "{set}"
    );
    let rm = t.call(OP_REMOVE, json!({"id": user})).await;
    assert!(rm["message"].as_str().unwrap().contains("this needs 'full'"), "{rm}");
    // Wiring from its outputs is fine, into an own node.
    let mine = t.ok(OP_PLACE, json!({"class_name": ARITH})).await["id"].as_str().unwrap().to_string();
    t.ok(OP_CONNECT, json!({"src_id": user, "src_port": "result", "dst_id": mine, "dst_port": "A"})).await;

    // The agent's own path: itself and what feeds it.
    for target in [&agent, &src] {
        let r = t
            .call(
                OP_CONNECT,
                json!({"src_id": mine, "src_port": "result", "dst_id": target, "dst_port": "B"}),
            )
            .await;
        assert!(r["message"].as_str().unwrap().starts_with(&format!("Refused: '{target}' is")), "{r}");
    }
    let ev = t.call(OP_EVALUATE, json!({"ids": [src]})).await;
    assert!(ev["message"].as_str().unwrap().contains("a node upstream of this agent"), "{ev}");
    let all = t.ok(OP_EVALUATE, json!({})).await;
    let evaluated: Vec<&str> = all["evaluated"].as_array().unwrap().iter().filter_map(J::as_str).collect();
    assert!(
        evaluated.contains(&mine.as_str())
            && !evaluated.contains(&agent.as_str())
            && !evaluated.contains(&src.as_str())
    );

    // Weave's own refusals come back as results.
    let gone = t.call(OP_SETTINGS, json!({"id": "nope"})).await;
    assert_eq!(gone["message"], "no node with id 'nope' in the graph");
    let port = t.call(OP_READ, json!({"id": mine, "port": "nope"})).await;
    assert!(port["message"].as_str().unwrap().contains("(its outputs: result)"), "{port}");

    slot.bind(None);
    assert!(t.call(OP_DESCRIBE, json!({})).await["message"]
        .as_str()
        .unwrap()
        .starts_with("This run cannot edit"));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_suite_tools_list_and_refuse() {
    let Some(s) = session() else { return };
    let root = s.tmp.path().join("plugins");
    fs::create_dir_all(root.join("half")).unwrap();
    let slot = GraphSlot::default();
    let env = SuiteEnv::new(vec![root.clone()], PinStore::in_dir(&s.tmp.path().join("pins")));
    let t = Tools(suite_tools(env.clone(), &slot));
    assert_eq!(t.get("load_suite").floor(), Floor::Load);
    assert_eq!(t.get("reload_suite").floor(), Floor::Load);
    assert!(t.call("list_suites", json!({})).await["message"]
        .as_str()
        .unwrap()
        .contains("no way to reach Weave"));

    slot.bind(Some(GraphBinding::new(s.client.clone(), "")));
    let listed = t.ok("list_suites", json!({})).await;
    assert_eq!(listed["suites"], json!([]), "a directory without a manifest is not a suite");
    let no = t.call("load_suite", json!({"name": "half"})).await;
    assert!(no["message"].as_str().unwrap().starts_with("No suite called 'half'."), "{no}");

    let r = t.ok("request_relaunch", json!({"reason": "a new provider"})).await;
    assert_eq!(r["queued"], 1);
    assert_eq!(env.relaunch.take(), ["a new provider"]);
}

/// A kernel for `SumSquares`: `y = gain * (a*a + b*b)`.
const KERNEL: &str = r##"use weave_node::prelude::*;

/// a*a + b*b, scaled.
#[derive(Default, Node)]
#[node(
    kind = "SumSquares",
    class = "Generated",
    state_api = 1,
    example = r#"{"inputs":{"a":3.0,"b":4.0},"params":{"gain":1.0},"outputs":{"y":25.0}}"#,
    example = r#"{"inputs":{"a":1.0,"b":2.0},"params":{"gain":2.0},"outputs":{"y":10.0}}"#
)]
pub struct SumSquares {
    #[input(description = "first")]
    a: f64,
    #[input(description = "second")]
    b: f64,
    #[param(default = 1.0, min = 0.0, max = 10.0)]
    gain: f64,
    #[output(description = "the scaled sum of squares")]
    y: f64,
}

impl Compute for SumSquares {
    fn compute(&mut self, _ctx: &mut Ctx) -> Result<(), String> {
        self.y = self.gain * (self.a * self.a + self.b * self.b);
        Ok(())
    }
}

weave_node::export!(SumSquares);
"##;

#[tokio::test(flavor = "multi_thread")]
async fn node_dev_runs_end_to_end() {
    let Some(s) = session() else { return };
    let project = s.tmp.path().join("project");
    let promote_root = s.tmp.path().join("plugins");
    fs::create_dir_all(&promote_root).unwrap();
    let pins = PinStore::in_dir(&s.tmp.path().join("pins"));
    let mut env = NodeDevEnv::new(
        s.weave_dev.clone(),
        weave_rust().join("sdk/weave-node").canonicalize().unwrap(),
        &project,
        promote_root.clone(),
        pins.clone(),
    );
    // Shared with the other WASM fixtures, so the SDK builds once.
    env.target_dir = Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/node-dev"));
    let slot = GraphSlot::default();
    slot.bind(Some(GraphBinding::new(s.client.clone(), "")));
    let t = Tools(node_dev_tools(env.clone(), &slot));
    let floors: Vec<(&str, Floor)> = t.0.iter().map(|x| (x.name(), x.floor())).collect();
    assert!(
        floors.contains(&("node_dev_load", Floor::Load))
            && floors.contains(&("node_dev_promote", Floor::Load))
    );
    assert!(floors.contains(&("node_dev_build", Floor::Process)));

    let bad = t
        .call("node_dev_declare", json!({"kind": "x", "description": "", "outputs": [], "examples": []}))
        .await;
    assert!(bad["message"].as_str().unwrap().starts_with("The declaration does not lint clean"), "{bad}");
    t.ok(
        "node_dev_declare",
        json!({
            "kind": "SumSquares", "description": "a*a + b*b, scaled.",
            "inputs": [{"name": "a", "datatype": "float"}, {"name": "b", "datatype": "float"}],
            "params": [{"name": "gain", "datatype": "float", "default": 1.0, "minimum": 0.0, "maximum": 10.0}],
            "outputs": [{"name": "y", "datatype": "float"}],
            "examples": [{"inputs": {"a": 3.0, "b": 4.0}, "params": {"gain": 1.0}, "outputs": {"y": 25.0}}],
            "budget_ms": 1000.0,
        }),
    )
    .await;
    let scaffolded = t.ok("node_dev_scaffold", json!({"kind": "SumSquares"})).await;
    assert!(scaffolded["lib_rs"].as_str().unwrap().contains("not written yet"));
    assert!(t.ok("node_dev_reference", json!({"kind": "SumSquares"})).await["guide"]
        .as_str()
        .unwrap()
        .contains("export!"));

    // The scaffold's stub builds and fails its example: the proof says so.
    let first = t.call("node_dev_build", json!({"kind": "SumSquares"})).await;
    if first["ok"] == false {
        let errs = first["result"]["errors"].to_string();
        if errs.contains("wasm32-wasip2") && errs.contains("not installed") {
            eprintln!("skipped: the wasm32-wasip2 target is not installed");
            return;
        }
        panic!("the scaffold does not build: {first}");
    }
    let unproven = t.call("node_dev_prove", json!({"kind": "SumSquares"})).await;
    assert_eq!(unproven["ok"], false, "{unproven}");
    assert!(t.call("node_dev_load", json!({"kind": "SumSquares"})).await["message"]
        .as_str()
        .unwrap()
        .starts_with("Prove the kernel first"));

    let broken = KERNEL.replace("Ok(())\n    }", "Ok(()) }}\n    }");
    t.ok("node_dev_write_kernel", json!({"kind": "SumSquares", "source": broken})).await;
    let failed = t.call("node_dev_build", json!({"kind": "SumSquares"})).await;
    assert_eq!(failed["ok"], false);
    assert!(failed["result"]["errors"][0].as_str().unwrap().starts_with("error"), "{failed}");

    t.ok("node_dev_write_kernel", json!({"kind": "SumSquares", "source": KERNEL})).await;
    let built = t.ok("node_dev_build", json!({"kind": "SumSquares"})).await;
    let sha = built["sha256"].as_str().unwrap().to_string();
    let proof = t.ok("node_dev_prove", json!({"kind": "SumSquares"})).await;
    assert_eq!(proof["sha256"], sha.as_str());

    let loaded = t.ok("node_dev_load", json!({"kind": "SumSquares"})).await;
    let kind = loaded["placed_as"].as_str().unwrap_or_else(|| panic!("{loaded}")).to_string();
    assert_eq!(loaded["how"], "loaded");
    assert_eq!(
        pins.status("scratch_wasm.sum_squares", Some(&env.scratch().join("bin/sum_squares.wasm")), &[])
            .as_str(),
        "ok"
    );

    // The new kind is placeable and computes in the graph.
    let g = Tools(graph_tools(Whitelist::new([kind.as_str()]), &slot));
    let n = g.ok(OP_PLACE, json!({"class_name": kind})).await["id"].as_str().unwrap().to_string();
    let rows = g.ok(OP_SETTINGS, json!({"id": n})).await;
    let names: Vec<&str> =
        rows["settings"].as_array().unwrap().iter().filter_map(|r| r["name"].as_str()).collect();
    assert!(names.contains(&"gain"), "{rows}");
    g.ok(OP_SET_VALUE, json!({"id": n, "port": "gain", "value": 2})).await;
    let unwired = g.ok(OP_READ, json!({"id": n, "port": "y"})).await;
    assert_eq!(unwired["error"], "input \"a\" is not connected", "{unwired}");
    let mut fed = vec![];
    for (port, x) in [("a", 1.0), ("b", 2.0)] {
        let src = s
            .client
            .call_blocking("node.add", json!({"kind": "BusyWork", "params": {"x": x, "iterations": 0}}));
        let src = src.unwrap()["uid"].as_str().unwrap().to_string();
        g.ok(OP_CONNECT, json!({"src_id": src, "src_port": "result", "dst_id": n, "dst_port": port})).await;
        fed.push(g.ok(OP_READ, json!({"id": src, "port": "result"})).await["value"].as_f64().unwrap());
    }
    let read = g.ok(OP_READ, json!({"id": n, "port": "y"})).await;
    assert_eq!(read["value"].as_f64(), Some(2.0 * (fed[0] * fed[0] + fed[1] * fed[1])), "{read}");

    // A second load of the same build reloads in place.
    assert_eq!(t.ok("node_dev_load", json!({"kind": "SumSquares"})).await["how"], "reloaded");

    let bench = t.ok("node_dev_bench", json!({"kind": "SumSquares", "runs": 3})).await;
    assert_eq!(bench["met"], true, "{bench}");
    let st = t.ok("node_dev_status", json!({})).await;
    assert_eq!(st["kinds"][0]["missing"], json!([]), "{st}");

    assert!(t.call("node_dev_promote", json!({"kind": "SumSquares", "set_id": "scratch_x"})).await
        ["message"]
        .as_str()
        .unwrap()
        .contains("not a scratch one"));
    let promoted = t.ok("node_dev_promote", json!({"kind": "SumSquares", "set_id": "geometry"})).await;
    assert!(promote_root.join("geometry/bin/sum_squares.wasm").is_file(), "{promoted}");
    assert_eq!(promoted["moved"], true, "{promoted}");

    // The promoted set is a suite under the plugin root: list and load it.
    let suites = Tools(suite_tools(SuiteEnv::new(vec![promote_root.clone()], pins.clone()), &slot));
    let listed = suites.ok("list_suites", json!({})).await;
    let row = listed["suites"].as_array().unwrap().iter().find(|r| r["name"] == "geometry").cloned().unwrap();
    assert_eq!(row["loaded"], false);
    assert_eq!(row["pin"], "ok", "{row}");
    let loaded = suites.call("load_suite", json!({"name": "geometry"})).await;
    assert_eq!(loaded["ok"], true, "{loaded}");
    assert_eq!(loaded["result"]["pinned"], true);
    let again = suites.call("load_suite", json!({"name": "geometry"})).await;
    assert!(again["message"].as_str().unwrap().contains("use reload_suite instead"), "{again}");
    let reloaded = suites.call("reload_suite", json!({"name": "geometry"})).await;
    assert_eq!(reloaded["ok"], true, "{reloaded}");
}
