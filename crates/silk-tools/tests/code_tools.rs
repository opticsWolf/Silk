// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! M7 step 4: Silk's `code` toolbox over `craie.*` (OKFGRAPH plan §8.2).
//!
//! * **Contract alignment** — every tool against the vendored
//!   `craie-rpc-1.json` (method names, access, required params, `session_id`
//!   and `dry_run`), and the vendored copy against the generating repo when
//!   it is checked out next door.
//! * **Weave's control channel** — an in-memory weave-control server stands in
//!   for the host that forwards `craie.*` to the Craie service child.
//! * **Standalone stdio** — this test binary plays `craie serve`: spawned with
//!   `fake_craie_child --exact -- serve --root <dir>`, the one test it runs
//!   speaks NDJSON JSON-RPC on its stdio (replies out of order, honours
//!   `$/cancelRequest`, floods stderr, dies on request).
//! * **Approval** — a non-dry-run mutation is asked about before it is sent,
//!   and a refusal sends nothing.

use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Map, Value as J};
use silk_core::{ApprovalPolicy, BatchCtx, Decision, DecisionScope, Floor, ToolBox, ToolRegistry};
use silk_tools::code::{self, OpKind, OPS, RESERVED};
use silk_tools::craie::{self, CraieConfig, StdioTransport};
use silk_tools::weave::Transport;
use silk_tools::{code_tools, CodeEnv, CraieClient, WeaveControlClient};
use silk_wire::{ToolCall, ToolResult};

// ------------------------------------------------------------ the contract

fn spec(method: &str) -> &'static J {
    code::method_spec(method).unwrap_or_else(|| panic!("{method} is in craie-rpc-1.json"))
}

fn strings(value: &J) -> Vec<String> {
    value.as_array().into_iter().flatten().filter_map(J::as_str).map(String::from).collect()
}

#[test]
fn the_vendored_contract_is_craie_rpc_1() {
    let contract = code::contract();
    assert_eq!(contract["contract"], "craie-rpc");
    assert_eq!(contract["namespace"], craie::NAMESPACE);
    assert!(contract["version"].as_str().is_some_and(|v| v.starts_with("1.")), "{}", contract["version"]);
    assert!(
        contract["errors"].get(craie::CANCELLED.to_string()).is_some(),
        "the cancel code is in the contract"
    );
    assert!(
        contract["transports"]["serve"].as_str().is_some_and(|t| t.contains(craie::CANCEL_METHOD)),
        "the serve transport cancels with $/cancelRequest"
    );
}

/// The vendored copy is the generated one, when weave-plugins is checked out
/// next door (or `CRAIE_CONTRACT` names it). Compared as JSON, not bytes, so a
/// line-ending conversion on the other checkout is not a drift.
#[test]
fn the_vendored_contract_matches_the_generating_repo_when_present() {
    let path = std::env::var_os("CRAIE_CONTRACT").map(PathBuf::from).unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../Rust/weave-plugins/plugins/craie/contract/craie-rpc-1.json")
    });
    let Ok(text) = std::fs::read_to_string(&path) else {
        eprintln!("skipped: no generated contract at {} (set CRAIE_CONTRACT)", path.display());
        return;
    };
    let generated: J = serde_json::from_str(&text).expect("the generated contract parses");
    assert_eq!(
        &generated,
        code::contract(),
        "crates/silk-tools/contracts/craie-rpc-1.json is stale: copy {}",
        path.display()
    );
}

#[test]
fn every_tool_calls_a_contract_method_with_the_matching_access() {
    let mut names = HashSet::new();
    for op in OPS {
        assert!(names.insert(op.tool), "{} is listed once", op.tool);
        assert!(op.tool.starts_with("code_"), "{}", op.tool);
        assert!(craie::is_craie_method(op.method), "{}", op.method);
        let access = spec(op.method)["access"].as_str().unwrap();
        let expected = match op.kind {
            OpKind::Read => "read",
            OpKind::Reindex => "reindex",
            OpKind::Plan | OpKind::Apply | OpKind::Sync => "write",
        };
        assert_eq!(access, expected, "{} -> {}", op.tool, op.method);
        let floor = match op.kind {
            OpKind::Apply | OpKind::Sync => Floor::Mutating,
            _ => Floor::ReadOnly,
        };
        assert_eq!(op.kind.floor(), floor, "{}", op.tool);
    }
}

/// §10.3's list: one tool per method, and every write method covered.
#[test]
fn the_plan_s_methods_and_every_mutation_have_tools() {
    let called: HashSet<&str> = OPS.iter().map(|op| op.method).collect();
    for name in [
        "search",
        "explore",
        "callers",
        "callees",
        "affected",
        "smells",
        "dead_code",
        "clones",
        "cycles",
        "coupling",
        "annotations",
        "open_items",
        "history",
        "blame",
        "status",
        "reindex",
    ] {
        let method = format!("craie.{name}");
        spec(&method);
        assert!(called.contains(method.as_str()), "{method} has a code tool");
        assert!(code::is_code_tool(&format!("code_{name}")), "code_{name}");
    }
    for (method, tool) in [
        ("craie.diff", "code_git_diff"),
        ("craie.branches", "code_git_branches"),
        ("craie.head", "code_git_head"),
        ("craie.is_clean", "code_git_is_clean"),
    ] {
        spec(method);
        assert!(called.contains(method), "{method} has a code tool");
        assert!(code::is_code_tool(tool), "{tool}");
    }
    for entry in code::contract()["methods"].as_array().unwrap() {
        if entry["access"] != "write" {
            continue;
        }
        let method = entry["name"].as_str().unwrap();
        let props = entry["params"]["properties"].as_object().unwrap();
        assert!(props.contains_key("session_id"), "{method} takes session_id");
        let kinds: Vec<OpKind> = OPS.iter().filter(|op| op.method == method).map(|op| op.kind).collect();
        if props.contains_key("dry_run") {
            assert_eq!(props["dry_run"]["default"], true, "{method} plans by default");
            assert!(kinds.contains(&OpKind::Plan) && kinds.contains(&OpKind::Apply), "{method}: {kinds:?}");
        } else {
            assert_eq!(kinds, [OpKind::Sync], "{method}");
        }
    }
}

#[test]
fn tool_parameters_are_the_contract_s_without_silk_s_three() {
    for op in OPS {
        let params = code::parameters(op);
        let contract = &spec(op.method)["params"];
        let props = params["properties"].as_object().unwrap();
        for reserved in RESERVED {
            assert!(!props.contains_key(*reserved), "{} exposes {reserved}", op.tool);
        }
        for (name, schema) in contract["properties"].as_object().unwrap() {
            if !RESERVED.contains(&name.as_str()) {
                assert_eq!(props.get(name), Some(schema), "{}.{name} is the contract's schema", op.tool);
            }
        }
        let mut want: Vec<String> =
            strings(&contract["required"]).into_iter().filter(|n| !RESERVED.contains(&n.as_str())).collect();
        let mut got = strings(&params["required"]);
        want.sort();
        got.sort();
        assert_eq!(got, want, "{} required", op.tool);
    }
}

#[test]
fn call_params_fill_root_session_and_dry_run() {
    let env = CodeEnv::new("/repo").with_session("conv-1");
    let find = |tool: &str| *OPS.iter().find(|op| op.tool == tool).unwrap();
    let mut args = Map::new();
    args.insert("entity_id".into(), json!("e1"));
    args.insert("new_name".into(), json!("better"));
    // The model cannot set Silk's three, nor anything the contract lacks.
    args.insert("root".into(), json!("/elsewhere"));
    args.insert("dry_run".into(), json!(false));
    args.insert("session_id".into(), json!("forged"));
    args.insert("bogus".into(), json!(1));

    let plan = code::call_params(&find("code_plan_rename"), &env, "run-9", &args);
    assert_eq!(
        plan,
        json!({"entity_id": "e1", "new_name": "better", "root": "/repo", "dry_run": true, "session_id": "conv-1"})
    );
    let apply = code::call_params(&find("code_rename"), &env, "run-9", &args);
    assert_eq!(apply["dry_run"], false);
    assert_eq!(apply["session_id"], "conv-1");
    // Without a conversation id, the run id names the session.
    let apply = code::call_params(&find("code_rename"), &CodeEnv::new("/repo"), "run-9", &args);
    assert_eq!(apply["session_id"], "run-9");
    // update_file carries a session and no dry_run; a read carries neither.
    let mut file = Map::new();
    file.insert("file_path".into(), json!("src/a.rs"));
    let sync = code::call_params(&find("code_update_file"), &env, "r", &file);
    assert_eq!(sync, json!({"file_path": "src/a.rs", "root": "/repo", "session_id": "conv-1"}));
    let mut query = Map::new();
    query.insert("query".into(), json!("parse"));
    let read = code::call_params(&find("code_search"), &env, "r", &query);
    assert_eq!(read, json!({"query": "parse", "root": "/repo"}));
}

// --------------------------------------------- the in-memory Weave control

type Calls = Arc<Mutex<Vec<(String, J)>>>;

fn fake_weave() -> (WeaveControlClient, Calls) {
    let calls: Calls = Arc::default();
    let seen = calls.clone();
    let transport = Transport::in_memory(move |method, params| {
        if method == "weave.handshake" {
            return Ok(json!({"contract": "weave-control", "revision": "1.1", "methods": ["craie.search"]}));
        }
        seen.lock().unwrap().push((method.to_string(), params.clone()));
        match method {
            "craie.status" => Err(silk_tools::ControlError {
                code: Some(-32000),
                message: "no index yet".into(),
                data: Some(json!({"kind": "EngineError"})),
            }),
            _ => Ok(json!({"schema_version": 1, "method": method, "rows": []})),
        }
    });
    (WeaveControlClient::connect(transport, "silk-test").expect("the handshake"), calls)
}

struct AlwaysAllow;

#[async_trait::async_trait]
impl silk_core::Answerer for AlwaysAllow {
    async fn answer(&self, _r: &silk_core::DecisionRequest) -> Decision {
        Decision::AllowOnce
    }
}

fn boxed(client: CraieClient, answer: DecisionScope) -> (ToolBox, BatchCtx) {
    let mut tools = ToolBox::new().with_project("/repo");
    for tool in code_tools(client, CodeEnv::new("/repo").with_session("conv-7")) {
        tools.add(tool);
    }
    tools.approval = ApprovalPolicy::standard();
    let (mut ctx, rx) = BatchCtx::detached();
    ctx.run_id = "run-7".into();
    ctx.decisions = answer;
    drop(rx);
    (tools, ctx)
}

fn call(tool: &str, args: J) -> ToolCall {
    ToolCall {
        call_id: format!("c-{tool}"),
        tool_name: tool.into(),
        tool_args: args.as_object().cloned().unwrap(),
    }
}

async fn one(tools: &ToolBox, ctx: &BatchCtx, tool: &str, args: J) -> ToolResult {
    tools.execute_batch(vec![call(tool, args)], ctx).await.remove(0)
}

#[tokio::test]
async fn reads_go_over_weave_s_control_channel_with_the_root() {
    let (weave, calls) = fake_weave();
    let client = CraieClient::over_weave(weave);
    assert_eq!(client.transport_kind(), "weave-control");
    let (tools, ctx) = boxed(client, DecisionScope::none());

    let result = one(&tools, &ctx, "code_search", json!({"query": "parse", "top_k": 3})).await;
    assert!(!result.error, "{result:?}");
    let reply: J = serde_json::from_str(&result.result).unwrap();
    assert_eq!(reply["result"]["schema_version"], 1);
    assert_eq!(
        calls.lock().unwrap().as_slice(),
        [("craie.search".to_string(), json!({"query": "parse", "top_k": 3, "root": "/repo"}))]
    );

    // A refusal keeps its code and CodeRadar's kind for the model to read.
    let refused = one(&tools, &ctx, "code_status", json!({})).await;
    assert!(refused.error);
    let message = refused.error_message.unwrap_or_default();
    assert!(message.contains("EngineError") && message.contains("no index yet"), "{message}");
}

#[tokio::test]
async fn a_mutation_is_planned_then_applied_with_session_and_dry_run() {
    let (weave, calls) = fake_weave();
    let (tools, ctx) = boxed(CraieClient::over_weave(weave), DecisionScope::new(Arc::new(AlwaysAllow)));
    let args = json!({"entity_id": "e1", "new_name": "better"});

    let plan = one(&tools, &ctx, "code_plan_rename", args.clone()).await;
    assert!(!plan.error, "{plan:?}");
    assert!(plan.result.contains("code_rename"), "the plan names its apply tool: {}", plan.result);
    let applied = one(&tools, &ctx, "code_rename", args.clone()).await;
    assert!(!applied.error, "{applied:?}");

    let sent = calls.lock().unwrap().clone();
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[0].0, "craie.rename");
    assert_eq!(sent[0].1["dry_run"], true);
    assert_eq!(sent[1].1["dry_run"], false);
    for (_, params) in &sent {
        assert_eq!(params["session_id"], "conv-7", "the conversation id");
        assert_eq!(params["root"], "/repo");
    }

    // The plan is spent: applying it again needs a new plan.
    let again = one(&tools, &ctx, "code_rename", args).await;
    assert!(again.error);
    assert!(again.error_message.unwrap_or_default().contains("code_plan_rename"));
    assert_eq!(calls.lock().unwrap().len(), 2, "nothing was sent");
}

#[tokio::test]
async fn an_apply_without_a_matching_plan_sends_nothing() {
    let (weave, calls) = fake_weave();
    let (tools, ctx) = boxed(CraieClient::over_weave(weave), DecisionScope::new(Arc::new(AlwaysAllow)));
    let planned =
        one(&tools, &ctx, "code_plan_replace_body", json!({"entity_id": "e1", "new_body": "a"})).await;
    assert!(!planned.error, "{planned:?}");
    // A different body is a different change.
    let other = one(&tools, &ctx, "code_replace_body", json!({"entity_id": "e1", "new_body": "b"})).await;
    assert!(other.error, "{other:?}");
    assert_eq!(calls.lock().unwrap().len(), 1, "only the dry run went out");
    assert_eq!(calls.lock().unwrap()[0].1["dry_run"], true);
}

/// The approval floor: a dry run is never asked about; the apply is, and a
/// refusal (here, nobody answering) sends no non-dry-run call at all.
#[tokio::test]
async fn a_refused_apply_never_reaches_craie() {
    let (weave, calls) = fake_weave();
    let (tools, ctx) = boxed(CraieClient::over_weave(weave), DecisionScope::none());
    let args = json!({"entity_id": "e1", "new_signature": "fn f(x: u8)"});

    let plan = one(&tools, &ctx, "code_plan_update_signature", args.clone()).await;
    assert!(!plan.error, "a dry run is read-only and asks nobody: {plan:?}");
    let apply = one(&tools, &ctx, "code_update_signature", args).await;
    assert!(apply.error);
    assert!(apply.error_message.as_deref().is_some_and(|m| m.contains("not approved")), "{apply:?}");
    let sync = one(&tools, &ctx, "code_update_file", json!({"file_path": "src/a.rs"})).await;
    assert!(sync.error, "update_file is approval-gated too: {sync:?}");

    let sent = calls.lock().unwrap().clone();
    assert_eq!(sent.len(), 1, "{sent:?}");
    assert_eq!(sent[0].1["dry_run"], true);
    assert!(sent.iter().all(|(_, p)| p["dry_run"] != false), "no non-dry-run call was sent");

    let floors: Vec<(String, Floor)> =
        tools.names().iter().map(|n| (n.clone(), tools.get(n).unwrap().floor())).collect();
    for (name, floor) in floors {
        let mutating = matches!(
            name.as_str(),
            "code_replace_body"
                | "code_update_signature"
                | "code_rename"
                | "code_create_entity"
                | "code_branch_create"
                | "code_commit"
                | "code_update_file"
        );
        assert_eq!(floor == Floor::Mutating, mutating, "{name}: {floor:?}");
    }
}

#[tokio::test]
async fn a_method_outside_the_namespace_is_refused_before_it_is_sent() {
    let (weave, calls) = fake_weave();
    let client = CraieClient::over_weave(weave);
    let error = client.call("graph.place", json!({})).await.unwrap_err();
    assert_eq!(error.code, Some(-32601));
    assert!(calls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn every_change_is_asked_about_a_low_risk_commit_too() {
    let (weave, _calls) = fake_weave();
    for tool in code_tools(CraieClient::over_weave(weave), CodeEnv::new("/repo")) {
        let op = OPS.iter().find(|op| op.tool == tool.name()).expect("a code op");
        assert_eq!(tool.ask_despite_low_risk(), op.kind == OpKind::Apply, "{}", tool.name());
    }
}

#[tokio::test]
async fn git_branch_create_and_commit_are_planned_then_applied() {
    let (weave, calls) = fake_weave();
    let (tools, ctx) = boxed(CraieClient::over_weave(weave), DecisionScope::new(Arc::new(AlwaysAllow)));
    for (plan_tool, apply_tool, method, args) in [
        (
            "code_plan_branch_create",
            "code_branch_create",
            "craie.branch_create",
            json!({"name": "feature/git-tools", "switch": true}),
        ),
        ("code_plan_commit", "code_commit", "craie.commit", json!({"message": "Commit this", "all": true})),
    ] {
        let plan = one(&tools, &ctx, plan_tool, args.clone()).await;
        assert!(!plan.error, "{plan:?}");
        assert!(plan.result.contains(apply_tool), "the plan names its apply tool: {}", plan.result);
        let planned: J = serde_json::from_str(&plan.result).unwrap();
        assert_eq!(planned["method"], method);
        assert_eq!(planned["dry_run"], true);

        let applied = one(&tools, &ctx, apply_tool, args.clone()).await;
        assert!(!applied.error, "{applied:?}");
        let applied: J = serde_json::from_str(&applied.result).unwrap();
        assert_eq!(applied["dry_run"], false);
    }

    let sent = calls.lock().unwrap().clone();
    assert_eq!(sent.len(), 4, "{sent:?}");
    for (index, method) in
        ["craie.branch_create", "craie.branch_create", "craie.commit", "craie.commit"].into_iter().enumerate()
    {
        assert_eq!(sent[index].0, method);
        assert_eq!(sent[index].1["dry_run"], index % 2 == 0);
        assert_eq!(sent[index].1["root"], "/repo");
        assert_eq!(sent[index].1["session_id"], "conv-7");
    }
    assert_eq!(sent[0].1["name"], "feature/git-tools");
    assert_eq!(sent[2].1["message"], "Commit this");
    assert_eq!(sent[2].1["all"], true);
}

#[tokio::test]
async fn an_older_craie_says_it_needs_a_newer_craie() {
    let calls: Calls = Arc::default();
    let seen = calls.clone();
    let transport = Transport::in_memory(move |method, params| {
        if method == "weave.handshake" {
            return Ok(json!({"contract": "weave-control", "revision": "1.1", "methods": ["craie.search"]}));
        }
        seen.lock().unwrap().push((method.to_string(), params.clone()));
        Err(silk_tools::ControlError {
            code: Some(-32601),
            message: format!("unknown method {method}"),
            data: Some(json!({"kind": "UnknownMethod"})),
        })
    });
    let client = CraieClient::over_weave(WeaveControlClient::connect(transport, "silk-test").unwrap());
    let (tools, ctx) = boxed(client, DecisionScope::new(Arc::new(AlwaysAllow)));
    for (tool, args) in [
        ("code_plan_branch_create", json!({"name": "feature"})),
        ("code_plan_commit", json!({"message": "Commit it", "all": true})),
    ] {
        let result = one(&tools, &ctx, tool, args).await;
        assert!(result.error, "{result:?}");
        let message = result.error_message.unwrap_or_default();
        assert!(message.contains("needs a newer Craie"), "{message}");
        assert!(!message.contains("Craie refused"), "{message}");
    }
    assert_eq!(calls.lock().unwrap().len(), 2);
}

// ------------------------------------------------ the real Craie binary

fn git_available() -> bool {
    silk_tools::toolchain::which("git").is_some()
}

fn git_in(dir: &Path, args: &[&str]) -> std::process::Output {
    Command::new("git")
        .args(args)
        .current_dir(dir)
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("git runs")
}

fn git_ok(dir: &Path, args: &[&str]) -> String {
    let output = git_in(dir, args);
    assert!(output.status.success(), "git {args:?} failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_commit_in_a_linked_worktree_lands_on_its_branch_and_leaves_the_main_checkout_alone() {
    if !git_available() {
        eprintln!("skipped: no git on PATH");
        return;
    }
    let config = CraieConfig::default();
    if craie::find_binary(&config).is_err() {
        eprintln!("skipped: no craie binary (set SILK_CRAIE to test against a recent one)");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let project = tmp.path().join("project");
    let worktree = tmp.path().join("worktree");
    std::fs::create_dir_all(&project).unwrap();
    git_ok(&project, &["init"]);
    git_ok(&project, &["symbolic-ref", "HEAD", "refs/heads/main"]);
    git_ok(&project, &["config", "user.name", "Silk Test"]);
    git_ok(&project, &["config", "user.email", "silk@example.invalid"]);
    std::fs::write(project.join("a.txt"), "base\n").unwrap();
    git_ok(&project, &["add", "-A"]);
    git_ok(&project, &["commit", "-m", "initial"]);
    git_ok(&project, &["worktree", "add", "-b", "feature", &worktree.to_string_lossy(), "main"]);
    std::fs::write(worktree.join("a.txt"), "changed in worktree\n").unwrap();

    let main_head = git_ok(&project, &["rev-parse", "HEAD"]);
    let client = CraieClient::standalone(config);
    let mut tools = ToolBox::new().with_project(worktree.to_string_lossy());
    for tool in code_tools(client.clone(), CodeEnv::new(&worktree).with_session("conv-wt")) {
        tools.add(tool);
    }
    tools.approval = ApprovalPolicy::standard();
    let (mut ctx, rx) = BatchCtx::detached();
    ctx.run_id = "run-wt".into();
    ctx.decisions = DecisionScope::new(Arc::new(AlwaysAllow));
    drop(rx);
    let args = json!({"message": "Worktree change", "all": true});

    let plan = within("plan", one(&tools, &ctx, "code_plan_commit", args.clone())).await;
    if plan.error
        && plan.error_message.as_deref().is_some_and(|message| message.contains("needs a newer Craie"))
    {
        eprintln!("skipped: the installed craie is older; set SILK_CRAIE to a recent binary");
        client.shutdown().await;
        return;
    }
    assert!(!plan.error, "{plan:?}");
    let applied = within("apply", one(&tools, &ctx, "code_commit", args)).await;
    assert!(!applied.error, "{applied:?}");
    let reply: J = serde_json::from_str(&applied.result).unwrap();
    assert_eq!(reply["result"]["dry_run"], false);
    assert_eq!(reply["result"]["branch"], "feature");
    assert_eq!(reply["result"]["committed"], true);

    let worktree_head = git_ok(&worktree, &["rev-parse", "HEAD"]);
    assert_ne!(worktree_head, main_head, "the commit landed on the worktree's branch");
    assert_eq!(git_ok(&worktree, &["symbolic-ref", "--short", "HEAD"]), "feature");
    assert_eq!(git_ok(&project, &["rev-parse", "refs/heads/feature"]), worktree_head);
    assert_eq!(git_ok(&project, &["symbolic-ref", "--short", "HEAD"]), "main");
    assert_eq!(git_ok(&project, &["rev-parse", "refs/heads/main"]), main_head);
    assert_eq!(std::fs::read_to_string(project.join("a.txt")).unwrap(), "base\n");
    assert_eq!(git_ok(&project, &["status", "--porcelain"]), "");
    assert_eq!(git_ok(&worktree, &["status", "--porcelain"]), "");
    assert!(git_ok(&worktree, &["log", "-1", "--format=%s"]).contains("Worktree change"));
    client.shutdown().await;
}

// ------------------------------------------------ the fake `craie serve`

/// Played by this test binary when it is started as `... -- serve --root X`;
/// otherwise a no-op that passes.
#[test]
fn fake_craie_child() {
    let args: Vec<String> = std::env::args().collect();
    let Some(at) = args.iter().position(|a| a == "serve") else { return };
    let root = args.iter().skip(at).skip_while(|a| *a != "--root").nth(1).cloned().unwrap_or_default();
    serve_fake(root);
}

fn serve_fake(root: String) {
    let out = Arc::new(Mutex::new(std::io::stdout()));
    let reply = {
        let out = out.clone();
        move |message: J| {
            let mut out = out.lock().unwrap();
            let _ = writeln!(out, "{message}");
            let _ = out.flush();
        }
    };
    // Whatever the harness printed is not on a line of ours.
    reply(
        json!({"jsonrpc": "2.0", "method": "craie.progress", "params": {"id": 0, "done": 0, "message": "up"}}),
    );
    let slow: Arc<Mutex<HashSet<u64>>> = Arc::default();
    let cancelled: Arc<Mutex<Vec<u64>>> = Arc::default();
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let Ok(message) = serde_json::from_str::<J>(&line) else { continue };
        let method = message["method"].as_str().unwrap_or_default().to_string();
        let params = message["params"].clone();
        if method == craie::CANCEL_METHOD {
            let id = params["id"].as_u64().unwrap_or_default();
            cancelled.lock().unwrap().push(id);
            if slow.lock().unwrap().remove(&id) {
                reply(
                    json!({"jsonrpc": "2.0", "id": id, "error": {"code": craie::CANCELLED, "message": "cancelled"}}),
                );
            }
            continue;
        }
        let id = message["id"].clone();
        let ok = |result: J| json!({"jsonrpc": "2.0", "id": id, "result": result});
        match method.as_str() {
            "craie.status" => {
                reply(ok(json!({"schema_version": 1, "root_arg": root, "root": params["root"]})))
            }
            "craie.slow" => {
                slow.lock().unwrap().insert(id.as_u64().unwrap_or_default());
            }
            "craie.delayed" => {
                let reply = reply.clone();
                let ms = params["ms"].as_u64().unwrap_or(0);
                let answer = ok(json!({"tag": params["tag"]}));
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(ms));
                    reply(answer);
                });
            }
            "craie.noisy" => {
                // Far more than any pipe buffer: a parent that does not drain
                // stderr leaves this write blocked and the reply never sent.
                let chunk = "x".repeat(1023);
                let mut err = std::io::stderr();
                for _ in 0..2048 {
                    let _ = writeln!(err, "{chunk}");
                }
                reply(ok(json!({"noisy": true})));
            }
            "craie.cancelled" => reply(ok(json!(cancelled.lock().unwrap().clone()))),
            "craie.null_error" => {
                reply(json!({"jsonrpc": "2.0", "id": id, "result": {"ok": true}, "error": null}));
            }
            "craie.exit" => {
                let _ = writeln!(std::io::stderr(), "fake craie: exiting on request");
                std::process::exit(3);
            }
            _ => reply(ok(json!({"method": method, "params": params}))),
        }
    }
}

fn fake_config(root: &Path) -> CraieConfig {
    CraieConfig::default()
        .with_exe(std::env::current_exe().expect("this test binary"))
        .with_leading_args(["fake_craie_child", "--exact", "--nocapture", "-q", "--test-threads=1", "--"])
        .with_root(root)
}

async fn within<T>(what: &str, f: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(30), f).await.unwrap_or_else(|_| panic!("{what} timed out"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stdio_starts_lazily_and_speaks_ndjson_json_rpc() {
    let tmp = tempfile::tempdir().unwrap();
    let transport = Arc::new(StdioTransport::new(fake_config(tmp.path())));
    let client = CraieClient::from_arc(transport.clone());
    assert_eq!(client.transport_kind(), "stdio");
    assert!(!transport.running().await, "nothing starts before the first call");

    let status = within("status", client.call("craie.status", json!({"root": "/r"}))).await.unwrap();
    assert_eq!(status["root_arg"], tmp.path().to_string_lossy().as_ref(), "craie serve --root <repo>");
    assert_eq!(status["root"], "/r");
    assert!(transport.running().await);

    // Replies are matched by id, whatever order they come back in.
    let (slow, fast) = within("two calls", async {
        tokio::join!(
            client.call("craie.delayed", json!({"ms": 400, "tag": "slow"})),
            client.call("craie.delayed", json!({"ms": 5, "tag": "fast"})),
        )
    })
    .await;
    assert_eq!(slow.unwrap()["tag"], "slow");
    assert_eq!(fast.unwrap()["tag"], "fast");

    assert!(within("shutdown", client.shutdown()).await, "the child was stopped");
    assert!(!transport.running().await);
    let after = client.call("craie.status", json!({})).await.unwrap_err();
    assert!(!after.refused(), "a closed transport refuses locally: {after}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dropped_call_sends_cancel_request() {
    let tmp = tempfile::tempdir().unwrap();
    let client = CraieClient::standalone(fake_config(tmp.path()));
    within("warm", client.call("craie.status", json!({}))).await.unwrap();
    let gave_up =
        tokio::time::timeout(Duration::from_millis(200), client.call("craie.slow", json!({}))).await;
    assert!(gave_up.is_err(), "the slow call never answers on its own");
    let cancelled = within("cancelled", client.call("craie.cancelled", json!({}))).await.unwrap();
    assert_eq!(cancelled.as_array().map(Vec::len), Some(1), "one $/cancelRequest: {cancelled}");
    client.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_flood_on_stderr_never_blocks_a_reply() {
    let tmp = tempfile::tempdir().unwrap();
    let client = CraieClient::standalone(fake_config(tmp.path()));
    let noisy = within("noisy", client.call("craie.noisy", json!({}))).await.unwrap();
    assert_eq!(noisy["noisy"], true);
    client.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_child_that_dies_fails_its_calls_and_is_restarted() {
    let tmp = tempfile::tempdir().unwrap();
    let transport = Arc::new(StdioTransport::new(fake_config(tmp.path())));
    let client = CraieClient::from_arc(transport.clone());
    let died = within("exit", client.call("craie.exit", json!({}))).await.unwrap_err();
    assert!(!died.refused(), "{died}");
    assert!(died.message.contains("exiting on request"), "the child's stderr is in the error: {died}");
    let again = within("restart", client.call("craie.status", json!({}))).await.unwrap();
    assert_eq!(again["schema_version"], 1, "a fresh craie serve answered");
    client.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_code_tools_work_over_stdio_too() {
    let tmp = tempfile::tempdir().unwrap();
    let client = CraieClient::standalone(fake_config(tmp.path()));
    let root = tmp.path().to_string_lossy().into_owned();
    let mut tools = ToolBox::new();
    for tool in code_tools(client.clone(), CodeEnv::new(&root).with_session("conv-s")) {
        tools.add(tool);
    }
    tools.approval = ApprovalPolicy::standard();
    let (mut ctx, rx) = BatchCtx::detached();
    ctx.decisions = DecisionScope::new(Arc::new(AlwaysAllow));
    drop(rx);
    let args =
        json!({"file_path": "a.py", "language": "python", "kind": "function", "name": "f", "body": "pass"});
    let plan = within("plan", one(&tools, &ctx, "code_plan_create_entity", args.clone())).await;
    assert!(!plan.error, "{plan:?}");
    let reply: J = serde_json::from_str(&plan.result).unwrap();
    assert_eq!(reply["result"]["method"], "craie.create_entity");
    assert_eq!(reply["result"]["params"]["dry_run"], true);
    assert_eq!(reply["result"]["params"]["session_id"], "conv-s");
    assert_eq!(reply["result"]["params"]["root"], root.as_str());
    let apply = within("apply", one(&tools, &ctx, "code_create_entity", args)).await;
    assert!(!apply.error, "{apply:?}");
    let reply: J = serde_json::from_str(&apply.result).unwrap();
    assert_eq!(reply["result"]["params"]["dry_run"], false);
    client.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explicit_null_error_is_treated_as_success() {
    let tmp = tempfile::tempdir().unwrap();
    let client = CraieClient::standalone(fake_config(tmp.path()));
    let reply = within("null_error", client.call("craie.null_error", json!({}))).await.unwrap();
    assert_eq!(reply, json!({"ok": true}));
    client.shutdown().await;
}
