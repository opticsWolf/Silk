// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The Tier 1 tools end to end: files and search through a sandbox, the
//! plan tools over a ledger, and a toolchain tool as a scrubbed child.

use std::fs;
use std::sync::Arc;

use serde_json::{json, Map, Value as J};
use silk_core::{RunControl, Tool, ToolCtx};
use silk_sandbox::{FileGrant, FileGrants, Mode, Sandbox};
use silk_tools::{file_tools, plan_tools, ripgrep_search, toolchain_tools, ToolchainEnv};

fn ctx() -> ToolCtx {
    ToolCtx {
        call_id: "c1".into(),
        run_id: "r1".into(),
        control: RunControl::new("test"),
        signals: Default::default(),
        decisions: Default::default(),
    }
}

fn args(v: J) -> Map<String, J> {
    v.as_object().cloned().unwrap()
}

async fn call(tools: &[Arc<dyn Tool>], name: &str, a: J) -> J {
    let t = tools.iter().find(|t| t.name() == name).unwrap_or_else(|| panic!("no tool {name}"));
    let out = t.call(args(a), &ctx()).await.unwrap_or_else(|e| panic!("{name}: {e}"));
    serde_json::from_str(&out).unwrap_or(J::String(out))
}

fn rig() -> (tempfile::TempDir, Arc<Sandbox>) {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("secret")).unwrap();
    fs::write(root.join("src/a.py"), "def f():\r\n    return 1\r\n").unwrap();
    fs::write(root.join("src/b.txt"), "alpha\nbeta\n").unwrap();
    fs::write(root.join("secret/key.txt"), "beta-key").unwrap();
    let grants = FileGrants {
        root: String::new(),
        roots: vec![],
        entries: vec![
            FileGrant::new(root.to_string_lossy(), Mode::ReadWrite),
            FileGrant::new(root.join("secret").to_string_lossy(), Mode::Blocked),
        ],
    };
    let sb = Sandbox::with_grants(root, &grants).unwrap();
    (tmp, Arc::new(sb))
}

#[tokio::test]
async fn a_picture_is_referred_to_and_a_drawing_is_still_text() {
    use silk_core::pictures::{find, ONE_PIXEL};
    let (tmp, sb) = rig();
    let tools = file_tools(sb.clone());
    // By its bytes, whatever the file is called.
    std::fs::write(tmp.path().join("src/photo.dat"), ONE_PIXEL).unwrap();
    std::fs::write(tmp.path().join("src/a.svg"), "<svg width='4' height='3'/>").unwrap();
    std::fs::write(tmp.path().join("src/b.svg"), "not a drawing").unwrap();
    for tool in ["read_file", "view_file"] {
        let r = call(&tools, tool, json!({"path": "src/photo.dat"})).await;
        assert_eq!(r["content"], "This file is a picture (image/png, 1 × 1).");
        assert!(r["error"].is_null());
        let found = find(r["picture"].as_str().unwrap());
        assert_eq!((found[0].name.as_str(), found[0].width), ("photo.dat", 1));

        let r = call(&tools, tool, json!({"path": "src/a.svg"})).await;
        assert!(r["content"].as_str().unwrap().contains("<svg width='4'"), "{r}");
        assert_eq!(find(r["picture"].as_str().unwrap())[0].mime, "image/svg+xml");

        let r = call(&tools, tool, json!({"path": "src/b.svg"})).await;
        assert!(r["content"].as_str().unwrap().contains("not a drawing"));
        assert!(r.get("picture").is_none());
    }
}

#[tokio::test]
async fn the_file_tools_read_write_and_edit_inside_the_grant() {
    let (tmp, sb) = rig();
    let tools = file_tools(sb.clone());
    assert_eq!(tools.len(), 16);
    let r = call(&tools, "read_file", json!({"path": "src/b.txt"})).await;
    assert_eq!(r["content"], "alpha\nbeta\n");
    assert!(r["error"].is_null());

    let r = call(&tools, "read_file", json!({"path": "secret/key.txt"})).await;
    assert!(r["error"].as_str().unwrap().contains("not covered"), "{r}");

    let r = call(
        &tools,
        "write_file",
        json!({"path": "out/new.txt", "content": "x", "expected_sha256": "absent"}),
    )
    .await;
    assert!(!r.as_str().unwrap().starts_with("Error"), "{r}");
    assert_eq!(fs::read_to_string(tmp.path().join("out/new.txt")).unwrap(), "x");
    let r = call(
        &tools,
        "write_file",
        json!({"path": "out/new.txt", "content": "y", "expected_sha256": "absent"}),
    )
    .await;
    assert!(r.as_str().unwrap().contains("does not match the precondition"), "{r}");

    // CRLF survives an edit.
    let r =
        call(&tools, "edit_file", json!({"path": "src/a.py", "old_str": "return 1", "new_str": "return 2"}))
            .await;
    assert!(r["error"].is_null(), "{r}");
    assert_eq!(fs::read_to_string(tmp.path().join("src/a.py")).unwrap(), "def f():\r\n    return 2\r\n");

    let r = call(&tools, "list_directory", json!({"path": "."})).await;
    let names: Vec<&str> =
        r["entries"].as_array().unwrap().iter().map(|e| e["name"].as_str().unwrap()).collect();
    assert!(names.contains(&"src") && !names.contains(&"secret"), "{names:?}");
}

#[tokio::test]
async fn search_does_not_look_into_a_blocked_directory() {
    let (_tmp, sb) = rig();
    let rg = ripgrep_search(sb.clone());
    let r =
        rg.call(args(json!({"pattern": "beta", "output_mode": "files_with_matches"})), &ctx()).await.unwrap();
    let r: J = serde_json::from_str(&r).unwrap();
    assert_eq!(r["files"], json!(["src/b.txt"]), "{r}");
    let tools = file_tools(sb);
    let r = call(&tools, "search_files", json!({"pattern": "beta"})).await;
    assert!(!r.to_string().contains("key.txt"), "{r}");
}

#[tokio::test]
async fn the_plan_tools_keep_a_plan() {
    let tmp = tempfile::tempdir().unwrap();
    let ledger = Arc::new(silk_ledger::TaskLedger::open(tmp.path()).await.unwrap());
    let tools = plan_tools(ledger, "agent");
    assert_eq!(tools.len(), 9);
    let r = call(
        &tools,
        "plan_start",
        json!({"goal": "ship it", "tasks": [{"title": "write"}, {"title": "test"}]}),
    )
    .await;
    assert_eq!(r["ok"], true, "{r}");
    let view = call(&tools, "plan_view", json!({})).await;
    let id = view["plan"]["tasks"][0]["id"].as_str().unwrap().to_string();
    let t = tools.iter().find(|t| t.name() == "task_complete").unwrap();
    let blank = t.call(args(json!({"id": id, "rationale": "  "})), &ctx()).await;
    assert!(blank.is_err() || blank.as_ref().unwrap().contains("rationale"), "{blank:?}");
    let r = call(&tools, "task_complete", json!({"id": id, "rationale": "the tests pass"})).await;
    assert_eq!(r["ok"], true, "{r}");
    let view = call(&tools, "plan_view", json!({})).await;
    assert!(view["markdown"].as_str().unwrap().contains("ship it"), "{view}");
}

#[tokio::test]
async fn a_toolchain_tool_runs_in_the_root_without_secrets() {
    let Some(python) = silk_tools::toolchain::which("python") else {
        eprintln!("skipped: no python on PATH");
        return;
    };
    let (tmp, sb) = rig();
    std::env::set_var("SILK_TOOLS_TEST_TOKEN", "leak");
    let env =
        ToolchainEnv { id: "python".into(), executable: python, version: "3".into(), ..Default::default() };
    let tools = toolchain_tools(sb, &[env], &["run_python".into()]);
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name(), "run_python_2", "a taken name gets a suffix");
    let code = "import os; print(os.getcwd()); print(os.environ.get('SILK_TOOLS_TEST_TOKEN'))";
    let out = tools[0].call(args(json!({"code": code})), &ctx()).await.unwrap();
    let here = tmp.path().canonicalize().unwrap();
    let here = silk_sandbox::path::strip_verbatim(here);
    assert!(out.to_lowercase().contains(&here.to_string_lossy().to_lowercase()), "{out}");
    assert!(out.contains("None") && !out.contains("leak"), "{out}");
}
