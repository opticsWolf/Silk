// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The one gated live check for M4b: Silk's `silk.okf_tools` tools, through
//! `silk-okf`'s Brocart client, to a locally built `brocart` and `embroider`.
//!
//! Off when the binaries are absent: the test prints why it skipped and returns.
//! Point it at built binaries with `SILK_BROCART_BIN` and
//! `SILK_BROCART_LIVE_EMBROIDER` (or `SILK_BROCART` / `BROCART_EMBROIDER`), or
//! leave them in a sibling `weave-plugins/brocart/target/{debug,release}`.
//! `SILK_BROCART_LIVE=0` forces the skip.
//!
//! It starts `embroider` in an isolated `WEAVE_PLUGINS_STATE_DIR`, then lets
//! Silk's client start `brocart` with the same state directory. The client must
//! find embroider through the discovery record, `/graphs/ensure` the graph, and
//! the three knowledge tools must ingest, search and read through `brocart.*`
//! RPC.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use silk_core::toolbox::{Tool, ToolCtx};
use silk_core::tools::SignalBox;
use silk_core::RunControl;
use silk_nodes::kinds::okf_tools::{knowledge_tools, TOOL_INGEST, TOOL_READ, TOOL_SEARCH};
use silk_okf::{Brocart, BrocartConfig, BrocartGraphOptions};

fn exe_name(stem: &str) -> String {
    if cfg!(windows) {
        format!("{stem}.exe")
    } else {
        stem.to_string()
    }
}

fn env_file(keys: &[&str]) -> Option<PathBuf> {
    keys.iter().find_map(|key| {
        std::env::var_os(key)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .filter(|path| path.is_file())
    })
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("the workspace root is two levels above the crate")
        .to_path_buf()
}

fn candidate_dirs() -> Vec<PathBuf> {
    let root = workspace_root();
    let mut dirs = Vec::new();
    for profile in ["debug", "release"] {
        dirs.push(root.join("target").join(profile));
    }
    if let Some(parent) = root.parent().and_then(Path::parent) {
        for worktree in ["brocart", "main"] {
            for profile in ["debug", "release"] {
                dirs.push(parent.join("weave-plugins").join(worktree).join("target").join(profile));
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME")
        .filter(|value| !value.is_empty())
        .or_else(|| std::env::var_os("USERPROFILE").filter(|value| !value.is_empty()))
    {
        let home = PathBuf::from(home);
        dirs.push(home.join(".weave").join("plugins").join("opticswolf").join("brocart").join("bin"));
    }
    dirs
}

fn find_live_binary(stem: &str, env_keys: &[&str]) -> Option<PathBuf> {
    if let Some(path) = env_file(env_keys) {
        return Some(path);
    }
    let name = exe_name(stem);
    candidate_dirs().into_iter().map(|dir| dir.join(&name)).find(|path| path.is_file())
}

fn health_ok(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("http://") else { return false };
    let authority = rest.split('/').next().unwrap_or_default();
    let Ok(address) = authority.parse::<std::net::SocketAddr>() else { return false };
    let Ok(mut stream) = TcpStream::connect_timeout(&address, Duration::from_millis(750)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(750)));
    let request = format!(
        "GET /health HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut response = String::new();
    let _ = stream.take(4096).read_to_string(&mut response);
    response.lines().next().is_some_and(|line| line.contains(" 200 "))
}

struct LiveEmbroider {
    child: Child,
    _state: tempfile::TempDir,
}

impl Drop for LiveEmbroider {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start_embroider(binary: &Path) -> LiveEmbroider {
    let state = tempfile::tempdir().expect("embroider state dir");
    let mut child = Command::new(binary)
        .args(["--listen", "127.0.0.1:0", "--idle", "0"])
        .env("WEAVE_PLUGINS_STATE_DIR", state.path())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap_or_else(|err| panic!("cannot start embroider at {}: {err}", binary.display()));
    let stdout = child.stdout.take().expect("embroider stdout");
    let mut line = String::new();
    BufReader::new(stdout).read_line(&mut line).expect("read embroider's announcement");
    let announcement: Value = serde_json::from_str(line.trim())
        .unwrap_or_else(|err| panic!("embroider announcement is not JSON ({err}): {line:?}"));
    let url = announcement["url"].as_str().expect("embroider url").to_string();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !health_ok(&url) {
        assert!(Instant::now() < deadline, "embroider at {url} never answered /health");
        std::thread::sleep(Duration::from_millis(50));
    }
    LiveEmbroider { child, _state: state }
}

fn tool_ctx() -> ToolCtx {
    ToolCtx {
        call_id: "call-brocart-live".to_string(),
        run_id: "brocart-live".to_string(),
        control: RunControl::default(),
        signals: SignalBox::default(),
        decisions: Default::default(),
    }
}

fn tool_named(tools: &[Arc<dyn Tool>], name: &str) -> Arc<dyn Tool> {
    tools.iter().find(|tool| tool.name() == name).unwrap_or_else(|| panic!("{name} is not offered")).clone()
}

fn args(pairs: &[(&str, Value)]) -> Map<String, Value> {
    pairs.iter().map(|(key, value)| ((*key).to_string(), value.clone())).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn silk_knowledge_tools_reach_a_live_brocart_through_embroider() {
    if std::env::var("SILK_BROCART_LIVE").is_ok_and(|value| value == "0") {
        eprintln!("skipping live Brocart check: SILK_BROCART_LIVE=0");
        return;
    }
    let Some(brocart_bin) =
        find_live_binary("brocart", &["SILK_BROCART_BIN", "SILK_BROCART", "BROCART_LIVE_BIN"])
    else {
        eprintln!(
            "skipping live Brocart check: no brocart binary (set SILK_BROCART_BIN or build \
             weave-plugins/brocart)"
        );
        return;
    };
    let Some(embroider_bin) = find_live_binary(
        "embroider",
        &["SILK_BROCART_LIVE_EMBROIDER", "BROCART_EMBROIDER", "EMBROIDER_LIVE_BIN"],
    ) else {
        eprintln!(
            "skipping live Brocart check: no embroider binary (set SILK_BROCART_LIVE_EMBROIDER \
             or build weave-plugins/brocart)"
        );
        return;
    };
    eprintln!("live brocart: {}", brocart_bin.display());
    eprintln!("live embroider: {}", embroider_bin.display());

    let embroider = start_embroider(&embroider_bin);
    let state = tempfile::tempdir().expect("state dir");
    let graph_dir = tempfile::tempdir().expect("graph dir");
    let db_path = graph_dir.path().join("graph.db").to_string_lossy().into_owned();
    let brocart = Brocart::with_config(
        BrocartConfig::default()
            .with_exe(&brocart_bin)
            .with_discovery_dir(state.path())
            .with_idle_exit(Duration::from_secs(1)),
    );
    let graph = BrocartGraphOptions::new(&db_path).model_id("google/embeddinggemma-2").embedding_dim(512);

    let tools = knowledge_tools(brocart.clone(), graph, true, true, true, silk_core::Floor::ReadOnly);
    let names: BTreeMap<&str, ()> = tools.iter().map(|tool| (tool.name(), ())).collect();
    assert!(names.contains_key(TOOL_SEARCH), "search offered");
    assert!(names.contains_key(TOOL_READ), "read offered");
    assert!(names.contains_key(TOOL_INGEST), "ingest offered");

    let ctx = tool_ctx();
    let ingest = tool_named(&tools, TOOL_INGEST)
        .call(
            args(&[
                ("text", json!("Glaciers carve valleys and leave moraines behind.")),
                ("title", json!("Glacier")),
                ("namespace", json!("geology")),
                ("tags", json!(["geology", "ice"])),
            ]),
            &ctx,
        )
        .await
        .unwrap_or_else(|err| panic!("okf_ingest through live Brocart failed: {err}"));
    let ingest: Value = serde_json::from_str(&ingest).expect("ingest answer is JSON");
    let concept_id = ingest["concept_id"].as_str().expect("ingest returns a concept_id").to_string();
    eprintln!("ingested {concept_id}");

    let search = tool_named(&tools, TOOL_SEARCH)
        .call(
            args(&[
                ("query", json!("glaciers carve valleys moraines")),
                ("limit", json!(5)),
                ("target", json!("chunks")),
                ("rank", json!("none")),
            ]),
            &ctx,
        )
        .await
        .unwrap_or_else(|err| panic!("okf_search through live Brocart failed: {err}"));
    let search: Value = serde_json::from_str(&search).expect("search answer is JSON");
    let hits = search.as_array().expect("search returns hits");
    assert!(!hits.is_empty(), "search returned no hits: {search}");
    assert!(
        hits.iter().any(|hit| hit.to_string().to_lowercase().contains("glacier")),
        "search hits do not mention the glacier: {search}"
    );

    let read = tool_named(&tools, TOOL_READ)
        .call(args(&[("concept_id", json!(concept_id)), ("include", json!("body"))]), &ctx)
        .await
        .unwrap_or_else(|err| panic!("okf_read through live Brocart failed: {err}"));
    let read: Value = serde_json::from_str(&read).expect("read answer is JSON");
    assert_eq!(read["title"], json!("Glacier"), "read returned the wrong concept: {read}");

    brocart.shutdown().await;
    drop(embroider);
}
