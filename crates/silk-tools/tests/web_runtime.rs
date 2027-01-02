// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The `spawn_blocking` seam, proven the only way it can be: by making a real
//! gossamer call from inside a multi-threaded Tokio runtime and watching it
//! fail as a tool error instead of panicking.
//!
//! gossamer 0.14 builds runtimes of its own — `fetch`'s shared multi-threaded
//! one, and a fresh current-thread runtime per `probe_liveness` /
//! `fetch_text` call — and blocks on them. On a Tokio worker that is a panic:
//! "Cannot start a runtime from within a runtime", and, when the current-thread
//! runtime is dropped, "Cannot drop a runtime in a context where blocking is not
//! allowed". This file is the regression test for both.
//!
//! It is a binary of its own because it sets `SILK_WEB_ALLOW_PRIVATE` and
//! gossamer's `GOSSAMER_ALLOW_PRIVATE`, which the rest of the suite depends on
//! being unset. The URL is `127.0.0.1:1`, where connecting is refused at once,
//! so nothing leaves the machine and the test needs no network.

use std::sync::Arc;

use serde_json::{json, Map, Value as J};
use silk_core::{RunControl, Tool, ToolCtx};
use silk_sandbox::{FileGrant, FileGrants, Mode, Sandbox};
use silk_tools::web_tools;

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

fn tool(tools: &[Arc<dyn Tool>], name: &str) -> Arc<dyn Tool> {
    tools.iter().find(|t| t.name() == name).cloned().unwrap_or_else(|| panic!("no tool {name}"))
}

fn rig() -> (tempfile::TempDir, Arc<Sandbox>) {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let grants = FileGrants {
        root: String::new(),
        roots: vec![],
        entries: vec![FileGrant::new(root.to_string_lossy(), Mode::ReadWrite)],
    };
    let sb = Sandbox::with_grants(root, &grants).unwrap();
    (tmp, Arc::new(sb))
}

/// Every gossamer fetch path, from a two-worker Tokio runtime.
///
/// A panic anywhere inside would abort this test: `spawn_blocking`'s join is
/// what turns one into the `Err` asserted here, and the runtime's own panic
/// ("Cannot drop a runtime…") would come from the blocking thread it was moved
/// to, which is exactly the situation the tool layer exists to prevent.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gossamer_fetches_run_off_the_worker_threads_and_fail_as_messages() {
    std::env::set_var("SILK_WEB_ALLOW_PRIVATE", "1");
    std::env::set_var("GOSSAMER_ALLOW_PRIVATE", "1");
    let (tmp, sb) = rig();
    let tools = web_tools(sb);

    // The shared multi-threaded runtime: `fetch_html_full_single`.
    let error = tool(&tools, "inspect_html_page")
        .call(args(json!({"url": "http://127.0.0.1:1/page"})), &ctx())
        .await
        .expect_err("a closed port is a tool error");
    assert!(!error.contains("blocked URL"), "the guard was deliberately opened: {error}");
    assert!(
        error.contains("127.0.0.1") || error.to_lowercase().contains("request"),
        "a transport failure, not a panic: {error}"
    );

    // The same runtime, through the resource transport: `fetch_public_binary`.
    let error = tool(&tools, "web_download")
        .call(args(json!({"source": "http://127.0.0.1:1/f.pdf", "output_path": "f.pdf"})), &ctx())
        .await
        .expect_err("a closed port is a tool error");
    assert!(error.to_lowercase().contains("request") || error.contains("127.0.0.1"), "{error}");
    assert!(!tmp.path().join("downloads").exists(), "nothing was written");

    // A document fetch: the same transport, then gossamer's sniffing.
    let error = tool(&tools, "extract_document")
        .call(args(json!({"source": "http://127.0.0.1:1/x.pdf"})), &ctx())
        .await
        .expect_err("a closed port is a tool error");
    assert!(!error.contains("blocked URL"), "{error}");

    // The current-thread runtime: `probe_liveness` builds one *and drops it*,
    // which is the "Cannot drop a runtime in a context where blocking is not
    // allowed" panic if the call is ever made on a worker thread.
    let reply = tool(&tools, "check_sources")
        .call(args(json!({"urls": ["http://127.0.0.1:1/page"]})), &ctx())
        .await
        .expect("check_sources reports a verdict rather than failing the batch");
    let verdict: J = serde_json::from_str(&reply).unwrap();
    let row = &verdict["results"][0];
    assert_ne!(row["status"], "blocked", "the guard was deliberately opened: {verdict}");
    assert_eq!(row["alive"], false, "{verdict}");
    assert!(row["error"].as_str().is_some(), "a refused connection is reported: {verdict}");

    std::env::remove_var("SILK_WEB_ALLOW_PRIVATE");
    std::env::remove_var("GOSSAMER_ALLOW_PRIVATE");
}
