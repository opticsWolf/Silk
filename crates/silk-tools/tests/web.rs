// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The six in-process web tools end to end, entirely offline.
//!
//! Every test here either never reaches the network (argument validation, the
//! sandbox, the SSRF guard — all of which answer *before* a request) or runs on
//! a real multi-threaded Tokio runtime so that a gossamer call which started a
//! runtime of its own would panic in the test rather than in production. The one
//! test that has to reach a gossamer fetch past the guard lives in
//! `tests/web_runtime.rs`, a separate binary, because it flips an environment
//! variable that the rest of this file depends on being unset.

use std::fs;
use std::sync::Arc;

use serde_json::{json, Map, Value as J};
use silk_core::{Floor, RunControl, Tool, ToolCtx};
use silk_sandbox::{FileGrant, FileGrants, Mode, Sandbox};
use silk_tools::web_tools;

/// The six tools, in the order an agent reads them: find, verify, read, then
/// the one that writes.
const NAMES: [&str; 6] = [
    "web_search",
    "research_by_category",
    "check_sources",
    "inspect_html_page",
    "extract_document",
    "web_download",
];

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

/// One tool's reply, or its refusal.
async fn call(tools: &[Arc<dyn Tool>], name: &str, a: J) -> Result<String, String> {
    let tool = tools.iter().find(|t| t.name() == name).unwrap_or_else(|| panic!("no tool {name}"));
    tool.call(args(a), &ctx()).await
}

/// One tool's reply, parsed; a refusal fails the test with its message.
async fn ok(tools: &[Arc<dyn Tool>], name: &str, a: J) -> J {
    let out = call(tools, name, a).await.unwrap_or_else(|e| panic!("{name}: {e}"));
    serde_json::from_str(&out).unwrap_or(J::String(out))
}

/// One tool's refusal, which every test below asserts is a message and not a panic.
async fn err(tools: &[Arc<dyn Tool>], name: &str, a: J) -> String {
    match call(tools, name, a).await {
        Ok(out) => panic!("{name} was expected to refuse; it returned {out}"),
        Err(error) => error,
    }
}

fn rig() -> (tempfile::TempDir, Arc<Sandbox>) {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir_all(root.join("docs")).unwrap();
    fs::create_dir_all(root.join("secret")).unwrap();
    fs::write(root.join("docs/notes.txt"), "alpha\nbeta\n").unwrap();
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

/// A sandbox that may read everything under its root and write nothing.
fn read_only() -> (tempfile::TempDir, Arc<Sandbox>) {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let grants = FileGrants {
        root: String::new(),
        roots: vec![],
        entries: vec![FileGrant::new(root.to_string_lossy(), Mode::Read)],
    };
    let sb = Sandbox::with_grants(root, &grants).unwrap();
    (tmp, Arc::new(sb))
}

// ── 1. the catalog and its declarations ──────────────────────────────────

#[tokio::test]
async fn the_six_web_tools_are_declared_as_external_calls() {
    let (_tmp, sb) = rig();
    let tools = web_tools(sb);
    let names: Vec<String> = tools.iter().map(|t| t.name().to_string()).collect();
    assert_eq!(names, NAMES, "the six tools, in catalog order");

    for tool in &tools {
        let schema = tool.schema();
        assert_eq!(schema.name, tool.name(), "the schema names the tool");
        assert!(!tool.description().is_empty(), "{} has a description", tool.name());
        assert_eq!(
            tool.floor(),
            Floor::External,
            "{} sends its query off-machine, so its floor is External",
            tool.name()
        );
        assert_eq!(schema.parameters["type"], "object", "{} parameters are an object", tool.name());
        let properties = schema.parameters["properties"]
            .as_object()
            .unwrap_or_else(|| panic!("{} has no properties", tool.name()));
        assert!(!properties.is_empty(), "{} declares its arguments", tool.name());
        assert!(
            schema.parameters["required"].is_array(),
            "{} declares which arguments are required",
            tool.name()
        );
    }

    let download = tools.iter().find(|t| t.name() == "web_download").unwrap();
    assert!(download.sequential(), "the one that writes runs alone");
    assert!(
        download.parameters()["required"].as_array().unwrap().iter().any(|name| name == "output_path"),
        "a download names its destination"
    );
    let search = tools.iter().find(|t| t.name() == "web_search").unwrap();
    assert_eq!(search.parameters()["required"], json!(["query"]), "web_search needs only a query");
}

// ── 2. the SSRF guard, on a real multi-threaded runtime ──────────────────

/// The four URLs the guard must refuse, and the words that say why.
const HOSTILE: [&str; 4] = [
    "http://127.0.0.1:8080/secret",
    "http://localhost/admin",
    "http://169.254.169.254/latest/meta-data/",
    "file:///etc/passwd",
];

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_url_tool_refuses_loopback_link_local_and_file_without_a_request() {
    let (tmp, sb) = rig();
    let tools = web_tools(sb);
    for url in HOSTILE {
        // A URL tool's refusal is the tool's own error.
        for name in ["inspect_html_page", "extract_document"] {
            let error = err(&tools, name, json!({"url": url, "source": url})).await;
            assert!(error.contains("blocked URL"), "{name} {url}: {error}");
            assert!(error.contains("SSRF guard"), "{name} {url}: {error}");
        }
        let error = err(&tools, "web_download", json!({"source": url, "output_path": "x.bin"})).await;
        assert!(error.contains("blocked URL"), "web_download {url}: {error}");
        assert!(error.contains("SSRF guard"), "web_download {url}: {error}");

        // `check_sources` reports a verdict per URL rather than failing the
        // batch, and the verdict for a blocked URL is exactly that.
        let out = ok(&tools, "check_sources", json!({"urls": [url]})).await;
        let row = &out["results"][0];
        assert_eq!(row["status"], "blocked", "check_sources {url}: {out}");
        assert_eq!(row["alive"], false);
        let error = row["error"].as_str().unwrap_or_default();
        assert!(error.contains("blocked URL"), "check_sources {url}: {out}");
        assert!(error.contains("SSRF guard"), "check_sources {url}: {out}");
        assert_eq!(out["alive"], 0);
    }
    // Nothing was written while refusing.
    assert!(!tmp.path().join("downloads").exists(), "a refused URL writes nothing");
    assert!(!tmp.path().join("x.bin").exists());
}

// ── 3. arguments, refused with something actionable ──────────────────────

#[tokio::test]
async fn missing_and_invalid_arguments_are_refused_with_a_remedy() {
    let (_tmp, sb) = rig();
    let tools = web_tools(sb);

    let error = err(&tools, "web_search", json!({})).await;
    assert!(error.contains("`query`"), "{error}");

    let error = err(&tools, "inspect_html_page", json!({})).await;
    assert!(error.contains("`url`"), "{error}");

    let error = err(&tools, "extract_document", json!({})).await;
    assert!(error.contains("`source`"), "{error}");

    let error = err(&tools, "web_download", json!({"source": "https://example.com/a.pdf"})).await;
    assert!(error.contains("`output_path`"), "{error}");
    let error = err(&tools, "web_download", json!({"output_path": "a.pdf"})).await;
    assert!(error.contains("`source`"), "{error}");

    let error = err(&tools, "check_sources", json!({})).await;
    assert!(error.contains("`urls`"), "{error}");
    let error = err(&tools, "check_sources", json!({"urls": []})).await;
    assert!(error.contains("`urls`"), "{error}");
    let many: Vec<String> = (0..21).map(|i| format!("https://example.com/{i}")).collect();
    let error = err(&tools, "check_sources", json!({"urls": many})).await;
    assert!(error.contains("at most 20"), "{error}");
    let error = err(&tools, "check_sources", json!({"urls": ["https://example.com"], "mode": "lint"})).await;
    assert!(error.contains("'status'") && error.contains("'content'"), "{error}");

    // gossamer's own `extract_document` validation, message for message.
    let error =
        err(&tools, "extract_document", json!({"source": "docs/notes.txt", "tables_as": "xml"})).await;
    assert!(error.contains("tables_as must be 'markdown', 'csv' or 'json'"), "{error}");
    let error =
        err(&tools, "extract_document", json!({"source": "docs/notes.txt", "include_images": true})).await;
    assert!(error.contains("include_images=True requires store=True"), "{error}");
    let error = err(&tools, "extract_document", json!({"source": "docs/notes.txt", "store": true})).await;
    assert!(error.contains("`store_dir`"), "{error}");
    let error =
        err(&tools, "extract_document", json!({"source": "docs/notes.txt", "store_dir": "out"})).await;
    assert!(error.contains("store"), "{error}");

    // `web_search` knows the providers gossamer's kernels know.
    let error = err(&tools, "web_search", json!({"query": "rust", "provider": "altavista"})).await;
    assert!(error.contains("Unknown search provider"), "{error}");
    assert!(error.contains("duckduckgo"), "{error}");
}

#[tokio::test]
async fn research_routing_is_explained_rather_than_guessed() {
    let (_tmp, sb) = rig();
    let tools = web_tools(sb);

    // No query and no category: gossamer's documented discovery path is the
    // taxonomy itself, so the caller can choose a provider.
    let out = ok(&tools, "research_by_category", json!({})).await;
    let categories: Vec<&str> =
        out["categories"].as_array().unwrap().iter().filter_map(|row| row["category"].as_str()).collect();
    assert_eq!(categories, ["scholarly", "legal", "patent", "financial", "geo", "general"]);

    let error = err(&tools, "research_by_category", json!({"query": "x", "category": "astrology"})).await;
    assert!(error.contains("unknown category 'astrology'"), "{error}");
    assert!(error.contains("scholarly"), "{error}");

    // A provider outside its category is refused with the category's own list.
    let error = err(
        &tools,
        "research_by_category",
        json!({"query": "graphene", "category": "legal", "provider": "openalex"}),
    )
    .await;
    assert!(error.contains("not in category 'legal'"), "{error}");
    assert!(error.contains("courtlistener"), "{error}");

    // A key-gated or Python-only adapter says so, and never dials out.
    let error = err(
        &tools,
        "research_by_category",
        json!({"query": "graphene", "category": "patent", "provider": "epo"}),
    )
    .await;
    assert!(error.contains("no in-process route"), "{error}");
    assert!(error.contains("key-gated"), "{error}");

    // OpenAlex-native knobs are refused elsewhere: no request is made.
    let error = err(
        &tools,
        "research_by_category",
        json!({"query": "graphene", "category": "legal", "provider": "courtlistener", "filter": "x"}),
    )
    .await;
    assert!(error.contains("OpenAlex-native"), "{error}");

    // A merge and a single provider are mutually exclusive.
    let error = err(
        &tools,
        "research_by_category",
        json!({"query": "graphene", "category": "scholarly", "provider": "openalex", "providers": ["arxiv"]}),
    )
    .await;
    assert!(error.contains("mutually exclusive"), "{error}");
}

// ── 4. the sandbox, before any request ───────────────────────────────────

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_path_outside_the_sandbox_is_refused_before_the_url_is_even_checked() {
    let (tmp, sb) = rig();
    let tools = web_tools(sb);
    // The URL is one the SSRF guard would refuse too; the message must be the
    // sandbox's, which is only possible if the path is checked first.
    let loopback = "http://127.0.0.1:8080/secret";
    let outside = std::env::temp_dir().join("silk-web-escape.bin");

    let error =
        err(&tools, "web_download", json!({"source": loopback, "output_path": "../escape.bin"})).await;
    assert!(error.contains("not covered by any granted permission"), "{error}");
    assert!(!error.contains("blocked URL"), "the sandbox answers first: {error}");

    let error =
        err(&tools, "web_download", json!({"source": loopback, "output_path": outside.to_string_lossy()}))
            .await;
    assert!(error.contains("not covered by any granted permission"), "{error}");
    assert!(!outside.exists(), "nothing was written outside the root");

    let error =
        err(&tools, "inspect_html_page", json!({"url": loopback, "store_dir": "../escape-dir"})).await;
    assert!(error.contains("not covered by any granted permission"), "{error}");

    let error = err(
        &tools,
        "extract_document",
        json!({"source": loopback, "store": true, "store_dir": "../escape-dir"}),
    )
    .await;
    assert!(error.contains("not covered by any granted permission"), "{error}");

    assert!(!tmp.path().parent().unwrap().join("escape.bin").exists());
    assert!(!tmp.path().parent().unwrap().join("escape-dir").exists());
}

#[tokio::test]
async fn a_read_only_sandbox_refuses_the_write_before_the_request() {
    let (tmp, sb) = read_only();
    let tools = web_tools(Arc::clone(&sb));
    let error =
        err(&tools, "web_download", json!({"source": "http://127.0.0.1:8080/x.bin", "output_path": "x.bin"}))
            .await;
    // A sandbox with no writable grant answers with its own policy message.
    assert!(error.contains("sandbox policy"), "{error}");
    assert!(!error.contains("blocked URL"), "the sandbox answers first: {error}");

    let error =
        err(&tools, "inspect_html_page", json!({"url": "http://127.0.0.1:8080/x", "store_dir": "pages"}))
            .await;
    assert!(error.contains("sandbox policy"), "{error}");
    assert!(!tmp.path().join("pages").exists());
    assert!(!tmp.path().join("downloads").exists());
}

// ── 5. local documents, through the sandbox ──────────────────────────────

#[tokio::test]
async fn a_local_document_is_read_through_the_sandbox_and_stored_inside_it() {
    let (tmp, sb) = rig();
    let tools = web_tools(sb);

    let out = ok(&tools, "extract_document", json!({"source": "docs/notes.txt"})).await;
    assert_eq!(out["text"], "alpha\nbeta\n", "{out}");
    assert_eq!(out["format"], "text");
    assert_eq!(out["resolved"], "docs/notes.txt");

    // A blocked grant is the sandbox's refusal, not a doc parse error.
    let error = err(&tools, "extract_document", json!({"source": "secret/key.txt"})).await;
    assert!(error.contains("not covered by any granted permission"), "{error}");

    let error = err(&tools, "extract_document", json!({"source": "docs/missing.txt"})).await;
    assert!(error.contains("no file at"), "{error}");

    // `file://` is an SSRF question, and it is answered in the guard's words.
    let error = err(&tools, "extract_document", json!({"source": "file:///etc/passwd"})).await;
    assert!(error.contains("blocked URL") || error.contains("SSRF guard"), "{error}");

    // Structured extraction of a plain-text source is refused before parsing.
    let error =
        err(&tools, "extract_document", json!({"source": "docs/notes.txt", "structured": true})).await;
    assert!(error.contains("Unsupported file format '.txt'"), "{error}");

    // store writes both halves under a sandbox-checked directory.
    let out = ok(
        &tools,
        "extract_document",
        json!({"source": "docs/notes.txt", "store": true, "store_dir": "out"}),
    )
    .await;
    assert_eq!(out["stored"]["bytes_path"], "out/notes.txt", "{out}");
    assert_eq!(out["stored"]["text_path"], "out/notes.md", "{out}");
    assert_eq!(out["stored"]["chars"], 11);
    assert_eq!(fs::read_to_string(tmp.path().join("out/notes.txt")).unwrap(), "alpha\nbeta\n");
    assert_eq!(fs::read_to_string(tmp.path().join("out/notes.md")).unwrap(), "alpha\nbeta\n");

    // ... and a store directory outside the root is still refused.
    let error = err(
        &tools,
        "extract_document",
        json!({"source": "docs/notes.txt", "store": true, "store_dir": "../outside"}),
    )
    .await;
    assert!(error.contains("not covered by any granted permission"), "{error}");
}

// ── 6. no cache directory in the working tree ────────────────────────────

#[tokio::test]
async fn the_tools_never_drop_a_gossamer_cache_into_the_sandbox() {
    let (tmp, sb) = rig();
    let tools = web_tools(sb);
    let _ = call(&tools, "inspect_html_page", json!({"url": "http://127.0.0.1:1/"})).await;
    let _ = call(&tools, "check_sources", json!({"urls": ["file:///etc/passwd"]})).await;
    let _ = call(&tools, "extract_document", json!({"source": "docs/notes.txt"})).await;
    assert!(
        !tmp.path().join(".gossamer_cache").exists(),
        "gossamer's cache is only created by a CacheStore, which these tools never build"
    );
}

// ── 7. mirrors and destinations ──────────────────────────────────────────

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_download_tries_every_candidate_and_reports_what_it_refused() {
    let (tmp, sb) = rig();
    let tools = web_tools(sb);
    let error = err(
        &tools,
        "web_download",
        json!({
            "source": "http://127.0.0.1:8080/a.pdf",
            "output_path": "a.pdf",
            "fallback_urls": ["http://localhost/b.pdf", "file:///c.pdf"],
        }),
    )
    .await;
    assert!(error.contains("the download failed for every candidate"), "{error}");
    assert_eq!(error.matches("blocked URL").count(), 3, "all three were refused: {error}");
    assert!(!tmp.path().join("downloads").exists(), "nothing was written");

    // gossamer's own candidate plan refuses a mirror list that is not one.
    let error = err(
        &tools,
        "web_download",
        json!({
            "source": "http://127.0.0.1:8080/a.pdf",
            "output_path": "a.pdf",
            "fallback_urls": "nope",
        }),
    )
    .await;
    assert!(error.contains("fallback_urls must be a list"), "{error}");

    // An existing destination is only replaced on request.
    fs::create_dir_all(tmp.path().join("downloads")).unwrap();
    fs::write(tmp.path().join("downloads/a.pdf"), "old").unwrap();
    let error =
        err(&tools, "web_download", json!({"source": "http://127.0.0.1:8080/a.pdf", "output_path": "a.pdf"}))
            .await;
    assert!(error.contains("already exists"), "{error}");
    assert!(error.contains("overwrite"), "{error}");
    assert_eq!(fs::read_to_string(tmp.path().join("downloads/a.pdf")).unwrap(), "old");
}
