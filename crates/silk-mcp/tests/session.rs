// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! One session, end to end over an in-process server (§19.6): listing, the
//! namespacing of D21, the floors of D77, redirection of content, resources
//! and prompts, and closing.

mod support;

use serde_json::json;
use silk_core::Floor;
use silk_mcp::{McpServerSpec, ReachReport, ToolEntry};

fn spec() -> McpServerSpec {
    McpServerSpec::stdio("mcp", "in-proc", &[])
}

#[tokio::test]
async fn a_session_lists_every_tool_under_its_namespace() {
    let (session, _server) = support::start(spec()).await.unwrap();
    let names: Vec<&str> = session.tools().iter().map(|t| t.namespaced.as_str()).collect();
    assert_eq!(names, ["mcp__bare", "mcp__boom", "mcp__read_file", "mcp__web_search", "mcp__write_file"]);
    assert!(session.tools().iter().all(|t| !t.name.starts_with("mcp__")));
    assert_eq!(session.status(), "mcp: connected, 5 tool(s)");
    assert_eq!(session.server().name, "in-proc");
    assert_eq!(session.server().version, "1.0.0");
    assert!(session.server().instructions.as_deref().unwrap_or_default().contains("test process"));
    assert!(session.server().has_tools && session.server().has_resources && session.server().has_prompts);
}

#[tokio::test]
async fn annotations_decide_the_floor() {
    let (session, _server) = support::start(spec()).await.unwrap();
    for (name, floor) in support::expected_floors() {
        let entry = session.tools().iter().find(|t| t.name == name).expect(name);
        assert_eq!(entry.floor, floor, "{name}");
    }
}

#[tokio::test]
async fn a_call_may_use_the_namespaced_name_or_the_servers_own() {
    let (session, _server) = support::start(spec()).await.unwrap();
    let namespaced =
        session.call("mcp__read_file", json!({"path": "a.txt"}).as_object().cloned().unwrap()).await.unwrap();
    assert_eq!(namespaced.text, "read a.txt");
    let bare =
        session.call("read_file", json!({"path": "b.txt"}).as_object().cloned().unwrap()).await.unwrap();
    assert_eq!(bare.text, "read b.txt");
    let wrote = session.call("write_file", serde_json::Map::new()).await.unwrap();
    assert_eq!(wrote.text, "wrote it");
    assert!(!wrote.is_error);
}

#[tokio::test]
async fn a_tool_that_fails_is_the_servers_own_words() {
    let (session, _server) = support::start(spec()).await.unwrap();
    let rendered = session.call("boom", serde_json::Map::new()).await.unwrap();
    assert!(rendered.is_error);
    assert_eq!(rendered.text, "the row does not exist");
    assert_eq!(rendered.into_result("mcp__boom"), Err("the row does not exist".to_string()));
    // A name no server offers is a protocol error, not a silent success.
    let error = session.call("mcp__nope", serde_json::Map::new()).await.unwrap_err();
    assert!(error.to_string().contains("no such tool"), "{error}");
}

#[tokio::test]
async fn an_allow_list_is_applied_before_the_role_gate() {
    let spec = McpServerSpec { allowed_tools: Some(vec!["read_file".to_string()]), ..spec() };
    let (session, _server) = support::start(spec).await.unwrap();
    assert_eq!(session.tools().len(), 1);
    assert_eq!(session.tools()[0].namespaced, "mcp__read_file");
    // A tool outside the list cannot be called by its bare name either.
    let error = session.call("write_file", serde_json::Map::new()).await.unwrap_err();
    assert!(error.to_string().contains("allowed_tools"), "{error}");
}

#[tokio::test]
async fn resources_and_prompts_are_listed_and_readable() {
    let (session, _server) = support::start(spec()).await.unwrap();
    assert_eq!(session.resources().len(), 1);
    assert_eq!(session.resources()[0].uri, "file:///hello.txt");
    assert_eq!(session.read_resource("file:///hello.txt").await.unwrap(), "hello");
    assert_eq!(session.prompts().len(), 1);
    assert_eq!(session.prompts()[0].name, "greet");
    let text =
        session.get_prompt("greet", json!({"who": "Silk"}).as_object().cloned().unwrap()).await.unwrap();
    assert!(text.contains("Silk"), "{text}");
}

#[tokio::test]
async fn the_reach_report_names_the_filesystem_tools_and_the_floors() {
    let (session, _server) = support::start(spec()).await.unwrap();
    let reach: ReachReport = session.reach();
    assert_eq!(reach.tools.len(), 5);
    let (writes, reads) = reach.file_tools();
    assert_eq!(writes, ["write_file"]);
    assert_eq!(reads, ["read_file"]);
    let notice = reach.notice();
    assert!(notice.contains("write_file") && notice.contains("do not apply"), "{notice}");
    assert_eq!(reach.counts().get(&Floor::ReadOnly), Some(&1));
    assert_eq!(reach.counts().get(&Floor::Mutating), Some(&1));
    assert_eq!(reach.counts().get(&Floor::External), Some(&3));
}

#[tokio::test]
async fn closing_a_session_ends_the_connection() {
    let (session, server) = support::start(spec()).await.unwrap();
    assert!(!session.is_closed());
    session.close().await;
    assert!(session.is_closed());
    // Idempotent: a second close is not an error.
    session.close().await;
    // The server's own loop ended with it.
    assert!(server.calls() == 0);
}

#[tokio::test]
async fn a_tool_entry_schema_is_what_the_model_sees() {
    let (session, _server) = support::start(spec()).await.unwrap();
    let entry: &ToolEntry = session.tools().iter().find(|t| t.name == "write_file").unwrap();
    let schema = entry.schema();
    assert_eq!(schema.name, "mcp__write_file");
    assert_eq!(schema.description, "The write_file tool.");
    assert_eq!(schema.parameters["type"], "object");
}
