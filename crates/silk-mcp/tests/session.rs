// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! One session, end to end over an in-process server (§19.6): listing, the
//! namespacing of D21, the floors of D77, redirection of content, the
//! resources and prompts of M-S10 (roster, reading, rendering, and what a
//! server without the capability says), and closing.

mod support;

use serde_json::{json, Map as JsonMap, Value as J};
use silk_core::Floor;
use silk_mcp::{McpError, McpServerSpec, ReachReport, ToolEntry};

fn spec() -> McpServerSpec {
    McpServerSpec::stdio("mcp", "in-proc", &[])
}

fn args(value: J) -> Option<JsonMap<String, J>> {
    value.as_object().cloned()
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
async fn every_page_of_a_resource_roster_is_listed() {
    let (session, _server) = support::start(spec()).await.unwrap();
    // Two pages of one entry each: a client that stopped at the first cursor
    // would see `hello.txt` alone.
    let uris: Vec<&str> = session.resources().iter().map(|r| r.uri.as_str()).collect();
    assert_eq!(uris, [support::HELLO_URI, support::LOGO_URI]);
    assert_eq!(session.resources()[0].name, "hello.txt");
    assert_eq!(session.resources()[0].mime_type.as_deref(), Some("text/plain"));
    // The templates are a second paginated list, cached alongside them.
    let templates: Vec<&str> = session.resource_templates().iter().map(|t| t.uri_template.as_str()).collect();
    assert_eq!(templates, ["file:///notes/{path}", "file:///logs/{date}"]);
    assert_eq!(session.resource_templates()[0].mime_type.as_deref(), Some("text/markdown"));
    assert!(session.listing_notes().is_empty(), "{:?}", session.listing_notes());
}

#[tokio::test]
async fn a_text_resource_is_its_text() {
    let (session, _server) = support::start(spec()).await.unwrap();
    let rendered = session.read_resource(support::HELLO_URI).await.unwrap();
    assert_eq!(rendered.uri, support::HELLO_URI);
    assert_eq!(rendered.mime_type.as_deref(), Some("text/plain"));
    assert_eq!(rendered.parts, ["hello"]);
    assert_eq!(rendered.text, "hello");
    assert!(!rendered.has_blob);
    assert!(!rendered.truncated);
    assert!(!rendered.is_empty());
}

#[tokio::test]
async fn a_blob_resource_is_described_rather_than_inlined() {
    let (session, _server) = support::start(spec()).await.unwrap();
    let rendered = session.read_resource(support::LOGO_URI).await.unwrap();
    assert!(rendered.has_blob);
    assert_eq!(rendered.uri, support::LOGO_URI);
    assert_eq!(rendered.mime_type.as_deref(), Some("image/png"));
    assert!(rendered.text.contains("image/png"), "{}", rendered.text);
    assert!(rendered.text.contains("4 bytes of base64"), "{}", rendered.text);
    assert!(!rendered.text.contains("AAAA"), "the base64 is not in the transcript: {}", rendered.text);
}

#[tokio::test]
async fn a_template_instance_is_read_by_the_uri_it_names() {
    let (session, _server) = support::start(spec()).await.unwrap();
    let rendered = session.read_resource("file:///notes/today.md").await.unwrap();
    // The server's echo wins over what was asked for: it may have served a
    // template, and the URI it read is the one that exists.
    assert_eq!(rendered.uri, "file:///notes/today.md");
    assert_eq!(rendered.text, "today's notes");
}

#[tokio::test]
async fn an_unknown_resource_says_which_uri_and_is_not_a_transport_failure() {
    let (session, _server) = support::start(spec()).await.unwrap();
    let error = session.read_resource(support::MISSING_URI).await.unwrap_err();
    assert!(matches!(error, McpError::Resource { .. }), "{error}");
    assert!(error.to_string().contains(support::MISSING_URI), "{error}");
    assert!(error.to_string().contains("no such resource"), "{error}");
    assert!(!error.is_transport(), "a refusal is not a reason to reconnect");
}

#[tokio::test]
async fn every_page_of_a_prompt_roster_is_listed() {
    let (session, _server) = support::start(spec()).await.unwrap();
    let names: Vec<&str> = session.prompts().iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["greet", "pair"]);
    assert_eq!(session.prompts()[0].description.as_deref(), Some("Say hello to someone."));
    let arguments = session.prompts()[0].arguments.clone().unwrap_or_default();
    let declared: Vec<(&str, Option<bool>)> =
        arguments.iter().map(|a| (a.name.as_str(), a.required)).collect();
    assert_eq!(declared, [("who", Some(true)), ("style", Some(false))]);
}

#[tokio::test]
async fn a_parameterized_prompt_renders_every_message_with_its_role() {
    let (session, _server) = support::start(spec()).await.unwrap();
    let rendered = session.get_prompt("greet", args(json!({"who": "Silk"}))).await.unwrap();
    assert_eq!(rendered.name, "greet");
    assert_eq!(rendered.description.as_deref(), Some("A greeting"));
    assert_eq!(rendered.messages.len(), 1);
    assert_eq!(rendered.messages[0].role, "user");
    assert_eq!(rendered.messages[0].text, "Hello Silk");
    assert_eq!(rendered.text, "Hello Silk");
}

#[tokio::test]
async fn a_prompt_with_no_arguments_is_asked_with_none() {
    let (session, _server) = support::start(spec()).await.unwrap();
    // No arguments at all is not the same as an empty object: the server is
    // asked for the prompt, not for a prompt with nothing filled in.
    let rendered = session.get_prompt("greet", None).await.unwrap();
    assert_eq!(rendered.text, "Hello world", "the server's own default");
    let pair = session.get_prompt("pair", None).await.unwrap();
    assert_eq!(pair.messages.len(), 2);
    assert_eq!(pair.messages[1].role, "assistant");
    assert_eq!(pair.text, "Show two lines.\n\nline one");
}

#[tokio::test]
async fn an_unknown_prompt_says_which_name_and_is_not_a_transport_failure() {
    let (session, _server) = support::start(spec()).await.unwrap();
    let error = session.get_prompt(support::MISSING_PROMPT, None).await.unwrap_err();
    assert!(matches!(error, McpError::Prompt { .. }), "{error}");
    assert!(error.to_string().contains(support::MISSING_PROMPT), "{error}");
    assert!(error.to_string().contains("no such prompt"), "{error}");
    assert!(!error.is_transport());
}

#[tokio::test]
async fn a_server_without_the_capability_says_so_before_the_wire() {
    let (session, _server) = support::start_with(spec(), support::Caps::ToolsOnly).await.unwrap();
    assert!(!session.server().has_resources);
    assert!(!session.server().has_prompts);
    assert!(session.resources().is_empty());
    assert!(session.resource_templates().is_empty());
    assert!(session.prompts().is_empty());
    // Not a method-not-found from the server: the session knows it never
    // claimed the capability, and says so in words a person can act on.
    let error = session.read_resource(support::HELLO_URI).await.unwrap_err();
    assert!(error.to_string().contains("resources capability"), "{error}");
    let error = session.get_prompt("greet", None).await.unwrap_err();
    assert!(error.to_string().contains("prompts capability"), "{error}");
}

#[tokio::test]
async fn refreshing_re_reads_every_roster() {
    let (mut session, _server) = support::start(spec()).await.unwrap();
    session.refresh().await.unwrap();
    assert_eq!(session.tools().len(), 5);
    assert_eq!(session.resources().len(), 2);
    assert_eq!(session.resource_templates().len(), 2);
    assert_eq!(session.prompts().len(), 2);
    assert!(session.listing_notes().is_empty(), "{:?}", session.listing_notes());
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
