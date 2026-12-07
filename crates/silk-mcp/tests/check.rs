// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `mcp-check` (§13, §20's M-S8 gate): connect to a configured server, list
//! its tools with their floors, make one call, print the reach report.

use serde_json::json;
use silk_core::secrets::Secrets;
use silk_mcp::check::{check, check_config, render};
use silk_mcp::{McpError, McpServerSpec};

fn fake_server() -> String {
    env!("CARGO_BIN_EXE_fake-mcp-server").to_string()
}

fn spec() -> McpServerSpec {
    McpServerSpec::stdio("fake", &fake_server(), &[])
}

#[tokio::test]
async fn mcp_check_lists_the_tools_the_floors_and_the_reach_of_one_server() {
    let report =
        check(spec(), &Secrets::environment_only(), Some("echo"), Some(json!({"text": "hi"}))).await.unwrap();
    assert_eq!(report.server.name, "silk-fake");
    assert_eq!(report.tools.len(), 10);
    let line = |name: &str| {
        report
            .tools
            .iter()
            .find(|(tool, _, _)| tool == name)
            .unwrap_or_else(|| panic!("{name} is missing from {:?}", report.tools))
            .clone()
    };
    assert_eq!(line("fake__read_file").1, "read-only");
    assert_eq!(line("fake__write_file").1, "mutating");
    assert_eq!(line("fake__web_search").1, "external");
    assert_eq!(line("fake__unannotated").1, "external");
    assert!(line("fake__echo").2.contains("readOnly"));
    // The probe ran and answered.
    let probe = report.probe.clone().unwrap();
    assert_eq!(probe.tool, "fake__echo");
    assert!(probe.ok, "{probe:?}");
    assert_eq!(probe.text, "hi");
    // Resources, templates and prompts are listed read-only (M-S10).
    assert_eq!(
        report.resources,
        vec![
            ("file:///hello.txt".to_string(), "hello.txt".to_string()),
            ("file:///logo.png".to_string(), "logo.png".to_string())
        ]
    );
    assert_eq!(
        report.resource_templates,
        vec![
            ("file:///notes/{path}".to_string(), "notes".to_string()),
            ("file:///logs/{date}".to_string(), "logs".to_string())
        ]
    );
    assert_eq!(report.prompts.len(), 2);
    assert!(report.notes.is_empty(), "{:?}", report.notes);
    // And what it can reach is said out loud.
    let text = render(&report);
    assert!(text.contains("MCP server 'fake' (stdio)"), "{text}");
    assert!(text.contains("probe: fake__echo"), "{text}");
    assert!(text.contains("reach:"), "{text}");
    assert!(text.contains("write_file"), "{text}");
    assert!(text.contains("do not apply"), "{text}");
    assert!(text.contains("resource templates (2)"), "{text}");
    assert!(text.contains("notes — file:///notes/{path}"), "{text}");
}

#[tokio::test]
async fn a_probe_that_does_not_need_a_name_picks_one_that_requires_no_arguments() {
    let report = check(spec(), &Secrets::environment_only(), None, None).await.unwrap();
    let probe = report.probe.unwrap();
    // `boom` is the first tool in name order whose schema requires nothing.
    assert_eq!(probe.tool, "fake__boom");
    assert!(!probe.ok);
    assert!(probe.text.contains("does not exist"), "{probe:?}");
}

#[tokio::test]
async fn a_roster_that_fails_to_list_is_printed_as_a_note() {
    let report = check(
        McpServerSpec { env: [("SILK_FAKE_FAIL_PROMPTS".to_string(), "1".to_string())].into(), ..spec() },
        &Secrets::environment_only(),
        Some("echo"),
        Some(json!({"text": "hi"})),
    )
    .await
    .unwrap();
    // The tools worked; the prompts could not be listed, and the report says
    // which of those two things happened.
    assert_eq!(report.tools.len(), 10);
    assert!(report.prompts.is_empty());
    assert_eq!(report.notes.len(), 1, "{:?}", report.notes);
    assert!(render(&report).contains("note: Listing the prompts"), "{}", render(&report));
}

#[tokio::test]
async fn a_config_file_in_the_claude_desktop_shape_is_checked() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mcp.json");
    std::fs::write(
        &path,
        serde_json::to_string(&json!({
            "mcpServers": {
                "fake": {"command": fake_server(), "args": []}
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let reports =
        check_config(&path, None, &Secrets::environment_only(), Some("add"), Some(json!({"a": 1, "b": 2})))
            .await
            .unwrap();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].spec.id, "fake");
    assert_eq!(reports[0].probe.clone().unwrap().text, "3");
    assert!(render(&reports[0]).contains("probe: fake__add"));
}

#[tokio::test]
async fn an_unknown_server_in_the_config_names_itself() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mcp.json");
    std::fs::write(&path, r#"{"mcpServers": {"fake": {"command": "echo"}}}"#).unwrap();
    let error =
        check_config(&path, Some("nope"), &Secrets::environment_only(), None, None).await.unwrap_err();
    assert!(error.to_string().contains("nope"), "{error}");
}

#[tokio::test]
async fn a_config_that_is_not_there_says_which_file() {
    let error = check_config(
        std::path::Path::new("no-such-mcp-config.json"),
        None,
        &Secrets::environment_only(),
        None,
        None,
    )
    .await
    .unwrap_err();
    assert!(error.to_string().contains("no-such-mcp-config.json"), "{error}");
}

#[tokio::test]
async fn a_credential_nobody_set_stops_a_check_with_the_fix_in_the_message() {
    let spec = McpServerSpec {
        credential: "SILK_MCP_UNSET_TOKEN".into(),
        ..McpServerSpec::http("remote", "http://127.0.0.1:9/mcp")
    };
    let error = check(spec, &Secrets::environment_only(), None, None).await.unwrap_err();
    assert!(matches!(error, McpError::Credential(_)), "{error}");
    assert!(error.to_string().contains("secrets.json"), "{error}");
}
