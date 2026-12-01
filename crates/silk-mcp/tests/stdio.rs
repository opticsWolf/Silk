// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A real child process on stdio (§13, §19.6): the scrubbed environment,
//! the floors a server's annotations earn, a call timeout, resources and
//! prompts, and a child that dies under the session.
//!
//! The server is `src/bin/fake-mcp-server.rs` — a second implementation of
//! the wire, written by hand so it cannot agree with Silk's client by
//! accident.

use std::time::Duration;

use silk_core::secrets::Secrets;
use silk_core::Floor;
use silk_mcp::{McpError, McpServerSpec, McpSession};

fn fake_server() -> String {
    env!("CARGO_BIN_EXE_fake-mcp-server").to_string()
}

fn spec(env: &[(&str, &str)]) -> McpServerSpec {
    McpServerSpec {
        env: env.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        ..McpServerSpec::stdio("fake", &fake_server(), &[])
    }
}

fn args(value: serde_json::Value) -> serde_json::Map<String, serde_json::Value> {
    value.as_object().cloned().unwrap_or_default()
}

#[tokio::test]
async fn a_stdio_child_lists_its_tools_with_the_floors_their_annotations_earn() {
    let session = McpSession::connect(spec(&[]), &Secrets::environment_only()).await.unwrap();
    assert_eq!(session.server().name, "silk-fake");
    assert!(session.server().instructions.is_some());
    let floors: Vec<(&str, Floor)> = session.tools().iter().map(|t| (t.name.as_str(), t.floor)).collect();
    for (name, floor) in [
        ("read_file", Floor::ReadOnly),
        ("write_file", Floor::Mutating),
        ("web_search", Floor::External),
        ("unannotated", Floor::External),
        ("die", Floor::Mutating),
    ] {
        assert!(floors.contains(&(name, floor)), "{name} is not {floor:?}: {floors:?}");
    }
    assert_eq!(session.tools().len(), 10);
    session.close().await;
}

#[tokio::test]
async fn a_call_over_stdio_returns_what_the_server_said() {
    let session = McpSession::connect(spec(&[]), &Secrets::environment_only()).await.unwrap();
    let echoed = session.call("fake__echo", args(serde_json::json!({"text": "hi"}))).await.unwrap();
    assert_eq!(echoed.text, "hi");
    let sum = session.call("add", args(serde_json::json!({"a": 2, "b": 3}))).await.unwrap();
    assert_eq!(sum.text, "5");
    let failed = session.call("boom", serde_json::Map::new()).await.unwrap();
    assert!(failed.is_error);
    assert_eq!(failed.text, "the row does not exist");
    session.close().await;
}

#[tokio::test]
async fn the_child_does_not_inherit_a_credential_shaped_variable() {
    std::env::set_var("SILK_MCP_LEAKY_TOKEN", "leak-me");
    let session =
        McpSession::connect(spec(&[("SILK_FAKE_ENV", "SILK_MCP_LEAKY_TOKEN")]), &Secrets::environment_only())
            .await
            .unwrap();
    let probe = session.call("env_probe", serde_json::Map::new()).await.unwrap();
    assert_eq!(probe.text, "SILK_MCP_LEAKY_TOKEN=false");
    session.close().await;
}

#[tokio::test]
async fn a_variable_the_spec_names_reaches_the_child() {
    let session = McpSession::connect(
        spec(&[("SILK_FAKE_ENV", "SILK_HANDED_VAR"), ("SILK_HANDED_VAR", "yes")]),
        &Secrets::environment_only(),
    )
    .await
    .unwrap();
    let probe = session.call("env_probe", serde_json::Map::new()).await.unwrap();
    assert_eq!(probe.text, "SILK_HANDED_VAR=true");
    session.close().await;
}

#[tokio::test]
async fn a_wedged_call_is_abandoned_at_its_timeout() {
    let spec = McpServerSpec { call_timeout: 0.2, ..spec(&[("SILK_FAKE_SLOW_MS", "2000")]) };
    let session = McpSession::connect(spec, &Secrets::environment_only()).await.unwrap();
    let started = std::time::Instant::now();
    let error = session.call("slow", serde_json::Map::new()).await.unwrap_err();
    assert!(matches!(error, McpError::Timeout { .. }), "{error}");
    assert!(error.to_string().contains("slow"), "{error}");
    assert!(started.elapsed() < Duration::from_secs(2), "the timeout fired, not the sleep");
    session.close().await;
}

#[tokio::test]
async fn resources_and_prompts_are_listed_and_read_over_stdio() {
    let session = McpSession::connect(spec(&[]), &Secrets::environment_only()).await.unwrap();
    assert_eq!(session.resources().len(), 1);
    assert_eq!(session.resources()[0].uri, "file:///hello.txt");
    assert_eq!(session.read_resource("file:///hello.txt").await.unwrap(), "hello");
    assert_eq!(session.prompts().len(), 1);
    let prompt = session.get_prompt("greet", args(serde_json::json!({"who": "Silk"}))).await.unwrap();
    assert_eq!(prompt, "Hello Silk");
    session.close().await;
}

#[tokio::test]
async fn closing_the_session_closes_the_child() {
    let session = McpSession::connect(spec(&[]), &Secrets::environment_only()).await.unwrap();
    assert!(!session.is_closed());
    session.close().await;
    assert!(session.is_closed());
    let error = session.call("echo", serde_json::Map::new()).await.unwrap_err();
    assert!(error.to_string().contains("closed"), "{error}");
}

#[tokio::test]
async fn a_child_that_dies_mid_session_is_a_transport_failure() {
    let dir = tempfile::tempdir().unwrap();
    let crash = dir.path().join("crash");
    std::fs::write(&crash, "once").unwrap();
    let spec = spec(&[("SILK_FAKE_CRASH_FILE", crash.to_str().unwrap())]);
    let session = McpSession::connect(spec, &Secrets::environment_only()).await.unwrap();
    // The die tool exits the child after removing the marker, so the next
    // child would stay up: exactly what a reconnect test needs.
    let error = session.call("die", serde_json::Map::new()).await.unwrap_err();
    assert!(error.is_transport() || error.to_string().contains("closed"), "{error}");
    assert!(!crash.exists(), "the child removed the marker before exiting");
    for _ in 0..100 {
        if session.is_closed() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(session.is_closed(), "the session noticed the dead child");
}

#[tokio::test]
async fn a_server_without_tools_connects_and_still_lists_its_resources() {
    let session = McpSession::connect(spec(&[("SILK_FAKE_NO_TOOLS", "1")]), &Secrets::environment_only())
        .await
        .unwrap();
    assert_eq!(session.tools().len(), 0, "it never claimed tools");
    assert!(!session.server().has_tools);
    assert_eq!(session.resources().len(), 1, "and its resources are still listed");
    assert_eq!(session.prompts().len(), 1);
    assert_eq!(session.status(), "fake: connected, 0 tool(s)");
    session.close().await;
}

#[tokio::test]
async fn a_program_that_cannot_start_names_itself() {
    let spec = McpServerSpec::stdio("ghost", "silk-mcp-no-such-program", &[]);
    let error = McpSession::connect(spec, &Secrets::environment_only()).await.unwrap_err();
    assert!(matches!(error, McpError::Connect { .. }), "{error}");
    assert!(error.to_string().contains("silk-mcp-no-such-program"), "{error}");
}
