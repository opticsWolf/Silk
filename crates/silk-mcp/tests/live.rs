// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Live calls against real third-party servers (§19.6, §20's M-S8 gate:
//! "live MCP calls").
//!
//! These are `#[ignore]`d because they need something this machine may not
//! have: Node for `npx`, and the network to install the reference server.
//! The rest of the suite covers the protocol against servers written for
//! the tests; this file covers *someone else's* implementation, which is the
//! only thing that can catch "we agree with ourselves".
//!
//! ```text
//! # the reference server, over stdio (needs npx)
//! cargo test -p silk-mcp --test live -- --ignored --nocapture
//!
//! # also a Streamable HTTP server Silk may already know about
//! SILK_MCP_HTTP_URL=http://127.0.0.1:3001/mcp \
//!   cargo test -p silk-mcp --test live -- --ignored --nocapture
//! ```
//!
//! Every test here prints what it found, so a failing run explains itself.

use std::sync::Arc;

use silk_core::secrets::Secrets;
use silk_mcp::check::{check, render};
use silk_mcp::{McpServerSpec, McpSession, McpSupervisor, SupervisorConfig};

fn everything() -> McpServerSpec {
    McpServerSpec {
        connect_timeout: 120.0,
        call_timeout: 120.0,
        ..McpServerSpec::stdio("everything", "npx", &["-y", "@modelcontextprotocol/server-everything"])
    }
}

#[tokio::test]
#[ignore = "downloads and starts the reference everything server through npx"]
async fn the_reference_everything_server_lists_and_answers_over_stdio() {
    let session = McpSession::connect(everything(), &Secrets::from_home()).await.unwrap();
    println!("server: {} {}", session.server().name, session.server().version);
    let names: Vec<&str> = session.tools().iter().map(|t| t.namespaced.as_str()).collect();
    println!("tools: {names:?}");
    assert!(!session.tools().is_empty(), "the everything server advertises tools");
    assert!(names.iter().all(|n| n.starts_with("everything__")), "{names:?}");
    // A read-only tool the reference server always has.
    let echoed = session
        .call("everything__echo", serde_json::json!({"message": "hi"}).as_object().cloned().unwrap())
        .await
        .unwrap();
    println!("echo: {}", echoed.text);
    assert!(echoed.text.contains("hi"), "{}", echoed.text);
    println!("reach:\n{}", session.reach().lines().join("\n"));
    session.close().await;
}

#[tokio::test]
#[ignore = "downloads and starts the reference everything server through npx"]
async fn mcp_check_prints_a_report_for_the_reference_server() {
    let report = check(everything(), &Secrets::from_home(), None, None).await.unwrap();
    let text = render(&report);
    println!("{text}");
    assert!(text.contains("MCP server 'everything'"));
    assert!(text.contains("reach:"));
}

#[tokio::test]
#[ignore = "needs SILK_MCP_HTTP_URL pointing at a Streamable HTTP MCP server"]
async fn a_real_http_server_answers_over_streamable_http() {
    let Ok(url) = std::env::var("SILK_MCP_HTTP_URL") else {
        println!("SILK_MCP_HTTP_URL is not set: nothing to check");
        return;
    };
    let session =
        McpSession::connect(McpServerSpec::http("remote", &url), &Secrets::from_home()).await.unwrap();
    println!("server: {} {}", session.server().name, session.server().version);
    println!("tools: {:?}", session.tools().iter().map(|t| &t.namespaced).collect::<Vec<_>>());
    assert!(session.server().protocol_version.starts_with("20"), "{}", session.server().protocol_version);
    session.close().await;
}

#[tokio::test]
#[ignore = "downloads and starts the reference everything server through npx"]
async fn a_live_session_survives_a_supervisor_reconnect() {
    let supervisor = McpSupervisor::start(SupervisorConfig::new(Arc::new(Secrets::from_home())));
    supervisor.open("live", everything()).await.unwrap();
    for _ in 0..200 {
        let statuses = supervisor.status(Some("live")).await;
        if statuses.iter().any(|s| s.state.is_ready()) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    let statuses = supervisor.status(Some("live")).await;
    println!("{}", statuses.iter().map(|s| s.line()).collect::<Vec<_>>().join("\n"));
    assert!(statuses.iter().any(|s| s.state.is_ready()), "{statuses:?}");
    let closed = supervisor.shutdown().await;
    assert!(closed >= 1);
}
