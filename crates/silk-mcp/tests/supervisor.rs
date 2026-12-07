// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The supervisor (D19–D22): sessions that outlive a run, a state the node
//! can read, a reconnect after a crash, a close on a delete or a config
//! change, and a credential that is resolved — or refused — at connect
//! time.

mod support;

use std::sync::Arc;
use std::time::Duration;

use silk_core::secrets::{SecretResolver, Secrets};
use silk_mcp::{McpServerSpec, McpSupervisor, ServerState, SupervisorConfig, Transport};

fn spec(env: &[(&str, &str)]) -> McpServerSpec {
    McpServerSpec {
        env: env.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        ..McpServerSpec::stdio("mcp", "in-proc", &[])
    }
}

fn supervisor(connector: Arc<support::InProcConnector>) -> McpSupervisor {
    McpSupervisor::start(
        SupervisorConfig::new(Arc::new(Secrets::environment_only()) as Arc<dyn SecretResolver>)
            .with_connector(connector)
            .with_backoff(Duration::from_millis(10), Duration::from_millis(80)),
    )
}

/// Poll until `check` says the state is what the test is waiting for, or
/// give up after three seconds. A supervisor test that sleeps a fixed time
/// is a flaky test.
async fn wait_for(
    supervisor: &McpSupervisor,
    node: &str,
    what: impl Fn(&silk_mcp::ServerStatus) -> bool,
) -> silk_mcp::ServerStatus {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    loop {
        if let Some(status) = supervisor.status(Some(node)).await.into_iter().next() {
            if what(&status) {
                return status;
            }
        }
        if tokio::time::Instant::now() > deadline {
            panic!("the MCP supervisor never reached the expected state for '{node}'");
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn a_session_survives_a_re_evaluation() {
    let connector = support::InProcConnector::new();
    let supervisor = supervisor(connector.clone());
    let reference = supervisor.open("node1", spec(&[])).await.unwrap();
    assert_eq!(reference.server_id, "mcp");
    let first = supervisor.session(&("node1".into(), "mcp".into())).await.unwrap();
    let status = wait_for(&supervisor, "node1", |s| s.state.is_ready()).await;
    assert_eq!(status.tools, 5);
    assert_eq!(status.resources, 2, "every page of the roster is counted");
    assert_eq!(status.prompts, 2);
    assert!(status.notice.contains("write_file"), "{}", status.notice);

    // D19: evaluating the node again must not re-handshake.
    supervisor.open("node1", spec(&[])).await.unwrap();
    let second = supervisor.session(&("node1".into(), "mcp".into())).await.unwrap();
    assert!(Arc::ptr_eq(&first, &second), "the same session, not a new one");
    assert_eq!(connector.connects(), 1);
}

#[tokio::test]
async fn a_changed_description_closes_the_old_session_and_opens_a_new_one() {
    let connector = support::InProcConnector::new();
    let supervisor = supervisor(connector.clone());
    supervisor.open("node1", spec(&[("A", "1")])).await.unwrap();
    let first = supervisor.session(&("node1".into(), "mcp".into())).await.unwrap();
    wait_for(&supervisor, "node1", |s| s.state.is_ready()).await;

    // The unchanged spec is left alone…
    supervisor.reconcile("node1", vec![spec(&[("A", "1")])]).await;
    assert_eq!(connector.connects(), 1);

    // …and a changed one is not (D19: "it closes when its config changes").
    supervisor.reconcile("node1", vec![spec(&[("A", "2")])]).await;
    // A reconcile starts the new connect in its own task, so the session
    // exists once the state says it is ready.
    wait_for(&supervisor, "node1", |s| s.state.is_ready()).await;
    let second = supervisor.session(&("node1".into(), "mcp".into())).await.unwrap();
    assert!(!Arc::ptr_eq(&first, &second), "a config change is a new session");
    assert!(first.is_closed(), "the old session is closed, not leaked");
    assert_eq!(connector.connects(), 2);
}

#[tokio::test]
async fn a_removed_server_is_closed() {
    let connector = support::InProcConnector::new();
    let supervisor = supervisor(connector.clone());
    supervisor.open("node1", spec(&[])).await.unwrap();
    wait_for(&supervisor, "node1", |s| s.state.is_ready()).await;
    let statuses = supervisor.reconcile("node1", Vec::new()).await;
    assert!(statuses.is_empty(), "{statuses:?}");
    assert!(supervisor.session(&("node1".into(), "mcp".into())).await.is_none());
}

#[tokio::test]
async fn a_crash_is_noticed_and_reconnected_with_a_backoff() {
    let connector = support::InProcConnector::new();
    let supervisor = supervisor(connector.clone());
    supervisor.open("node1", spec(&[])).await.unwrap();
    wait_for(&supervisor, "node1", |s| s.state.is_ready()).await;
    let before = supervisor.session(&("node1".into(), "mcp".into())).await.unwrap();

    // The server process dies under the session, as a real one would.
    connector.crash_last();
    let seen = wait_for(&supervisor, "node1", |s| {
        matches!(s.state, ServerState::Reconnecting { .. } | ServerState::Ready)
    })
    .await;
    assert!(
        matches!(seen.state, ServerState::Reconnecting { .. }) || seen.state.is_ready(),
        "{:?}",
        seen.state
    );
    let after = wait_for(&supervisor, "node1", |s| s.state.is_ready()).await;
    assert_eq!(after.tools, 5, "the tool list is back");
    assert!(connector.connects() >= 2, "it reconnects");

    // And the tools the model already had keep working: they call through
    // the supervisor, not through the dead session (this is why McpTool
    // holds a key, not an Arc).
    let session = supervisor.session(&("node1".into(), "mcp".into())).await.unwrap();
    assert!(!session.is_closed());
    assert!(!Arc::ptr_eq(&before, &session));
    let rendered = supervisor
        .call(
            &("node1".into(), "mcp".into()),
            "mcp__read_file",
            serde_json::json!({"path": "x"}).as_object().cloned().unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rendered.text, "read x");
}

#[tokio::test]
async fn a_connect_that_fails_is_retried_and_then_reported_ready() {
    let connector = support::InProcConnector::new();
    connector.fail(1);
    let supervisor = supervisor(connector.clone());
    let error = supervisor.open("node1", spec(&[])).await.unwrap_err();
    assert!(error.is_transport(), "{error}");
    // The state says a retry is coming, not that the server is broken.
    let status = wait_for(&supervisor, "node1", |s| {
        matches!(s.state, ServerState::Reconnecting { .. }) || s.state.is_ready()
    })
    .await;
    assert!(status.last_error.is_some());
    let ready = wait_for(&supervisor, "node1", |s| s.state.is_ready()).await;
    assert_eq!(ready.tools, 5);
    assert_eq!(connector.connects(), 2);
}

#[tokio::test]
async fn a_missing_credential_fails_at_once_and_says_where_to_put_it() {
    let connector = support::InProcConnector::new();
    let supervisor = supervisor(connector.clone());
    let spec = McpServerSpec {
        credential: "SILK_MCP_UNSET_TOKEN".into(),
        ..McpServerSpec::http("remote", "http://127.0.0.1:9/mcp")
    };
    let error = supervisor.open("node1", spec).await.unwrap_err();
    let said = error.to_string();
    assert!(said.contains("SILK_MCP_UNSET_TOKEN"), "{said}");
    assert!(said.contains("secrets.json"), "{said}");
    // It does not retry: no amount of retrying sets a credential.
    let status = wait_for(&supervisor, "node1", |s| matches!(s.state, ServerState::Failed { .. })).await;
    assert!(status.last_error.unwrap().contains("secrets.json"));
    assert_eq!(connector.connects(), 0, "a config error is not a connect attempt");
}

#[tokio::test]
async fn a_credential_that_is_set_is_resolved_at_connect_time() {
    std::env::set_var("SILK_MCP_TEST_TOKEN", "s3cret");
    let connector = support::InProcConnector::new();
    let supervisor = supervisor(connector.clone());
    let spec = McpServerSpec {
        credential: "SILK_MCP_TEST_TOKEN".into(),
        ..McpServerSpec::http("remote", "http://127.0.0.1:9/mcp")
    };
    supervisor.open("node1", spec).await.unwrap();
    wait_for(&supervisor, "node1", |s| s.state.is_ready()).await;
    assert_eq!(connector.connects(), 1);
}

#[tokio::test]
async fn a_node_that_is_deleted_takes_its_sessions_with_it() {
    let connector = support::InProcConnector::new();
    let supervisor = supervisor(connector.clone());
    supervisor.open("node1", spec(&[])).await.unwrap();
    wait_for(&supervisor, "node1", |s| s.state.is_ready()).await;
    assert_eq!(supervisor.close_node("node1").await, 1);
    assert!(supervisor.status(None).await.is_empty());
    assert_eq!(supervisor.close_node("node1").await, 0, "closing twice is nothing");
}

#[tokio::test]
async fn a_call_without_a_session_says_why() {
    let connector = support::InProcConnector::new();
    let supervisor = supervisor(connector);
    let error = supervisor
        .call(&("node1".into(), "mcp".into()), "mcp__read_file", serde_json::Map::new())
        .await
        .unwrap_err();
    assert!(error.to_string().contains("not connected"), "{error}");
    assert!(error.to_string().contains("no session"), "{error}");
}

#[tokio::test]
async fn two_nodes_on_one_server_id_are_two_sessions() {
    let connector = support::InProcConnector::new();
    let supervisor = supervisor(connector.clone());
    supervisor.open("node1", spec(&[])).await.unwrap();
    supervisor.open("node2", spec(&[])).await.unwrap();
    wait_for(&supervisor, "node1", |s| s.state.is_ready()).await;
    wait_for(&supervisor, "node2", |s| s.state.is_ready()).await;
    assert_eq!(connector.connects(), 2, "the key is (node, server), not the server");
    assert_eq!(supervisor.status(None).await.len(), 2);
}

#[tokio::test]
async fn shutdown_closes_every_session() {
    let connector = support::InProcConnector::new();
    let supervisor = supervisor(connector);
    supervisor.open("node1", spec(&[])).await.unwrap();
    supervisor.open("node2", spec(&[])).await.unwrap();
    wait_for(&supervisor, "node1", |s| s.state.is_ready()).await;
    wait_for(&supervisor, "node2", |s| s.state.is_ready()).await;
    let closed = supervisor.shutdown().await;
    assert_eq!(closed, 2);
    // The actor is gone: further commands fail rather than hang.
    assert!(supervisor.status(None).await.is_empty());
}

#[tokio::test]
async fn a_spec_that_names_nothing_is_refused_before_anything_starts() {
    let connector = support::InProcConnector::new();
    let supervisor = supervisor(connector.clone());
    let error = supervisor
        .open("node1", McpServerSpec { transport: Transport::Stdio, ..Default::default() })
        .await
        .unwrap_err();
    assert!(error.to_string().contains("command"), "{error}");
    assert_eq!(connector.connects(), 0);
}
