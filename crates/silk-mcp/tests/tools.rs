// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! MCP tools as ordinary Silk tools (D20–D21, §9.5): the namespacing, the
//! floor the approval gate reads, the `disabled_tools` of the Aggregator,
//! and a batch that runs through the real `ToolBox`.

mod support;

use std::sync::Arc;

use silk_core::{BatchCtx, Floor, ToolBox, ToolRegistry};
use silk_mcp::{
    attach, Attached, McpBundle, McpServerSpec, McpSessionRef, McpSupervisor, SecretResolver,
    SupervisorConfig,
};
use silk_models::secrets::Secrets as ModelSecrets;
use silk_wire::ToolCall;

fn spec(env: &[(&str, &str)]) -> McpServerSpec {
    McpServerSpec {
        env: env.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        ..McpServerSpec::stdio("mcp", "in-proc", &[])
    }
}

async fn setup(
    connector: Arc<support::InProcConnector>,
    bundle: McpBundle,
) -> (ToolBox, McpSupervisor, Attached) {
    let supervisor = McpSupervisor::start(
        SupervisorConfig::new(Arc::new(ModelSecrets::environment_only()) as Arc<dyn SecretResolver>)
            .with_connector(connector),
    );
    for reference in &bundle.servers {
        supervisor.open(&reference.node_uid, spec(&[])).await.unwrap();
    }
    for _ in 0..100 {
        let statuses = supervisor.status(None).await;
        if !statuses.is_empty() && statuses.iter().all(|s| s.state.is_ready()) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let mut toolbox = ToolBox::new();
    let attached = attach(&mut toolbox, &supervisor, &bundle).await;
    (toolbox, supervisor, attached)
}

fn one_server_bundle() -> McpBundle {
    McpBundle::default().with_server(McpSessionRef::new("node1", "mcp"))
}

#[tokio::test]
async fn attach_registers_every_tool_under_its_namespace() {
    let connector = support::InProcConnector::new();
    let (toolbox, _supervisor, attached) = setup(connector, one_server_bundle()).await;
    assert_eq!(
        attached.names,
        ["mcp__bare", "mcp__boom", "mcp__read_file", "mcp__web_search", "mcp__write_file"]
    );
    assert_eq!(toolbox.names(), attached.names.as_slice());
    assert_eq!(attached.catalog.len(), 5);
    // The reach notice is said once, where the tools become callable.
    assert!(attached.notes.iter().any(|n| n.contains("write_file")), "{:?}", attached.notes);
}

#[tokio::test]
async fn the_floor_the_gate_asks_about_comes_from_the_annotations() {
    let connector = support::InProcConnector::new();
    let (toolbox, _supervisor, _attached) = setup(connector, one_server_bundle()).await;
    let floor = |name: &str| toolbox.get(name).expect(name).floor();
    assert_eq!(floor("mcp__read_file"), Floor::ReadOnly);
    assert_eq!(floor("mcp__write_file"), Floor::Mutating);
    assert_eq!(floor("mcp__web_search"), Floor::External);
    assert_eq!(floor("mcp__bare"), Floor::External);
}

#[tokio::test]
async fn a_disabled_tool_keeps_its_session_but_is_not_registered() {
    let connector = support::InProcConnector::new();
    let bundle = McpBundle { disabled_tools: ["mcp__web_search".to_string()].into(), ..one_server_bundle() };
    let (toolbox, supervisor, attached) = setup(connector, bundle).await;
    assert!(!attached.names.contains(&"mcp__web_search".to_string()));
    assert_eq!(attached.names.len(), 4);
    assert!(toolbox.get("mcp__web_search").is_none());
    // D20: switching a tool off is not a reason to tear the server down.
    let session = supervisor.session(&("node1".into(), "mcp".into())).await.unwrap();
    assert!(!session.is_closed());
    assert_eq!(session.tools().len(), 5);
}

#[tokio::test]
async fn a_whole_server_that_is_switched_off_contributes_nothing() {
    let connector = support::InProcConnector::new();
    let bundle = McpBundle { disabled_servers: ["mcp".to_string()].into(), ..one_server_bundle() };
    let (toolbox, _supervisor, attached) = setup(connector, bundle).await;
    assert!(attached.is_empty());
    assert!(toolbox.names().is_empty());
}

#[tokio::test]
async fn an_mcp_tool_runs_through_the_real_toolbox() {
    let connector = support::InProcConnector::new();
    let (toolbox, _supervisor, _attached) = setup(connector.clone(), one_server_bundle()).await;
    let (ctx, _events) = BatchCtx::detached();
    let call = |id: &str, name: &str, args: serde_json::Value| ToolCall {
        call_id: id.to_string(),
        tool_name: name.to_string(),
        tool_args: args.as_object().cloned().unwrap_or_default(),
    };
    let calls = vec![
        call("1", "mcp__read_file", serde_json::json!({"path": "a.txt"})),
        call("2", "mcp__boom", serde_json::json!({})),
        call("3", "mcp__not_a_tool", serde_json::json!({})),
    ];
    let results = toolbox.execute_batch(calls, &ctx).await;
    assert_eq!(results.len(), 3, "I1: one result per call");
    assert_eq!(results[0].result, "read a.txt");
    assert!(!results[0].error);
    // A tool that ran and failed is a failed result with the server's words.
    assert!(results[1].error);
    assert!(results[1].result.contains("does not exist"), "{}", results[1].result);
    // A name nobody offers names the roster, as every ToolBox error does.
    assert!(results[2].error);
    assert!(results[2].result.contains("not registered"), "{}", results[2].result);
    assert!(connector.calls() >= 2, "the calls reached the server");
}

#[tokio::test]
async fn a_server_that_is_not_up_is_a_note_not_a_failure() {
    let connector = support::InProcConnector::new();
    let supervisor = McpSupervisor::start(
        SupervisorConfig::new(Arc::new(ModelSecrets::environment_only()) as Arc<dyn SecretResolver>)
            .with_connector(connector),
    );
    // Opened but never waited for: the attach sees no session yet.
    let bundle = one_server_bundle();
    let mut toolbox = ToolBox::new();
    let attached = attach(&mut toolbox, &supervisor, &bundle).await;
    assert!(attached.is_empty());
    assert!(attached.notes.iter().any(|n| n.contains("not connected")), "{:?}", attached.notes);
}

#[tokio::test]
async fn two_nodes_claiming_one_server_id_is_said_out_loud() {
    let connector = support::InProcConnector::new();
    let bundle = one_server_bundle().with_server(McpSessionRef::new("node2", "mcp"));
    // `with_server` replaces by server id, so build the collision by hand:
    // two refs with the same id and different nodes is what a graph with
    // two MCP Server nodes both called "mcp" produces.
    let bundle = McpBundle {
        servers: vec![McpSessionRef::new("node1", "mcp"), McpSessionRef::new("node2", "mcp")],
        ..bundle
    };
    let (mut toolbox, _supervisor, attached) = setup(connector, bundle).await;
    assert!(attached.notes.iter().any(|n| n.contains("two MCP nodes")), "{:?}", attached.notes);
    assert_eq!(attached.names.len(), 5, "one server's tools, not two");
    let _ = &mut toolbox;
}
