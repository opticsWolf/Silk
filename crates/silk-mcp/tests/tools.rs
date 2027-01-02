// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! MCP tools as ordinary Silk tools (D20–D21, §9.5): the namespacing, the
//! floor the approval gate reads, the `disabled_tools` of the Aggregator, a
//! batch that runs through the real `ToolBox`, and the read-only resource
//! and prompt tools of M-S10 — including what a host switches off and what
//! a name collision resolves to.

mod support;

use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use silk_core::secrets::{SecretResolver, Secrets};
use silk_core::toolbox::ToolCtx;
use silk_core::{BatchCtx, Floor, RunControl, ToolBox, ToolRegistry};
use silk_mcp::{
    attach, attach_with, Attached, Expose, McpBundle, McpServerSpec, McpSessionRef, McpSupervisor,
    SupervisorConfig,
};
use silk_wire::ToolCall;

fn spec(env: &[(&str, &str)]) -> McpServerSpec {
    McpServerSpec {
        env: env.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        ..McpServerSpec::stdio("mcp", "in-proc", &[])
    }
}

fn supervisor(connector: Arc<support::InProcConnector>) -> McpSupervisor {
    McpSupervisor::start(
        SupervisorConfig::new(Arc::new(Secrets::environment_only()) as Arc<dyn SecretResolver>)
            .with_connector(connector),
    )
}

/// Poll until every server is up: a supervisor test that sleeps a fixed
/// time is a flaky test.
async fn wait_ready(supervisor: &McpSupervisor) {
    for _ in 0..100 {
        let statuses = supervisor.status(None).await;
        if !statuses.is_empty() && statuses.iter().all(|s| s.state.is_ready()) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the MCP supervisor never reported a ready session");
}

async fn setup(
    connector: Arc<support::InProcConnector>,
    bundle: McpBundle,
) -> (ToolBox, McpSupervisor, Attached) {
    setup_with(connector, bundle, Expose::default()).await
}

async fn setup_with(
    connector: Arc<support::InProcConnector>,
    bundle: McpBundle,
    expose: Expose,
) -> (ToolBox, McpSupervisor, Attached) {
    let supervisor = supervisor(connector);
    for reference in &bundle.servers {
        supervisor.open(&reference.node_uid, spec(&[])).await.unwrap();
    }
    wait_ready(&supervisor).await;
    let mut toolbox = ToolBox::new();
    let attached = attach_with(&mut toolbox, &supervisor, &bundle, expose).await;
    (toolbox, supervisor, attached)
}

fn one_server_bundle() -> McpBundle {
    McpBundle::default().with_server(McpSessionRef::new("node1", "mcp"))
}

/// The four names M-S10 generates for a server that advertises both.
const GENERATED: [&str; 4] =
    ["mcp__list_resources", "mcp__read_resource", "mcp__list_prompts", "mcp__get_prompt"];

/// Call one tool the way the ToolBox does, without a batch.
async fn call(toolbox: &ToolBox, name: &str, args: serde_json::Value) -> Result<String, String> {
    let ctx = ToolCtx {
        call_id: "c".into(),
        run_id: "r".into(),
        control: RunControl::new("test"),
        signals: Default::default(),
        decisions: Default::default(),
    };
    let tool = toolbox.get(name).unwrap_or_else(|| panic!("{name} is not registered"));
    tool.call(args.as_object().cloned().unwrap_or_default(), &ctx).await
}

#[tokio::test]
async fn attach_registers_every_tool_under_its_namespace() {
    let connector = support::InProcConnector::new();
    let (toolbox, _supervisor, attached) = setup(connector, one_server_bundle()).await;
    assert_eq!(
        attached.names,
        [
            "mcp__bare",
            "mcp__boom",
            "mcp__read_file",
            "mcp__web_search",
            "mcp__write_file",
            // M-S10: the resources and prompts, after the server's own tools.
            "mcp__list_resources",
            "mcp__read_resource",
            "mcp__list_prompts",
            "mcp__get_prompt",
        ]
    );
    assert_eq!(toolbox.names(), attached.names.as_slice());
    assert_eq!(attached.catalog.len(), 5, "the tool rows are the server's own tools");
    // The resources, templates and prompts are catalogued for the tree.
    assert_eq!(attached.catalog.resources().len(), 4, "two resources and two templates");
    assert_eq!(attached.catalog.prompts().len(), 2);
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
    // M-S10: nothing generated may raise a floor, ever.
    for name in GENERATED {
        assert_eq!(floor(name), Floor::ReadOnly, "{name}");
    }
}

#[tokio::test]
async fn a_disabled_tool_keeps_its_session_but_is_not_registered() {
    let connector = support::InProcConnector::new();
    let bundle = McpBundle { disabled_tools: ["mcp__web_search".to_string()].into(), ..one_server_bundle() };
    let (toolbox, supervisor, attached) = setup(connector, bundle).await;
    assert!(!attached.names.contains(&"mcp__web_search".to_string()));
    assert_eq!(attached.names.len(), 8, "four tools and the four generated ones");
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
    assert!(attached.catalog.resources().is_empty());
    assert!(attached.catalog.prompts().is_empty());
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
        call("1", "mcp__read_file", json!({"path": "a.txt"})),
        call("2", "mcp__boom", json!({})),
        call("3", "mcp__not_a_tool", json!({})),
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
async fn the_generated_resource_tools_list_the_roster_and_read_one_resource() {
    let connector = support::InProcConnector::new();
    let (toolbox, _supervisor, _attached) = setup(connector, one_server_bundle()).await;
    let roster = call(&toolbox, "mcp__list_resources", json!({})).await.unwrap();
    assert!(roster.contains("2 resource(s) and 2 URI template(s)"), "{roster}");
    assert!(roster.contains("file:///hello.txt — hello.txt (text/plain)"), "{roster}");
    assert!(roster.contains("file:///notes/{path} — notes (template) (text/markdown)"), "{roster}");
    assert_eq!(
        call(&toolbox, "mcp__read_resource", json!({"uri": "file:///hello.txt"})).await.unwrap(),
        "hello"
    );
    // The blob is described, not inlined: the model gets a line, not base64.
    let blob = call(&toolbox, "mcp__read_resource", json!({"uri": "file:///logo.png"})).await.unwrap();
    assert!(blob.contains("image/png") && blob.contains("bytes of base64"), "{blob}");
    assert!(!blob.contains("AAAA"), "{blob}");
}

#[tokio::test]
async fn the_generated_read_tool_names_the_uri_it_could_not_read() {
    let connector = support::InProcConnector::new();
    let (toolbox, _supervisor, _attached) = setup(connector, one_server_bundle()).await;
    // An unknown URI is the server's refusal, with the URI in it.
    let error =
        call(&toolbox, "mcp__read_resource", json!({"uri": "file:///nowhere.txt"})).await.unwrap_err();
    assert!(error.contains("file:///nowhere.txt"), "{error}");
    assert!(error.contains("no such resource"), "{error}");
    // A missing argument names the argument.
    let error = call(&toolbox, "mcp__read_resource", json!({})).await.unwrap_err();
    assert!(error.contains("'uri'"), "{error}");
}

#[tokio::test]
async fn the_generated_prompt_tools_list_the_roster_and_render_arguments() {
    let connector = support::InProcConnector::new();
    let (toolbox, _supervisor, _attached) = setup(connector, one_server_bundle()).await;
    let roster = call(&toolbox, "mcp__list_prompts", json!({})).await.unwrap();
    assert!(roster.contains("2 prompt(s)"), "{roster}");
    assert!(roster.contains("greet(who, style?) — Say hello to someone."), "{roster}");
    assert!(roster.contains("who: who to greet"), "{roster}");
    let rendered = call(&toolbox, "mcp__get_prompt", json!({"name": "greet", "arguments": {"who": "Silk"}}))
        .await
        .unwrap();
    assert_eq!(rendered, "Hello Silk");
    // A one-message prompt renders as its text; a two-message one keeps the
    // roles, because a model reading it has to tell them apart.
    assert_eq!(call(&toolbox, "mcp__get_prompt", json!({"name": "greet"})).await.unwrap(), "Hello world");
    let pair = call(&toolbox, "mcp__get_prompt", json!({"name": "pair"})).await.unwrap();
    assert_eq!(pair, "[user]\nShow two lines.\n\n[assistant]\nline one");
}

#[tokio::test]
async fn a_generated_prompt_refuses_an_argument_that_is_not_text() {
    let connector = support::InProcConnector::new();
    let (toolbox, _supervisor, _attached) = setup(connector, one_server_bundle()).await;
    // Refused here, where the message can name the argument, rather than on
    // the wire where the server says "invalid params".
    let error = call(&toolbox, "mcp__get_prompt", json!({"name": "greet", "arguments": {"who": 3}}))
        .await
        .unwrap_err();
    assert!(error.contains("'who'") && error.contains("string"), "{error}");
    let error = call(&toolbox, "mcp__get_prompt", json!({"name": "explode"})).await.unwrap_err();
    assert!(error.contains("explode") && error.contains("no such prompt"), "{error}");
}

#[tokio::test]
async fn expose_none_registers_only_the_servers_own_tools() {
    let connector = support::InProcConnector::new();
    let (toolbox, _supervisor, attached) = setup_with(connector, one_server_bundle(), Expose::none()).await;
    assert_eq!(attached.names.len(), 5);
    for name in GENERATED {
        assert!(toolbox.get(name).is_none(), "{name} is not registered");
    }
    // The catalog is a report of the wire, so it still says what the server
    // offers even when nothing generated was attached.
    assert_eq!(attached.catalog.resources().len(), 4);
    assert_eq!(attached.catalog.prompts().len(), 2);
}

#[tokio::test]
async fn a_server_without_the_capability_contributes_no_generated_tools() {
    let connector = support::InProcConnector::new();
    connector.set_caps(support::Caps::ToolsOnly);
    let (toolbox, _supervisor, attached) = setup(connector, one_server_bundle()).await;
    assert_eq!(attached.names.len(), 5, "tools only, because that is all it claimed");
    assert!(attached.catalog.resources().is_empty());
    assert!(attached.catalog.prompts().is_empty());
    for name in GENERATED {
        assert!(toolbox.get(name).is_none(), "{name} is not registered");
    }
    // The server's own tools still work: nothing about this failed.
    assert_eq!(call(&toolbox, "mcp__read_file", json!({"path": "a.txt"})).await.unwrap(), "read a.txt");
}

#[tokio::test]
async fn a_generated_name_the_server_uses_itself_is_not_shadowed() {
    let connector = support::InProcConnector::new();
    connector.set_caps(support::Caps::Shadowing);
    let (toolbox, _supervisor, attached) = setup(connector, one_server_bundle()).await;
    // The server's own `read_resource` keeps the name; Silk's is not
    // registered over it, and the collision is said once.
    assert!(
        attached.notes.iter().any(|n| n.contains("already offers a tool called")),
        "{:?}",
        attached.notes
    );
    assert!(attached.names.contains(&"mcp__list_resources".to_string()));
    // The server's tool says nothing about itself, so it earns `External`:
    // that is how a test tells the two apart.
    assert_eq!(toolbox.get("mcp__read_resource").expect("the server's own").floor(), Floor::External);
    let text = call(&toolbox, "mcp__read_resource", json!({"uri": "file:///hello.txt"})).await.unwrap();
    assert_eq!(text, "the server's own read_resource");
}

#[tokio::test]
async fn an_aggregated_catalog_sorts_every_servers_resources_and_prompts() {
    let connector = support::InProcConnector::new();
    let supervisor = supervisor(connector);
    // Two servers, opened in an order that is not the sorted one: the tree
    // must not depend on which node evaluated first.
    let refs = [McpSessionRef::new("node2", "zulu"), McpSessionRef::new("node1", "alpha")];
    for reference in &refs {
        let spec = McpServerSpec::stdio(&reference.server_id, "in-proc", &[]);
        supervisor.open(&reference.node_uid, spec).await.unwrap();
    }
    wait_ready(&supervisor).await;
    let bundle = McpBundle { servers: refs.to_vec(), ..Default::default() };
    let mut toolbox = ToolBox::new();
    let attached = attach(&mut toolbox, &supervisor, &bundle).await;
    let resources: Vec<(&str, &str)> =
        attached.catalog.resources().iter().map(|r| (r.server_id.as_str(), r.uri.as_str())).collect();
    assert_eq!(
        resources,
        [
            ("alpha", "file:///hello.txt"),
            ("alpha", "file:///logo.png"),
            ("alpha", "file:///logs/{date}"),
            ("alpha", "file:///notes/{path}"),
            ("zulu", "file:///hello.txt"),
            ("zulu", "file:///logo.png"),
            ("zulu", "file:///logs/{date}"),
            ("zulu", "file:///notes/{path}"),
        ]
    );
    let prompts: Vec<(&str, &str)> =
        attached.catalog.prompts().iter().map(|p| (p.server_id.as_str(), p.name.as_str())).collect();
    assert_eq!(prompts, [("alpha", "greet"), ("alpha", "pair"), ("zulu", "greet"), ("zulu", "pair")]);
    // And the rows say what a tree needs: a stable category, a label, and
    // whether a URI is a template.
    let first = &attached.catalog.resources()[0];
    assert_eq!(first.category, "mcp:alpha");
    assert_eq!(first.node_uid, "node1");
    assert!(!first.is_template);
    assert_eq!(first.label(), "hello.txt");
    let template = &attached.catalog.resources()[2];
    assert!(template.is_template);
    assert_eq!(template.label(), "logs (template)");
    assert_eq!(attached.catalog.prompts()[0].signature(), "greet(who, style?)");
    assert_eq!(attached.catalog.prompts()[1].signature(), "pair");
}

#[tokio::test]
async fn a_server_that_is_not_up_is_a_note_not_a_failure() {
    let connector = support::InProcConnector::new();
    let supervisor = supervisor(connector);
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
    assert_eq!(attached.names.len(), 9, "one server's tools and surfaces, not two");
    let _ = &mut toolbox;
}
