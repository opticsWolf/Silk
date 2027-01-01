// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.mcp_server` (§15.1 row 35): `SilkMCPServerNode`, form **D**.
//!
//! The node owns **one live session** to one MCP server and hands it downstream
//! as a handle (D19). The connection is the runtime's: `silk-runtime` holds one
//! `McpSupervisor`, keyed by `(node_uid, server_id)`, so derived ToolBoxes attach
//! to the same open session — one server means one handshake however many agents
//! use it — and the node holds no process, socket or client of its own.
//!
//! Attaching an MCP server through the ToolBox recipe is what this exists to
//! avoid: recipes are replayed per derived ToolSet, per agent, per evaluation,
//! so a stdio server would be respawned constantly and a remote one
//! re-authenticated for every tool call.
//!
//! ## Credentials are named, never typed in
//!
//! D22: the field holds the *name* of an environment variable or an entry in
//! `~/.weave/silk/secrets.json`, resolved at connect time. A graph file or preset
//! built from this node stays shareable by construction.
//!
//! ## The wire value is a session reference, not a session
//!
//! `mcp_servers` carries `McpSessionRef { node_uid, server_id }` (§5.1) — data
//! that can be saved, diffed and validated, with the live session looked up by
//! its key when a run needs it. So this node's output is `silk-mcp`'s own
//! `McpBundle` plus this server, and what it reports about the connection comes
//! from the supervisor's `ServerStatus`.
//!
//! ## Missing service
//!
//! Connecting needs the runtime's supervisor. With no runtime attached — a
//! context with none, §5 — everything up to the connect is done first (the spec,
//! its validation, the wire shape) and then `compute` names the service it
//! needed. A *server* that will not come up is a different case, and stays what
//! Python made it: a status line, never a failed node — one unreachable server
//! must not take the graph down with it.

use serde_json::{json, Value};
use silk_mcp::{McpBundle, McpServerSpec, McpSessionRef, ServerState, Transport};

use crate::kernel::{detached_error, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::parse_declaration;

/// The kind's declaration (`declarations/silk.mcp_server.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.mcp_server.json");

/// The default server id, as V6's field default (Python's `"mcp"`).
pub const DEFAULT_ID: &str = "mcp";

/// The default transport, as V6's choice's default (Python's `STDIO`).
pub const DEFAULT_TRANSPORT: &str = "stdio";

/// What a compute without a runtime says: the bridge's own sentence, naming the
/// call rather than the crate's internals. A test holds it to
/// [`detached_error`].
pub const NO_SESSION: &str =
    "connecting to an MCP server needs Silk's runtime and this node was computed without one";

/// What [`SilkCx::wait`] names for the reconcile: the connect this node asks for.
pub const CONNECTING: &str = "connecting to an MCP server";

/// How long one reconcile gets. A server that will not come up reports for
/// itself (Python's rule: a status line, never a failed node), so this only
/// bounds a supervisor that stopped answering — a stdio handshake is seconds,
/// not minutes.
pub const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// How long the node waits for a server that is still starting, so its status
/// and the nodes after it see the outcome. A server that needs longer is handed
/// on anyway: a run looks the live session up by its key.
pub const SETTLE_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// `silk.mcp_server`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.mcp_server", declaration: DECLARATION, make: new_kernel };

/// A new `silk.mcp_server` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(McpServerKernel)
}

/// The server description these inputs describe (D22-safe: a credential *name*).
///
/// Python's `spec_from`, with its two defaults kept: an unwired `server_id` is
/// `mcp` and an unwired `transport` is `stdio`, so a node somebody dropped on the
/// canvas and wired nothing into still describes a server.
pub fn spec_from(inputs: &PortValues) -> Result<McpServerSpec, NodeError> {
    let transport = text_or(inputs, "transport", DEFAULT_TRANSPORT)?;
    let transport = Transport::parse(&transport).map_err(|error| NodeError::new(error.to_string()))?;
    Ok(McpServerSpec {
        id: text_or(inputs, "server_id", DEFAULT_ID)?,
        transport,
        command: inputs.text("command")?,
        args: inputs.text("args")?.split_whitespace().map(str::to_string).collect(),
        url: inputs.text("url")?,
        credential: inputs.text("credential")?,
        ..McpServerSpec::default()
    })
}

/// A text port, or *default* when nothing is wired or it is blank (Python's
/// `text_input(inputs, key, default)`).
fn text_or(inputs: &PortValues, port: &str, default: &str) -> Result<String, NodeError> {
    let text = inputs.text(port)?;
    Ok(if text.is_empty() { default.to_string() } else { text })
}

/// The bundle arriving on `mcp_in`, or an empty one when nothing arrives.
/// Anything else is an error: dropping it would lose the servers before this one.
fn upstream_of(inputs: &PortValues) -> Result<McpBundle, NodeError> {
    match inputs.get("mcp_in") {
        None | Some(Value::Null) => Ok(McpBundle::default()),
        Some(value) => serde_json::from_value(value.clone())
            .map_err(|error| NodeError::new(format!("'mcp_in' needs the output of an MCP node: {error}"))),
    }
}

/// Python's `f"Invalid input: {error}."`, without doubling a full stop the
/// error already ends with — `silk-mcp`'s `McpError` messages are sentences.
fn invalid_input(error: &str) -> String {
    let message = error.trim_end();
    match message.strip_suffix('.') {
        Some(body) => format!("Invalid input: {body}."),
        None => format!("Invalid input: {message}."),
    }
}

/// The kernel.
#[derive(Debug, Default)]
pub struct McpServerKernel;

impl SilkKernel for McpServerKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let upstream = upstream_of(inputs)?;
        let spec = match spec_from(inputs) {
            Ok(spec) => spec,
            Err(error) => {
                // Reported like an unreachable server: never raised.
                cx.display("status", json!(invalid_input(&error.message)));
                return Ok(Outputs::new().with("mcp", json!(upstream)));
            }
        };

        if let Some(incomplete) = spec.incomplete() {
            // A description that cannot be connected is a node to fill in, not a
            // failed node.
            cx.display("status", json!(incomplete));
            return Ok(Outputs::new().with("mcp", json!(upstream)));
        }

        let node_uid = cx.node_uid().to_string();
        let server_id = spec.id.clone();
        let wanted_uid = node_uid.clone();
        // One evaluation asks the supervisor to make this node's sessions match
        // what it now describes: unchanged is left alone, changed is restarted,
        // new is opened (D19).
        //
        // The supervisor is the runtime's, and its `reconcile` is `async`:
        // [`SilkCx::wait`] is the seam's one answer to that. The explicit
        // absence check is for the sentence — [`NO_SESSION`] is the bridge's own
        // words, held to them by a test — and for the clone the future needs to
        // outlive this call.
        let Some(supervisor) = cx.runtime().map(|runtime| runtime.mcp.clone()) else {
            return Err(detached_error(CONNECTING));
        };
        let statuses = cx.wait(CONNECTING, CONNECT_TIMEOUT, async move {
            let mut statuses = supervisor.reconcile(&wanted_uid, vec![spec]).await;
            let started = tokio::time::Instant::now();
            while started.elapsed() < SETTLE_WAIT
                && statuses.iter().any(|status| matches!(status.state, ServerState::Connecting))
            {
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                statuses = supervisor.status(Some(&wanted_uid)).await;
            }
            statuses
        })?;
        let Some(status) = statuses.iter().find(|status| status.server_id == server_id) else {
            cx.display("status", json!(format!("{server_id}: the MCP supervisor did not report it")));
            return Ok(Outputs::new().with("mcp", json!(upstream)));
        };
        cx.display("status", json!(status.line()));
        // A server that is not up is reported, never raised, and still handed on:
        // the value is a reference, the supervisor keeps trying, and this node is
        // not computed again when the server comes up. A run mounts what is live
        // by then and says which server is missing.
        let bundle = upstream.with_server(McpSessionRef::new(&node_uid, &server_id));
        Ok(Outputs::new().with("mcp", json!(bundle)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn compute(inputs: PortValues) -> (Result<Outputs, NodeError>, String) {
        let mut sink = RecordingSink::new();
        let outcome = {
            let mut cx = SilkCx::detached("uid-mcp", &mut sink);
            McpServerKernel.compute(&inputs, &mut cx)
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (outcome, status)
    }

    #[test]
    fn an_unfilled_stdio_server_is_incomplete_and_the_wire_is_unchanged() {
        let inputs =
            PortValues::new().with("mcp_in", json!({"servers": [{"node_uid": "u", "server_id": "s"}]}));
        let (outcome, status) = compute(inputs);
        let outputs = outcome.expect("an incomplete server is not a failed node");
        assert_eq!(
            outputs.get("mcp"),
            Some(&json!({"servers": [{"node_uid": "u", "server_id": "s"}],
                         "disabled_servers": [], "disabled_tools": []}))
        );
        assert!(status.starts_with("Incomplete: a stdio MCP server needs a command"), "{status}");
    }

    #[test]
    fn a_remote_server_with_no_url_is_incomplete_too() {
        let (outcome, status) = compute(PortValues::new().with("transport", "http"));
        assert!(outcome.is_ok());
        assert!(status.contains("needs a URL"), "{status}");
    }

    #[test]
    fn a_value_that_is_not_text_is_reported_and_never_raised() {
        let (outcome, status) = compute(PortValues::new().with("server_id", json!({"a": 1})));
        assert!(outcome.is_ok());
        assert_eq!(status, "Invalid input: 'server_id' needs text, got a map.");
    }

    #[test]
    fn a_transport_that_is_not_one_names_the_three_that_are() {
        let (outcome, status) = compute(PortValues::new().with("transport", "carrier-pigeon"));
        assert!(outcome.is_ok());
        assert_eq!(
            status,
            "Invalid input: 'carrier-pigeon' is not an MCP transport: a server is reached over \
             'stdio', 'http' or 'sse'."
        );
    }

    #[test]
    fn a_connectable_server_with_no_runtime_names_the_service_it_needs() {
        let inputs = PortValues::new().with("command", "python").with("args", "-m my_server --flag");
        let (outcome, _status) = compute(inputs);
        let error = outcome.expect_err("a live session is a runtime resource");
        assert_eq!(error.message, NO_SESSION);
        // One sentence, said by the bridge, not a second spelling of it here.
        assert_eq!(detached_error(CONNECTING).message, NO_SESSION);
    }

    #[test]
    fn the_description_is_pythons_spec_from() {
        let spec = spec_from(&PortValues::new()).unwrap();
        assert_eq!(spec.id, DEFAULT_ID);
        assert_eq!(spec.transport, Transport::Stdio);
        assert!(spec.args.is_empty());

        let spec = spec_from(
            &PortValues::new()
                .with("server_id", " github ")
                .with("transport", "sse")
                .with("url", "http://localhost:8000/mcp")
                .with("args", "  -m   my_server\t--flag ")
                .with("credential", "GITHUB_TOKEN"),
        )
        .unwrap();
        assert_eq!(spec.id, "github");
        assert_eq!(spec.transport, Transport::Sse);
        assert_eq!(spec.args, vec!["-m", "my_server", "--flag"], "whitespace runs split once");
        assert_eq!(spec.credential, "GITHUB_TOKEN", "a name, never a value");
        assert!(spec.is_valid());
    }

    #[test]
    fn the_bundle_arriving_on_the_wire_is_carried_through() {
        let bundle = upstream_of(&PortValues::new().with(
            "mcp_in",
            json!({"servers": [{"node_uid": "a", "server_id": "first"}], "disabled_tools": ["first__x"]}),
        ))
        .unwrap();
        assert_eq!(bundle.servers.len(), 1);
        assert_eq!(bundle.disabled_tools.len(), 1);
        assert_eq!(upstream_of(&PortValues::new()).unwrap(), McpBundle::default());
        assert_eq!(
            upstream_of(&PortValues::new().with("mcp_in", Value::Null)).unwrap(),
            McpBundle::default()
        );
        // A value that is not a bundle must not empty the wire without a word.
        let (outcome, _) = compute(PortValues::new().with("mcp_in", json!("nonsense")));
        let error = outcome.unwrap_err();
        assert!(error.message.contains("'mcp_in'"), "{}", error.message);
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = McpServerKernel::declaration();
        assert_eq!(declaration["kind"], "silk.mcp_server");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "SilkMCPServerNode: a v7 declaration aliases no V6 class"
        );
        assert_eq!(declaration["state"]["api"], 2);
    }
}
