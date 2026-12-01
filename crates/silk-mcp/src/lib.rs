// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! # silk-mcp: Tier 3 tools (SILK_RUST_PLAN §13, §9.5; M-S8)
//!
//! An MCP server is someone else's process reached over a wire. This crate
//! builds **one live session per `(node_uid, server_id)`** and keeps it open
//! across runs (D19–D21); registers the tools it advertises on an ordinary
//! `ToolBox` under `<server_id>__<tool>` (D21); resolves a credential by
//! *name* at connect time and never stores the value (D22); and says out
//! loud what a server can reach, because Silk's file sandbox does not
//! describe another process (G21, D84).
//!
//! ```text
//! spec ──► McpSession ──► ToolEntry ──► McpTool ──► ToolBox
//!           (rmcp)        (floor from         (calls through the
//!                          annotations)        supervisor, always)
//!               ▲
//!               └── McpSupervisor: one actor, keyed by (node, server),
//!                   reconnects with a backoff, reports a state per node
//! ```
//!
//! * [`spec`]: what a graph carries — a transport, a command or URL, and
//!   the *name* of a credential. No secret, no socket, no session.
//! * [`session`]: one connection, its handshake, its tool/resource/prompt
//!   lists, and the timeouts that bound a wedged server.
//! * [`transports`]: the scrubbed stdio child (Job Object on Windows,
//!   process group on Unix, stderr kept for diagnosis).
//! * [`http`]: Streamable HTTP over the workspace's reqwest, with rmcp's
//!   built-in SSE fallback for older servers.
//! * [`supervisor`]: the actor that owns sessions, keeps them across runs,
//!   closes them on a node delete or a config change, and reconnects.
//! * [`tools`]: MCP tools as `silk_core::Tool`s — never re-wrapped, and
//!   calling through the supervisor so a reconnect is invisible.
//! * [`aggregator`]: the checkable tree over several servers, and the
//!   `disabled_tools` it records (D20).
//! * [`reach`]: annotations → approval floor, and the per-server reach
//!   report.
//! * [`check`]: `silk-cli mcp-check`, the support tool and the CI gate.
//!
//! What is deliberately **not** here: MCP resources and prompts exposed to
//! the model as tools (M-S10), and sampling/elicitation callbacks (a server
//! asking the model or the user for something). Both need the run's context
//! this crate is not given; listing them read-only is what Phase 4 asked
//! for.

pub mod aggregator;
pub mod check;
pub mod content;
pub mod error;
pub mod http;
pub mod reach;
pub mod session;
pub mod spec;
pub mod supervisor;
pub mod tools;
pub mod transports;

pub use error::McpError;
pub use reach::{floor_for, FileAccess, ReachReport, ToolReach};
pub use session::{McpSession, ServerView, ToolEntry};
pub use spec::{McpBundle, McpServerSpec, McpSessionRef, Transport};
pub use supervisor::{
    Connector, LiveConnector, McpSupervisor, ServerState, ServerStatus, SessionKey, SupervisorConfig,
};
pub use tools::{attach, Attached, McpTool};

/// D22: the message a person acts on when a named secret has no value.
pub use silk_models::secrets::missing_credential;
pub use silk_models::secrets::{SecretResolver, Secrets};
