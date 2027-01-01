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
//! * [`transports`]: how a server is reached — the scrubbed stdio child
//!   (Job Object on Windows, process group on Unix, stderr kept for
//!   diagnosis), and Streamable HTTP through rmcp's own reqwest client with
//!   the spec's headers and the resolved credential.
//! * [`supervisor`]: the actor that owns sessions, keeps them across runs,
//!   closes them on a node delete or a config change, and reconnects.
//! * [`tools`]: MCP tools as `silk_core::Tool`s — never re-wrapped, and
//!   calling through the supervisor so a reconnect is invisible.
//! * [`resources`] and [`prompts`]: a server's resources (including its URI
//!   templates) and prompts as read-only tools (M-S10), generated per server
//!   and registered under the same namespace.
//! * [`aggregator`]: the checkable tree over several servers, the
//!   `disabled_tools` it records (D20), and the resource/prompt catalogue
//!   every server contributes to (M-S10).
//! * Mounting: [`attach`], [`attach_with`] and [`attach_filtered`] register
//!   only a bundle's permitted tools, never replace a name Silk already uses,
//!   and note a missing server together with its state. [`mountable_names`]
//!   lists what a bundle would register, for status counts.
//! * [`reach`]: annotations → approval floor, and the per-server reach
//!   report.
//! * [`check`]: `silk-cli mcp-check`, the support tool and the CI gate.
//!
//! What is deliberately **not** here: sampling and elicitation callbacks (a
//! server asking the model or the user for something). Both need the run's
//! context this crate is not given.

pub mod aggregator;
pub mod bridge;
pub mod check;
pub mod content;
pub mod error;
pub mod prompts;
pub mod reach;
pub mod resources;
pub mod session;
pub mod spec;
pub mod supervisor;
pub mod tools;
pub mod transports;

pub use error::McpError;
pub use prompts::{PromptGet, PromptList};
pub use reach::{floor_for, FileAccess, ReachReport, ToolReach};
pub use resources::{ResourceList, ResourceRead};
pub use session::{McpSession, RenderedMessage, RenderedPrompt, RenderedResource, ServerView, ToolEntry};
pub use spec::{McpBundle, McpServerSpec, McpSessionRef, Transport};
pub use supervisor::{
    Connector, LiveConnector, McpSupervisor, ServerState, ServerStatus, SessionKey, SupervisorConfig,
};
pub use tools::{attach, attach_filtered, attach_with, mountable_names, Attached, Expose, McpTool};
