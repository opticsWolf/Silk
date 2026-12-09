// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! # silk-wire: what travels between Silk's nodes
//!
//! Every value on a Silk wire is a plain descriptor: it can be shown in a
//! tooltip, saved, diffed, sent to another process and checked by its port's
//! validator. It never holds a socket, a thread, a pool or a closure; live
//! resources are looked up by the ids inside it when a run needs them
//! (SILK_RUST_PLAN §5).
//!
//! This crate holds only `serde` types — plus the `strum` derives that spell an
//! enum's wire word once, a proc macro with no runtime behind it — so every
//! other Silk crate and Weave's adapter can share them without pulling in a
//! runtime:
//!
//! * [`ports`]: the 23 port types and their canvas colours.
//! * [`ids`]: run, session, node and agent ids.
//! * [`event`]: the stream-event vocabulary and its envelope, with type
//!   strings identical to Python Silk's `stream_events.py`.
//! * [`stream`]: the typed events, with Python's field names.
//! * [`message`]: `AgentMessage`, as Python's `messaging.py` writes it.
//! * [`tool`]: a tool call and its result.
//! * [`contracts`]: the Weave contract files Silk vendors, by digest.

pub mod contracts;
pub mod event;
pub mod ids;
pub mod message;
pub mod ports;
pub mod stream;
pub mod tool;

pub use event::{Envelope, EventType, Outcome, WireEvent};
pub use ids::{AgentId, NodeUid, RunId, SessionId};
pub use message::AgentMessage;
pub use ports::{PortType, PORT_TYPES};
pub use stream::StreamEvent;
pub use tool::{ToolCall, ToolResult};
