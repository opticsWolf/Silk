// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! # silk-okf: Silk's OKFgraph lane
//!
//! Python Silk's `okf_graph.py`, `okf_wiring.py` and its duplicated model
//! tables, replaced by okfgraph's own types and one HTTP client
//! (SILK_RUST_PLAN §12, M-S8). What this crate adds is the part okfgraph
//! deliberately does not do from inside a GUI:
//!
//! * [`OkfDaemonManager`] — **one server per database** (§12.2). A knowledge
//!   graph gets `okf serve`; the workspace session database prefers the lean
//!   `canette` server and falls back to `okf serve --mode session` (M1b). It
//!   discovers a live owner (the CLI's, an IDE's, another window's) or starts
//!   one, waits for the record that means "ready", connects to the holder when
//!   the database is locked, and holds a lease so the daemon knows a Silk window
//!   needs it. It never kills a daemon: `--idle-exit` ends Silk's own, and
//!   someone else's keeps running.
//! * [`LaneConfig`] — §12.3's three lanes as one typed settings file. Lane A is
//!   the daemon's own model, lane B is a shared `embroider` plugin host, lane C is a
//!   GGUF behind `llama-server`. Validation is okfgraph's own, and a lane change
//!   on a pinned graph is a typed [`Refusal`] carrying okf's fix text.
//! * [`Ops`] — §12.4's ops, typed, one `POST /ops/<op>` each, plus [`jobs`] for
//!   the long ones: submit, live Server-Sent Events, cancel.
//! * [`Daemon`] — one attached graph: its URL, its record, its `/health`, its
//!   pins, its lease.
//!
//! ## What links in-process
//!
//! Only `okfgraph` with `features = ["client"]` (R4, §12.1): the async
//! `OkfClient`, discovery, the settings schema, the model registry and the typed
//! op contract. **No LadybugDB, no ONNX Runtime, no SQLite** — the graph, the
//! embeddings and the producers all live in the `okf serve` process, which is
//! why `weave-gpui.exe` can link this crate. Two checks hold that line:
//! `cargo tree -p silk-okf -e normal` and `cargo xtask pins`.
//!
//! ## Three rules, in one place
//!
//! * **One owner per database.** LadybugDB locks the file; a second `okf serve`
//!   exits with code 3 and names the holder, and Silk connects to that holder.
//!   Everything is keyed by the canonical database path ([`paths::canonical`]).
//! * **Nothing is killed.** A lease plus `--idle-exit` is the whole lifecycle
//!   (§OKF-6). Silk's teardown releases its lease and says what it left running
//!   ([`Stop`]).
//! * **Errors carry the fix.** okfgraph's `remedy` is forwarded verbatim, and
//!   Silk's own failures each name the thing to change ([`Error::fix`]).
//!
//! ## Not this crate's job
//!
//! The Knowledge Graph node, its form and its *Re-embed* button live in
//! `silk-nodes`/`silk-gpui` (M-S9). The `embroider` plugin is the lane B host,
//! built to OKF-8's external API document. This crate is the seam between them:
//! it says how to serve a graph or the session database, it does not draw one.

pub mod binary;
pub mod daemon;
pub mod discovery;
pub mod error;
mod handshake;
pub mod jobs;
pub mod lanes;
pub mod lease;
mod log_tail;
pub mod ops;
pub mod paths;

#[cfg(test)]
mod fake;

pub use binary::{find_canette, find_okf, find_session_server, OkfBinary, OkfVersion, SessionServer};
pub use daemon::{Daemon, DaemonOptions, DaemonStatus, OkfDaemonManager, Stop};
pub use discovery::{DiscoveryRecord, LockedRefusal};
pub use error::{Error, Result};
pub use handshake::pid_alive;
pub use jobs::Watch;
pub use lanes::{Counter, External, Identity, Lane, LaneConfig, Refusal};
pub use lease::LeaseKeeper;
pub use ops::Ops;

/// The typed `okf-ops/1` params and output types the wrappers in [`ops`]
/// take, re-exported so a consumer does not link `okfgraph` itself.
pub use okfgraph::meta::contract;
/// The op contract this build speaks (`okf-ops/1`).
pub use okfgraph::meta::ops::CONTRACT;

/// okfgraph's model registry view (OKF-2): the embedding, rerank and vision
/// models with their native widths, Matryoshka ladders, precision tiers,
/// vision partners and rerank limits.
///
/// Re-exported so a Silk crate reads one table instead of copying okfgraph's,
/// without taking `okfgraph` as a dependency of its own: `silk-nodes`' ONNX
/// roles and the Knowledge Graph both ask `silk_okf::models`.
pub use okfgraph::meta::models;

/// The okfgraph release this crate links; an `okf` binary must match its
/// major.minor (§12.2).
pub const OKFGRAPH_VERSION: &str = okfgraph::VERSION;
