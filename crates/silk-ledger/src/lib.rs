// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! # silk-ledger: what Silk remembers (SILK_RUST_PLAN §7)
//!
//! The workspace's session database and the plain files beside it:
//!
//! * [`LedgerRegistry`]: one handle per session database per process,
//!   refcounted over a [`SessionStore`] and its daemon lease (D3, D62);
//! * [`SessionStore`]: `<workspace>/.silk/session.okf` through `canette` (or
//!   `okf serve --mode session` when `canette` is not found),
//!   opened or started by `silk-okf`'s `OkfDaemonManager`; a server that
//!   cannot start is a typed error with the fix text (D4);
//! * [`TaskLedger`]: the plan, its tasks and its revision log, over the
//!   `plan_*` / `task_*` ops with `expected_revision`;
//! * [`HistoryLedger`]: runs, turns, compactions and keyword
//!   [`recall`](HistoryLedger::recall) over the `history_*` ops;
//! * [`TranscriptLedger`]: the full context as a tree over `transcript_*`
//!   and `blob_*`;
//! * [`CostLedger`], [`RunSink`] and [`SpillWriter`]: spend per run, the
//!   redacted event log, and large tool results on disk.
//!
//! Everything that touches the session database is async (it is an HTTP op
//! against its session server); the plain-file stores are synchronous and never fail
//! a run.

pub mod cost;
pub mod error;
pub mod events;
pub mod history;
pub mod preview;
pub mod registry;
pub mod session;
pub mod spill;
pub mod task;
pub mod time;
pub mod transcript;

/// A JSON object payload, in the order its keys were written.
pub type Payload = serde_json::Map<String, serde_json::Value>;

pub use cost::{CostLedger, RunInfo, Spend};
pub use error::{LedgerError, Result};
pub use events::{redact, RunSink};
pub use history::{HistoryLedger, RecallHit};
pub use preview::{BlobRange, PreviewCache};
pub use registry::{Ledger, LedgerHandle, LedgerKind, LedgerRegistry};
pub use session::SessionStore;
pub use spill::{preview, sweep, SpillWriter};
pub use task::{status_glyph, Commit, Conflict, Deviation, Goal, Plan, Task, TaskLedger, TaskSpec};
pub use time::{now_iso, now_timestamp};
pub use transcript::{Entry, EntryKind, Head, Links, TranscriptLedger};
