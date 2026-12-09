// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! # silk-ledger: what Silk remembers (SILK_RUST_PLAN §7)
//!
//! The Macrame ledgers and the plain files beside them:
//!
//! * [`LedgerRegistry`]: one handle per file per process, refcounted, each
//!   file stamped with its kind so a wrong-kind open says so (D62);
//! * [`TaskLedger`]: the plan, its tasks and its revision log, with
//!   read-check-assert decisions under a per-file lock (D63–D66);
//! * [`HistoryLedger`]: runs and turns as concepts, compaction as
//!   supersession, and keyword [`recall`](HistoryLedger::recall) (§17);
//! * [`TranscriptLedger`]: the full context as a tree, with append, build,
//!   rewind and fork (T11);
//! * [`CostLedger`], [`RunSink`] and [`SpillWriter`]: spend per run, the
//!   redacted event log, and large tool results on disk.
//!
//! Python Silk writes the task and history ledgers with the same
//! `macrame-db` 0.22 behind PyO3, and this crate writes Python's model
//! concept for concept, so a file either side wrote opens on the other.
//! The JSONL and spill files are Python's byte layout too.
//!
//! Everything that touches Macrame is async (its write actor runs on
//! tokio); the plain-file stores are synchronous and never fail a run.

pub mod cost;
pub mod error;
pub mod events;
pub mod history;
pub mod registry;
pub mod spill;
pub mod store;
pub mod task;
pub mod transcript;

pub use cost::{CostLedger, RunInfo, Spend};
pub use error::{LedgerError, Result};
pub use events::{redact, RunSink};
pub use history::{HistoryLedger, RecallHit};
pub use registry::{Ledger, LedgerHandle, LedgerKind, LedgerRegistry};
pub use spill::{preview, sweep, SpillWriter};
pub use task::{status_glyph, Commit, Conflict, Deviation, Goal, Plan, Task, TaskLedger, TaskSpec};
pub use transcript::{Entry, EntryKind, Head, Links, TranscriptLedger};
