// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! # silk-nodes: Silk's node kinds
//!
//! SILK_RUST_PLAN §5.3, §15, §18. Python's `nodes/` is 16k lines, much of it Qt
//! layout; what is left is a *declaration* per kind (what it is, as data), a
//! *kernel* per kind (what it computes), a *validator* per port type, and a
//! *migration* table per kind for the graphs V6 saved. This crate is those four,
//! and it does not depend on Weave: what crosses the boundary is JSON.
//!
//! ```text
//! catalog() ─► KindEntry ─┬─ declaration()  §15.1  weave-declaration-1, with supersedes
//!                         ├─ make()         §15.2  the kernel
//!                         ├─ migrate()      §18    V6 state → this kind's state
//!                         └─ supersedes     §18    the V6 classes it replaces
//! kind_for_class("SilkTaskNode") ─► ClassKind { kind: "silk.task", role: None }
//! validate("model_handle", &value) ─► Ok(()) | PortError naming the fix
//! contract::violations(&declaration) ─► [] (the schema's rules, restated)
//! ```
//!
//! ## The layout
//!
//! * [`kernel`] — [`SilkKernel`](kernel::SilkKernel), [`SilkCx`](kernel::SilkCx),
//!   [`LiveSink`](kernel::LiveSink), `PortValues`, `Outputs`, `NodeError`,
//!   `ActionOutcome`: §15.2, shaped so `weave-silk` maps it to
//!   `weave_core::Kernel` one for one. §15.3's detached runs are the same seam
//!   with two more types: [`ComputeOutcome`](kernel::ComputeOutcome) (a node
//!   that answers now, or names the run that will) and
//!   [`DetachedLive`](kernel::DetachedLive) /
//!   [`DetachedOutcome`](kernel::DetachedOutcome) (where that run forwards to,
//!   and how it ends).
//! * [`sinks`] — `PrintSink` (what `silk-cli` prints with),
//!   `RecordingSink` (what a test reads), and `RecordingDetachedLive`.
//! * [`ports`] — `validate(port_type, &Value)` for all 23 port types in
//!   `silk-wire`, ported from Python `nodes/silk_ports.py`.
//! * [`registry`] — `catalog()`, `kind(id)`, `kind_for_class(class)`, the two
//!   ONNX aliases with their roles, and `migrate_for_class`.
//! * [`kinds`] — one module per kind (`kinds::task`).
//! * [`migrate`] — one module per kind's V6 table (`migrate::task`).
//! * [`contract`] — the `weave-declaration-1` schema copy, its digest, and the
//!   hand-written check every declaration is held to.
//! * [`declaration`] — readers for a declaration, and the two checks the fixture
//!   harness makes (migrated controls, V6 ports).
//!
//! ## Adding a kind
//!
//! The short version; `README.md` has the checklist with the files.
//!
//! 1. `declarations/<kind>.json` — the declaration, `supersedes` included.
//! 2. `src/kinds/<kind>.rs` — `DECLARATION`, `ENTRY`, the kernel.
//! 3. `src/migrate/<kind>.rs` — the V6 `widget_data` table.
//! 4. `src/registry.rs` — add the `ENTRY` to [`KINDS`](registry::KINDS).
//! 5. `tests/v6_fixtures.rs` — remove the class from `PENDING`; the harness
//!    fails until its fixture rows pass.
//!
//! ## Not here
//!
//! No renderer (`silk-gpui`, §16), no runtime manager (`silk-runtime`), no
//! Weave types. A kind that needs a pool, a ledger or a sidecar names it on a
//! port and looks it up through [`SilkCx::runtime`](kernel::SilkCx::runtime)
//! (§5); `silk-nodes` must reach none of `ort`, `lbug`, `pyo3` or Qt, and
//! `cargo xtask pins` checks that alongside `silk-runtime`.

pub mod contract;
pub mod declaration;
pub mod kernel;
pub mod kinds;
pub mod migrate;
pub mod ports;
pub mod registry;
pub mod sinks;

pub use contract::{violations, DECLARATION_SCHEMA, DECLARATION_SCHEMA_SHA256};
pub use declaration::{migrated_violations, port_violations};
pub use kernel::{
    ActionOutcome, ComputeOutcome, DetachedLive, DetachedOutcome, LiveSink, NodeError, Outputs, PortValues,
    SilkCx, SilkKernel,
};
pub use ports::{validate, PortError};
pub use registry::{
    catalog, class_kinds, kind, kind_for_class, migrate_for_class, ClassKind, KindEntry, ALIASES, KINDS,
};
pub use sinks::{Frame, PrintSink, RecordingDetachedLive, RecordingSink};
