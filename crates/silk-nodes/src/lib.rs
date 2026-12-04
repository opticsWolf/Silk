// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! # silk-nodes: Silk's node kinds
//!
//! SILK_RUST_PLAN §5.3, §15, §18. Python's `nodes/` is 16k lines, much of it Qt
//! layout; what is left is a *declaration* per kind (what it is, as data), a
//! *kernel* per kind (what it computes), and a *validator* per port type. This
//! crate is those three, and it does not depend on Weave: what crosses the
//! boundary is JSON.
//!
//! ```text
//! catalog() ─► KindEntry ─┬─ declaration()  §15.1  weave-declaration-1
//!                         └─ make()         §15.2  the kernel
//! kind("silk.task") ─► Some(&KindEntry)
//! legacy_v6_replacement("SilkTaskNode") ─► Some("silk.task")
//! control_violations(&declaration, &params) ─► [] (a saved graph's controls)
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
//! * [`registry`] — `catalog()`, `kind(id)`, and the V6 class table
//!   [`LEGACY_V6_CLASSES`](registry::LEGACY_V6_CLASSES) with
//!   `is_legacy_v6_class` / `legacy_v6_replacement`: a v6 `.weave` file's class
//!   is refused by name, with the kind to make instead.
//! * [`kinds`] — one module per kind (`kinds::task`).
//! * [`contract`] — the `weave-declaration-1` schema copy, its digest, and the
//!   hand-written check every declaration is held to.
//! * [`declaration`] — readers for a declaration, and
//!   [`control_violations`](declaration::control_violations): what a saved
//!   node's `params` may carry.
//!
//! ## Adding a kind
//!
//! The short version; `README.md` has the checklist with the files.
//!
//! 1. `declarations/<kind>.json` — the declaration.
//! 2. `src/kinds/<kind>.rs` — `DECLARATION`, `ENTRY`, the kernel.
//! 3. `src/registry.rs` — add the `ENTRY` to [`KINDS`](registry::KINDS), in
//!    §15.1's row order.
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
pub mod ports;
pub mod registry;
pub mod sinks;

pub use contract::{violations, DECLARATION_SCHEMA, DECLARATION_SCHEMA_SHA256};
pub use declaration::control_violations;
pub use kernel::{
    ActionOutcome, ComputeOutcome, DetachedLive, DetachedOutcome, LiveSink, NodeError, Outputs, PortValues,
    SilkCx, SilkKernel,
};
pub use ports::{validate, PortError};
pub use registry::{
    catalog, is_legacy_v6_class, kind, legacy_v6_replacement, KindEntry, LegacyV6Class, KINDS,
    LEGACY_V6_CLASSES,
};
pub use sinks::{Frame, PrintSink, RecordingDetachedLive, RecordingSink};
