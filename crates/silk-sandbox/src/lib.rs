// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Silk's sandbox (SILK_RUST_PLAN §8): what a tool may touch, checked
//! where it is touched.
//!
//! * [`grants`]: file grants as data, and narrowing (I6).
//! * [`grant_store`]: durable standing grants in `grants.json` (D35).
//! * [`path`]: spellings that lie (Windows' devices, streams, verbatim
//!   paths) and resolution on disk.
//! * [`handle`]: what an open handle really is, to close the gap between
//!   checking a path and opening it.
//! * [`dirfd`]: directory handles, so a write is resolved relative to the
//!   grant it was checked against rather than by its path.
//! * [`sandbox`]: the checks file tools go through.
//! * [`locks`]: per-path and per-root locks.
//! * [`process`]: scrubbed, bounded, killable child processes.
//! * [`pins`]: approvals frozen to bytes.
//! * [`reach`]: a sandbox as WASI preopens.

pub mod dirfd;
pub mod grant_store;
pub mod grants;
pub mod handle;
pub mod locks;
pub mod path;
pub mod pins;
pub mod process;
pub mod reach;
pub mod sandbox;

pub use grant_store::{open_grant_store, open_grant_store_at, project_key, FileGrantStore};
pub use grants::{grants_from_paths, resolve_grants, FileGrant, FileGrants, Mode};
pub use locks::PathLocks;
pub use pins::{Pin, PinStatus, PinStore};
pub use process::{ChildOutput, ChildSpec};
pub use reach::{preopens, Preopen};
pub use sandbox::{Access, Limits, Resolved, Sandbox};
