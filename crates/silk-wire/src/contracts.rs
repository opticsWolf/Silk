// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The Weave contract files Silk vendors (SILK_RUST_PLAN R3).
//!
//! Silk does not depend on Weave, but it must speak two of its contracts:
//! `weave:fn@1.0` (WASM tools are function components) and
//! `weave-declaration-2` (Silk's node kinds declare themselves to Weave).
//! Byte copies live in the repository's `contracts/` folder, laid out as in
//! Weave's `crates/weave-contracts/contracts/`, and a test holds each
//! copy to the SHA-256 below. A changed file in Weave is a new revision
//! there, and a new copy plus a new digest here.

/// One vendored contract file.
#[derive(Clone, Copy, Debug)]
pub struct Vendored {
    /// The revision, as Weave's table names it.
    pub revision: &'static str,
    /// The path under the repository's `contracts/`.
    pub path: &'static str,
    /// SHA-256 of the file's bytes.
    pub sha256: &'static str,
}

/// `weave:fn@1.0`, stable in Weave.
pub const WEAVE_FN_1_0: Vendored = Vendored {
    revision: "weave-fn 1.0",
    path: "weave-fn/1.0/fn.wit",
    sha256: "ef306c71389350a3ef696e861c1b0c2da0995167b2b3f45d2cb0444e76a43028",
};

/// `weave-declaration 2.0-draft`. A draft in Weave: this digest moves with
/// it until it is frozen.
pub const WEAVE_DECLARATION_2_0: Vendored = Vendored {
    revision: "weave-declaration 2.0-draft",
    path: "weave-declaration/2.0-draft/declaration.schema.json",
    sha256: "6fff965bb69fdd794d58ef712b1a253cba461b00822f7e312dc56823d0e92c27",
};

/// Every vendored file.
pub const VENDORED: [Vendored; 2] = [WEAVE_FN_1_0, WEAVE_DECLARATION_2_0];
