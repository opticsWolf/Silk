// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The vendored Weave contract files are the bytes their digests name.
//!
//! When this fails after a Weave change, copy the new revision's file from
//! Weave's `crates/weave-contracts/contracts/` and update the digest in
//! `src/contracts.rs`; never edit the copy by hand.

use std::path::PathBuf;

use sha2::{Digest, Sha256};
use silk_wire::contracts::VENDORED;

fn contracts_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../contracts")
}

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn every_vendored_file_is_the_bytes_its_digest_names() {
    for v in VENDORED {
        let path = contracts_dir().join(v.path);
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert!(!bytes.contains(&b'\r'), "{} has CRLF line ends; check .gitattributes", v.path);
        assert_eq!(
            hex(&bytes),
            v.sha256,
            "{} ({}) changed: re-copy it from Weave and update its digest",
            v.path,
            v.revision
        );
    }
}

#[test]
fn the_declaration_schema_is_the_revision_it_claims() {
    let v = silk_wire::contracts::WEAVE_DECLARATION_1_0;
    let text = std::fs::read_to_string(contracts_dir().join(v.path)).unwrap();
    let schema: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(schema["$id"], v.revision);
    assert_eq!(schema["properties"]["format"]["const"], "weave-declaration-1");
}

#[test]
fn the_function_contract_is_weave_fn_1_0() {
    let v = silk_wire::contracts::WEAVE_FN_1_0;
    let text = std::fs::read_to_string(contracts_dir().join(v.path)).unwrap();
    assert!(text.contains("package weave:fn@1.0.0"), "the package line");
    assert!(text.contains("world tool-component"), "the world");
}

/// When a Weave checkout sits next door (Silk's `../Weave`, or wherever
/// `WEAVE_CONTRACTS` points), the vendored copies are Weave's own bytes. A
/// CI run that cannot find Weave fails here instead of skipping: the whole
/// point of the check is that nobody merges a stale copy.
#[test]
fn the_copies_match_weave_when_weave_is_next_door() {
    let next_door =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../Weave/crates/weave-contracts/contracts");
    let configured = std::env::var_os("WEAVE_CONTRACTS").map(PathBuf::from);
    let weave = configured.clone().unwrap_or(next_door);
    if !weave.is_dir() {
        if let Some(set) = configured {
            panic!(
                "WEAVE_CONTRACTS={} does not exist: point it at Weave's \
                 crates/weave-contracts/contracts",
                set.display()
            );
        }
        if std::env::var_os("CI").is_some() && std::env::var("SILK_OFFLINE").as_deref() != Ok("1") {
            panic!(
                "no Weave checkout at {}: CI compares the vendored contract files, so set \
                 WEAVE_CONTRACTS to Weave's crates/weave-contracts/contracts (or SILK_OFFLINE=1 \
                 to skip it on purpose)",
                weave.display()
            );
        }
        eprintln!("no Weave checkout at {}; skipped", weave.display());
        return;
    }
    for v in VENDORED {
        let theirs =
            std::fs::read(weave.join(v.path)).unwrap_or_else(|e| panic!("Weave has no {}: {e}", v.path));
        assert_eq!(hex(&theirs), v.sha256, "Weave's {} moved on: re-copy it", v.path);
    }
}
