// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The `weave:fn` fixture (`tests/fixtures/fn-guest`), staged under
//! `target/fn-guests` with its lock and the contract's WIT, and built for
//! `wasm32-wasip2` offline.
//!
//! Shared by the loader's own tests and by `silk-runtime`'s catalog tests,
//! which include this file by path: both have to run a real component, and
//! there is one fixture.
//!
//! [`component`] is `None` when the target is not installed, so a test that
//! needs it says so and passes rather than failing for the toolchain's sake.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

/// The workspace root: the nearest directory above the test's working
/// directory that holds the `weave:fn` contract.
///
/// Not `CARGO_MANIFEST_DIR`: `silk-runtime`'s tests include this file too, and
/// that variable would then name *their* crate. Both crates' test binaries run
/// with their package root as the working directory, so walking up is the one
/// answer that is right for both.
pub fn silk_root() -> PathBuf {
    let mut dir = std::env::current_dir().expect("the test has a working directory");
    loop {
        if dir.join("contracts/weave-fn/1.0/fn.wit").is_file() {
            return dir;
        }
        if !dir.pop() {
            panic!("no workspace root above {:?}", std::env::current_dir());
        }
    }
}

/// The built fixture's `.wasm`, or `None` without the `wasm32-wasip2` target.
pub fn component() -> Option<PathBuf> {
    static P: OnceLock<Option<PathBuf>> = OnceLock::new();
    P.get_or_init(|| {
        let root = silk_root();
        let src = root.join("crates/silk-tools/tests/fixtures/fn-guest");
        let target = root.join("target/fn-guests");
        let dst = target.join("fn-crate");
        fs::create_dir_all(dst.join("src")).unwrap();
        fs::create_dir_all(dst.join("wit")).unwrap();
        for f in ["Cargo.toml", "Cargo.lock", "src/lib.rs"] {
            fs::copy(src.join(f), dst.join(f)).unwrap();
        }
        fs::copy(root.join("contracts/weave-fn/1.0/fn.wit"), dst.join("wit/fn.wit")).unwrap();
        let out = Command::new(env!("CARGO"))
            .args(["build", "--offline", "--release", "--target", "wasm32-wasip2", "--manifest-path"])
            .arg(dst.join("Cargo.toml"))
            .env("CARGO_TARGET_DIR", &target)
            .output()
            .ok()?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            if err.contains("may not be installed") {
                eprintln!("skipped: the wasm32-wasip2 target is not installed");
                return None;
            }
            panic!("cargo build fn-guest:\n{err}");
        }
        Some(target.join("wasm32-wasip2/release/fn_guest.wasm"))
    })
    .clone()
}
