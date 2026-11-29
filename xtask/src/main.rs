// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `cargo xtask pins [--weave <Weave/rust/Cargo.lock>]`
//!
//! The pin invariants of SILK_RUST_PLAN §3.3, checked from the two lock
//! files with no network and no dependencies:
//!
//! 1. The crates Silk and Weave both link into `weave-gpui.exe` resolve to
//!    the same versions in `Cargo.lock` and Weave's `rust/Cargo.lock`, or
//!    Cargo builds two copies of each.
//! 2. No crate that must stay out of Silk's libraries is in its lock file:
//!    ONNX Runtime and LadybugDB live in sidecars, PyO3 and Qt in the
//!    retiring Python app, and a second SQLite next to macrame's libsql
//!    (R5). `silk-onnx-serve` (Phase 4) is the one crate allowed `ort`; its
//!    entry joins the allow-list when it lands.
//!
//! Without `--weave`, the Weave lock file is looked for where Weave's
//! `weave/plugins/silk` submodule puts this checkout, then in `$WEAVE_LOCK`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Crates that must resolve to the same version in both lock files.
const SHARED: [&str; 8] =
    ["wasmtime", "wasmtime-wasi", "gpui-kit", "lace-gpui", "lace-widgets", "serde", "serde_json", "tokio"];

/// Crates that must not appear in Silk's lock file at all, with the reason.
const BANNED: [(&str, &str); 6] = [
    ("ort", "ONNX Runtime runs in silk-onnx-serve, never in a library crate"),
    ("lbug", "LadybugDB runs in okf serve (okfgraph's client feature has none)"),
    ("pyo3", "Rust Silk has no Python"),
    ("rusqlite", "macrame (libsql) is the only SQLite (R5)"),
    ("libsqlite3-sys", "macrame (libsql) is the only SQLite (R5)"),
    ("qt_core", "no Qt in Rust Silk"),
];

/// `name -> versions` from a Cargo.lock.
fn read_lock(path: &Path) -> Result<BTreeMap<String, BTreeSet<String>>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for block in text.split("[[package]]").skip(1) {
        let field = |key: &str| {
            block.lines().find_map(|l| {
                l.strip_prefix(key)?.strip_prefix(" = \"")?.strip_suffix('"').map(str::to_string)
            })
        };
        if let (Some(name), Some(version)) = (field("name"), field("version")) {
            out.entry(name).or_default().insert(version);
        }
    }
    if out.is_empty() {
        return Err(format!("{} lists no packages", path.display()));
    }
    Ok(out)
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn weave_lock(arg: Option<String>) -> Option<PathBuf> {
    if let Some(p) = arg {
        return Some(PathBuf::from(p));
    }
    if let Some(p) = std::env::var_os("WEAVE_LOCK") {
        return Some(PathBuf::from(p));
    }
    // Weave/weave/plugins/silk -> Weave/rust/Cargo.lock
    let next_door = repo_root().join("../../../rust/Cargo.lock");
    next_door.is_file().then_some(next_door)
}

fn pins(weave: Option<String>) -> Result<Vec<String>, String> {
    let silk = read_lock(&repo_root().join("Cargo.lock"))?;
    let mut problems = Vec::new();
    for (name, why) in BANNED {
        if let Some(v) = silk.get(name) {
            problems.push(format!("{name} {v:?} is in Silk's Cargo.lock: {why}"));
        }
    }
    match weave_lock(weave) {
        None => println!(
            "pins: no Weave Cargo.lock found (pass --weave or set WEAVE_LOCK); shared pins not checked"
        ),
        Some(path) => {
            let weave = read_lock(&path)?;
            for name in SHARED {
                match (silk.get(name), weave.get(name)) {
                    (Some(s), Some(w)) if s != w => problems.push(format!(
                        "{name}: Silk resolves {s:?}, Weave {w:?}; pin Silk to Weave's (cargo update -p {name} --precise <version>)"
                    )),
                    (Some(s), Some(_)) => println!("pins: {name} {s:?} matches Weave"),
                    _ => {}
                }
            }
        }
    }
    Ok(problems)
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let task = args.next();
    let mut weave = None;
    while let Some(a) = args.next() {
        if a == "--weave" {
            weave = args.next();
        }
    }
    match task.as_deref() {
        Some("pins") => match pins(weave) {
            Ok(problems) if problems.is_empty() => {
                println!("pins: ok");
                ExitCode::SUCCESS
            }
            Ok(problems) => {
                for p in problems {
                    eprintln!("pins: {p}");
                }
                ExitCode::FAILURE
            }
            Err(e) => {
                eprintln!("pins: {e}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("usage: cargo xtask pins [--weave <path to Weave's rust/Cargo.lock>]");
            ExitCode::FAILURE
        }
    }
}
