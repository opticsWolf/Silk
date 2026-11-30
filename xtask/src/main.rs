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
//! 2. No crate that must stay out of Silk's libraries reaches one: ONNX
//!    Runtime and LadybugDB live in sidecars, PyO3 and Qt are gone with the
//!    Python app, and a second SQLite next to macrame's libsql (R5) is
//!    banned. `silk-onnx-serve` (Phase 4, M-S7) is the one binary allowed
//!    `ort`: the rule is "no workspace member except the allow-list depends
//!    on it, directly or transitively", which is the `cargo tree -e normal`
//!    answer for every library crate, read out of the lock instead of built.
//!
//! Without `--weave`, the Weave lock file is looked for where Weave's
//! `weave/plugins/silk` submodule puts this checkout, then in `$WEAVE_LOCK`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Crates that must resolve to the same version in both lock files.
const SHARED: [&str; 8] =
    ["wasmtime", "wasmtime-wasi", "gpui-kit", "lace-gpui", "lace-widgets", "serde", "serde_json", "tokio"];

/// Crates that must stay out of every workspace member but the named ones:
/// `(crate, allowed members, reason)`.
const BANNED: [(&str, &[&str], &str); 6] = [
    ("ort", &["silk-onnx-serve"], "ONNX Runtime runs in silk-onnx-serve, never in a library crate"),
    ("lbug", &[], "LadybugDB runs in okf serve (okfgraph's client feature has none)"),
    ("pyo3", &[], "Rust Silk has no Python"),
    ("rusqlite", &[], "macrame (libsql) is the only SQLite (R5)"),
    ("libsqlite3-sys", &[], "macrame (libsql) is the only SQLite (R5)"),
    ("qt_core", &[], "no Qt in Rust Silk"),
];

/// One `[[package]]` block of a Cargo.lock.
struct Package {
    name: String,
    version: String,
    /// `None` for a workspace (path) package — the crates under test.
    source: Option<String>,
    dependencies: Vec<String>,
}

/// `name -> versions` from a Cargo.lock (the pre-M-S7 view of the file).
fn read_lock(path: &Path) -> Result<BTreeMap<String, BTreeSet<String>>, String> {
    let packages = read_packages(path)?;
    let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for package in packages {
        out.entry(package.name).or_default().insert(package.version);
    }
    Ok(out)
}

/// Every `[[package]]` block, with its dependencies and source.
fn read_packages(path: &Path) -> Result<Vec<Package>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut packages = Vec::new();
    for block in text.split("[[package]]").skip(1) {
        let field = |key: &str| {
            block.lines().find_map(|l| {
                l.strip_prefix(key)?.strip_prefix(" = \"")?.strip_suffix('"').map(str::to_string)
            })
        };
        let (Some(name), Some(version)) = (field("name"), field("version")) else {
            continue;
        };
        packages.push(Package {
            name,
            version,
            source: field("source"),
            dependencies: dependencies_of(block),
        });
    }
    if packages.is_empty() {
        return Err(format!("{} lists no packages", path.display()));
    }
    Ok(packages)
}

/// The names in a package block's `dependencies = [ ... ]` array.
fn dependencies_of(block: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut inside = false;
    for line in block.lines() {
        let line = line.trim();
        if !inside {
            if line.starts_with("dependencies = [") {
                inside = true;
            } else {
                continue;
            }
        } else if line.starts_with(']') {
            break;
        }
        // `"name"`, `"name 1.2.3"` and `"name 1.2.3 (registry+...)"` all name
        // one package; the version suffix is noise for reachability.
        if let Some(start) = line.find('"') {
            if let Some(end) = line[start + 1..].find('"') {
                let entry = &line[start + 1..start + 1 + end];
                let name = entry.split_whitespace().next().unwrap_or(entry);
                out.push(name.to_string());
            }
        }
        if line.ends_with("],") || line.ends_with(']') {
            break;
        }
    }
    out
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

/// Every workspace member that depends on *banned*, directly or through any
/// other package (the `cargo tree -e normal` answer, without building).
fn members_reaching(packages: &[Package], banned: &str) -> BTreeSet<String> {
    let members: BTreeSet<&str> = packages
        .iter()
        .filter(|package| package.source.is_none())
        .map(|package| package.name.as_str())
        .collect();
    let mut dependents: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for package in packages {
        for dependency in &package.dependencies {
            dependents.entry(dependency.as_str()).or_default().push(package.name.as_str());
        }
    }
    let mut found = BTreeSet::new();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut queue: Vec<&str> = vec![banned];
    while let Some(name) = queue.pop() {
        if !seen.insert(name) {
            continue;
        }
        for dependent in dependents.get(name).into_iter().flatten() {
            if members.contains(dependent) {
                found.insert((*dependent).to_string());
            }
            queue.push(dependent);
        }
    }
    found
}

fn pins(weave: Option<String>) -> Result<Vec<String>, String> {
    let silk_path = repo_root().join("Cargo.lock");
    let silk = read_lock(&silk_path)?;
    let packages = read_packages(&silk_path)?;
    let mut problems = Vec::new();
    for (name, allowed, why) in BANNED {
        if !silk.contains_key(name) {
            continue;
        }
        let reaching = members_reaching(&packages, name);
        let offenders: Vec<&String> =
            reaching.iter().filter(|member| !allowed.contains(&member.as_str())).collect();
        if offenders.is_empty() {
            if reaching.is_empty() {
                println!("pins: {name} is in the lock but no workspace member reaches it");
            } else {
                println!(
                    "pins: {name} reaches only {} ({})",
                    reaching.iter().cloned().collect::<Vec<_>>().join(", "),
                    why
                );
            }
            continue;
        }
        problems.push(format!(
            "{name} reaches {} — {why}",
            offenders.iter().map(|member| member.as_str()).collect::<Vec<_>>().join(", ")
        ));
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-off lock file, so the reachability rule is tested without
    /// touching the workspace's own.
    fn lock(text: &str) -> Vec<Package> {
        let path = std::env::temp_dir().join(format!(
            "silk-pins-test-{}-{:?}.lock",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, text).unwrap();
        let packages = read_packages(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        packages
    }

    const SHIPPED: &str = r#"
[[package]]
name = "silk-core"
version = "0.2.0-dev"
dependencies = [
 "serde",
]

[[package]]
name = "silk-onnx-serve"
version = "0.2.0-dev"
dependencies = [
 "embroider",
 "ort",
]

[[package]]
name = "embroider"
version = "0.16.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
dependencies = [
 "ort",
]

[[package]]
name = "ort"
version = "2.0.0-rc.13"
source = "registry+https://github.com/rust-lang/crates.io-index"

[[package]]
name = "serde"
version = "1.0.229"
source = "registry+https://github.com/rust-lang/crates.io-index"
"#;

    /// `ort` reaches exactly the one binary that is allowed it.
    #[test]
    fn the_sidecar_is_the_only_member_reaching_ort() {
        let packages = lock(SHIPPED);
        let reaching = members_reaching(&packages, "ort");
        assert_eq!(reaching, BTreeSet::from(["silk-onnx-serve".to_string()]));
    }

    /// A library crate that links embroider — and so ONNX Runtime — trips it.
    #[test]
    fn a_library_crate_reaching_ort_is_reported() {
        let leaky = SHIPPED.replace(
            "name = \"silk-core\"\nversion = \"0.2.0-dev\"\ndependencies = [\n \"serde\",\n]",
            "name = \"silk-core\"\nversion = \"0.2.0-dev\"\ndependencies = [\n \"serde\",\n \"embroider\",\n]",
        );
        assert!(
            leaky.contains("\"embroider\",\n]\n\n[[package]]\nname = \"silk-onnx-serve\""),
            "the replacement missed"
        );
        let packages = lock(&leaky);
        let reaching = members_reaching(&packages, "ort");
        assert!(reaching.contains("silk-core"), "{reaching:?}");
    }

    /// Dependencies list names only, and names with a version suffix.
    #[test]
    fn dependency_entries_parse_both_shapes() {
        let packages = lock(
            &(SHIPPED.to_string()
                + "\n[[package]]\nname = \"libsqlite3-sys\"\nversion = \"0.30.1\"\n"
                + "source = \"registry+x\"\ndependencies = [\n \"vcpkg 0.2.15\",\n]\n"),
        );
        let found = packages.iter().find(|package| package.name == "libsqlite3-sys").expect("package");
        assert_eq!(found.dependencies, vec!["vcpkg".to_string()]);
    }
}
