// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `cargo xtask pins [--weave <Weave/rust/Cargo.lock>] [--okfgraph <OKFgraph Cargo.toml|Cargo.lock>]`
//!
//! The pin invariants of SILK_RUST_PLAN §3.3 and OKF-11, checked from the
//! manifests with no network and no dependencies:
//!
//! 1. The runtime crates Silk and Weave share (the WASM tool host, serde and
//!    tokio, under the `weave-node` / `weave-contracts` wire both speak)
//!    resolve to the same versions in `Cargo.lock` and Weave's `Cargo.lock`.
//!    The GUI libraries (`gpui-kit`, `lace-gpui`, `lace-widgets`) are not
//!    shared any more: since OKFGRAPH plan M7, Silk runs as the
//!    `silk-weave-plugin` process, `weave-silk` is gone from Weave, and Weave
//!    draws Silk's surfaces natively over `weave-agent-ui`, so nothing links
//!    Silk's retired `silk-gpui` into `weave-gpui.exe`.
//! 2. No crate that must stay out of Silk's libraries reaches one: ONNX
//!    Runtime and LadybugDB live in the Weave plugin binaries / okf serve,
//!    PyO3 and Qt are gone with the Python app, and SQLite is banned outright:
//!    the session database lives in OKFgraph's `okf serve` (D3). ONNX Runtime
//!    runs in the `embroider` and `bobine-plugin` Weave plugins now, so `ort`
//!    is allowed in no workspace member at all: the rule is "no workspace
//!    member depends on it, directly or transitively", which is the
//!    `cargo tree -e normal` answer for every library crate, read out of the
//!    lock instead of built.
//! 3. The exact pins Silk and OKFgraph share agree (OKF-11 of Weave's
//!    `OKFGRAPH_INTEGRATION_PLAN.md`): what OKFgraph declares with `=` in its
//!    manifest is what Silk resolves, so Silk and OKFgraph's embed lane load
//!    the same models and write the same vectors — embroider, and the ONNX
//!    Runtime it pins, above all. A version Silk is ahead or behind on is
//!    reported with both versions; OKFgraph announces such a bump under a
//!    "Pins" heading in its `CHANGELOG.md`.
//! 4. Every git repository the lock resolves from is in `deny.toml`'s
//!    `allow-git`, so a new git pin fails here and not only in cargo-deny.
//!
//! A lock file cannot see *features*, and one edge in Silk needs that: `silk-okf`
//! links `okfgraph` with `features = ["client"]`, and that build takes
//! embroider's `registry` feature — no ONNX Runtime, no tokenizers, no `ort`
//! (OKF-1, OKF-2, R4). The lock still records `embroider → ort` because the
//! optional dependency is part of the registry crate, so the walk cuts that
//! one edge and says so. Everything else stays name-exact: a future `okfgraph`
//! with `embed` would put `ort` directly under `okfgraph` in the lock, which is
//! not cut and is caught. The feature-aware confirmation is
//! `cargo tree -p silk-okf -e normal` (no `ort`, no `lbug`, no SQLite).
//!
//! Without `--weave`, the Weave lock file is looked for where Weave's
//! `weave/plugins/silk` submodule puts this checkout, then in `$WEAVE_LOCK`.
//! Without `--okfgraph`, OKFgraph's manifest is taken from `$OKFGRAPH_MANIFEST`
//! or `$OKFGRAPH_LOCK`; with neither, the shared pins are not checked.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Crates that must resolve to the same version in both lock files.
const SHARED: [&str; 5] = ["wasmtime", "wasmtime-wasi", "serde", "serde_json", "tokio"];

/// The GUI libraries Silk no longer shares with Weave (M7): `silk-gpui` is
/// retired and Weave renders Silk's surfaces itself, so these may drift.
const NOT_SHARED: [&str; 3] = ["gpui-kit", "lace-gpui", "lace-widgets"];

/// Crates that must stay out of every workspace member but the named ones:
/// `(crate, allowed members, reason)`.
const BANNED: [(&str, &[&str], &str); 10] = [
    ("ort", &[], "ONNX Runtime runs in the embroider and bobine-plugin Weave plugins, never in Silk"),
    ("lbug", &[], "LadybugDB runs in okf serve (okfgraph's client feature has none)"),
    ("pyo3", &[], "Rust Silk has no Python"),
    ("qt_core", &[], "no Qt in Rust Silk"),
    ("rusqlite", &[], "SQLite is gone (session storage lives in OKFgraph / Canette)"),
    ("libsqlite3-sys", &[], "SQLite is gone (session storage lives in OKFgraph / Canette)"),
    ("libsql", &[], "libsql/Macrame is gone (session storage lives in OKFgraph / Canette)"),
    ("tree-sitter", &[], "tree-sitter stays in the opticswolf/craie plugin, never in Silk"),
    ("gix", &[], "gix stays in the opticswolf/craie plugin, never in Silk"),
    ("coderadar", &[], "CodeRadar stays in the opticswolf/craie plugin, never in Silk"),
];

/// Edges the banned-crate walk does not follow, because a *feature* decides
/// them and the lock file cannot say so: `(parent, child, why)`.
const EDGE_CUTS: [(&str, &str, &str); 1] = [(
    "okfgraph",
    "embroider",
    "silk-okf links okfgraph's client build, which takes embroider's registry feature only (OKF-2)",
)];

/// §3.3 invariant 2's crates: `cargo tree -p <crate> -e normal` shows none of
/// [`RUNTIME_BANNED`] for any of them. Each is checked only when the lock
/// carries it, so a branch before its milestone is not a failure.
///
/// `silk-runtime` is the process's one `Arc<SilkRuntime>`; `silk-nodes` (M-S9a)
/// is the one crate that *computes* on a graph, and the plan says the same of
/// it: "silk-nodes must not reach `ort`, `lbug`, `pyo3` or Qt". It depends on
/// `silk-runtime`, so today the two walks agree — but a node that reached a
/// sidecar's crate directly would be caught here, which is exactly the mistake
/// worth catching.
///
/// `silk-gpui` (M-S9b, retired by M7) is §16's front end: views over
/// `silk-wire` and the three GUI libraries, never over a runtime, a sidecar's
/// crate or Qt. While it is still a workspace member the rule covers it: a
/// view that reached `ort` would be in this walk.
/// `silk-weave` and `silk-weave-plugin` (M7) are the plugin process crates that
/// host `silk-runtime` and `silk-nodes` over weave-node 2.0; they are walked
/// here so no sidecar/SQLite/Craie crate can sneak in via the plugin layer.
const RUNTIMES: [&str; 5] = ["silk-runtime", "silk-nodes", "silk-gpui", "silk-weave", "silk-weave-plugin"];

/// What the runtime may not reach: ONNX Runtime and LadybugDB (sidecars),
/// SQLite/libsql (removed), tree-sitter/gix/coderadar (Craie plugin), PyO3 and
/// Qt (gone with the Python app), and any `llama*` crate (the pool talks to
/// `llama-server`, it never links llama.cpp).
const RUNTIME_BANNED: [&str; 10] = [
    "ort",
    "lbug",
    "pyo3",
    "qt_core",
    "rusqlite",
    "libsqlite3-sys",
    "libsql",
    "tree-sitter",
    "gix",
    "coderadar",
];

/// Whether `name` is one of §3.3 invariant 2's banned crates: the list above,
/// or the `qt*` and `llama*` families the plan names.
fn banned_for_runtime(name: &str) -> bool {
    RUNTIME_BANNED.contains(&name) || name.starts_with("qt") || name.starts_with("llama")
}

/// Crates Silk and OKFgraph must resolve to the same version (OKF-11), and
/// what drifts when they do not: `(crate, reason)`.
const OKFGRAPH_SHARED: [(&str, &str); 6] = [
    ("embroider", "model registry parity between okfgraph's client feature and Silk's catalog (inference runs in the embroider plugin)"),
    ("ort", "ONNX Runtime ABI shared across the embroider and bobine plugins (neither Silk nor okfgraph's client feature links ort)"),
    ("bobine", "document converter plugin parity (Silk no longer links bobine directly)"),
    ("mordant", "the converter engine bobine drives"),
    ("rmcp", "silk-mcp and okf-mcp must speak the same protocol"),
    ("image", "the vision lane must decode the same pixels"),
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

/// The exact pins (`=1.2.3`) a manifest declares in `[dependencies]` and
/// `[dev-dependencies]`, as `name -> version`. A version range, a path or a
/// git dependency is not a pin and is left out. An inline table has to sit on
/// one line, as OKFgraph's manifest writes them.
fn parse_manifest_pins(text: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let mut section = String::new();
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix('[') {
            section = rest.trim_end_matches(']').trim().to_string();
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        // Two shapes, both from OKFgraph: `[dependencies]` with an inline table
        // (`embroider = { version = "=0.17.1" }`), which is the checked-out
        // manifest, and `[dependencies.embroider]` with a `version` key, which
        // is what `cargo publish` writes and so what `~/.cargo/registry` holds.
        let (name, requirement) = match section.as_str() {
            "dependencies" | "dev-dependencies" => (key.trim(), value),
            _ => {
                let published = section
                    .strip_prefix("dependencies.")
                    .or_else(|| section.strip_prefix("dev-dependencies."));
                match published {
                    Some(name) if key.trim() == "version" => (name, value),
                    _ => continue,
                }
            }
        };
        let Some(version) = declared_version(requirement) else {
            continue;
        };
        if let Some(exact) = version.strip_prefix('=') {
            out.insert(name.to_string(), exact.trim().to_string());
        }
    }
    out
}

/// The `version` of a dependency value: bare (`"0.16"`) or inside an inline
/// table (`{ version = "=0.16.0", optional = true }`).
fn declared_version(value: &str) -> Option<String> {
    let value = value.trim();
    let quoted = match value.strip_prefix('"') {
        Some(bare) => bare,
        None => value.split_once("version")?.1.split_once('"')?.1,
    };
    quoted.split('"').next().map(str::to_string)
}

/// The one version a lock resolved, when it resolved exactly one.
fn lone(mut versions: BTreeSet<String>) -> Option<String> {
    if versions.len() == 1 {
        versions.pop_first()
    } else {
        None
    }
}

/// What OKFgraph pins: the `=` requirements of its `Cargo.toml`, or, given its
/// `Cargo.lock`, what it resolved. A directory means the `Cargo.toml` in it.
fn okfgraph_pins(path: &Path) -> Result<BTreeMap<String, String>, String> {
    let path = if path.is_dir() { path.join("Cargo.toml") } else { path.to_path_buf() };
    if path.extension().is_some_and(|extension| extension == "lock") {
        let resolved = read_lock(&path)?;
        return Ok(resolved
            .into_iter()
            .filter_map(|(name, versions)| lone(versions).map(|version| (name, version)))
            .collect());
    }
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let pins = parse_manifest_pins(&text);
    if pins.is_empty() {
        return Err(format!(
            "{} pins no dependency exactly (`=1.2.3`); pass OKFgraph's Cargo.lock instead",
            path.display()
        ));
    }
    Ok(pins)
}

/// The OKFgraph manifest or lock: `--okfgraph`, then `$OKFGRAPH_MANIFEST`,
/// then `$OKFGRAPH_LOCK`. No next-door guess: OKFgraph is a checkout
/// somewhere else, not Weave's submodule.
fn okfgraph_path(arg: Option<String>) -> Option<PathBuf> {
    if let Some(p) = arg {
        return Some(PathBuf::from(p));
    }
    if let Some(p) = std::env::var_os("OKFGRAPH_MANIFEST") {
        return Some(PathBuf::from(p));
    }
    std::env::var_os("OKFGRAPH_LOCK").map(PathBuf::from)
}

/// Compare the pins OKFgraph declares with the versions Silk resolves, as
/// `(problems, notes)`. A shared crate Silk does not link yet is a note, not a
/// problem: the check arms itself the moment Silk adds it.
fn compare_okfgraph(
    pins: &BTreeMap<String, String>,
    silk: &BTreeMap<String, BTreeSet<String>>,
) -> (Vec<String>, Vec<String>) {
    let mut problems = Vec::new();
    let mut notes = Vec::new();
    for (name, why) in OKFGRAPH_SHARED {
        let Some(pinned) = pins.get(name) else {
            notes.push(format!("{name}: not pinned exactly in OKFgraph; not compared"));
            continue;
        };
        match silk.get(name) {
            None => notes.push(format!("{name}: Silk does not link it yet (OKFgraph pins {pinned})")),
            Some(versions) if versions.len() == 1 && versions.contains(pinned) => {
                notes.push(format!("{name} {pinned} matches OKFgraph"));
            }
            Some(versions) => problems.push(format!(
                "{name}: Silk resolves {}, OKFgraph pins {pinned} — {why}; align one to the other \
                 and announce it under \"Pins\" in OKFgraph's CHANGELOG",
                versions.iter().cloned().collect::<Vec<_>>().join(", ")
            )),
        }
    }
    (problems, notes)
}

/// CI (but not an offline build) must not skip a check it only passes because
/// two checkouts happen to sit next to each other.
fn sibling_checkout_required() -> bool {
    std::env::var_os("CI").is_some() && std::env::var("SILK_OFFLINE").as_deref() != Ok("1")
}

/// The Weave lock file the shared pins are compared against: `--weave`,
/// `WEAVE_LOCK`, or the sibling `Weave` checkout's. `None` means Silk is alone
/// on this machine and not in CI; `Err` means CI found no Weave lock file,
/// which is a failure rather than a silently skipped check.
fn weave_lock(arg: Option<String>) -> Result<Option<PathBuf>, String> {
    if let Some(p) = arg {
        return Ok(Some(PathBuf::from(p)));
    }
    if let Some(p) = std::env::var_os("WEAVE_LOCK") {
        return Ok(Some(PathBuf::from(p)));
    }
    // Silk/ and Weave/ are checkouts side by side, so Silk/../Weave/Cargo.lock.
    let next_door = repo_root().join("../Weave/Cargo.lock");
    if next_door.is_file() {
        return Ok(Some(next_door));
    }
    if sibling_checkout_required() {
        return Err(format!(
            "no Weave Cargo.lock at {}: CI compares the shared pins, so pass --weave <path> or \
             set WEAVE_LOCK (SILK_OFFLINE=1 skips it)",
            next_door.display()
        ));
    }
    Ok(None)
}

/// Everything *root* depends on, directly or through any other package: the
/// forward walk §3.3 invariant 2 asks of `cargo tree -p silk-runtime -e normal`,
/// read out of the lock instead of built. The same cut edges apply.
fn reaches_from(packages: &[Package], root: &str) -> BTreeSet<String> {
    let mut children: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for package in packages {
        for dependency in &package.dependencies {
            let cut = EDGE_CUTS
                .iter()
                .any(|(parent, child, _)| *parent == package.name && *child == dependency.as_str());
            if cut {
                continue;
            }
            children.entry(package.name.as_str()).or_default().push(dependency.as_str());
        }
    }
    let mut found = BTreeSet::new();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut queue: Vec<&str> = vec![root];
    while let Some(name) = queue.pop() {
        if !seen.insert(name) {
            continue;
        }
        for child in children.get(name).into_iter().flatten() {
            found.insert((*child).to_string());
            queue.push(child);
        }
    }
    found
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
            // A cut edge is one a *feature* decides, which a lock cannot say.
            let cut = EDGE_CUTS
                .iter()
                .any(|(parent, child, _)| *parent == package.name && *child == dependency.as_str());
            if cut {
                continue;
            }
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

/// The repositories `deny.toml` lists under `allow-git`, one or several to a
/// line, comments left out.
fn allowed_git(deny: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut inside = false;
    for line in deny.lines().map(str::trim).filter(|line| !line.starts_with('#')) {
        if !inside && !line.starts_with("allow-git") {
            continue;
        }
        inside = true;
        // Every odd piece between quotes is a string.
        out.extend(line.split('"').skip(1).step_by(2).map(str::to_string));
        if line.ends_with(']') {
            break;
        }
    }
    out
}

/// The git repositories the lock resolves from that `deny.toml` does not
/// allow: what cargo-deny's `sources` check refuses, found without it.
fn unlisted_git_sources(packages: &[Package], allowed: &BTreeSet<String>) -> BTreeSet<String> {
    packages
        .iter()
        .filter_map(|package| package.source.as_deref()?.strip_prefix("git+"))
        .map(|url| url.split(['?', '#']).next().unwrap_or(url).to_string())
        .filter(|url| !allowed.contains(url))
        .collect()
}

fn pins(weave: Option<String>, okfgraph: Option<String>) -> Result<Vec<String>, String> {
    let silk_path = repo_root().join("Cargo.lock");
    let silk = read_lock(&silk_path)?;
    let packages = read_packages(&silk_path)?;
    for (parent, child, why) in EDGE_CUTS {
        println!("pins: not following {parent} -> {child}: {why}");
    }
    let mut problems = Vec::new();
    let deny_path = repo_root().join("deny.toml");
    let deny = std::fs::read_to_string(&deny_path).map_err(|e| format!("{}: {e}", deny_path.display()))?;
    for url in unlisted_git_sources(&packages, &allowed_git(&deny)) {
        problems.push(format!(
            "{url} is a git source deny.toml does not allow; add it to [sources] allow-git, or drop the dependency"
        ));
    }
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
    // §3.3 invariant 2, in the shape the plan writes it: the runtime's own
    // normal tree has no `ort`, `lbug`, `pyo3`, `qt*` or `llama*`, and neither
    // has the node crate's. Armed per crate, only when the lock carries it.
    for crate_name in RUNTIMES {
        if !silk.contains_key(crate_name) {
            println!("pins: no {crate_name} in the lock yet; §3.3 invariant 2 not checked for it");
            continue;
        }
        let reached = reaches_from(&packages, crate_name);
        let offenders: Vec<&str> =
            reached.iter().map(String::as_str).filter(|name| banned_for_runtime(name)).collect();
        if offenders.is_empty() {
            println!(
                "pins: {crate_name} reaches none of {} or qt*/llama*: §3.3 invariant 2 holds",
                RUNTIME_BANNED.join(", ")
            );
        } else {
            problems.push(format!(
                "{crate_name} reaches {} — §3.3 invariant 2 keeps ONNX Runtime, LadybugDB, PyO3, \
                 Qt and llama.cpp bindings out of the runtime and its nodes; the embroider and \
                 bobine-plugin Weave plugins are the process boundary",
                offenders.join(", ")
            ));
        }
    }
    match weave_lock(weave)? {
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
            println!(
                "pins: not comparing {} with Weave: silk-gpui is retired and Weave renders Silk's UI natively (M7)",
                NOT_SHARED.join(", ")
            );
        }
    }
    match okfgraph_path(okfgraph) {
        None => println!(
            "pins: no OKFgraph manifest found (pass --okfgraph or set OKFGRAPH_MANIFEST); OKFgraph pins not checked"
        ),
        Some(path) => {
            let pins = okfgraph_pins(&path)?;
            println!("pins: OKFgraph pins from {}", path.display());
            let (mut okf_problems, notes) = compare_okfgraph(&pins, &silk);
            for note in notes {
                println!("pins: {note}");
            }
            problems.append(&mut okf_problems);
        }
    }
    Ok(problems)
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let task = args.next();
    let (mut weave, mut okfgraph) = (None, None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--weave" => weave = args.next(),
            "--okfgraph" => okfgraph = args.next(),
            _ => {}
        }
    }
    match task.as_deref() {
        Some("pins") => match pins(weave, okfgraph) {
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
            eprintln!(
                "usage: cargo xtask pins [--weave <path to Weave's Cargo.lock>] \
                 [--okfgraph <path to OKFgraph's Cargo.toml or Cargo.lock>]"
            );
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gui_libraries_are_not_shared_with_weave_any_more() {
        for name in NOT_SHARED {
            assert!(!SHARED.contains(&name), "{name}: M7 retired silk-gpui, so Weave need not share it");
        }
    }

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
name = "embroider"
version = "0.17.1"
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

    /// `ort` in the lock is not reached by any workspace member (the embroid
    /// registry edge is cut; no member links the runtime).
    #[test]
    fn no_member_reaches_ort() {
        let packages = lock(SHIPPED);
        let reaching = members_reaching(&packages, "ort");
        assert!(reaching.is_empty(), "a member must not reach ort: {reaching:?}");
    }

    /// A library crate that links embroider — and so ONNX Runtime — trips it.
    #[test]
    fn a_library_crate_reaching_ort_is_reported() {
        let leaky = SHIPPED.replace(
            "name = \"silk-core\"\nversion = \"0.2.0-dev\"\ndependencies = [\n \"serde\",\n]",
            "name = \"silk-core\"\nversion = \"0.2.0-dev\"\ndependencies = [\n \"serde\",\n \"embroider\",\n]",
        );
        assert_ne!(leaky, SHIPPED, "the replacement missed");
        let packages = lock(&leaky);
        let reaching = members_reaching(&packages, "ort");
        assert!(reaching.contains("silk-core"), "{reaching:?}");
    }

    /// Dependencies list names only, and names with a version suffix.
    #[test]
    fn dependency_entries_parse_both_shapes() {
        let packages = lock(
            &(SHIPPED.to_string()
                + "\n[[package]]\nname = \"vcpkg\"\nversion = \"0.2.15\"\n"
                + "source = \"registry+x\"\ndependencies = [\n \"cc 1.0.83\",\n]\n"),
        );
        let found = packages.iter().find(|package| package.name == "vcpkg").expect("package");
        assert_eq!(found.dependencies, vec!["cc".to_string()]);
    }

    /// OKFgraph's manifest shape: exact pins in `[dependencies]`, ranges and
    /// path overrides elsewhere.
    const OKF_MANIFEST: &str = r#"
[package]
name = "okfgraph"
version = "0.18.0"

[dependencies]
serde = { version = "1", features = ["derive"] }
ort = { version = "=2.0.0-rc.13", optional = true, default-features = false }
embroider = { version = "=0.17.1", optional = true, default-features = false, features = ["registry"] }
# 0.11 enables every engine by default; keep the 0.17 engine set explicitly.
mordant = { version = "=0.11.0", default-features = false, features = ["std"] }

[dev-dependencies]
tokio = { version = "1", features = ["rt"] }

[patch.crates-io]
esaxx-rs = { path = "vendor/esaxx-rs" }
"#;

    /// Only the `=` requirements are pins, with the `=` taken off.
    #[test]
    fn a_manifest_yields_only_its_exact_pins() {
        let pins = parse_manifest_pins(OKF_MANIFEST);
        assert_eq!(
            pins,
            BTreeMap::from([
                ("embroider".to_string(), "0.17.1".to_string()),
                ("mordant".to_string(), "0.11.0".to_string()),
                ("ort".to_string(), "2.0.0-rc.13".to_string()),
            ])
        );
    }

    /// The published shape (`[dependencies.embroider]`) yields the same pins.
    /// `cargo publish` rewrites the inline tables that way, so this is what
    /// `--okfgraph ~/.cargo/registry/src/<reg>/okfgraph-<version>/Cargo.toml`
    /// reads: the release that is actually installed, not a checkout.
    #[test]
    fn a_published_manifest_yields_the_same_pins() {
        const PUBLISHED: &str = r#"
[dependencies.embroider]
version = "=0.17.1"
optional = true
default-features = false
features = ["registry"]

[dependencies.ort]
version = "=2.0.0-rc.13"
optional = true
default-features = false

[dev-dependencies.tokio]
version = "1"
"#;
        assert_eq!(
            parse_manifest_pins(PUBLISHED),
            BTreeMap::from([
                ("embroider".to_string(), "0.17.1".to_string()),
                ("ort".to_string(), "2.0.0-rc.13".to_string()),
            ])
        );
    }

    /// A bare string value is a pin too (`embroider = "=0.17.1"`).
    #[test]
    fn a_bare_requirement_is_a_pin_as_well() {
        let pins = parse_manifest_pins("[dependencies]\nembroider = \"=0.17.1\"\nbobine = \"0.10\"\n");
        assert_eq!(pins, BTreeMap::from([("embroider".to_string(), "0.17.1".to_string())]));
    }

    /// §3.3 invariant 2's forward walk: what the runtime reaches, with the
    /// feature-decided edge cut.
    #[test]
    fn the_runtime_tree_is_walked_forward() {
        const RUNTIME_LOCK: &str = r#"
[[package]]
name = "silk-runtime"
version = "0.2.0-dev"
dependencies = [
 "silk-okf",
 "tokio",
]

[[package]]
name = "silk-okf"
version = "0.2.0-dev"
dependencies = [
 "okfgraph",
]

[[package]]
name = "okfgraph"
version = "0.18.1"
source = "registry+https://github.com/rust-lang/crates.io-index"
dependencies = [
 "embroider",
 "rmcp",
]

[[package]]
name = "embroider"
version = "0.17.1"
source = "registry+https://github.com/rust-lang/crates.io-index"
dependencies = [
 "ort",
]

[[package]]
name = "rmcp"
version = "3.11.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
dependencies = [
 "tokio",
]

[[package]]
name = "ort"
version = "2.0.0-rc.13"
source = "registry+https://github.com/rust-lang/crates.io-index"

[[package]]
name = "tokio"
version = "1.53.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
"#;
        let packages = lock(RUNTIME_LOCK);
        let reached = reaches_from(&packages, RUNTIMES[0]);
        assert!(reached.contains("silk-okf") && reached.contains("rmcp"), "{reached:?}");
        // okfgraph -> embroider is the one cut edge, so `ort` is not reached…
        assert!(!reached.contains("embroider") && !reached.contains("ort"), "{reached:?}");
        assert!(reached.iter().all(|name| !banned_for_runtime(name)), "{reached:?}");
        // …but a direct `ort` under the runtime is: the ban is on the runtime's
        // own tree, not on the cut.
        let leaky = RUNTIME_LOCK
            .replace(" \"silk-okf\",\n \"tokio\",\n]", " \"silk-okf\",\n \"tokio\",\n \"ort\",\n]");
        assert!(leaky.contains("\"ort\",\n]"), "the replacement missed");
        let packages = lock(&leaky);
        let reached = reaches_from(&packages, RUNTIMES[0]);
        assert!(reached.iter().any(|name| banned_for_runtime(name)), "{reached:?}");
        // The `qt*` and `llama*` families are banned by prefix, not by name.
        assert!(banned_for_runtime("qt_core") && banned_for_runtime("qt_gui"));
        assert!(banned_for_runtime("llama-cpp-sys") && banned_for_runtime("llamafile"));
        assert!(!banned_for_runtime("tokio") && !banned_for_runtime("serde"));
    }

    /// A version Silk resolves differently from OKFgraph's pin names both.
    #[test]
    fn a_version_okfgraph_pins_elsewhere_is_reported() {
        let pins = parse_manifest_pins(OKF_MANIFEST);
        let silk = BTreeMap::from([
            ("embroider".to_string(), BTreeSet::from(["0.17.0".to_string()])),
            ("ort".to_string(), BTreeSet::from(["2.0.0-rc.13".to_string()])),
            ("mordant".to_string(), BTreeSet::from(["0.11.0".to_string()])),
        ]);
        let (problems, notes) = compare_okfgraph(&pins, &silk);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("embroider"), "{problems:?}");
        assert!(problems[0].contains("0.17.0") && problems[0].contains("0.17.1"), "{problems:?}");
        assert!(notes.iter().any(|note| note.contains("ort 2.0.0-rc.13 matches")), "{notes:?}");
    }

    /// The same versions are no problem at all.
    #[test]
    fn the_same_pins_match() {
        let pins = parse_manifest_pins(OKF_MANIFEST);
        let silk = BTreeMap::from([
            ("embroider".to_string(), BTreeSet::from(["0.17.1".to_string()])),
            ("ort".to_string(), BTreeSet::from(["2.0.0-rc.13".to_string()])),
            ("mordant".to_string(), BTreeSet::from(["0.11.0".to_string()])),
            ("bobine".to_string(), BTreeSet::from(["0.10.1".to_string()])),
        ]);
        let (problems, _) = compare_okfgraph(&pins, &silk);
        assert!(problems.is_empty(), "{problems:?}");
    }

    /// A crate Silk does not link yet is a note: rmcp arrives with `silk-mcp`
    /// and the check arms itself then.
    #[test]
    fn a_crate_silk_does_not_link_yet_is_not_a_problem() {
        let pins = parse_manifest_pins("[dependencies]\nrmcp = { version = \"=3.11.0\", optional = true }\n");
        assert_eq!(pins.get("rmcp").map(String::as_str), Some("3.11.0"));
        let (problems, notes) = compare_okfgraph(&pins, &BTreeMap::new());
        assert!(problems.is_empty(), "{problems:?}");
        assert!(notes.iter().any(|note| note.contains("rmcp: Silk does not link it yet")), "{notes:?}");
    }

    /// The 0.7.0 release linked Weave from git without listing it, which only
    /// cargo-deny, the last step of CI, would have said.
    #[test]
    fn a_git_source_deny_toml_does_not_list_is_named() {
        let packages = lock(concat!(
            "[[package]]\nname = \"weave-node\"\nversion = \"0.3.0\"\n",
            "source = \"git+https://example.com/Weave?tag=v0.3.0#abc\"\n\n",
            "[[package]]\nname = \"lace-gpui\"\nversion = \"0.5.0\"\n",
            "source = \"git+https://example.com/Lace?tag=v0.5.0#def\"\n\n",
            "[[package]]\nname = \"serde\"\nversion = \"1.0.0\"\nsource = \"registry+x\"\n",
        ));
        let one = allowed_git("[sources]\nallow-git = [\"https://example.com/Lace\"]\n");
        assert_eq!(
            unlisted_git_sources(&packages, &one),
            BTreeSet::from(["https://example.com/Weave".to_string()])
        );
        let both = allowed_git(
            "allow-git = [\n  \"https://example.com/Lace\",\n  # \"why\"\n  \"https://example.com/Weave\",\n]\n",
        );
        assert!(unlisted_git_sources(&packages, &both).is_empty());
    }

    /// The repository's own lock and deny.toml agree.
    #[test]
    fn every_git_source_in_the_lock_is_allowed() {
        let packages = read_packages(&repo_root().join("Cargo.lock")).unwrap();
        let deny = std::fs::read_to_string(repo_root().join("deny.toml")).unwrap();
        let unlisted = unlisted_git_sources(&packages, &allowed_git(&deny));
        assert!(unlisted.is_empty(), "{unlisted:?}");
    }
}
