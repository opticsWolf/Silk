// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Where a server keeps its rendezvous files beside a database
//! (SILK_RUST_PLAN §12.2, OKF-6/OKF-7).
//!
//! One server per database, and everything about it beside itself:
//!
//! ```text
//! <db>                  the database (owned by the session server or Brocart)
//! <db>.serve.json       the live owner's rendezvous record
//! <db>.serve.token      its bearer token (OKF-7)
//! ```
//!
//! Knowledge-graph layout (`<root>/.okfgraph/...`) belongs to Brocart now;
//! this crate only keys the session database and reads a live owner's record.
//! A path is *canonicalised* before it becomes a manager key: two spellings of
//! one database (a relative path, a symlink) must find the same owner, because
//! a second server on the same file meets LadybugDB's lock rather than a second
//! graph.

use std::path::{Path, PathBuf};

/// The path as the kernel spells it, with a file that does not exist yet
/// resolved through its parent.
///
/// This is the manager's key (§12.2: "key = the canonical
/// `.okfgraph/okfgraph.db` path"), so `./g/okfgraph.db` and
/// `C:\...\g\okfgraph.db` reach one server, not two.
pub fn canonical(db: &Path) -> PathBuf {
    let resolved = std::fs::canonicalize(db).ok().or_else(|| {
        let parent = db.parent()?;
        let parent = std::fs::canonicalize(parent).ok()?;
        Some(parent.join(db.file_name()?))
    });
    let path = resolved.unwrap_or_else(|| std::path::absolute(db).unwrap_or_else(|_| db.to_path_buf()));
    strip_verbatim(path)
}

/// Drop the Windows `\\?\` prefix `canonicalize` adds, so a path Silk shows or
/// passes to `okf serve` reads like the one a person typed. OKFgraph strips it
/// from its record for the same reason.
fn strip_verbatim(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let text = path.to_string_lossy();
        if let Some(rest) = text.strip_prefix(r"\\?\") {
            // `\\?\UNC\server\share` is the verbatim spelling of `\\server\share`.
            if let Some(unc) = rest.strip_prefix("UNC\\") {
                return PathBuf::from(format!(r"\\{unc}"));
            }
            return PathBuf::from(rest);
        }
    }
    path
}

/// Whether two paths name one file, whether or not it exists yet.
pub fn same_file(a: &Path, b: &Path) -> bool {
    canonical(a) == canonical(b)
}

/// `<db>.serve.json`: the record a live owner writes (OKF-6 format 1).
///
/// Built here rather than only through `okfgraph::client::discovery_file`
/// because that takes a `&str`; a test pins the two to the same name.
pub fn record_path(db: &Path) -> PathBuf {
    beside(db, ".serve.json")
}

/// `<db>.serve.token`: the owner's bearer token (OKF-7).
pub fn token_path(db: &Path) -> PathBuf {
    beside(db, ".serve.token")
}

fn beside(db: &Path, suffix: &str) -> PathBuf {
    let name = db.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default();
    db.with_file_name(format!("{name}{suffix}"))
}

/// The current user's home directory, ignoring empty environment variables.
///
/// Prefers `USERPROFILE` on Windows and `HOME` elsewhere, falling back to the
/// other variable when the primary one is unset or empty.
pub fn home_dir() -> Option<PathBuf> {
    let (primary, secondary) = if cfg!(windows) { ("USERPROFILE", "HOME") } else { ("HOME", "USERPROFILE") };
    std::env::var_os(primary)
        .filter(|home| !home.is_empty())
        .or_else(|| std::env::var_os(secondary).filter(|home| !home.is_empty()))
        .map(PathBuf::from)
}

/// Every place a plugin's discovery record (`<service_id>.json`) may live, in
/// lookup order.
///
/// Covers both plugin-common (`WEAVE_PLUGINS_STATE_DIR` / platform state dir)
/// and bobine (`WEAVE_STATE_DIR` / `~/.weave/weave-plugins`). When
/// `discovery_dir` is given, only that directory is searched so tests stay
/// isolated from the user's running plugins.
pub fn plugin_record_paths(service_id: &str, discovery_dir: Option<&Path>) -> Vec<PathBuf> {
    let file = format!("{service_id}.json");
    let mut out = Vec::new();
    let mut push = |path: PathBuf| {
        if !out.iter().any(|existing| existing == &path) {
            out.push(path);
        }
    };
    if let Some(dir) = discovery_dir {
        push(dir.join(&file));
        push(dir.join("weave-plugins").join(&file));
        return out;
    }
    let env_dir = |key: &str| std::env::var_os(key).filter(|value| !value.is_empty()).map(PathBuf::from);
    if let Some(dir) = env_dir("WEAVE_PLUGINS_STATE_DIR") {
        push(dir.join(&file));
        push(dir.join("weave-plugins").join(&file));
    }
    if let Some(dir) = env_dir("WEAVE_STATE_DIR") {
        push(dir.join("weave-plugins").join(&file));
    }
    if let Some(home) = home_dir() {
        push(home.join(".weave").join("weave-plugins").join(&file));
    }
    if cfg!(windows) {
        if let Some(local) = env_dir("LOCALAPPDATA") {
            push(local.join("weave-plugins").join(&file));
        } else if let Some(home) = home_dir() {
            push(home.join("AppData").join("Local").join("weave-plugins").join(&file));
        }
    } else if cfg!(target_os = "macos") {
        if let Some(home) = home_dir() {
            push(home.join("Library").join("Application Support").join("weave-plugins").join(&file));
        }
    } else if let Some(state) = env_dir("XDG_STATE_HOME").filter(|dir| dir.is_absolute()) {
        push(state.join("weave-plugins").join(&file));
    } else if let Some(home) = home_dir() {
        push(home.join(".local").join("state").join("weave-plugins").join(&file));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rendezvous_files_are_named_after_the_database() {
        let db = Path::new("/work/g/okfgraph.db");
        assert_eq!(record_path(db), Path::new("/work/g/okfgraph.db.serve.json"));
        assert_eq!(token_path(db), Path::new("/work/g/okfgraph.db.serve.token"));
    }

    /// OKFgraph owns the record's name; Silk must not drift from it, or a
    /// daemon the CLI started would be invisible.
    #[test]
    fn the_record_name_matches_okfgraphs_own() {
        let db = "/work/g/okfgraph.db";
        assert_eq!(record_path(Path::new(db)), okfgraph::client::discovery_file(db));
        assert_eq!(
            token_path(Path::new(db)),
            okfgraph::client::discovery_file(db).with_file_name("okfgraph.db.serve.token")
        );
    }

    #[test]
    fn a_missing_file_resolves_through_its_parent() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join(".okfgraph").join("okfgraph.db");
        std::fs::create_dir_all(db.parent().unwrap()).unwrap();
        let key = canonical(&db);
        assert!(key.is_absolute());
        assert!(key.ends_with("okfgraph.db"));
        assert!(!key.to_string_lossy().starts_with(r"\\?\"), "verbatim prefix kept: {key:?}");
        assert_eq!(key, canonical(&db));
    }

    #[test]
    fn one_database_has_one_key() {
        let dir = tempfile::TempDir::new().unwrap();
        let nested = dir.path().join("a").join("b");
        std::fs::create_dir_all(&nested).unwrap();
        let direct = canonical(&nested.join("g.db"));
        let roundabout = canonical(&nested.join(".").join("g.db"));
        assert_eq!(direct, roundabout);
        assert!(same_file(&nested.join("g.db"), &nested.join("g.db")));
        assert!(!same_file(&nested.join("g.db"), &nested.join("h.db")));
    }
}
