// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Where a graph keeps its files (SILK_RUST_PLAN §12.2, Python `okf_graph.py`'s
//! path helpers).
//!
//! One database per project, and everything about it beside itself:
//!
//! ```text
//! <root>/.okfgraph/okfgraph.db                  the graph (LadybugDB, exclusive lock)
//! <root>/.okfgraph/okfgraph.db.serve.json       the live owner's rendezvous record
//! <root>/.okfgraph/okfgraph.db.serve.token      its bearer token (OKF-7)
//! <root>/.okfgraph/okfgraph.db.serve.settings.json  the lane Silk asked for (§12.3)
//! <root>/.okfgraph/bundle/                      the markdown bundle
//! ```
//!
//! A path is *canonicalised* before it becomes a manager key: two nodes naming
//! the same database through different spellings (a relative path, a symlink)
//! must find the same daemon, because a second `okf serve` on the same file
//! meets LadybugDB's lock rather than a second graph.

use std::path::{Path, PathBuf};

/// The folder, directly under a root, that holds a project's graph.
///
/// OKFgraph's own name for it, so `okf` run by hand in the project finds the
/// same database Silk serves.
pub const GRAPH_DIR: &str = okfgraph::settings::GRAPH_HOME;

/// OKFgraph's default database name inside [`GRAPH_DIR`].
pub const DB_NAME: &str = "okfgraph.db";

/// The bundle directory a graph gets when nothing else is configured.
pub const BUNDLE_DIR: &str = "bundle";

/// `<root>/.okfgraph/okfgraph.db`: where a graph for `root` goes.
pub fn default_db_path(root: &Path) -> PathBuf {
    root.join(GRAPH_DIR).join(DB_NAME)
}

/// `<graph>/.okfgraph/bundle` for the graph at `db` (Python's
/// `default_bundle_root`).
///
/// The project is the database's folder, or the one above it when the database
/// already sits in `.okfgraph` — either way the bundles land beside the
/// database, inside `.okfgraph`.
pub fn default_bundle_root(db: &Path) -> PathBuf {
    let parent = db.parent().unwrap_or_else(|| Path::new("."));
    let graph_dir = if parent.file_name().is_some_and(|name| name == GRAPH_DIR) {
        parent.to_path_buf()
    } else {
        parent.join(GRAPH_DIR)
    };
    graph_dir.join(BUNDLE_DIR)
}

/// The path as the kernel spells it, with a file that does not exist yet
/// resolved through its parent.
///
/// This is the manager's key (§12.2: "key = the canonical
/// `.okfgraph/okfgraph.db` path"), so `./g/okfgraph.db` and
/// `C:\...\g\okfgraph.db` reach one daemon, not two.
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

/// `<db>.serve.settings.json`: the lane settings Silk last started this graph
/// with (§12.3).
pub fn settings_path(db: &Path) -> PathBuf {
    beside(db, ".serve.settings.json")
}

fn beside(db: &Path, suffix: &str) -> PathBuf {
    let name = db.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default();
    db.with_file_name(format!("{name}{suffix}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_project_graph_sits_in_the_graph_folder() {
        let root = Path::new("/work/project");
        let db = default_db_path(root);
        assert_eq!(db, Path::new("/work/project/.okfgraph/okfgraph.db"));
        assert_eq!(default_bundle_root(&db), Path::new("/work/project/.okfgraph/bundle"));
    }

    #[test]
    fn a_graph_outside_the_folder_still_bundles_beside_itself() {
        let bundle = default_bundle_root(Path::new("/work/project/graphs/x.db"));
        assert_eq!(bundle, Path::new("/work/project/graphs/.okfgraph/bundle"));
    }

    #[test]
    fn the_rendezvous_files_are_named_after_the_database() {
        let db = Path::new("/work/g/okfgraph.db");
        assert_eq!(record_path(db), Path::new("/work/g/okfgraph.db.serve.json"));
        assert_eq!(token_path(db), Path::new("/work/g/okfgraph.db.serve.token"));
        assert_eq!(settings_path(db), Path::new("/work/g/okfgraph.db.serve.settings.json"));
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
