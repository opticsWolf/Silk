// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! File grants as data (D16, D17; Python `file_grants.py`).
//!
//! A grant names paths and what may be done to them. The nearest entry to
//! a path wins, so a `blocked` entry carves a hole in a granted directory
//! and a file created later inherits the nearest granted directory.
//!
//! The operation that matters is [`FileGrants::narrow`]: a grant travels
//! ToolSet → Role → Agent and each layer may only narrow what it received
//! (I6). A path the receiver does not cover is not granted, the lesser
//! mode wins where both cover it, and a root outside the receiver's roots
//! is dropped. Nothing in this model can turn confinement off (D18).
//!
//! Comparison here is on spelling, not on disk: a grant may name a path
//! that does not exist yet. [`crate::Sandbox`] resolves against the disk.

use std::path::{Component, Path};

use serde::{Deserialize, Serialize};
use serde_json::Value as J;

/// What may be done to a path, in ascending order of access.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Blocked,
    #[default]
    Read,
    ReadWrite,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Blocked => "blocked",
            Mode::Read => "read",
            Mode::ReadWrite => "read_write",
        }
    }

    pub fn readable(self) -> bool {
        self != Mode::Blocked
    }

    pub fn writable(self) -> bool {
        self == Mode::ReadWrite
    }

    /// The more restrictive of two modes.
    pub fn lesser(self, other: Mode) -> Mode {
        self.min(other)
    }
}

/// One path and what may be done to it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileGrant {
    pub path: String,
    #[serde(default)]
    pub mode: Mode,
}

impl FileGrant {
    pub fn new(path: impl Into<String>, mode: Mode) -> Self {
        FileGrant { path: path.into(), mode }
    }
}

/// A complete grant: roots, plus per-path modes (the `file_permissions`
/// port's shape, `{"root", "roots", "entries": [{"path", "mode"}]}`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileGrants {
    #[serde(default)]
    pub root: String,
    #[serde(default)]
    pub roots: Vec<String>,
    #[serde(default)]
    pub entries: Vec<FileGrant>,
}

/// A path's components as compared: `.` dropped, separators unified, and
/// case folded on Windows, whose file systems ignore it.
pub(crate) fn key(path: &Path) -> Vec<String> {
    path.components()
        .filter(|c| !matches!(c, Component::CurDir))
        .map(|c| {
            let s = c.as_os_str().to_string_lossy();
            let s = s.trim_end_matches(['\\', '/']);
            if cfg!(windows) {
                s.to_lowercase()
            } else {
                s.to_string()
            }
        })
        .collect()
}

/// Whether *ancestor* is *path* or one of its parents, by spelling.
pub fn covers(ancestor: &str, path: &str) -> bool {
    let (a, p) = (key(Path::new(ancestor.trim())), key(Path::new(path.trim())));
    !a.is_empty() && p.starts_with(&a)
}

impl FileGrants {
    /// Accept a grant, or `null` (no grant travelled, which leaves the
    /// upstream sandbox alone, unlike an empty grant, which grants
    /// nothing). Anything else, or an entry without a path, is refused.
    pub fn coerce(value: &J) -> Result<Option<FileGrants>, String> {
        if value.is_null() {
            return Ok(None);
        }
        if !value.is_object() {
            return Err(format!("file grants must be an object, not {value}"));
        }
        let mut g: FileGrants =
            serde_json::from_value(value.clone()).map_err(|e| format!("invalid file grants: {e}"))?;
        for e in &mut g.entries {
            e.path = e.path.trim().to_string();
            if e.path.is_empty() {
                return Err("a file grant needs a path".into());
            }
        }
        Ok(Some(g))
    }

    pub fn is_valid(value: &J) -> bool {
        Self::coerce(value).is_ok()
    }

    /// `roots` if given, else `root`, else nothing.
    pub fn effective_roots(&self) -> Vec<String> {
        let found: Vec<String> = self.roots.iter().filter(|r| !r.trim().is_empty()).cloned().collect();
        if found.is_empty() && !self.root.trim().is_empty() {
            return vec![self.root.clone()];
        }
        found
    }

    /// The mode this grant gives *path*: the nearest covering entry's
    /// (the one with the most components; between equally near entries
    /// the lesser mode). Nothing covering it is `blocked`.
    pub fn mode_for(&self, path: &str) -> Mode {
        let target = key(Path::new(path));
        let mut best: Option<(usize, Mode)> = None;
        for e in &self.entries {
            let k = key(Path::new(&e.path));
            if k.is_empty() || !target.starts_with(&k) {
                continue;
            }
            best = match best {
                Some((n, m)) if n > k.len() => Some((n, m)),
                Some((n, m)) if n == k.len() => Some((n, m.lesser(e.mode))),
                _ => Some((k.len(), e.mode)),
            };
        }
        best.map_or(Mode::Blocked, |(_, m)| m)
    }

    /// Whether any path is readable at all.
    pub fn grants_anything(&self) -> bool {
        self.entries.iter().any(|e| e.mode.readable())
    }

    /// This grant restricted by *other*, never widened by it (I6).
    /// `None` asks for nothing in particular and returns this grant.
    pub fn narrow(&self, other: Option<&FileGrants>) -> FileGrants {
        let Some(asked) = other else { return self.clone() };
        let mut entries: Vec<FileGrant> = asked
            .entries
            .iter()
            .filter_map(|e| {
                let mode = self.mode_for(&e.path).lesser(e.mode);
                (mode != Mode::Blocked).then(|| FileGrant::new(e.path.clone(), mode))
            })
            .collect();
        // A block downstream stays a block, or a granted ancestor would
        // cover the hole again.
        entries.extend(asked.entries.iter().filter(|e| e.mode == Mode::Blocked).cloned());
        let mine = self.effective_roots();
        let mut roots: Vec<String> = asked
            .effective_roots()
            .into_iter()
            .filter(|r| mine.is_empty() || mine.iter().any(|m| covers(m, r)))
            .collect();
        if roots.is_empty() {
            roots = mine;
        }
        FileGrants { root: roots.first().cloned().unwrap_or_default(), roots, entries }
    }

    /// One line for a node's status readout.
    pub fn summary(&self) -> String {
        if self.entries.is_empty() {
            return "no paths granted".into();
        }
        let n = |m: Mode| self.entries.iter().filter(|e| e.mode == m).count();
        let mut parts = vec![format!("{} read", n(Mode::Read)), format!("{} read/write", n(Mode::ReadWrite))];
        if n(Mode::Blocked) > 0 {
            parts.push(format!("{} blocked", n(Mode::Blocked)));
        }
        parts.join(", ")
    }

    pub fn to_json(&self) -> J {
        serde_json::to_value(self).expect("grants serialize")
    }
}

/// Compose the two ways a grant reaches an agent (D16): by narrowing, so
/// a wire can only reduce access. A grant that does not parse becomes an
/// empty grant, never the wider one it failed to be.
pub fn resolve_grants(direct: &J, inherited: &J) -> Option<FileGrants> {
    let Ok(asked) = FileGrants::coerce(direct) else { return Some(FileGrants::default()) };
    let Ok(upstream) = FileGrants::coerce(inherited) else { return Some(FileGrants::default()) };
    match (upstream, asked) {
        (None, asked) => asked,
        (Some(up), None) => Some(up),
        (Some(up), Some(asked)) => Some(up.narrow(Some(&asked))),
    }
}

/// A grant over *paths*, all at one mode.
pub fn grants_from_paths<I, S>(paths: I, mode: Mode, root: &str) -> FileGrants
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let entries = paths
        .into_iter()
        .map(Into::into)
        .filter(|p: &String| !p.trim().is_empty())
        .map(|p| FileGrant::new(p, mode))
        .collect();
    let roots = if root.is_empty() { vec![] } else { vec![root.to_string()] };
    FileGrants { root: root.into(), roots, entries }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn g(entries: &[(&str, Mode)]) -> FileGrants {
        FileGrants {
            root: "/repo".into(),
            roots: vec!["/repo".into()],
            entries: entries.iter().map(|(p, m)| FileGrant::new(*p, *m)).collect(),
        }
    }

    #[test]
    fn the_nearest_entry_wins() {
        let grants = g(&[
            ("/repo", Mode::ReadWrite),
            ("/repo/secrets", Mode::Blocked),
            ("/repo/secrets/public", Mode::Read),
        ]);
        assert_eq!(grants.mode_for("/repo/src/a.rs"), Mode::ReadWrite);
        assert_eq!(grants.mode_for("/repo/secrets/key"), Mode::Blocked);
        assert_eq!(grants.mode_for("/repo/secrets/public/x"), Mode::Read);
        assert_eq!(grants.mode_for("/repository"), Mode::Blocked, "a prefix of a name is not a parent");
        assert_eq!(grants.mode_for("/etc/passwd"), Mode::Blocked);
    }

    #[test]
    fn narrowing_never_widens() {
        let up = g(&[("/repo/src", Mode::Read), ("/repo/out", Mode::ReadWrite)]);
        let asked = g(&[
            ("/repo/src", Mode::ReadWrite),
            ("/repo/out", Mode::ReadWrite),
            ("/etc", Mode::ReadWrite),
            ("/repo/out/keep", Mode::Blocked),
        ]);
        let n = up.narrow(Some(&asked));
        assert_eq!(n.mode_for("/repo/src/a"), Mode::Read);
        assert_eq!(n.mode_for("/repo/out/a"), Mode::ReadWrite);
        assert_eq!(n.mode_for("/etc/passwd"), Mode::Blocked);
        assert_eq!(n.mode_for("/repo/out/keep/x"), Mode::Blocked);
        assert_eq!(up.narrow(None), up);
    }

    #[test]
    fn a_bad_grant_is_an_empty_grant() {
        assert_eq!(resolve_grants(&json!(5), &json!(null)), Some(FileGrants::default()));
        assert_eq!(resolve_grants(&json!(null), &json!(null)), None);
        assert!(FileGrants::coerce(&json!({"entries": [{"path": "  "}]})).is_err());
        let ok =
            FileGrants::coerce(&json!({"root": "/r", "entries": [{"path": "/r", "mode": "read_write"}]}))
                .unwrap()
                .unwrap();
        assert_eq!(ok.summary(), "0 read, 1 read/write");
        assert!(FileGrants::coerce(&json!({"entries": [{"path": "/r", "mode": "root"}]})).is_err());
    }
}
