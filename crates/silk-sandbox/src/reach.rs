// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What a WASM guest may reach, as WASI preopens (§8.4).
//!
//! WASI grants whole directories, one mode each, with no way to punch a
//! hole in one. So a granted directory that has a narrower rule somewhere
//! beneath it is not preopened itself: it is split into its child
//! directories, recursively, until every preopen is uniform. Files that
//! sit directly in a split directory are therefore not visible to the
//! guest: less than the grant, never more. A rule on a single file is not
//! preopened at all.
//!
//! Guest names mirror the host layout: the sandbox root is `/project` and
//! a split child of it is `/project/<rel>`, so a guest's paths look the
//! same whatever was split. Other granted trees are `/grant0`, `/grant1`, ….

use std::path::{Path, PathBuf};

use crate::grants::Mode;
use crate::path;
use crate::sandbox::Sandbox;

/// One directory the guest gets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Preopen {
    pub host: PathBuf,
    pub guest: String,
    pub mode: Mode,
}

fn strictly_under(p: &Path, dir: &Path) -> bool {
    path::under(p, dir) && !path::same(p, dir)
}

fn visit(sb: &Sandbox, dir: &Path, guest: &str, out: &mut Vec<Preopen>) {
    // Silk's own state is never handed to a guest, and a granted parent
    // that contains it is split so that it is not included.
    if sb.is_protected(dir) {
        return;
    }
    let nested = sb.rules().iter().any(|(p, _)| strictly_under(p, dir))
        || sb.protected().iter().any(|p| strictly_under(p, dir));
    if !nested {
        let mode = sb.mode_of(dir);
        if mode.readable() && dir.is_dir() {
            out.push(Preopen { host: dir.to_path_buf(), guest: guest.to_string(), mode });
        }
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut children: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path())
        .collect();
    children.sort();
    for child in children {
        let name = child.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        visit(sb, &child, &format!("{guest}/{name}"), out);
    }
}

/// The preopens that give a guest exactly what *sb* grants, or less.
pub fn preopens(sb: &Sandbox) -> Vec<Preopen> {
    let mut tops: Vec<PathBuf> = sb
        .rules()
        .iter()
        .map(|(p, _)| p.clone())
        .filter(|p| !sb.rules().iter().any(|(q, _)| strictly_under(p, q)))
        .collect();
    tops.sort();
    tops.dedup_by(|a, b| path::same(a, b));
    let mut out = Vec::new();
    let mut n = 0;
    for top in tops {
        let guest = match path::relative(&top, sb.root()) {
            Some(rel) if rel == "." => "/project".to_string(),
            Some(rel) => format!("/project/{rel}"),
            None => {
                n += 1;
                format!("/grant{}", n - 1)
            }
        };
        visit(sb, &top, &guest, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grants::{FileGrant, FileGrants};

    #[test]
    fn a_hole_splits_its_parent_into_uniform_children() {
        let dir = tempfile::tempdir().unwrap();
        for d in ["src", "secret", "docs/public", "docs/private"] {
            std::fs::create_dir_all(dir.path().join(d)).unwrap();
        }
        std::fs::write(dir.path().join("top.txt"), "x").unwrap();
        let g = FileGrants {
            entries: vec![
                FileGrant::new(".", Mode::ReadWrite),
                FileGrant::new("secret", Mode::Blocked),
                FileGrant::new("docs", Mode::Read),
                FileGrant::new("docs/private", Mode::Blocked),
            ],
            ..Default::default()
        };
        let sb = Sandbox::with_grants(dir.path(), &g).unwrap();
        let got: Vec<(String, Mode)> = preopens(&sb).into_iter().map(|p| (p.guest, p.mode)).collect();
        assert_eq!(
            got,
            vec![
                ("/project/docs/public".to_string(), Mode::Read),
                ("/project/src".to_string(), Mode::ReadWrite)
            ]
        );
        let plain = Sandbox::open(dir.path()).unwrap();
        assert_eq!(preopens(&plain).len(), 1);
        assert_eq!(preopens(&plain)[0].guest, "/project");
    }
}
