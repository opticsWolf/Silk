// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A grant that covers the state directory's *parent* (C1).
//!
//! `~/.weave/silk` is refused by path, which is not enough: `move_file` and
//! `delete_file` act on a whole directory, and neither can see a grant that
//! only covers the new name. With `~` granted read/write, renaming `.weave`
//! to `x` moves the state directory out from under its own prefix — no rule
//! ever named `x/`, so `x/silk/secrets.json` is just a file — and renaming it
//! back edits `grants.json` (D34/D35). Deleting it loses the same.
//!
//! So a subtree may be moved or deleted only when nothing protected lies
//! under it, which is what [`Sandbox::subtree_writable`] is asked by both
//! tools (`silk-tools/src/files.rs`).

use std::fs;
use std::path::PathBuf;

use silk_sandbox::{path, Access, FileGrant, FileGrants, Mode, Sandbox};

struct Rig {
    _tmp: tempfile::TempDir,
    /// The sandbox root, standing in for `~`.
    root: PathBuf,
    /// The state directory inside it, standing in for `~/.weave/silk`.
    silk: PathBuf,
}

/// `root/` holds `.weave/silk/{grants.json,secrets.json}` and `work/a.txt`.
fn rig() -> Rig {
    let tmp = tempfile::tempdir().unwrap();
    let base = path::strip_verbatim(tmp.path().canonicalize().unwrap());
    let root = base.join("root");
    let silk = root.join(".weave").join("silk");
    fs::create_dir_all(&silk).unwrap();
    fs::create_dir_all(root.join("work")).unwrap();
    fs::write(silk.join("grants.json"), b"{}").unwrap();
    fs::write(silk.join("secrets.json"), b"{}").unwrap();
    fs::write(root.join("work/a.txt"), b"inside").unwrap();
    Rig { _tmp: tmp, root, silk }
}

/// The root granted read/write throughout, as `~` would be, with a fake
/// state directory the test owns.
fn sandbox(r: &Rig) -> Sandbox {
    sandbox_over(r, vec![FileGrant::new(".", Mode::ReadWrite)])
}

fn sandbox_over(r: &Rig, entries: Vec<FileGrant>) -> Sandbox {
    let mut sb = Sandbox::with_grants(&r.root, &FileGrants { entries, ..Default::default() })
        .unwrap()
        .with_protected_dir(r.silk.clone());
    // `delete_file` is off by default; a rig that tests deletion turns it on.
    sb.limits.delete_enabled = true;
    sb
}

/// What `move_file` asks of a directory: the source resolves and its whole
/// subtree may be written.
fn movable(sb: &Sandbox, raw: &str) -> Result<bool, String> {
    sb.resolve(raw, Access::Write).map(|r| sb.subtree_writable(&r.path))
}

/// What `delete_file` asks of a directory.
fn deletable(sb: &Sandbox, raw: &str) -> Result<bool, String> {
    sb.resolve(raw, Access::Delete).map(|r| sb.subtree_writable(&r.path))
}

#[test]
fn an_ancestor_of_the_state_directory_is_neither_movable_nor_deletable() {
    let r = rig();
    let sb = sandbox(&r);

    // The root itself and every directory between it and the state
    // directory: renaming or removing any of them takes `silk/` with it.
    for raw in [".", ".weave"] {
        assert_ne!(
            movable(&sb, raw),
            Ok(true),
            "move_file({raw:?}) would rename Silk's own state out from under its prefix"
        );
        assert_ne!(
            deletable(&sb, raw),
            Ok(true),
            "delete_file({raw:?}) would remove Silk's own state with it"
        );
    }
    // Spelled out, for the root and the directory that holds the state: the
    // refusal is the subtree check, not a missing grant.
    assert_eq!(movable(&sb, ".weave"), Ok(false));
    assert_eq!(deletable(&sb, "."), Ok(false));
}

#[test]
fn the_state_directory_and_what_is_in_it_are_neither_movable_nor_deletable() {
    let r = rig();
    let sb = sandbox(&r);

    for raw in [".weave/silk", ".weave/silk/grants.json", ".weave/silk/secrets.json"] {
        for answer in [movable(&sb, raw), deletable(&sb, raw)] {
            assert_ne!(answer, Ok(true), "{raw:?} must be refused: {answer:?}");
        }
    }
    // The state directory is refused before any rule is consulted, so the
    // refusal names it rather than a missing grant.
    let err = sb.resolve(".weave/silk/grants.json", Access::Write).unwrap_err();
    assert!(err.contains("Silk's own state"), "{err}");
}

#[test]
fn a_sibling_still_moves_and_is_deleted() {
    let r = rig();
    let sb = sandbox(&r);

    // Nothing protected is under it, so the whole subtree is fair game: the
    // guard is about the state directory, not about the root being granted.
    assert_eq!(movable(&sb, "work"), Ok(true));
    assert_eq!(deletable(&sb, "work"), Ok(true));
    assert_eq!(movable(&sb, "work/a.txt"), Ok(true));
    // `.weave` may still be written in: only the state directory inside it
    // is untouchable.
    assert!(sb.resolve(".weave/other.txt", Access::Write).is_ok());
}

#[test]
fn a_walk_never_descends_into_the_state_directory() {
    let r = rig();
    // A rule that names the state directory itself (a hand-edited
    // `grants.json`, or a grant given before the directory existed) must not
    // make a walk treat it as reachable: `reachable` is what `children`
    // descends by, and descending is how its files get listed.
    let mut sb = sandbox_over(
        &r,
        vec![
            FileGrant::new(".", Mode::ReadWrite),
            FileGrant::new(".weave/silk", Mode::ReadWrite),
        ],
    );
    sb.limits.delete_enabled = true;
    let silk = path::canonical(&r.silk).unwrap();
    assert!(!sb.reachable(&silk), "the state directory is not reachable, whatever a rule says");
    assert!(!sb.visible(&silk.join("grants.json")), "nor is what it holds visible");
    // Its parent is still reachable, and still not movable.
    assert!(sb.reachable(&path::canonical(&r.root.join(".weave")).unwrap()));
    assert_eq!(movable(&sb, ".weave"), Ok(false));
}
