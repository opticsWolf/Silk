// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Leaf escapes on the write path (W1.4) and parent-directory swaps (W4.4).
//!
//! The write paths walk the grant from a directory handle, one component at a
//! time, refusing to follow a link at any of them. So a link at the leaf must
//! neither create nor truncate anything, and a parent directory swapped for a
//! link between the check and the write must leave **nothing at all** outside
//! the grant — not a written file, not a temporary one, not an empty shell.
//!
//! Every case resolves the path *before* the swap, because that is the race
//! being closed: resolving afterwards already refuses the path. A case the
//! platform cannot set up (a symlink without the privilege) says so and is
//! skipped, never passed silently.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use silk_sandbox::{Access, FileGrant, FileGrants, Mode, Sandbox};

struct Rig {
    _tmp: tempfile::TempDir,
    /// The granted directory.
    a: PathBuf,
    /// A sibling outside the grant.
    b: PathBuf,
}

fn rig() -> Rig {
    let tmp = tempfile::tempdir().unwrap();
    let base = silk_sandbox::path::strip_verbatim(tmp.path().canonicalize().unwrap());
    let (a, b) = (base.join("a"), base.join("b"));
    fs::create_dir_all(&a).unwrap();
    fs::create_dir_all(&b).unwrap();
    Rig { _tmp: tmp, a, b }
}

/// `a` read/write, `b` uncovered.
fn sandbox(r: &Rig) -> Sandbox {
    let grants = FileGrants {
        root: String::new(),
        roots: vec![],
        entries: vec![FileGrant::new(r.a.to_string_lossy(), Mode::ReadWrite)],
    };
    Sandbox::with_grants(&r.a, &grants).unwrap()
}

/// Whether the failure is the one an unelevated Windows shell gives for a
/// symlink (`ERROR_PRIVILEGE_NOT_HELD`, which older runtimes do not fold into
/// `PermissionDenied`).
fn no_symlink_privilege(e: &std::io::Error) -> bool {
    e.kind() == std::io::ErrorKind::PermissionDenied || e.raw_os_error() == Some(1314)
}

fn symlinked(made: std::io::Result<()>, link: &Path) -> bool {
    match made {
        Ok(()) => true,
        Err(e) if no_symlink_privilege(&e) => {
            eprintln!("skipped: this shell cannot make a symlink at {} ({e})", link.display());
            false
        }
        Err(e) => panic!("cannot make a symlink at {}: {e}", link.display()),
    }
}

fn symlink_file(target: &Path, link: &Path) -> bool {
    #[cfg(windows)]
    let made = std::os::windows::fs::symlink_file(target, link);
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink(target, link);
    symlinked(made, link)
}

/// A directory link at *link* to *target*: a junction on Windows, which needs
/// no privilege, so the parent-swap case runs on an unelevated shell too.
fn dir_link(target: &Path, link: &Path) -> bool {
    #[cfg(windows)]
    let made = mklink_junction(link, target);
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink(target, link);
    symlinked(made, link)
}

#[cfg(windows)]
fn mklink_junction(link: &Path, target: &Path) -> std::io::Result<()> {
    let out =
        std::process::Command::new("cmd").args(["/c", "mklink", "/J"]).arg(link).arg(target).output()?;
    if out.status.success() {
        Ok(())
    } else {
        Err(std::io::Error::other(String::from_utf8_lossy(&out.stderr).into_owned()))
    }
}

/// Every entry under *dir*, relative and with forward slashes: what "nothing
/// outside the grant" means, exactly.
fn entries(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(next) = stack.pop() {
        for entry in fs::read_dir(&next).unwrap() {
            let path = entry.unwrap().path();
            let meta = fs::symlink_metadata(&path).unwrap();
            let rel = path.strip_prefix(dir).unwrap().to_string_lossy().replace('\\', "/");
            out.push(rel);
            if meta.is_dir() {
                stack.push(path);
            }
        }
    }
    out.sort();
    out
}

/// A dangling link at the leaf: `create(true)` would have made its target
/// outside the grant, and the delete-on-failure would then have been aimed at
/// whatever the path pointed to.
#[test]
fn open_write_rejects_dangling_symlink_without_creating_target() {
    let r = rig();
    let sb = sandbox(&r);
    let resolved = sb.resolve("link", Access::Write).unwrap();
    let target = r.b.join("escaped.txt");
    if !symlink_file(&target, &r.a.join("link")) {
        return;
    }
    assert!(sb.open_write(&resolved).is_err());
    assert!(!target.exists(), "a link at the leaf must not create {}", target.display());
}

/// A link at the leaf to a file that does exist: refused, and the victim keeps
/// both its bytes and its place.
#[test]
fn open_write_rejects_live_symlink_without_truncating_or_deleting_victim() {
    let r = rig();
    let sb = sandbox(&r);
    let resolved = sb.resolve("link", Access::Write).unwrap();
    let victim = r.b.join("keep.txt");
    fs::write(&victim, "keep").unwrap();
    if !symlink_file(&victim, &r.a.join("link")) {
        return;
    }
    assert!(sb.open_write(&resolved).is_err());
    assert!(victim.exists(), "the victim outside the grant must survive");
    assert_eq!(fs::read_to_string(&victim).unwrap(), "keep");
}

/// The parent swapped for a link after the check, then `open_write`: the walk
/// refuses the link at `sub`, so nothing is created anywhere — the victim keeps
/// its bytes and no file of ours appears beside it (W4.4).
#[test]
fn open_write_parent_swap_leaves_nothing_outside_the_grant() {
    let r = rig();
    let sb = sandbox(&r);
    let resolved = sb.resolve("sub/keep.txt", Access::Write).unwrap();
    let victim = r.b.join("keep.txt");
    fs::write(&victim, "keep").unwrap();
    if !dir_link(&r.b, &r.a.join("sub")) {
        return;
    }
    let err = sb.open_write(&resolved).unwrap_err();
    assert!(err.contains("no path component of a write is followed"), "{err}");
    assert_eq!(fs::read_to_string(&victim).unwrap(), "keep");
    assert_eq!(entries(&r.b), vec!["keep.txt"], "nothing may be created outside the grant");
}

/// The same swap on the atomic path: the temp file and the rename both happen
/// inside the verified directory handle, so a swapped parent leaves nothing
/// behind — no target, no `.tmp`, no empty file.
#[test]
fn write_atomic_parent_swap_leaves_nothing_outside_the_grant() {
    let r = rig();
    let sb = sandbox(&r);
    let resolved = sb.resolve("sub/new.txt", Access::Write).unwrap();
    let victim = r.b.join("keep.txt");
    fs::write(&victim, "keep").unwrap();
    if !dir_link(&r.b, &r.a.join("sub")) {
        return;
    }
    let err = sb.write_atomic(&resolved, b"pwned").unwrap_err();
    assert!(err.contains("no path component of a write is followed"), "{err}");
    assert_eq!(fs::read_to_string(&victim).unwrap(), "keep");
    assert_eq!(entries(&r.b), vec!["keep.txt"], "no target and no temp file outside the grant");
    assert_eq!(entries(&r.a), vec!["sub"], "nothing was written inside the grant either");
}

/// Making a parent for a write does not follow a link either, so a grant that
/// is reached through one cannot be written through.
#[test]
fn ensure_parent_refuses_a_swapped_directory() {
    let r = rig();
    let sb = sandbox(&r);
    let resolved = sb.resolve("sub/deep/new.txt", Access::Write).unwrap();
    if !dir_link(&r.b, &r.a.join("sub")) {
        return;
    }
    assert!(sb.ensure_parent(&resolved).is_err());
    assert_eq!(entries(&r.b), Vec::<String>::new(), "no directory may be made outside the grant");
}

/// The append path gets the same leaf refusal, so a resume cannot be taken
/// outside the grant.
#[test]
fn open_append_rejects_symlink() {
    let r = rig();
    let sb = sandbox(&r);
    let resolved = sb.resolve("log.txt", Access::Write).unwrap();
    let victim = r.b.join("keep.txt");
    fs::write(&victim, "keep").unwrap();
    if !symlink_file(&victim, &r.a.join("log.txt")) {
        return;
    }
    assert!(sb.open_append(&resolved).is_err());
    assert_eq!(fs::read_to_string(&victim).unwrap(), "keep");
}

/// The two-phase open still does what callers expect of a plain file: it is
/// created when missing, emptied when there, and the handle stays writable.
#[test]
fn open_write_creates_then_empties_a_plain_file() {
    let r = rig();
    let sb = sandbox(&r);
    let resolved = sb.resolve("notes.txt", Access::Write).unwrap();
    let mut f = sb.open_write(&resolved).unwrap();
    f.write_all(b"one").unwrap();
    drop(f);
    assert_eq!(fs::read_to_string(r.a.join("notes.txt")).unwrap(), "one");
    let f = sb.open_write(&resolved).unwrap();
    drop(f);
    assert_eq!(fs::read_to_string(r.a.join("notes.txt")).unwrap(), "");
}
