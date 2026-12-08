// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Leaf escapes on the write path (W1.4): a link at the leaf must never
//! create, truncate or delete anything, and a check that fails after the open
//! must never touch a file the call did not make.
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

/// The parent swapped for a link after the check: the open lands on a file
/// outside the grant, the handle check catches it, and the file that was
/// already there is neither truncated nor deleted.
#[test]
fn open_write_parent_swap_preserves_preexisting_victim() {
    let r = rig();
    let sb = sandbox(&r);
    let resolved = sb.resolve("sub/keep.txt", Access::Write).unwrap();
    let victim = r.b.join("keep.txt");
    fs::write(&victim, "keep").unwrap();
    if !dir_link(&r.b, &r.a.join("sub")) {
        return;
    }
    let err = sb.open_write(&resolved).unwrap_err();
    assert!(err.contains("changed while it was being opened"), "{err}");
    assert_eq!(fs::read_to_string(&victim).unwrap(), "keep");
}

/// Windows has to open the leaf before it can ask what it is, so the file the
/// two-phase open made through a swapped parent is discarded through that
/// handle, never by path (a path would name the victim above).
///
/// Unix has no handle mark and leaves the empty file where it made it, which
/// is what W4.4's directory-handle write path closes.
#[cfg(windows)]
#[test]
fn open_write_parent_swap_discards_the_file_it_made() {
    let r = rig();
    let sb = sandbox(&r);
    let resolved = sb.resolve("sub/new.txt", Access::Write).unwrap();
    if !dir_link(&r.b, &r.a.join("sub")) {
        return;
    }
    assert!(sb.open_write(&resolved).is_err());
    assert!(
        !r.b.join("new.txt").exists(),
        "the file this call made beyond the grant is discarded through its handle"
    );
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
