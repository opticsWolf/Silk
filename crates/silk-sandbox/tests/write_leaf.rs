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

/// *granted* read/write under the sandbox root *root*.
fn sandbox_over(root: &Path, granted: &Path) -> Sandbox {
    let grants = FileGrants {
        root: String::new(),
        roots: vec![],
        entries: vec![FileGrant::new(granted.to_string_lossy(), Mode::ReadWrite)],
    };
    Sandbox::with_grants(root, &grants).unwrap()
}

/// `a` read/write, `b` uncovered.
fn sandbox(r: &Rig) -> Sandbox {
    sandbox_over(&r.a, &r.a)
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

/// A directory link at *link* to the sibling directory *name*: a **relative**
/// symlink wherever the platform allows one, because that is the link cap-std
/// follows — it resolves inside the handle, which is exactly B1's redirect. An
/// unelevated Windows shell cannot make a symlink at all, so there a junction
/// stands in: `openat`-style no-follow opens refuse it on both platforms, and
/// the sandbox's own reparse check refuses it as well. `_target` is the
/// junction's absolute target, which only that fallback needs.
fn sibling_dir_link(name: &str, link: &Path, _target: &Path) -> bool {
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink(name, link);
    #[cfg(windows)]
    let made = match std::os::windows::fs::symlink_dir(name, link) {
        Ok(()) => Ok(()),
        Err(e) if no_symlink_privilege(&e) => return dir_link(_target, link),
        Err(e) => Err(e),
    };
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

/// The grant root reached *through* a link. `open_ambient_dir` follows every
/// link in the path, and so does the `lstat` identity is compared against, so a
/// link placed on a directory **above** the grant root passes both and the write
/// lands where the link points (P2). Identity cannot see it; asking each
/// component without following it can.
#[cfg(unix)]
#[test]
fn open_write_refuses_a_grant_root_reached_through_a_link() {
    let tmp = tempfile::tempdir().unwrap();
    let base = silk_sandbox::path::strip_verbatim(tmp.path().canonicalize().unwrap());
    let granted = base.join("proj/grant");
    fs::create_dir_all(&granted).unwrap();
    let redirect = base.join("elsewhere");
    fs::create_dir_all(redirect.join("grant")).unwrap();
    let victim = redirect.join("grant/notes.txt");
    fs::write(&victim, "keep").unwrap();
    let sb = sandbox_over(&base, &granted);

    // Resolved while `proj` is still a directory, then swapped: the grant root
    // `proj/grant` now names `elsewhere/grant` through the link.
    let written = sb.resolve("proj/grant/notes.txt", Access::Write).unwrap();
    let atomic = sb.resolve("proj/grant/new.txt", Access::Write).unwrap();
    fs::rename(base.join("proj"), base.join("proj-old")).unwrap();
    std::os::unix::fs::symlink(&redirect, base.join("proj")).unwrap();

    let err = sb.open_write(&written).unwrap_err();
    assert!(err.contains("is reached through a link"), "{err}");
    let err = sb.write_atomic(&atomic, b"pwned").unwrap_err();
    assert!(err.contains("is reached through a link"), "{err}");
    assert_eq!(fs::read_to_string(&victim).unwrap(), "keep", "nothing may be written through the link");
    assert_eq!(
        entries(&redirect),
        vec!["grant".to_string(), "grant/notes.txt".to_string()],
        "nothing may be created under the link either"
    );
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
    // B3: the one-shot `append` is the same open now, so it refuses before it
    // writes a byte instead of reporting the escape afterwards.
    let err = sb.append(&resolved, b"pwned").unwrap_err();
    assert!(err.contains("link") || err.contains("refused"), "{err}");
    assert_eq!(fs::read_to_string(&victim).unwrap(), "keep", "nothing may be appended through a link");
}

/// A directory link *inside* the grant: `a/sub -> a/other` redirects a path the
/// policy approved, and cap-std's own `open_dir` follows it because the
/// destination is inside the same handle (B1). Every write path must refuse it
/// **before** anything is created or modified in `a/other`.
#[test]
fn a_directory_link_inside_the_grant_is_refused_before_any_write() {
    let r = rig();
    let sb = sandbox(&r);
    let other = r.a.join("other");
    fs::create_dir_all(&other).unwrap();
    fs::write(other.join("log.txt"), "keep").unwrap();
    // Resolve first: the policy approves `a/sub/…`, and *then* `a/sub` becomes
    // a junction to `a/other`. Because the destination is inside the same
    // grant, cap-std's own `open_dir` would follow it happily — this is the
    // redirect B1 is about, and the policy has already been consulted.
    let written = sb.resolve("sub/keep.txt", Access::Write).unwrap();
    let atomic = sb.resolve("sub/new.txt", Access::Write).unwrap();
    let appended = sb.resolve("sub/log.txt", Access::Write).unwrap();
    if !sibling_dir_link("other", &r.a.join("sub"), &other) {
        return;
    }

    let refusal = "no path component of a write is followed";
    // The prevention, at the walk itself: `descend` will not step through the
    // link. This is the half that has to hold on a platform whose handles
    // cannot be asked where they lead; `verify` is the second line of defence.
    let walked = match silk_sandbox::dirfd::descend(&r.a, &["sub".to_string()], |_| Ok(())) {
        Ok(_) => panic!("the walk must not step through a link inside the grant"),
        Err(e) => e,
    };
    assert!(walked.contains(refusal), "{walked}");
    let err = sb.open_write(&written).unwrap_err();
    assert!(err.contains(refusal), "{err}");
    let err = sb.write_atomic(&atomic, b"pwned").unwrap_err();
    assert!(err.contains(refusal), "{err}");
    // B3: the one-shot append is the same walk, so a link is refused before a
    // byte is written rather than reported after it.
    let err = sb.append(&appended, b"pwned").unwrap_err();
    assert!(err.contains(refusal), "{err}");
    assert!(sb.ensure_parent(&atomic).is_err(), "and no directory is made through it");

    assert_eq!(fs::read_to_string(other.join("log.txt")).unwrap(), "keep", "nothing may be appended");
    assert!(!other.join("keep.txt").exists(), "nothing may be created in the redirect's target");
    assert!(!other.join("new.txt").exists());
    assert_eq!(entries(&other), vec!["log.txt".to_string()], "nothing may land in the redirect's target");
    // The rest of the grant is untouched by the refusal: a plain write works.
    let plain = sb.resolve("other/ok.txt", Access::Write).unwrap();
    sb.write_atomic(&plain, b"ok").unwrap();
    assert_eq!(fs::read_to_string(other.join("ok.txt")).unwrap(), "ok");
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
