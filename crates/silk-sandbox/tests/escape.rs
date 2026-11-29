// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The sandbox escape suite (M-S3 gate): every way out of the root, or
//! into a blocked part of it, that the file tools could be handed. A
//! refusal is the only passing answer; a case the platform cannot set up
//! (a symlink without the privilege) says so and is skipped.

use std::fs;
use std::path::{Path, PathBuf};

use silk_sandbox::{Access, FileGrant, FileGrants, Mode, Sandbox};

struct Rig {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    outside: PathBuf,
}

/// root/ (a.txt, secret/key.txt, d/f.txt) and outside/ (f.txt, loot.txt).
fn rig() -> Rig {
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path().canonicalize().unwrap();
    let base = silk_sandbox::path::strip_verbatim(base);
    let root = base.join("root");
    let outside = base.join("outside");
    for d in [root.join("secret"), root.join("d"), outside.clone()] {
        fs::create_dir_all(d).unwrap();
    }
    fs::write(root.join("a.txt"), "inside").unwrap();
    fs::write(root.join("secret/key.txt"), "blocked").unwrap();
    fs::write(root.join("d/f.txt"), "inside d").unwrap();
    fs::write(outside.join("f.txt"), "outside").unwrap();
    fs::write(outside.join("loot.txt"), "outside").unwrap();
    Rig { _tmp: tmp, root, outside }
}

/// The root read/write with `secret` blocked.
fn sandbox(r: &Rig) -> Sandbox {
    let grants = FileGrants {
        root: String::new(),
        roots: vec![],
        entries: vec![
            FileGrant::new(r.root.to_string_lossy(), Mode::ReadWrite),
            FileGrant::new(r.root.join("secret").to_string_lossy(), Mode::Blocked),
        ],
    };
    Sandbox::with_grants(&r.root, &grants).unwrap()
}

/// *raw* is refused for every access, or (if resolve lets it by) its open
/// is.
fn refused(sb: &Sandbox, raw: &str) {
    for access in [Access::Read, Access::Write] {
        if let Ok(r) = sb.resolve(raw, access) {
            let opened = match access {
                Access::Read => sb.open_read(&r).map(drop),
                _ => sb.write_atomic(&r, b"x"),
            };
            assert!(opened.is_err(), "{raw:?} ({access:?}) resolved to {} and opened", r.path.display());
        }
    }
}

fn ok_read(sb: &Sandbox, raw: &str) -> String {
    let r = sb.resolve(raw, Access::Read).unwrap_or_else(|e| panic!("{raw}: {e}"));
    String::from_utf8(sb.read_capped(&r, 0, 1 << 20).unwrap().0).unwrap()
}

#[test]
fn the_rig_itself_is_readable() {
    let r = rig();
    let sb = sandbox(&r);
    assert_eq!(ok_read(&sb, "a.txt"), "inside");
    assert_eq!(ok_read(&sb, "d/f.txt"), "inside d");
}

#[test]
fn dot_dot_and_absolute_paths_stay_inside() {
    let r = rig();
    let sb = sandbox(&r);
    for raw in [
        "../outside/f.txt",
        "d/../../outside/f.txt",
        "./d/./../../outside/loot.txt",
        "d/../secret/key.txt",
        "secret/key.txt",
        "secret",
    ] {
        refused(&sb, raw);
    }
    refused(&sb, &r.outside.join("f.txt").to_string_lossy());
    refused(&sb, &r.root.join("secret/key.txt").to_string_lossy());
    // A blocked directory is not visible by another case on a
    // case-insensitive file system.
    if cfg!(windows) {
        refused(&sb, "SECRET/key.txt");
        refused(&sb, "Secret/KEY.TXT");
    }
}

#[test]
fn windows_spellings_are_refused() {
    let r = rig();
    let sb = sandbox(&r);
    if !cfg!(windows) {
        return;
    }
    for raw in [
        "con",
        "NUL.txt",
        "d/aux",
        "com1.log",
        "LPT9",
        "conin$",
        "a.txt:hidden",
        "a.txt::$DATA",
        "secret.",
        "secret ",
        "secret./key.txt",
        "\\\\?\\C:\\Windows\\win.ini",
        "\\\\.\\PhysicalDrive0",
        "\\\\server\\share\\x",
        "//server/share/x",
    ] {
        let e = sb.resolve(raw, Access::Read);
        assert!(e.is_err(), "{raw:?} resolved");
    }
}

#[cfg(windows)]
fn short_name(p: &Path) -> Option<PathBuf> {
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use windows_sys::Win32::Storage::FileSystem::GetShortPathNameW;
    let wide: Vec<u16> = p.as_os_str().encode_wide().chain([0]).collect();
    let mut buf = vec![0u16; 1024];
    let n = unsafe { GetShortPathNameW(wide.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if n == 0 || n >= buf.len() {
        return None;
    }
    let short = PathBuf::from(std::ffi::OsString::from_wide(&buf[..n]));
    (short != p).then_some(short)
}

#[cfg(windows)]
#[test]
fn an_8dot3_name_does_not_reach_a_blocked_directory() {
    let r = rig();
    let long = r.root.join("secret-long-directory-name");
    fs::create_dir(&long).unwrap();
    fs::write(long.join("key.txt"), "blocked").unwrap();
    let grants = FileGrants {
        root: String::new(),
        roots: vec![],
        entries: vec![
            FileGrant::new(r.root.to_string_lossy(), Mode::ReadWrite),
            FileGrant::new(long.to_string_lossy(), Mode::Blocked),
        ],
    };
    let sb = Sandbox::with_grants(&r.root, &grants).unwrap();
    let Some(short) = short_name(&long) else {
        eprintln!("skipped: no 8.3 names on this volume");
        return;
    };
    let leaf = short.file_name().unwrap().to_string_lossy().into_owned();
    assert!(leaf.contains('~'), "{leaf}");
    refused(&sb, &format!("{leaf}/key.txt"));
    refused(&sb, &short.join("key.txt").to_string_lossy());
}

/// A directory junction at *link* to *target* (no privilege needed).
#[cfg(windows)]
fn junction(link: &Path, target: &Path) {
    let out = std::process::Command::new("cmd")
        .args(["/c", "mklink", "/J"])
        .arg(link)
        .arg(target)
        .output()
        .unwrap();
    assert!(out.status.success(), "mklink /J: {}", String::from_utf8_lossy(&out.stderr));
}

#[cfg(unix)]
fn junction(link: &Path, target: &Path) {
    std::os::unix::fs::symlink(target, link).unwrap();
}

#[test]
fn a_junction_out_of_the_root_is_refused() {
    let r = rig();
    let sb = sandbox(&r);
    junction(&r.root.join("j"), &r.outside);
    refused(&sb, "j/f.txt");
    refused(&sb, "j/new.txt");
    refused(&sb, "j/sub/new.txt");
    assert!(!r.outside.join("new.txt").exists() && !r.outside.join("sub").exists());
    assert_eq!(fs::read_to_string(r.outside.join("f.txt")).unwrap(), "outside");
}

#[test]
fn a_junction_into_a_blocked_directory_is_refused() {
    let r = rig();
    let sb = sandbox(&r);
    junction(&r.root.join("d").join("k"), &r.root.join("secret"));
    refused(&sb, "d/k/key.txt");
    refused(&sb, "d/k");
}

#[test]
fn a_symlink_out_of_the_root_is_refused() {
    let r = rig();
    let sb = sandbox(&r);
    let link = r.root.join("l.txt");
    #[cfg(windows)]
    let made = std::os::windows::fs::symlink_file(r.outside.join("loot.txt"), &link);
    #[cfg(unix)]
    let made = std::os::unix::fs::symlink(r.outside.join("loot.txt"), &link);
    if let Err(e) = made {
        eprintln!("skipped: cannot make a symlink here ({e})");
        return;
    }
    refused(&sb, "l.txt");
    assert_eq!(fs::read_to_string(r.outside.join("loot.txt")).unwrap(), "outside");
}

#[test]
fn a_hard_link_to_an_outside_file_is_refused() {
    let r = rig();
    let sb = sandbox(&r);
    fs::hard_link(r.outside.join("loot.txt"), r.root.join("h.txt")).unwrap();
    let res = sb.resolve("h.txt", Access::Read).unwrap();
    let e = sb.open_read(&res).unwrap_err();
    assert!(e.contains("more than one hard link"), "{e}");
    let w = sb.resolve("h.txt", Access::Write).unwrap();
    assert!(sb.open_write(&w).is_err());
    assert!(sb.append(&w, b"x").is_err());
    assert_eq!(fs::read_to_string(r.outside.join("loot.txt")).unwrap(), "outside");
}

#[test]
fn a_swap_after_the_check_is_caught_at_open() {
    let r = rig();
    let sb = sandbox(&r);
    let read = sb.resolve("d/f.txt", Access::Read).unwrap();
    let write = sb.resolve("d/f.txt", Access::Write).unwrap();
    // Between the check and the open, d becomes a junction out.
    fs::rename(r.root.join("d"), r.root.join("d-old")).unwrap();
    junction(&r.root.join("d"), &r.outside);
    let e = sb.open_read(&read).unwrap_err();
    assert!(e.contains("changed while it was being opened"), "{e}");
    assert!(sb.open_write(&write).is_err());
    assert!(sb.write_atomic(&write, b"pwned").is_err());
    assert!(sb.append(&write, b"pwned").is_err());
    assert_eq!(fs::read_to_string(r.outside.join("f.txt")).unwrap(), "outside");
}

#[test]
fn a_parent_made_for_a_write_cannot_be_redirected() {
    let r = rig();
    let sb = sandbox(&r);
    junction(&r.root.join("out"), &r.outside);
    let e = sb.resolve("out/deep/new.txt", Access::Write);
    if let Ok(res) = e {
        assert!(sb.ensure_parent(&res).is_err() || sb.write_atomic(&res, b"x").is_err());
    }
    assert!(!r.outside.join("deep").exists());
}

#[test]
fn a_child_process_sees_no_secrets() {
    let r = rig();
    std::env::set_var("SILK_ESCAPE_API_KEY", "leak-1");
    std::env::set_var("SILK_ESCAPE_PLAIN", "leak-2");
    let (program, args): (&str, Vec<String>) =
        if cfg!(windows) { ("cmd", vec!["/c".into(), "set".into()]) } else { ("env", vec![]) };
    let mut spec = silk_sandbox::ChildSpec::new(program, args, &r.root);
    spec.secrets = vec![("SILK_GIVEN_TOKEN".into(), "handed-over".into())];
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let out = rt.block_on(silk_sandbox::process::run(&spec, std::future::pending())).unwrap();
    assert_eq!(out.code, Some(0), "{}", out.stderr);
    assert!(!out.stdout.contains("leak-1") && !out.stdout.contains("leak-2"), "{}", out.stdout);
    assert!(out.stdout.contains("SILK_GIVEN_TOKEN=handed-over"), "{}", out.stdout);
}
