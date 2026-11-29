// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Paths as the sandbox checks them (SILK_RUST_PLAN §8.1).
//!
//! Two steps, both before any grant is consulted:
//!
//! 1. [`spelling`]: refuse spellings that name something other than what
//!    they look like. On Windows: verbatim and device paths (`\\?\`,
//!    `\\.\`), network paths, reserved device names in any component
//!    (`CON`, `NUL`, `COM1`, `aux.txt`, …), alternate data streams
//!    (`file.txt:stream`) and components ending in a dot or a space, which
//!    Windows strips (`secret.` opens `secret`).
//! 2. [`canonical`]: resolve on disk. Symlinks, junctions, `..` and 8.3
//!    short names all resolve to the real path. For a path that does not
//!    exist yet, the deepest existing ancestor is resolved and the rest is
//!    appended, which must then be plain names; a dangling link in the way
//!    is refused, because creating through it would land where it points.

use std::path::{Component, Path, PathBuf};

/// Windows' reserved device names, matched on a component's stem.
const DEVICES: [&str; 25] = [
    "con", "prn", "aux", "nul", "com0", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8",
    "com9", "lpt0", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9", "clock$",
];

/// Spellings Windows reads differently from how they look, as a refusal.
/// Checked on every platform by the tests; applied on Windows.
pub fn windows_spelling(raw: &str) -> Result<(), String> {
    let s = raw.trim();
    let flat = s.replace('/', "\\");
    if flat.starts_with("\\\\?\\") || flat.starts_with("\\\\.\\") || flat.starts_with("\\??\\") {
        return Err(format!("'{raw}' is a device or verbatim path; give a plain path inside the sandbox."));
    }
    if flat.starts_with("\\\\") {
        return Err(format!("'{raw}' is a network path; give a path inside the sandbox."));
    }
    for (i, part) in flat.split('\\').enumerate() {
        if part.is_empty() || part == "." || part == ".." {
            continue;
        }
        let drive =
            i == 0 && part.len() == 2 && part.as_bytes()[0].is_ascii_alphabetic() && part.ends_with(':');
        if drive {
            continue;
        }
        if part.contains(':') {
            return Err(format!(
                "'{raw}' names an alternate data stream ('{part}'); streams are not files the sandbox can check."
            ));
        }
        if part.ends_with('.') || part.ends_with(' ') {
            return Err(format!(
                "'{raw}' has a component ending in a dot or a space ('{part}'), which Windows strips; spell the name exactly."
            ));
        }
        let stem = part.split('.').next().unwrap_or(part).trim_end().to_lowercase();
        let superscript = matches!(stem.as_str(), "com¹" | "com²" | "com³" | "lpt¹" | "lpt²" | "lpt³");
        if DEVICES.contains(&stem.as_str()) || superscript || stem == "conin$" || stem == "conout$" {
            return Err(format!("'{raw}' names the Windows device '{part}', not a file."));
        }
    }
    Ok(())
}

/// The spelling check for this platform.
pub fn spelling(raw: &str) -> Result<(), String> {
    if raw.contains('\0') {
        return Err("a path cannot contain a NUL character".into());
    }
    if cfg!(windows) {
        windows_spelling(raw)
    } else {
        Ok(())
    }
}

/// `\\?\C:\x` → `C:\x`, `\\?\UNC\s\x` → `\\s\x`: the form people write
/// and grants are given in.
pub fn strip_verbatim(p: PathBuf) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    if let Some(rest) = s.strip_prefix(r"\\?\") {
        if rest.as_bytes().get(1) == Some(&b':') {
            return PathBuf::from(rest);
        }
    }
    p
}

/// The real path of *abs* (an absolute path), resolved on disk.
pub fn canonical(abs: &Path) -> Result<PathBuf, String> {
    if !abs.is_absolute() {
        return Err(format!("'{}' is not absolute", abs.display()));
    }
    if let Ok(p) = std::fs::canonicalize(abs) {
        return Ok(strip_verbatim(p));
    }
    // The deepest prefix that exists, then plain names after it.
    let parts: Vec<Component> = abs.components().collect();
    for cut in (1..parts.len()).rev() {
        let prefix: PathBuf = parts[..cut].iter().collect();
        let Ok(base) = std::fs::canonicalize(&prefix) else { continue };
        let mut out = strip_verbatim(base);
        for (i, c) in parts[cut..].iter().enumerate() {
            match c {
                Component::Normal(name) => {
                    if i == 0 && std::fs::symlink_metadata(out.join(name)).is_ok() {
                        return Err(format!(
                            "'{}' goes through a link that points nowhere; it cannot be checked.",
                            abs.display()
                        ));
                    }
                    out.push(name);
                }
                Component::CurDir => {}
                _ => {
                    return Err(format!(
                        "'{}' climbs with '..' below a directory that does not exist; spell it without '..'.",
                        abs.display()
                    ))
                }
            }
        }
        return Ok(out);
    }
    Err(format!("'{}' has no existing ancestor", abs.display()))
}

/// Whether two canonical paths are the same path (case folded on Windows).
pub fn same(a: &Path, b: &Path) -> bool {
    crate::grants::key(a) == crate::grants::key(b)
}

/// Whether *path* is *ancestor* or under it (canonical paths).
pub fn under(path: &Path, ancestor: &Path) -> bool {
    let (p, a) = (crate::grants::key(path), crate::grants::key(ancestor));
    !a.is_empty() && p.starts_with(&a)
}

/// *path* relative to *base* with forward slashes, or `None` if it is not
/// under it. The base itself is `.`.
pub fn relative(path: &Path, base: &Path) -> Option<String> {
    let (p, b) = (path.components().collect::<Vec<_>>(), base.components().count());
    if !under(path, base) {
        return None;
    }
    let rest: Vec<String> = p[b..].iter().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    Some(if rest.is_empty() { ".".into() } else { rest.join("/") })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_spellings_that_lie_are_refused() {
        for bad in [
            r"\\?\C:\Windows",
            r"\\.\PhysicalDrive0",
            "//?/C:/x",
            r"\\server\share\x",
            "CON",
            r"src\nul.txt",
            "a/COM1",
            "lpt9.log",
            "conout$",
            "file.txt:stream",
            "file.txt::$DATA",
            "secret.",
            "dir /x",
        ] {
            assert!(windows_spelling(bad).is_err(), "{bad}");
        }
        for good in [r"C:\work\src\main.rs", "src/console.rs", "a/connect", "notes.txt", "..", "./x", "com10"]
        {
            assert!(windows_spelling(good).is_ok(), "{good}");
        }
    }

    #[test]
    fn relative_paths_use_forward_slashes() {
        let base = std::env::temp_dir();
        assert_eq!(relative(&base.join("a").join("b"), &base).as_deref(), Some("a/b"));
        assert_eq!(relative(&base, &base).as_deref(), Some("."));
        assert_eq!(relative(Path::new("/elsewhere"), &base), None);
    }
}
