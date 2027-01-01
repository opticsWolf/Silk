// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The file tools (Python `file_read.py`, `file_write.py`,
//! `file_manipulate.py`), every one through the [`Sandbox`].
//!
//! Replies keep Python's field names, defaults and messages. Where this
//! port differs, on purpose:
//!
//! * paths shown to the model use forward slashes on every platform;
//! * `edit_file` keeps a CRLF file CRLF (Python wrote it back as LF);
//! * `move_file` needs the source to be writable, not just readable, and
//!   a directory moves or is deleted only when nothing under it has a
//!   narrower grant;
//! * walks never follow a link into a directory, and a link is listed
//!   only when what it points at is visible;
//! * `diff_files` prints each line once (Python's `lineterm=""` with
//!   `readlines()` doubled every line break).

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use globset::{GlobBuilder, GlobMatcher};
use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use silk_core::pictures::{self, Picture};
use silk_core::{Floor, FnTool, Tool};
use silk_sandbox::{path as spath, Access, PathLocks, Resolved, Sandbox};

use crate::util::{self, boolean, integer, object, string, Args};

const SEARCH_MAX_FILE_BYTES: u64 = 20 * 1024 * 1024;
const VIEW_MAX_BYTES: u64 = 64 * 1024 * 1024;
const ABSENT: &str = "absent";

fn show(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

/// A glob as `fnmatch` reads it (case-insensitive on Windows).
pub fn glob(pattern: &str) -> Result<GlobMatcher, String> {
    GlobBuilder::new(pattern)
        .case_insensitive(cfg!(windows))
        .literal_separator(false)
        .build()
        .map(|g| g.compile_matcher())
        .map_err(|e| format!("Invalid glob pattern '{pattern}': {e}"))
}

/// One entry a walk may show.
struct Entry {
    path: PathBuf,
    name: String,
    is_dir: bool,
    is_link: bool,
    size: Option<u64>,
}

/// The visible children of a (canonical) directory, sorted by name. A
/// blocked directory that has a grant inside it is listed as reachable
/// only when *reach* is set (walks that look for files go through it).
fn children(sb: &Sandbox, dir: &Path, reach: bool) -> Vec<Entry> {
    let Ok(rd) = std::fs::read_dir(dir) else { return vec![] };
    let mut out = Vec::new();
    for e in rd.flatten() {
        let Ok(ft) = e.file_type() else { continue };
        let path = dir.join(e.file_name());
        let name = e.file_name().to_string_lossy().into_owned();
        let link = ft.is_symlink() || is_reparse(&path);
        if link {
            if !sb.visible(&path) {
                continue;
            }
            let meta = std::fs::metadata(&path).ok();
            let is_dir = meta.as_ref().is_some_and(|m| m.is_dir());
            out.push(Entry {
                size: meta.filter(|m| m.is_file()).map(|m| m.len()),
                path,
                name,
                is_dir,
                is_link: true,
            });
            continue;
        }
        let ok = if ft.is_dir() && reach { sb.reachable(&path) } else { sb.mode_of(&path).readable() };
        if !ok {
            continue;
        }
        let size = if ft.is_file() { e.metadata().ok().map(|m| m.len()) } else { None };
        out.push(Entry { path, name, is_dir: ft.is_dir(), is_link: false, size });
    }
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

/// A junction is not a symlink to `file_type`, but it is a reparse point.
#[cfg(windows)]
fn is_reparse(p: &Path) -> bool {
    use std::os::windows::fs::MetadataExt;
    std::fs::symlink_metadata(p).is_ok_and(|m| m.file_attributes() & 0x400 != 0)
}

#[cfg(not(windows))]
fn is_reparse(_p: &Path) -> bool {
    false
}

/// Every visible file under *dir*, depth first, links not followed.
fn files_under(sb: &Sandbox, dir: &Path, out: &mut dyn FnMut(&Path, u64) -> bool) -> bool {
    for e in children(sb, dir, true) {
        if e.is_dir {
            if !e.is_link && !files_under(sb, &e.path, out) {
                return false;
            }
        } else if (e.is_link || sb.mode_of(&e.path).readable()) && !out(&e.path, e.size.unwrap_or(0)) {
            return false;
        }
    }
    true
}

/// Does *pattern* (rglob's) match *p* under *base*?
fn rglob_match(m: &GlobMatcher, pattern: &str, p: &Path, base: &Path) -> bool {
    if pattern.contains('/') || pattern.contains('\\') {
        let rel = spath::relative(p, base).unwrap_or_default();
        let parts: Vec<&str> = rel.split('/').collect();
        (0..parts.len()).any(|i| m.is_match(parts[i..].join("/")))
    } else {
        p.file_name().is_some_and(|n| m.is_match(n))
    }
}

/// Python's `str.splitlines()` for the common line breaks.
fn split_lines(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        match rest.find(['\n', '\r']) {
            Some(i) => {
                out.push(&rest[..i]);
                let skip = if rest[i..].starts_with("\r\n") { 2 } else { 1 };
                rest = &rest[i + skip..];
            }
            None => {
                out.push(rest);
                break;
            }
        }
    }
    out
}

/// Bytes as text, dropping a multi-byte character cut by a size cap.
fn lossy_cut(mut bytes: Vec<u8>, cut: bool) -> String {
    if cut {
        if let Err(e) = std::str::from_utf8(&bytes) {
            if e.error_len().is_none() {
                bytes.truncate(e.valid_up_to());
            }
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn read_all(sb: &Sandbox, r: &Resolved, cap: u64) -> Result<Vec<u8>, String> {
    sb.read_capped(r, 0, cap).map(|(b, _)| b)
}

/// The picture in *r*, when it is one: what to tell the model, and the
/// reference the conversation keeps. A photo's bytes read as text help nobody.
fn picture(sb: &Sandbox, r: &Resolved) -> Option<Result<Picture, String>> {
    let (head, _) = sb.read_capped(r, 0, 4096).ok()?;
    // The extension is a hint only: what is told from the first bytes is a
    // photo, and a drawing is text that starts like one.
    let drawing = r.path.extension().is_some_and(|e| e.eq_ignore_ascii_case("svg"));
    if !drawing && !pictures::looks_raster(&head) {
        return None;
    }
    let bytes = match sb.read_capped(r, 0, pictures::MAX_BYTES as u64) {
        Ok((_, true)) => {
            let limit = pictures::MAX_BYTES / 1_048_576;
            return Some(Err(format!("the picture is larger than the {limit} MB limit")));
        }
        Ok((bytes, false)) => bytes,
        Err(e) => return Some(Err(e)),
    };
    Some(pictures::put(&r.rel, &bytes))
}

/// What a tool says about a photo instead of its bytes.
fn picture_note(found: &Result<Picture, String>) -> String {
    match found {
        Ok(picture) => format!("This file is a picture ({}).", picture.facts()),
        Err(why) => format!("This file is a picture and could not be shown: {why}."),
    }
}

fn digest(sb: &Sandbox, r: &Resolved) -> Result<String, String> {
    if !r.path.exists() {
        return Ok(ABSENT.into());
    }
    let mut f = sb.open_read(r)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 65536];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn too_big(sb: &Sandbox, data: &str) -> Option<String> {
    let size = data.len() as u64;
    (size > sb.limits.max_write_bytes).then(|| {
        format!(
            "Error: Content ({size} bytes) exceeds maximum write size ({} bytes).",
            sb.limits.max_write_bytes
        )
    })
}

/// Resolve for a file operation: the path, then its extension.
fn checked(sb: &Sandbox, raw: &str, access: Access) -> Result<Resolved, String> {
    let r = sb.resolve(raw, access)?;
    sb.check_extension(&r.path)?;
    Ok(r)
}

// ── read tools ───────────────────────────────────────────────────────────

fn read_file(sb: &Sandbox, a: &Args) -> J {
    let path = util::s(a, "path", "");
    let offset = util::i(a, "offset", 0).max(0) as u64;
    let fail = |e: String| json!({"path": path, "content": "", "bytes_read": 0, "truncated": false, "offset": offset, "error": e});
    let r = match checked(sb, &path, Access::Read) {
        Ok(r) => r,
        Err(e) => return fail(e),
    };
    if !r.path.is_file() {
        return fail(format!("'{}' is not a file or does not exist.", show(&r.path)));
    }
    let picture = picture(sb, &r);
    if let Some(found) = picture.as_ref().filter(|found| !is_drawing(found, &r)) {
        let mut answer = json!({"path": r.rel, "content": picture_note(found), "bytes_read": 0, "truncated": false, "offset": 0, "error": null});
        refer(&mut answer, picture.as_ref());
        return answer;
    }
    let cap = (util::i(a, "max_bytes", 512_000).max(1) as u64).min(sb.limits.max_read_bytes);
    let (bytes, more) = match sb.read_capped(&r, offset, cap) {
        Ok(x) => x,
        Err(e) => return fail(format!("Error reading '{}': {e}", show(&r.path))),
    };
    let n = bytes.len();
    let mut content = lossy_cut(bytes, more);
    if more {
        content.push_str(&format!(
            "\n\n[Truncated — returned the first {cap} bytes from offset {offset}; increase max_bytes or use offset to read more]"
        ));
    }
    let mut answer = json!({"path": r.rel, "content": content, "bytes_read": n, "truncated": more, "offset": offset, "error": null});
    refer(&mut answer, picture.as_ref());
    answer
}

/// Whether *found* is a drawing, whose text a model reads like any other.
fn is_drawing(found: &Result<Picture, String>, r: &Resolved) -> bool {
    match found {
        Ok(picture) => !picture.is_raster(),
        Err(_) => r.path.extension().is_some_and(|e| e.eq_ignore_ascii_case("svg")),
    }
}

/// Put the picture's reference into a tool's answer.
fn refer(answer: &mut J, picture: Option<&Result<Picture, String>>) {
    if let Some(Ok(picture)) = picture {
        answer["picture"] = json!(picture.reference());
    }
}

fn view_file(sb: &Sandbox, a: &Args) -> J {
    let path = util::s(a, "path", "");
    let start_line = util::i(a, "start_line", 1).max(1);
    let max_lines = util::i(a, "max_lines", 400).clamp(1, 5000);
    let fail = |e: String| json!({"path": path, "content": "", "start_line": start_line, "end_line": start_line, "total_lines": 0, "truncated": false, "error": e});
    let r = match checked(sb, &path, Access::Read) {
        Ok(r) => r,
        Err(e) => return fail(e),
    };
    if !r.path.is_file() {
        return fail(format!("'{}' is not a file or does not exist.", show(&r.path)));
    }
    let picture = picture(sb, &r);
    if let Some(found) = picture.as_ref().filter(|found| !is_drawing(found, &r)) {
        let mut answer = json!({"path": r.rel, "content": picture_note(found), "start_line": 0, "end_line": 0, "total_lines": 0, "truncated": false, "error": null});
        refer(&mut answer, picture.as_ref());
        return answer;
    }
    let text = match read_all(sb, &r, VIEW_MAX_BYTES) {
        Ok(b) => String::from_utf8_lossy(&b).into_owned(),
        Err(e) => return fail(format!("Error reading '{}': {e}", show(&r.path))),
    };
    let lines = split_lines(&text);
    let total = lines.len() as i64;
    if total == 0 {
        return json!({"path": r.rel, "content": "", "start_line": 0, "end_line": 0, "total_lines": 0, "truncated": false, "error": null});
    }
    let start = start_line.min(total).max(1);
    let mut end = match util::opt_i(a, "end_line") {
        None => total,
        Some(e) => e.min(total).max(start),
    };
    let mut truncated = false;
    if end - start + 1 > max_lines {
        end = start + max_lines - 1;
        truncated = true;
    }
    let width = end.to_string().len();
    let numbered: Vec<String> =
        (start..=end).map(|n| format!("{n:>width$}\t{}", lines[(n - 1) as usize])).collect();
    let mut answer = json!({"path": r.rel, "content": numbered.join("\n"), "start_line": start, "end_line": end,
           "total_lines": total, "truncated": truncated, "error": null});
    refer(&mut answer, picture.as_ref());
    answer
}

fn list_directory(sb: &Sandbox, a: &Args) -> J {
    let path = util::s(a, "path", ".");
    let recursive = util::b(a, "recursive", false);
    let depth = if recursive { util::i(a, "depth", 3).clamp(1, 10) } else { 1 };
    let pattern = util::s(a, "pattern", "*");
    let r = match sb.resolve(&path, Access::Read) {
        Ok(r) => r,
        Err(e) => return json!({"path": path, "entries": [], "error": e}),
    };
    if !r.path.is_dir() {
        return json!({"path": path, "entries": [], "error": format!("'{}' is not a directory.", show(&r.path))});
    }
    let m = match glob(&pattern) {
        Ok(m) => m,
        Err(e) => return json!({"path": path, "entries": [], "error": e}),
    };
    let listing = Listing { sb, depth, recursive, pattern: &pattern, m: &m };
    let mut entries = Vec::new();
    listing.walk(&r.path, 0, &mut entries);
    json!({"path": r.rel, "entries": entries, "error": null})
}

/// What one `list_directory` walks with: the sandbox, how deep it goes,
/// whether it recurses, and the name pattern files are held to.
struct Listing<'a> {
    sb: &'a Sandbox,
    depth: i64,
    recursive: bool,
    pattern: &'a str,
    m: &'a GlobMatcher,
}

impl Listing<'_> {
    /// The entries of `dir` (at depth `d`) into `out`: a recursive listing
    /// names every directory and descends into it unless it is a link; a
    /// file, or a directory of a flat listing, is listed when its name
    /// matches the pattern.
    fn walk(&self, dir: &Path, d: i64, out: &mut Vec<J>) {
        if d >= self.depth {
            return;
        }
        for e in children(self.sb, dir, false) {
            let rel = self.sb.rel(&e.path);
            if self.recursive && e.is_dir {
                out.push(
                    json!({"name": e.name, "type": "directory", "size_bytes": null, "relative_path": rel}),
                );
                if !e.is_link {
                    self.walk(&e.path, d + 1, out);
                }
                continue;
            }
            if self.pattern == "*" || self.m.is_match(&e.name) {
                let kind = if e.is_dir { "directory" } else { "file" };
                out.push(json!({"name": e.name, "type": kind, "size_bytes": e.size, "relative_path": rel}));
            }
        }
    }
}

fn directory_tree(sb: &Sandbox, a: &Args) -> String {
    let path = util::s(a, "path", ".");
    let depth = util::i(a, "depth", 3).clamp(1, 12);
    let pattern = util::s(a, "pattern", "*");
    let show_files = util::b(a, "show_files", true);
    let max_entries = util::i(a, "max_entries", 500).clamp(1, 5000) as usize;
    let r = match sb.resolve(&path, Access::Read) {
        Ok(r) => r,
        Err(e) => return format!("Error: {e}"),
    };
    if !r.path.is_dir() {
        return format!("Error: '{}' is not a directory.", show(&r.path));
    }
    let m = match glob(&pattern) {
        Ok(m) => m,
        Err(e) => return format!("Error: {e}"),
    };
    let label = r.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| show(&r.path));
    let mut lines = vec![format!("{label}/")];
    struct St<'a> {
        sb: &'a Sandbox,
        m: GlobMatcher,
        pattern: String,
        show_files: bool,
        depth: i64,
        max: usize,
        rendered: usize,
        truncated: bool,
    }
    fn walk(st: &mut St, dir: &Path, prefix: &str, d: i64, lines: &mut Vec<String>) {
        if d >= st.depth {
            return;
        }
        let mut kids: Vec<Entry> = children(st.sb, dir, false)
            .into_iter()
            .filter(|e| e.is_dir || (st.show_files && (st.pattern == "*" || st.m.is_match(&e.name))))
            .collect();
        kids.sort_by_key(|e| (!e.is_dir, e.name.to_lowercase()));
        let n = kids.len();
        for (i, e) in kids.into_iter().enumerate() {
            if st.rendered >= st.max {
                st.truncated = true;
                return;
            }
            let last = i == n - 1;
            lines.push(format!(
                "{prefix}{}{}{}",
                if last { "└── " } else { "├── " },
                e.name,
                if e.is_dir { "/" } else { "" }
            ));
            st.rendered += 1;
            if e.is_dir && !e.is_link {
                walk(st, &e.path, &format!("{prefix}{}", if last { "    " } else { "│   " }), d + 1, lines);
                if st.truncated {
                    return;
                }
            }
        }
    }
    let mut st = St { sb, m, pattern, show_files, depth, max: max_entries, rendered: 0, truncated: false };
    walk(&mut st, &r.path, "", 0, &mut lines);
    if st.truncated {
        lines.push(format!("… (truncated at {max_entries} entries)"));
    }
    lines.join("\n")
}

fn find_files(sb: &Sandbox, a: &Args) -> J {
    let pattern = util::s(a, "pattern", "*.py");
    let path = util::s(a, "path", ".");
    let max = util::i(a, "max_results", 200).max(1) as usize;
    let fail = |e: String| json!({"pattern": pattern, "path": path, "results": [], "total_found": 0, "truncated": false, "error": e});
    let r = match sb.resolve(&path, Access::Read) {
        Ok(r) => r,
        Err(e) => return fail(e),
    };
    if !r.path.is_dir() {
        return fail(format!("'{}' is not a directory.", show(&r.path)));
    }
    let m = match glob(&pattern) {
        Ok(m) => m,
        Err(e) => return fail(e),
    };
    let mut results = Vec::new();
    let mut truncated = false;
    files_under(sb, &r.path, &mut |p, _| {
        if rglob_match(&m, &pattern, p, &r.path) {
            results.push(sb.rel(p));
            if results.len() >= max {
                truncated = true;
                return false;
            }
        }
        true
    });
    let n = results.len();
    json!({"pattern": pattern, "path": r.rel, "results": results, "total_found": n,
           "truncated": truncated, "error": null})
}

fn search_files(sb: &Sandbox, a: &Args) -> J {
    let pattern = util::s(a, "pattern", "");
    let path = util::s(a, "path", ".");
    let file_pattern = util::s(a, "file_pattern", "*");
    let ctx_n = util::i(a, "context_lines", 0).clamp(0, 10) as usize;
    let max = util::i(a, "max_results", 100).max(1) as usize;
    let fail = |e: String| json!({"pattern": pattern, "path": path, "file_pattern": file_pattern, "matches": [], "total_matches": 0, "truncated": false, "error": e});
    let r = match sb.resolve(&path, Access::Read) {
        Ok(r) => r,
        Err(e) => return fail(e),
    };
    if !r.path.is_dir() {
        return fail(format!("'{}' is not a directory.", show(&r.path)));
    }
    let re =
        match regex::RegexBuilder::new(&pattern).case_insensitive(util::b(a, "ignore_case", false)).build() {
            Ok(re) => re,
            Err(e) => return fail(format!("Invalid regex pattern '{pattern}': {e}")),
        };
    let m = match glob(&file_pattern) {
        Ok(m) => m,
        Err(e) => return fail(e),
    };
    let mut matches = Vec::new();
    let mut count = 0usize;
    let mut truncated = false;
    files_under(sb, &r.path, &mut |p, size| {
        if size > SEARCH_MAX_FILE_BYTES || !rglob_match(&m, &file_pattern, p, &r.path) {
            return true;
        }
        let Ok(res) = sb.resolve(&p.to_string_lossy(), Access::Read) else { return true };
        let Ok(bytes) = read_all(sb, &res, SEARCH_MAX_FILE_BYTES) else { return true };
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.split_inclusive('\n').collect();
        let rel = sb.rel(p);
        for (i, line) in lines.iter().enumerate() {
            if !re.is_match(line) {
                continue;
            }
            let (start, end) = (i.saturating_sub(ctx_n), (i + ctx_n + 1).min(lines.len()));
            for (j, l) in lines.iter().enumerate().take(end).skip(start) {
                matches.push(
                    json!({"file": rel, "line_number": j + 1, "line": l.trim_end(), "is_context": j != i}),
                );
            }
            if ctx_n > 0 && end < lines.len() {
                matches.push(json!({"file": rel, "line_number": end + 1, "line": "...", "is_context": true}));
            }
            count += 1;
            if count >= max {
                truncated = true;
                return false;
            }
        }
        true
    });
    json!({"pattern": pattern, "path": r.rel, "file_pattern": file_pattern, "matches": matches,
           "total_matches": count, "truncated": truncated, "error": null})
}

fn file_info(sb: &Sandbox, a: &Args) -> J {
    let path = util::s(a, "path", "");
    let r = match sb.resolve(&path, Access::Read) {
        Ok(r) => r,
        Err(e) => {
            return json!({"path": path, "absolute_path": "", "type": "unknown", "size_bytes": null, "modified": "", "error": e})
        }
    };
    let Ok(meta) = std::fs::metadata(&r.path) else {
        return json!({"path": path, "absolute_path": show(&r.path), "type": "unknown", "size_bytes": null, "modified": "",
                      "error": format!("'{}' does not exist.", show(&r.path))});
    };
    let modified = meta
        .modified()
        .ok()
        .map(|t| chrono::DateTime::<chrono::Local>::from(t).format("%Y-%m-%d %H:%M:%S").to_string())
        .unwrap_or_default();
    json!({"path": r.rel, "absolute_path": show(&r.path), "type": if meta.is_dir() { "directory" } else { "file" },
           "size_bytes": if meta.is_file() { Some(meta.len()) } else { None }, "modified": modified, "error": null})
}

// ── write tools ──────────────────────────────────────────────────────────

async fn write_file(sb: &Sandbox, a: &Args) -> String {
    let content = util::s(a, "content", "");
    let r = match checked(sb, &util::s(a, "path", ""), Access::Write) {
        Ok(r) => r,
        Err(e) => return e,
    };
    if let Some(e) = too_big(sb, &content) {
        return e;
    }
    let expected = util::s(a, "expected_sha256", "").trim().to_lowercase();
    let _g = PathLocks::global().write(&[&r.path]).await;
    if !expected.is_empty() {
        let actual = match digest(sb, &r) {
            Ok(d) => d,
            Err(e) => return format!("Error writing '{}': {e}", show(&r.path)),
        };
        if actual != expected {
            let found = if actual == ABSENT {
                "the file does not exist".to_string()
            } else if expected == ABSENT {
                format!("it already exists (sha256 {actual})")
            } else {
                format!("it is now sha256 {actual}")
            };
            return format!(
                "Error: '{}' does not match the precondition -- {found}. Someone else changed it since you read it. Read it again and re-apply your change on top of what is there now.",
                r.rel
            );
        }
    }
    match sb.write_atomic(&r, content.as_bytes()) {
        Ok(()) => format!("Successfully wrote {} bytes to '{}'.", content.chars().count(), r.rel),
        Err(e) => format!("Error writing '{}': {e}", show(&r.path)),
    }
}

async fn append_file(sb: &Sandbox, a: &Args) -> String {
    let content = util::s(a, "content", "");
    let r = match checked(sb, &util::s(a, "path", ""), Access::Write) {
        Ok(r) => r,
        Err(e) => return e,
    };
    if !r.path.exists() {
        return format!("Error: '{}' does not exist. Use write_file to create it first.", show(&r.path));
    }
    if let Some(e) = too_big(sb, &content) {
        return e;
    }
    let _g = PathLocks::global().write(&[&r.path]).await;
    match sb.append(&r, content.as_bytes()) {
        Ok(()) => format!("Successfully appended {} bytes to '{}'.", content.chars().count(), r.rel),
        Err(e) => format!("Error appending to '{}': {e}", show(&r.path)),
    }
}

async fn create_directory(sb: &Sandbox, a: &Args) -> String {
    let r = match sb.resolve(&util::s(a, "path", ""), Access::Write) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let _g = PathLocks::global().write(&[&r.path]).await;
    if !r.path.exists() {
        // The parents, each checked, then the directory itself.
        let marker = Resolved { path: r.path.join(".silk-mkdir"), mode: r.mode, rel: r.rel.clone() };
        if let Err(e) = sb.ensure_parent(&marker) {
            return format!("Error creating directory '{}': {e}", show(&r.path));
        }
    }
    if r.path.is_dir() {
        if let Err(e) = sb.verify_dir(&r) {
            return e;
        }
        format!("Successfully created directory '{}'.", r.rel)
    } else {
        format!("Error: '{}' exists but is not a directory.", r.rel)
    }
}

fn find_all(text: &str, pat: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut start = 0;
    while let Some(i) = text[start..].find(pat) {
        out.push(start + i);
        // Overlapping: step one character, not past the match.
        start += i + text[start + i..].chars().next().map_or(1, char::len_utf8);
        if start > text.len() {
            break;
        }
    }
    out
}

fn normalize(s: &str) -> String {
    s.replace("\r\n", "\n").replace('\r', "\n")
}

/// Read a checked file as strict UTF-8 under its lock.
fn read_text(sb: &Sandbox, r: &Resolved) -> Result<String, String> {
    let bytes =
        read_all(sb, r, VIEW_MAX_BYTES).map_err(|e| format!("Error reading '{}': {e}", show(&r.path)))?;
    String::from_utf8(bytes).map_err(|_| format!("'{}' is not valid UTF-8 text and cannot be edited.", r.rel))
}

async fn edit_file(sb: &Sandbox, a: &Args) -> J {
    let path = util::s(a, "path", "");
    let reply = |p: &str,
                 found: usize,
                 replaced: bool,
                 n: usize,
                 err: Option<String>,
                 lines: Vec<usize>,
                 preview: &str| {
        json!({"path": p, "matches_found": found, "replaced": replaced, "replacements": n, "error": err,
               "match_lines": lines, "preview": preview})
    };
    let r = match checked(sb, &path, Access::Write) {
        Ok(r) => r,
        Err(e) => return reply(&path, 0, false, 0, Some(e), vec![], ""),
    };
    if !r.path.is_file() {
        let p = if r.path.exists() { r.rel.clone() } else { path.clone() };
        return reply(
            &p,
            0,
            false,
            0,
            Some(format!("'{}' is not a file or does not exist.", show(&r.path))),
            vec![],
            "",
        );
    }
    let _g = PathLocks::global().write(&[&r.path]).await;
    let raw = match read_text(sb, &r) {
        Ok(t) => t,
        Err(e) => return reply(&r.rel, 0, false, 0, Some(e), vec![], ""),
    };
    let old = util::s(a, "old_str", "");
    if old.is_empty() {
        return reply(
            &r.rel,
            raw.chars().count() + 1,
            false,
            0,
            Some("old_str is empty — would match at every position.".into()),
            vec![],
            "",
        );
    }
    let crlf = raw.contains("\r\n");
    let content = normalize(&raw);
    let old = normalize(&old);
    let new = util::s(a, "new_str", "");
    let matches = find_all(&content, &old);
    if matches.is_empty() {
        let preview: Vec<&str> = content.split('\n').take(5).collect();
        return reply(
            &r.rel,
            0,
            false,
            0,
            Some("old_str not found. The text to replace must match exactly (including whitespace and indentation).".into()),
            vec![],
            &preview.join("\n"),
        );
    }
    let replace_all = util::b(a, "replace_all", false);
    if matches.len() > 1 && !replace_all {
        let lines: Vec<usize> =
            matches.iter().take(20).map(|&i| content[..i].matches('\n').count() + 1).collect();
        return reply(
            &r.rel,
            matches.len(),
            false,
            0,
            Some(format!(
                "old_str matches {} times — replacement would be ambiguous. Provide more surrounding context so old_str matches once, or set replace_all=true.",
                matches.len()
            )),
            lines,
            "",
        );
    }
    let (mut updated, n) = if replace_all {
        (content.replace(&old, &new), matches.len())
    } else {
        let s = matches[0];
        (format!("{}{}{}", &content[..s], new, &content[s + old.len()..]), 1)
    };
    if crlf {
        updated = normalize(&updated).replace('\n', "\r\n");
    }
    if let Some(e) = too_big(sb, &updated) {
        return reply(&r.rel, matches.len(), false, 0, Some(e), vec![], "");
    }
    match sb.write_atomic(&r, updated.as_bytes()) {
        Ok(()) => reply(&r.rel, matches.len(), true, n, None, vec![], ""),
        Err(e) => reply(
            &r.rel,
            matches.len(),
            false,
            0,
            Some(format!("Error writing '{}': {e}", show(&r.path))),
            vec![],
            "",
        ),
    }
}

async fn insert_text(sb: &Sandbox, a: &Args) -> J {
    let path = util::s(a, "path", "");
    let after = util::i(a, "after_line", 0).max(0);
    let reply = |p: &str, ok: bool, n: usize, err: Option<String>| json!({"path": p, "inserted": ok, "after_line": after, "lines_inserted": n, "error": err});
    let r = match checked(sb, &path, Access::Write) {
        Ok(r) => r,
        Err(e) => return reply(&path, false, 0, Some(e)),
    };
    if !r.path.is_file() {
        let p = if r.path.exists() { r.rel.clone() } else { path.clone() };
        return reply(
            &p,
            false,
            0,
            Some(format!(
                "'{}' is not a file or does not exist. Use write_file to create it first.",
                show(&r.path)
            )),
        );
    }
    let _g = PathLocks::global().write(&[&r.path]).await;
    let original = match read_text(sb, &r) {
        Ok(t) => t,
        Err(e) => return reply(&r.rel, false, 0, Some(e)),
    };
    let mut lines: Vec<String> = original.split_inclusive('\n').map(str::to_string).collect();
    let total = lines.len() as i64;
    if after > total {
        return reply(
            &r.rel,
            false,
            0,
            Some(format!("after_line {after} is beyond end of file ({total} lines).")),
        );
    }
    let text = util::s(a, "text", "");
    let block = if text.ends_with('\n') { text } else { format!("{text}\n") };
    let at = after as usize;
    if at > 0 && !lines[at - 1].ends_with('\n') {
        lines[at - 1].push('\n');
    }
    let updated = format!("{}{}{}", lines[..at].concat(), block, lines[at..].concat());
    if let Some(e) = too_big(sb, &updated) {
        return reply(&r.rel, false, 0, Some(e));
    }
    match sb.write_atomic(&r, updated.as_bytes()) {
        Ok(()) => reply(&r.rel, true, split_lines(&block).len(), None),
        Err(e) => reply(&r.rel, false, 0, Some(format!("Error writing '{}': {e}", show(&r.path)))),
    }
}

// ── manipulation tools ───────────────────────────────────────────────────

fn copy_one(sb: &Sandbox, src: &Resolved, dst: &Resolved) -> Result<(), String> {
    let mut from = sb.open_read(src)?;
    let mut to = sb.open_write(dst)?;
    std::io::copy(&mut from, &mut to).map_err(|e| e.to_string())?;
    to.flush().map_err(|e| e.to_string())
}

fn copy_tree(sb: &Sandbox, src: &Path, dst: &Path) -> Result<(), String> {
    let d = sb.resolve(&dst.to_string_lossy(), Access::Write)?;
    if !d.path.exists() {
        std::fs::create_dir(&d.path).map_err(|e| e.to_string())?;
    }
    sb.verify_dir(&d)?;
    for e in children(sb, src, false) {
        if e.is_link {
            continue;
        }
        let target = dst.join(&e.name);
        if e.is_dir {
            copy_tree(sb, &e.path, &target)?;
        } else {
            let s = sb.resolve(&e.path.to_string_lossy(), Access::Read)?;
            let t = checked(sb, &target.to_string_lossy(), Access::Write)?;
            copy_one(sb, &s, &t)?;
        }
    }
    Ok(())
}

async fn copy_file(sb: &Sandbox, a: &Args) -> String {
    let (src, dst) = match (
        sb.resolve(&util::s(a, "source", ""), Access::Read),
        checked(sb, &util::s(a, "destination", ""), Access::Write),
    ) {
        (Ok(s), Ok(d)) => (s, d),
        (Err(e), _) | (_, Err(e)) => return e,
    };
    if !src.path.exists() {
        return format!("Error: Source '{}' does not exist.", show(&src.path));
    }
    let _g = PathLocks::global().write(&[&src.path, &dst.path]).await;
    let mut to = dst.clone();
    let done = if src.path.is_dir() {
        if to.path.exists() {
            to.path = to.path.join(src.path.file_name().unwrap_or_default());
            to.rel = sb.rel(&to.path);
        }
        if to.path.exists() {
            Err(format!("[Errno 17] File exists: '{}'", show(&to.path)))
        } else {
            copy_tree(sb, &src.path, &to.path)
        }
    } else {
        copy_one(sb, &src, &to)
    };
    match done {
        Ok(()) => format!("Successfully copied '{}' to '{}'.", src.rel, to.rel),
        Err(e) => format!("Error copying '{}' to '{}': {e}", show(&src.path), show(&to.path)),
    }
}

async fn move_file(sb: &Sandbox, a: &Args) -> String {
    let (src, dst) = match (
        sb.resolve(&util::s(a, "source", ""), Access::Write),
        checked(sb, &util::s(a, "destination", ""), Access::Write),
    ) {
        (Ok(s), Ok(d)) => (s, d),
        (Err(e), _) | (_, Err(e)) => return e,
    };
    let Ok(meta) = std::fs::symlink_metadata(&src.path) else {
        return format!("Error: Source '{}' does not exist.", show(&src.path));
    };
    if meta.is_dir() && (!sb.subtree_writable(&src.path) || !sb.subtree_writable(&dst.path)) {
        return format!(
            "Error: '{}' contains paths with a narrower grant; move what may be moved one by one.",
            src.rel
        );
    }
    let _g = PathLocks::global().write(&[&src.path, &dst.path]).await;
    if dst.path.exists() {
        return format!("Error: Destination '{}' already exists.", show(&dst.path));
    }
    let done = (|| {
        if meta.is_dir() {
            sb.verify_dir(&src)?;
        } else {
            drop(sb.open_read(&src)?);
        }
        let marker = Resolved { path: dst.path.clone(), mode: dst.mode, rel: dst.rel.clone() };
        sb.ensure_parent(&marker)?;
        std::fs::rename(&src.path, &dst.path).map_err(|e| e.to_string())
    })();
    match done {
        Ok(()) => format!("Successfully moved '{}' to '{}'.", src.rel, dst.rel),
        Err(e) => format!("Error moving '{}' to '{}': {e}", show(&src.path), show(&dst.path)),
    }
}

async fn delete_file(sb: &Sandbox, a: &Args) -> String {
    let r = match sb.resolve(&util::s(a, "path", ""), Access::Delete) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let Ok(meta) = std::fs::symlink_metadata(&r.path) else {
        return format!("Error: '{}' does not exist.", show(&r.path));
    };
    let _g = PathLocks::global().write(&[&r.path]).await;
    let done = if meta.is_dir() {
        if !sb.subtree_writable(&r.path) {
            Err("it contains paths with a narrower grant".to_string())
        } else {
            sb.verify_dir(&r).and_then(|()| {
                if util::b(a, "recursive", false) {
                    std::fs::remove_dir_all(&r.path).map_err(|e| e.to_string())
                } else {
                    std::fs::remove_dir(&r.path).map_err(|e| e.to_string())
                }
            })
        }
    } else {
        sb.open_read(&r).and_then(|f| {
            drop(f);
            std::fs::remove_file(&r.path).map_err(|e| e.to_string())
        })
    };
    match done {
        Ok(()) => format!("Successfully deleted '{}'.", r.rel),
        Err(e) => format!("Error deleting '{}': {e}", show(&r.path)),
    }
}

fn diff_files(sb: &Sandbox, a: &Args) -> String {
    let (ra, rb) = match (
        checked(sb, &util::s(a, "file_a", ""), Access::Read),
        checked(sb, &util::s(a, "file_b", ""), Access::Read),
    ) {
        (Ok(x), Ok(y)) => (x, y),
        (Err(e), _) | (_, Err(e)) => return e,
    };
    for r in [&ra, &rb] {
        if !r.path.is_file() {
            return format!("Error: '{}' is not a file or does not exist.", show(&r.path));
        }
    }
    let (ta, tb) = match (read_all(sb, &ra, VIEW_MAX_BYTES), read_all(sb, &rb, VIEW_MAX_BYTES)) {
        (Ok(x), Ok(y)) => {
            (String::from_utf8_lossy(&x).into_owned(), String::from_utf8_lossy(&y).into_owned())
        }
        (Err(e), _) | (_, Err(e)) => return format!("Error reading files: {e}"),
    };
    let max = util::i(a, "max_lines", 200).max(1) as usize;
    let diff = similar::TextDiff::from_lines(&ta, &tb);
    let text = diff.unified_diff().context_radius(3).header(&ra.rel, &rb.rel).to_string();
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    if lines.is_empty() {
        return format!("Files '{}' and '{}' are identical.", ra.rel, rb.rel);
    }
    if lines.len() > max {
        lines.truncate(max);
        lines.push(format!("[Diff truncated at {max} lines]"));
    }
    lines.join("\n")
}

// ── registration ─────────────────────────────────────────────────────────

fn p_path(desc: &str) -> J {
    string(desc)
}

/// The sixteen file tools over *sb*.
pub fn file_tools(sb: Arc<Sandbox>) -> Vec<Arc<dyn Tool>> {
    let mut tools: Vec<Arc<dyn Tool>> = Vec::new();
    macro_rules! sync_json {
        ($name:expr, $desc:expr, $schema:expr, $f:ident) => {{
            let sb = sb.clone();
            tools.push(
                FnTool::new($name, $desc, $schema, move |a: Args, _| {
                    let sb = sb.clone();
                    async move { util::out($f(&sb, &a)) }
                })
                .arc(),
            );
        }};
    }
    macro_rules! write {
        ($name:expr, $desc:expr, $schema:expr, $f:ident, json) => {{
            let sb = sb.clone();
            tools.push(
                FnTool::new($name, $desc, $schema, move |a: Args, _| {
                    let sb = sb.clone();
                    async move { util::out($f(&sb, &a).await) }
                })
                .floor(Floor::Mutating)
                .arc(),
            );
        }};
        ($name:expr, $desc:expr, $schema:expr, $f:ident, text) => {{
            let sb = sb.clone();
            tools.push(
                FnTool::new($name, $desc, $schema, move |a: Args, _| {
                    let sb = sb.clone();
                    async move { Ok($f(&sb, &a).await) }
                })
                .floor(Floor::Mutating)
                .arc(),
            );
        }};
    }

    sync_json!(
        "read_file",
        "Read the raw contents of a file. Supports byte offset and size limits. Returns structured JSON.",
        object(
            &[
                ("path", p_path("Path to the file (relative to sandbox root).")),
                (
                    "max_bytes",
                    integer("Maximum bytes to read. Capped by sandbox policy.", 512_000, Some(1), None)
                ),
                ("offset", integer("Byte offset to start reading from.", 0, Some(0), None)),
            ],
            &["path"]
        ),
        read_file
    );
    sync_json!(
        "view_file",
        "View a file with line numbers, optionally a [start_line, end_line] range. Use this before edit_file so you can copy exact text. Returns structured JSON.",
        object(&[
            ("path", p_path("Path to the file (relative to sandbox root).")),
            ("start_line", integer("1-based line number to start viewing from.", 1, Some(1), None)),
            ("end_line", json!({"type": ["integer", "null"], "description": "1-based inclusive line to stop at. None = to end of file (capped by max_lines)."})),
            ("max_lines", integer("Maximum number of lines to return.", 400, Some(1), Some(5000))),
        ], &["path"]),
        view_file
    );
    sync_json!(
        "list_directory",
        "List files and directories. Supports glob filtering and optional recursion. Returns structured JSON.",
        object(&[
            ("path", json!({"type": "string", "default": ".", "description": "Directory to list (relative to sandbox root)."})),
            ("recursive", boolean("Recurse into subdirectories.", false)),
            ("depth", integer("Maximum recursion depth (ignored if recursive=False).", 3, Some(1), Some(10))),
            ("pattern", json!({"type": "string", "default": "*", "description": "Glob pattern to filter entries (e.g. '*.py', 'test_*')."})),
        ], &[]),
        list_directory
    );
    {
        let sb = sb.clone();
        tools.push(FnTool::new(
            "directory_tree",
            "Render a directory as a compact ASCII tree (├──/└── connectors). Returns a plain text tree. Honours the sandbox read policy: files or subtrees you cannot read are omitted entirely.",
            object(&[
                ("path", json!({"type": "string", "default": ".", "description": "Directory to render (relative to sandbox root)."})),
                ("depth", integer("Maximum tree depth.", 3, Some(1), Some(12))),
                ("pattern", json!({"type": "string", "default": "*", "description": "Glob pattern applied to file names (directories are always shown)."})),
                ("show_files", boolean("Include files; set False for a directories-only tree.", true)),
                ("max_entries", integer("Cap on rendered entries; the tree is truncated past this.", 500, Some(1), Some(5000))),
            ], &[]),
            move |a: Args, _| {
                let sb = sb.clone();
                async move { Ok(directory_tree(&sb, &a)) }
            },
        ).arc());
    }
    sync_json!(
        "find_files",
        "Search for files matching a glob pattern recursively. Returns structured JSON.",
        object(
            &[
                (
                    "pattern",
                    json!({"type": "string", "default": "*.py", "description": "Glob pattern to match against file names (e.g. '*.txt', 'test_*')."})
                ),
                (
                    "path",
                    json!({"type": "string", "default": ".", "description": "Directory to search (relative to sandbox root)."})
                ),
                ("max_results", integer("Maximum number of results to return.", 200, Some(1), None)),
            ],
            &[]
        ),
        find_files
    );
    sync_json!(
        "search_files",
        "Search file contents with a regex pattern. Returns structured JSON with matches, file paths, and line numbers.",
        object(&[
            ("pattern", string("Regular expression pattern to search for.")),
            ("path", json!({"type": "string", "default": ".", "description": "Directory to search (relative to sandbox root)."})),
            ("file_pattern", json!({"type": "string", "default": "*", "description": "Glob pattern to select which files to search (e.g. '*.py')."})),
            ("context_lines", integer("Number of context lines before/after each match.", 0, Some(0), Some(10))),
            ("max_results", integer("Maximum number of matching lines to return.", 100, Some(1), None)),
            ("ignore_case", boolean("Case-insensitive search.", false)),
        ], &["pattern"]),
        search_files
    );
    sync_json!(
        "file_info",
        "Get metadata about a file or directory (size, type, modification time). Returns structured JSON.",
        object(&[("path", p_path("Path to the file or directory (relative to sandbox root)."))], &["path"]),
        file_info
    );
    write!(
        "write_file",
        "Write content to a file (atomic). Creates parent directories automatically. Overwrites existing files.",
        object(&[
            ("path", p_path("Path to write to (relative to sandbox root). Parent directories are created automatically.")),
            ("content", string("Content to write to the file.")),
            ("expected_sha256", json!({"type": "string", "default": "", "description": "Optional precondition: only write if the file's current SHA-256 is exactly this. Use 'absent' to require that the file does not exist yet. Leave empty for a blind overwrite."})),
        ], &["path", "content"]),
        write_file, text
    );
    write!(
        "append_file",
        "Append content to an existing file. The file must already exist.",
        object(
            &[
                ("path", p_path("Path of the file to append to (relative to sandbox root).")),
                ("content", string("Content to append to the end of the file.")),
            ],
            &["path", "content"]
        ),
        append_file,
        text
    );
    write!(
        "create_directory",
        "Create a directory (and any missing parent directories).",
        object(&[("path", p_path("Path of the directory to create (relative to sandbox root). Parent directories are created automatically."))], &["path"]),
        create_directory, text
    );
    write!(
        "edit_file",
        "Replace an exact text match in a file (atomic). old_str must match exactly once — include enough surrounding context to disambiguate — unless replace_all is set. Returns structured JSON with match count, replacement status, and error details.",
        object(&[
            ("path", p_path("Path to the file to edit (relative to sandbox root).")),
            ("old_str", json!({"type": "string", "minLength": 1, "description": "Exact text to find and replace. Must match a unique, non-overlapping region of the file unless replace_all is true. Include enough surrounding context (indentation, neighbouring lines) to disambiguate — a bare keyword or short phrase will likely match multiple times."})),
            ("new_str", string("Replacement text that will replace the matched old_str.")),
            ("replace_all", boolean("If true, replace every occurrence of old_str instead of erroring on multiple matches.", false)),
        ], &["path", "old_str", "new_str"]),
        edit_file, json
    );
    write!(
        "insert_text",
        "Insert text after a given 1-based line number (atomic). Use after_line=0 to insert at the start of the file. The file must already exist. Returns structured JSON.",
        object(&[
            ("path", p_path("Path to the file to insert into (relative to sandbox root). Must already exist.")),
            ("after_line", json!({"type": "integer", "minimum": 0, "description": "Insert the text AFTER this 1-based line number. Use 0 to insert at the very beginning of the file."})),
            ("text", string("Text to insert. A trailing newline is added if missing.")),
        ], &["path", "after_line", "text"]),
        insert_text, json
    );
    write!(
        "copy_file",
        "Copy a file or directory to a new location within the sandbox.",
        object(
            &[
                ("source", p_path("Source file or directory (relative to sandbox root).")),
                ("destination", p_path("Destination path (relative to sandbox root).")),
            ],
            &["source", "destination"]
        ),
        copy_file,
        text
    );
    write!(
        "move_file",
        "Move or rename a file or directory within the sandbox.",
        object(
            &[
                ("source", p_path("Source file or directory to move (relative to sandbox root).")),
                ("destination", p_path("Destination path (relative to sandbox root).")),
            ],
            &["source", "destination"]
        ),
        move_file,
        text
    );
    write!(
        "delete_file",
        "Delete a file or directory. Directories require recursive=True. Delete is disabled by default in sandbox policy.",
        object(&[
            ("path", p_path("File or directory to delete (relative to sandbox root).")),
            ("recursive", boolean("If True, delete directories recursively. Only applies to directories.", false)),
        ], &["path"]),
        delete_file, text
    );
    {
        let sb = sb.clone();
        tools.push(
            FnTool::new(
                "diff_files",
                "Show a unified diff between two text files.",
                object(
                    &[
                        ("file_a", p_path("First file (relative to sandbox root).")),
                        ("file_b", p_path("Second file (relative to sandbox root).")),
                        ("max_lines", integer("Maximum diff lines to return.", 200, Some(1), None)),
                    ],
                    &["file_a", "file_b"],
                ),
                move |a: Args, _| {
                    let sb = sb.clone();
                    async move { Ok(diff_files(&sb, &a)) }
                },
            )
            .arc(),
        );
    }
    tools
}
