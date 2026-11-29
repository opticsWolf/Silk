// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Large tool results to files, a preview in their place (Python
//! `spill.py`, D57, §22 q4).
//!
//! A result over the threshold is written to `<root>/.silk/spill/` and the
//! model gets its head, its tail, and the path to read for the rest. A
//! write that fails leaves the result whole: correct, merely large.
//!
//! Old files are swept when a run *attaches*, never when one ends: a run
//! that ended is exactly when its files are interesting (its history names
//! them, workers may still read them). Two bounds, age then total size,
//! oldest first, and only files matching the writer's own name pattern.
//!
//! Names and the sweep match Python's, so either side sweeps the other's.
//! (SILK_RUST_PLAN §7.5 sketched `.silk/spill/<run>/<call>.txt`; Python's
//! flat `.md` layout stays so mixed runs share one directory.)

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::SystemTime;

use regex::Regex;

use crate::store;

pub const SPILL_DIR: &str = ".silk/spill";
pub const DEFAULT_THRESHOLD: usize = 4000;
pub const DEFAULT_HEAD: usize = 800;
pub const DEFAULT_TAIL: usize = 400;
pub const RETAIN_DAYS: u64 = 14;
pub const RETAIN_BYTES: u64 = 256 * 1024 * 1024;

fn slug_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"[^A-Za-z0-9_.-]+").expect("static regex"))
}

fn spilled_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"^[0-9]{8}T[0-9]{6}-.+\.md$").expect("static regex"))
}

fn slug(text: &str, limit: usize) -> String {
    let s = slug_re().replace_all(text, "-");
    let s = s.trim_matches('-');
    let s = if s.is_empty() { "result" } else { s };
    s.chars().take(limit).collect()
}

/// Delete spill files no run can still be pointing at; returns what went.
/// Never fails: housekeeping must not stop a run.
pub fn sweep(
    root: &Path,
    subdir: &str,
    retain_days: u64,
    retain_bytes: u64,
    now: Option<SystemTime>,
) -> Vec<PathBuf> {
    let dir = root.join(subdir);
    let now = now.unwrap_or_else(SystemTime::now);
    let cutoff = now
        .checked_sub(std::time::Duration::from_secs(retain_days * 86_400))
        .unwrap_or(SystemTime::UNIX_EPOCH);
    let Ok(read) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut aged: Vec<(SystemTime, u64, PathBuf)> = read
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter(|e| spilled_re().is_match(&e.file_name().to_string_lossy()))
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            Some((m.modified().ok()?, m.len(), e.path()))
        })
        .collect();
    aged.sort();
    let mut removed = Vec::new();
    let mut kept = Vec::new();
    for (mtime, size, path) in aged {
        if mtime < cutoff && std::fs::remove_file(&path).is_ok() {
            removed.push(path);
            continue;
        }
        kept.push((size, path));
    }
    let mut total: u64 = kept.iter().map(|(s, _)| s).sum();
    for (size, path) in kept {
        if total <= retain_bytes {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            total -= size;
            removed.push(path);
        }
    }
    removed
}

/// Writes spilled text under one sandbox root, numbering as it goes, so two
/// spills in one batch cannot collide on a name.
pub struct SpillWriter {
    root: PathBuf,
    subdir: String,
    n: usize,
    written: Vec<PathBuf>,
}

impl SpillWriter {
    pub fn new(root: impl AsRef<Path>) -> Self {
        let root = root.as_ref();
        SpillWriter {
            root: std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf()),
            subdir: SPILL_DIR.into(),
            n: 0,
            written: Vec::new(),
        }
    }

    pub fn subdir(mut self, subdir: impl Into<String>) -> Self {
        self.subdir = subdir.into();
        self
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn written(&self) -> &[PathBuf] {
        &self.written
    }

    /// Sweep this writer's directory (call when the run attaches).
    pub fn sweep(&self, retain_days: u64, retain_bytes: u64) -> Vec<PathBuf> {
        sweep(&self.root, &self.subdir, retain_days, retain_bytes, None)
    }

    /// Write `text`; its path, or `None` if it could not be written.
    pub fn write(&mut self, text: &str, tool_name: &str, label: &str) -> Option<PathBuf> {
        self.n += 1;
        let stamp = store::timestamp_compact(&store::now_iso(), 'T');
        let mut name = format!("{stamp}-{}-{:02}", slug(tool_name, 40), self.n);
        if !label.is_empty() {
            name = format!("{name}-{}", slug(label, 40));
        }
        let path = self.root.join(&self.subdir).join(format!("{name}.md"));
        let dir = path.parent()?;
        std::fs::create_dir_all(dir).ok()?;
        std::fs::write(&path, text).ok()?;
        self.written.push(path.clone());
        Some(path)
    }

    /// The path as the model should see it: relative to the root, forward
    /// slashes.
    pub fn relative(&self, path: &Path) -> String {
        match path.strip_prefix(&self.root) {
            Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
            Err(_) => path.to_string_lossy().into_owned(),
        }
    }

    /// `text`, or its preview once it is spilled.
    pub fn spill(
        &mut self,
        text: &str,
        tool_name: &str,
        label: &str,
        threshold: usize,
        head: usize,
        tail: usize,
    ) -> String {
        if text.chars().count() <= threshold {
            return text.to_string();
        }
        match self.write(text, tool_name, label) {
            Some(path) => preview(text, &self.relative(&path), head, tail),
            None => text.to_string(),
        }
    }
}

/// Head, tail, and where the rest is, saying why there is a gap.
pub fn preview(text: &str, path_text: &str, head: usize, tail: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let kept_head: String = chars[..head.min(n)].iter().collect::<String>().trim_end().to_string();
    let kept_tail: String = if tail > 0 {
        chars[n.saturating_sub(tail)..].iter().collect::<String>().trim_start().to_string()
    } else {
        String::new()
    };
    let dropped = n as i64 - kept_head.chars().count() as i64 - kept_tail.chars().count() as i64;
    let marker = format!(
        "\n\n[... {dropped} characters omitted. The complete result was written to `{path_text}` \
         -- read that file if you need the part that is not shown here ...]\n\n"
    );
    format!("{kept_head}{marker}{kept_tail}").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slug_matches_python() {
        assert_eq!(slug("delegate parallel/1", 40), "delegate-parallel-1");
        assert_eq!(slug("!!!", 40), "result");
    }

    #[test]
    fn preview_counts_what_it_dropped() {
        let text = "a".repeat(100);
        let p = preview(&text, "x.md", 10, 5);
        assert!(p.starts_with("aaaaaaaaaa\n\n[... 85 characters omitted."));
        assert!(p.ends_with("...]\n\naaaaa"));
    }
}
