// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Pins: a human approval frozen to the bytes it was given (D53, D64;
//! Python `suite_pins.py`, same file and format).
//!
//! The store lives at `~/.weave/silk/suite_pins.json` as
//! `{"version": 1, "pins": [{name, path, digests, pinned_at, pinned_by,
//! note}]}`. Python pins suites (directories); the Rust ToolLoader pins
//! WASM components (single files) in the same store, keyed by name. A
//! single file's digest map has one entry, its file name.
//!
//! Reads are total and fail closed: every way the file can be unusable
//! answers *not pinned*, which means asking a person. The agent never
//! pins: [`PinStore::pin`] is the approval surface's call.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const FORMAT_VERSION: u32 = 1;
pub const PIN_FILE: &str = "suite_pins.json";
/// What is digested in a pinned directory. `.wasm` is the Rust loader's
/// addition; Python ignores files it does not import.
pub const PINNED_SUFFIXES: [&str; 8] = [".py", ".pyi", ".pth", ".pyd", ".so", ".dll", ".json", ".wasm"];
pub const MAX_PINNED_FILES: usize = 400;

/// What a load should do about a pinned name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinStatus {
    Ok,
    Changed,
    Missing,
    Quarantined,
    Unpinned,
}

impl PinStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            PinStatus::Ok => "ok",
            PinStatus::Changed => "changed",
            PinStatus::Missing => "missing",
            PinStatus::Quarantined => "quarantined",
            PinStatus::Unpinned => "unpinned",
        }
    }
}

/// One approval.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pin {
    pub name: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub digests: BTreeMap<String, String>,
    #[serde(default)]
    pub pinned_at: f64,
    #[serde(default)]
    pub pinned_by: String,
    #[serde(default)]
    pub note: String,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 of one file, or `None` if it cannot be read.
pub fn digest_file(path: &Path) -> Option<String> {
    let mut f = std::fs::File::open(path).ok()?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 65536];
    loop {
        let n = f.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Some(hex(&h.finalize()))
}

/// SHA-256 of bytes in hand.
pub fn digest_bytes(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn walk(dir: &Path, root: &Path, out: &mut BTreeMap<String, String>) -> Result<(), ()> {
    let mut items: Vec<PathBuf> =
        std::fs::read_dir(dir).map_err(|_| ())?.filter_map(|e| e.ok().map(|e| e.path())).collect();
    items.sort();
    for item in items {
        let meta = std::fs::symlink_metadata(&item).map_err(|_| ())?;
        if meta.is_dir() {
            if item.file_name().is_some_and(|n| n == "__pycache__") {
                continue;
            }
            walk(&item, root, out)?;
            continue;
        }
        let name = item.to_string_lossy().to_lowercase();
        if !PINNED_SUFFIXES.iter().any(|s| name.ends_with(s)) {
            continue;
        }
        if out.len() >= MAX_PINNED_FILES {
            return Err(());
        }
        let stamp = digest_file(&item).ok_or(())?;
        let rel = item.strip_prefix(root).map_err(|_| ())?.to_string_lossy().replace('\\', "/");
        out.insert(rel, stamp);
    }
    Ok(())
}

/// Every pinned file under *path* (a directory), or the one file *path*
/// is. Empty for anything unreadable or too large; an empty map never
/// matches, so what cannot be described is asked about.
pub fn digest_tree(path: &Path) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    if path.is_file() {
        if let (Some(name), Some(d)) = (path.file_name(), digest_file(path)) {
            out.insert(name.to_string_lossy().into_owned(), d);
        }
        return out;
    }
    if !path.is_dir() || walk(path, path, &mut out).is_err() {
        return BTreeMap::new();
    }
    out
}

/// `~/.weave/silk`, where the grant files live.
pub fn default_dir() -> Option<PathBuf> {
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
        .or_else(|| std::env::var_os("HOME"))?;
    Some(PathBuf::from(home).join(".weave").join("silk"))
}

/// The pin file, read fresh for every question.
#[derive(Clone, Debug)]
pub struct PinStore {
    pub path: PathBuf,
}

#[derive(Serialize, Deserialize)]
struct Document {
    #[serde(default)]
    version: u32,
    #[serde(default)]
    pins: Vec<serde_json::Value>,
}

impl PinStore {
    /// The store in *dir* (the default directory, normally).
    pub fn in_dir(dir: &Path) -> Self {
        PinStore { path: dir.join(PIN_FILE) }
    }

    /// The store at `~/.weave/silk`, if there is a home directory.
    pub fn default_store() -> Option<Self> {
        default_dir().map(|d| Self::in_dir(&d))
    }

    /// Every readable pin. Unreadable rows are skipped; an unreadable file
    /// is no pins at all.
    pub fn all(&self) -> Vec<Pin> {
        let Ok(text) = std::fs::read_to_string(&self.path) else { return vec![] };
        let Ok(doc) = serde_json::from_str::<Document>(&text) else { return vec![] };
        let mut pins: Vec<Pin> =
            doc.pins.into_iter().filter_map(|r| serde_json::from_value(r).ok()).collect();
        pins.sort_by(|a, b| b.pinned_at.total_cmp(&a.pinned_at).then_with(|| a.name.cmp(&b.name)));
        pins
    }

    pub fn get(&self, name: &str) -> Option<Pin> {
        self.all().into_iter().find(|p| p.name == name)
    }

    /// Keep rows this code cannot read (Python's, a newer format's) when
    /// rewriting: only the named row changes.
    fn rewrite(&self, name: &str, replacement: Option<&Pin>) -> Result<bool, String> {
        let mut rows: Vec<serde_json::Value> = std::fs::read_to_string(&self.path)
            .ok()
            .and_then(|t| serde_json::from_str::<Document>(&t).ok())
            .map(|d| d.pins)
            .unwrap_or_default();
        let before = rows.len();
        rows.retain(|r| r.get("name").and_then(|n| n.as_str()) != Some(name));
        let had = rows.len() != before;
        if let Some(p) = replacement {
            rows.push(serde_json::to_value(p).map_err(|e| e.to_string())?);
        }
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("cannot make '{}': {e}", dir.display()))?;
        }
        let doc = Document { version: FORMAT_VERSION, pins: rows };
        let text = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
        let tmp = self.path.with_extension("json.tmp");
        std::fs::write(&tmp, text).map_err(|e| format!("cannot write the pin file: {e}"))?;
        std::fs::rename(&tmp, &self.path).map_err(|e| format!("cannot write the pin file: {e}"))?;
        Ok(had)
    }

    /// Record a person's approval of the bytes now at *path*. `None` when
    /// nothing could be digested there.
    pub fn pin(&self, name: &str, path: &Path, pinned_by: &str, note: &str) -> Result<Option<Pin>, String> {
        let digests = digest_tree(path);
        if digests.is_empty() {
            return Ok(None);
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64());
        let pin = Pin {
            name: name.into(),
            path: path.to_string_lossy().into_owned(),
            digests,
            pinned_at: now,
            pinned_by: pinned_by.into(),
            note: note.into(),
        };
        self.rewrite(name, Some(&pin))?;
        Ok(Some(pin))
    }

    /// Withdraw an approval. Whether there was one.
    pub fn unpin(&self, name: &str) -> Result<bool, String> {
        if self.get(name).is_none() {
            return Ok(false);
        }
        self.rewrite(name, None)
    }

    /// What a load should do about *name* at *path* (the pinned path when
    /// `None`).
    pub fn status(&self, name: &str, path: Option<&Path>, quarantine: &[&str]) -> PinStatus {
        if quarantine.contains(&name) {
            return PinStatus::Quarantined;
        }
        let Some(pin) = self.get(name) else { return PinStatus::Unpinned };
        let where_ = path.map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from(&pin.path));
        if !where_.exists() {
            return PinStatus::Missing;
        }
        let now = digest_tree(&where_);
        if now.is_empty() {
            return PinStatus::Missing;
        }
        if now == pin.digests {
            PinStatus::Ok
        } else {
            PinStatus::Changed
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pin_matches_only_the_bytes_it_was_given() {
        let dir = tempfile::tempdir().unwrap();
        let store = PinStore::in_dir(&dir.path().join("grants"));
        let wasm = dir.path().join("tool.wasm");
        std::fs::write(&wasm, b"\0asm one").unwrap();
        assert_eq!(store.status("tool", Some(&wasm), &[]), PinStatus::Unpinned);
        store.pin("tool", &wasm, "tester", "").unwrap().unwrap();
        assert_eq!(store.status("tool", Some(&wasm), &[]), PinStatus::Ok);
        assert_eq!(store.status("tool", Some(&wasm), &["tool"]), PinStatus::Quarantined);
        std::fs::write(&wasm, b"\0asm two").unwrap();
        assert_eq!(store.status("tool", Some(&wasm), &[]), PinStatus::Changed);
        std::fs::remove_file(&wasm).unwrap();
        assert_eq!(store.status("tool", Some(&wasm), &[]), PinStatus::Missing);
        assert!(store.unpin("tool").unwrap());
        assert_eq!(store.status("tool", None, &[]), PinStatus::Unpinned);
    }

    #[test]
    fn a_broken_file_pins_nothing_and_foreign_rows_survive() {
        let dir = tempfile::tempdir().unwrap();
        let store = PinStore::in_dir(dir.path());
        std::fs::write(&store.path, "{not json").unwrap();
        assert!(store.all().is_empty());
        std::fs::write(
            &store.path,
            r#"{"version":1,"pins":[{"name":"py","digests":{"a.py":"x"}},{"bad":1}]}"#,
        )
        .unwrap();
        let wasm = dir.path().join("t.wasm");
        std::fs::write(&wasm, b"x").unwrap();
        store.pin("t", &wasm, "", "").unwrap();
        let text = std::fs::read_to_string(&store.path).unwrap();
        assert!(text.contains("\"py\"") && text.contains("\"bad\""), "{text}");
    }
}
