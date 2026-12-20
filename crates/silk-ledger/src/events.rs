// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The run's event log: shape and sizes, never text (Python
//! `event_sink.py`, D85).
//!
//! One JSONL file per run under `~/.weave/silk/runs/`, opened on the first
//! event so an agent that never runs leaves nothing behind. Every field
//! that can carry content is replaced by its size (`text` → `text_chars`),
//! and a tool's arguments by their keys. The newest `keep_runs` files are
//! kept, and a run stops recording at `max_lines` with one line saying so.
//!
//! A sink that cannot write disables itself and the run goes on: `write`
//! answers `false`, never an error.
//!
//! File names are `YYYYmmdd-HHMMSS-<run8>.jsonl` as Python's, in UTC where
//! Python uses local time; both sort by when they were made.

use std::fs::File;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value as J};

use crate::time;

pub const DEFAULT_KEEP_RUNS: usize = 50;
pub const DEFAULT_MAX_LINES: usize = 20_000;

/// The fields whose value is content, kept only as `<key>_chars`.
pub const REDACTED: [&str; 14] = [
    "delta",
    "cumulative_text",
    "text",
    "content",
    "result",
    "message",
    "answer",
    "response",
    "prompt",
    "system_prompt",
    "instructions",
    "summary",
    "note",
    "goal",
];

/// `~/.weave/silk/runs`.
pub fn default_dir() -> PathBuf {
    crate::cost::home().join(".weave").join("silk").join("runs")
}

/// How much text this was, without keeping any of it (Python's `_sizeof`:
/// characters of a string, else of its JSON).
fn size_of(v: &J) -> usize {
    match v {
        J::Null => 0,
        J::String(s) => s.chars().count(),
        other => serde_json::to_string(other).map(|s| s.chars().count()).unwrap_or(0),
    }
}

/// One wire event as the sink may keep it.
pub fn redact(wire: &Map<String, J>) -> Map<String, J> {
    let mut out = Map::new();
    for (k, v) in wire {
        if REDACTED.contains(&k.as_str()) {
            out.insert(format!("{k}_chars"), json!(size_of(v)));
        } else if k == "tool_args" {
            let mut keys: Vec<String> =
                v.as_object().map(|m| m.keys().cloned().collect()).unwrap_or_default();
            keys.sort();
            out.insert("tool_args_keys".into(), json!(keys));
            out.insert("tool_args_chars".into(), json!(size_of(v)));
        } else {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

pub struct RunSink {
    dir: PathBuf,
    keep_runs: usize,
    max_lines: usize,
    path: Option<PathBuf>,
    lines: usize,
    file: Option<File>,
    disabled: bool,
    truncated: bool,
}

impl Default for RunSink {
    fn default() -> Self {
        RunSink::new(default_dir())
    }
}

impl RunSink {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        RunSink {
            dir: dir.into(),
            keep_runs: DEFAULT_KEEP_RUNS,
            max_lines: DEFAULT_MAX_LINES,
            path: None,
            lines: 0,
            file: None,
            disabled: false,
            truncated: false,
        }
    }

    pub fn keep_runs(mut self, n: usize) -> Self {
        self.keep_runs = n.max(1);
        self
    }

    pub fn max_lines(mut self, n: usize) -> Self {
        self.max_lines = n.max(1);
        self
    }

    /// The run's file, once the first event opened it.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn lines(&self) -> usize {
        self.lines
    }

    pub fn is_disabled(&self) -> bool {
        self.disabled
    }

    fn open(&mut self, run_id: &str) -> bool {
        let stamp = time::timestamp_compact(&time::now_iso(), '-');
        let run: String = (if run_id.is_empty() { "run" } else { run_id }).chars().take(8).collect();
        let path = self.dir.join(format!("{stamp}-{run}.jsonl"));
        let opened = std::fs::create_dir_all(&self.dir).and_then(|()| {
            self.prune();
            std::fs::OpenOptions::new().create(true).append(true).open(&path)
        });
        match opened {
            Ok(f) => {
                self.file = Some(f);
                self.path = Some(path);
                true
            }
            Err(_) => {
                self.fail();
                false
            }
        }
    }

    /// Keep the newest `keep_runs` files, counting the one about to open.
    fn prune(&self) {
        let Ok(read) = std::fs::read_dir(&self.dir) else {
            return;
        };
        let mut files: Vec<PathBuf> = read
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
            .collect();
        files.sort();
        let excess = (files.len() + 1).saturating_sub(self.keep_runs);
        for stale in files.into_iter().take(excess) {
            let _ = std::fs::remove_file(stale);
        }
    }

    fn fail(&mut self) {
        self.disabled = true;
        self.close();
    }

    pub fn close(&mut self) {
        if let Some(mut f) = self.file.take() {
            let _ = f.flush();
        }
    }

    /// Append one event; whether it was written.
    pub fn write(&mut self, wire: &Map<String, J>) -> bool {
        if self.disabled || wire.is_empty() {
            return false;
        }
        let run_id = wire.get("run_id").and_then(J::as_str).unwrap_or("").to_string();
        if self.file.is_none() && !self.open(&run_id) {
            return false;
        }
        if self.lines >= self.max_lines {
            if !self.truncated {
                self.truncated = true;
                let J::Object(note) = json!({
                    "type": "sink_truncated", "ts": time::epoch_now(),
                    "run_id": run_id, "lines": self.lines,
                    "note": "cap reached; later events are not recorded",
                }) else {
                    unreachable!()
                };
                self.raw(&note);
            }
            return false;
        }
        if self.raw(&redact(wire)) {
            self.lines += 1;
            return true;
        }
        false
    }

    fn raw(&mut self, record: &Map<String, J>) -> bool {
        let Some(f) = self.file.as_mut() else {
            return false;
        };
        let line = serde_json::to_string(&J::Object(record.clone())).unwrap_or_default();
        match writeln!(f, "{line}").and_then(|()| f.flush()) {
            Ok(()) => true,
            Err(_) => {
                self.fail();
                false
            }
        }
    }
}

impl Drop for RunSink {
    fn drop(&mut self) {
        self.close();
    }
}
