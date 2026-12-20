// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What the runs cost, kept across them (Python `cost_ledger.py`, D90).
//!
//! One append-only JSONL file (`~/.weave/silk/spend.jsonl`), one line per
//! run, no content of any kind. It writes only when money was spent, so a
//! person who never touches a paid endpoint never gets a file. A broken
//! ledger is a silent ledger: an I/O failure is reported as `false` and
//! never fails the run it is keeping books on.
//!
//! The file is Python's, line for line, so either side reads the other's
//! years of history. (SILK_RUST_PLAN §7.5 sketched `cost:` concepts in a
//! session database; the gate is reading what Python wrote, so the JSONL stays.)

use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value as J};

use crate::time;

pub const SCHEMA: u32 = 1;
pub const DEFAULT_MAX_LINES: usize = 50_000;

/// `~/.weave/silk/spend.jsonl`.
pub fn default_path() -> PathBuf {
    home().join(".weave").join("silk").join("spend.jsonl")
}

pub(crate) fn home() -> PathBuf {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// One model a run reached (`GraphEngine.spend_report`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Spend {
    pub model: String,
    pub backend: String,
    pub requests: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// `None`: this model is not priced.
    pub cost: Option<f64>,
}

/// Who ran, and how it ended.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunInfo<'a> {
    pub run_id: &'a str,
    pub session_id: &'a str,
    pub agent: &'a str,
    pub elapsed_s: f64,
    pub outcome: &'a str,
}

fn round8(x: f64) -> f64 {
    (x * 1e8).round() / 1e8
}

pub struct CostLedger {
    path: PathBuf,
    max_lines: usize,
}

impl Default for CostLedger {
    fn default() -> Self {
        CostLedger::at(default_path())
    }
}

impl CostLedger {
    pub fn at(path: impl Into<PathBuf>) -> Self {
        CostLedger { path: path.into(), max_lines: DEFAULT_MAX_LINES }
    }

    pub fn max_lines(mut self, n: usize) -> Self {
        self.max_lines = n.max(1);
        self
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Append one line for a finished run; whether it wrote. Nothing priced
    /// is nothing to record.
    pub fn record_run(&self, spend: &[Spend], run: &RunInfo<'_>) -> bool {
        let entries: Vec<&Spend> = spend.iter().filter(|e| e.requests > 0).collect();
        let priced: Vec<f64> = entries.iter().filter_map(|e| e.cost).collect();
        if priced.is_empty() {
            return false;
        }
        let total = round8(priced.iter().sum());
        let line = json!({
            "schema": SCHEMA,
            "ts": iso_offset(&time::now_iso()),
            "run_id": run.run_id,
            "session_id": run.session_id,
            "agent": run.agent,
            "elapsed_s": (run.elapsed_s * 1000.0).round() / 1000.0,
            "outcome": run.outcome,
            "cost": total,
            "currency": "USD",
            "models": entries.iter().map(|e| json!({
                "model": e.model, "backend": e.backend, "requests": e.requests,
                "input_tokens": e.input_tokens, "output_tokens": e.output_tokens,
                "cost": e.cost.map(round8),
            })).collect::<Vec<_>>(),
        });
        let written = (|| -> std::io::Result<()> {
            if let Some(dir) = self.path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&self.path)?;
            writeln!(f, "{}", serde_json::to_string(&line).unwrap_or_default())
        })();
        if written.is_err() {
            return false;
        }
        self.prune();
        true
    }

    /// Keep the newest `max_lines`, reading the file only once it could be
    /// over, and replacing it through a temporary file.
    fn prune(&self) {
        let Ok(meta) = std::fs::metadata(&self.path) else {
            return;
        };
        if meta.len() < (self.max_lines as u64) * 64 {
            return;
        }
        let Ok(text) = std::fs::read_to_string(&self.path) else {
            return;
        };
        let lines: Vec<&str> = text.lines().collect();
        if lines.len() <= self.max_lines {
            return;
        }
        let tmp = self.path.with_extension("jsonl.tmp");
        let kept = lines[lines.len() - self.max_lines..].join("\n") + "\n";
        if std::fs::write(&tmp, kept).is_ok() {
            let _ = std::fs::rename(&tmp, &self.path);
        }
    }

    /// Every readable line, oldest first; a torn line is skipped.
    pub fn read_lines(&self) -> Vec<Map<String, J>> {
        let Ok(text) = std::fs::read_to_string(&self.path) else {
            return Vec::new();
        };
        text.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .filter_map(|l| match serde_json::from_str::<J>(l) {
                Ok(J::Object(m)) => Some(m),
                _ => None,
            })
            .collect()
    }

    /// What the last `days` cost, in total and per model, most expensive
    /// first; `None` reads the whole file.
    pub fn summarize(&self, days: Option<f64>) -> J {
        let cutoff = days.map(|d| time::epoch_now() - d * 86_400.0);
        let (mut runs, mut total, mut tin, mut tout) = (0u64, 0.0f64, 0u64, 0u64);
        let mut per: Vec<Map<String, J>> = Vec::new();
        let (mut first, mut last): (Option<String>, Option<String>) = (None, None);
        for rec in self.read_lines() {
            let ts = rec.get("ts").and_then(J::as_str);
            if let (Some(cut), Some(stamp)) = (cutoff, ts.and_then(epoch)) {
                if stamp < cut {
                    continue;
                }
            }
            runs += 1;
            total += rec.get("cost").and_then(J::as_f64).unwrap_or(0.0);
            if let Some(ts) = ts {
                first = Some(first.map_or(ts.to_string(), |f| f.min(ts.to_string())));
                last = Some(last.map_or(ts.to_string(), |l| l.max(ts.to_string())));
            }
            for e in rec.get("models").and_then(J::as_array).into_iter().flatten() {
                let name = e.get("model").and_then(J::as_str).unwrap_or("?").to_string();
                let n = |k: &str| e.get(k).and_then(J::as_u64).unwrap_or(0);
                let i = match per.iter().position(|m| m["model"] == name.as_str()) {
                    Some(i) => i,
                    None => {
                        let J::Object(m) = json!({"model": name, "runs": 0, "requests": 0,
                            "input_tokens": 0, "output_tokens": 0, "cost": 0.0, "unpriced": false})
                        else {
                            unreachable!()
                        };
                        per.push(m);
                        per.len() - 1
                    }
                };
                let acc = &mut per[i];
                let bump = |acc: &mut Map<String, J>, k: &str, by: u64| {
                    let v = acc[k].as_u64().unwrap_or(0) + by;
                    acc.insert(k.into(), json!(v));
                };
                bump(acc, "runs", 1);
                bump(acc, "requests", n("requests"));
                bump(acc, "input_tokens", n("input_tokens"));
                bump(acc, "output_tokens", n("output_tokens"));
                tin += n("input_tokens");
                tout += n("output_tokens");
                match e.get("cost").and_then(J::as_f64) {
                    Some(c) => {
                        let v = acc["cost"].as_f64().unwrap_or(0.0) + c;
                        acc.insert("cost".into(), json!(v));
                    }
                    None => {
                        acc.insert("unpriced".into(), json!(true));
                    }
                }
            }
        }
        per.sort_by(|a, b| {
            let (ca, cb) = (a["cost"].as_f64().unwrap_or(0.0), b["cost"].as_f64().unwrap_or(0.0));
            cb.total_cmp(&ca).then_with(|| a["model"].as_str().cmp(&b["model"].as_str()))
        });
        json!({
            "days": days, "runs": runs, "cost": round8(total), "currency": "USD",
            "input_tokens": tin, "output_tokens": tout, "first": first, "last": last,
            "models": per,
        })
    }
}

/// `2026-11-29T12:00:00Z` as Python's `isoformat(timespec="seconds")`
/// writes a UTC instant: `2026-11-29T12:00:00+00:00`.
fn iso_offset(z: &str) -> String {
    format!("{}+00:00", z.trim_end_matches('Z'))
}

/// An ISO timestamp (`…Z`, `…+HH:MM`, or naive as UTC) as epoch seconds.
pub(crate) fn epoch(ts: &str) -> Option<f64> {
    let b = ts.as_bytes();
    if b.len() < 19 || b[4] != b'-' || b[7] != b'-' || (b[10] != b'T' && b[10] != b' ') {
        return None;
    }
    let num = |r: std::ops::Range<usize>| ts.get(r)?.parse::<i64>().ok();
    let (y, mo, d) = (num(0..4)?, num(5..7)?, num(8..10)?);
    let (h, mi, s) = (num(11..13)?, num(14..16)?, num(17..19)?);
    let mut rest = &ts[19..];
    let mut frac = 0.0;
    if let Some(r) = rest.strip_prefix('.') {
        let digits: String = r.chars().take_while(char::is_ascii_digit).collect();
        frac = format!("0.{digits}").parse().unwrap_or(0.0);
        rest = &r[digits.len()..];
    }
    let offset = match rest {
        "" | "Z" => 0,
        o if o.len() == 6 && (o.starts_with('+') || o.starts_with('-')) => {
            let sign = if o.starts_with('-') { -1 } else { 1 };
            sign * (o[1..3].parse::<i64>().ok()? * 3600 + o[4..6].parse::<i64>().ok()? * 60)
        }
        _ => return None,
    };
    let days = days_from_civil(y, mo, d);
    Some((days * 86_400 + h * 3600 + mi * 60 + s - offset) as f64 + frac)
}

/// Days since 1970-01-01 (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_reads_every_spelling() {
        assert_eq!(epoch("1970-01-01T00:00:00Z"), Some(0.0));
        assert_eq!(epoch("1970-01-02T00:00:00+00:00"), Some(86_400.0));
        assert_eq!(epoch("1970-01-01T01:00:00+01:00"), Some(0.0));
        assert_eq!(epoch("2026-11-29T00:00:00Z"), Some(1_795_910_400.0));
        assert_eq!(epoch("nonsense"), None);
    }
}
