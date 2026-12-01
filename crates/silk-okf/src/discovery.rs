// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The rendezvous files beside a graph (OKF-6, OKF-7).
//!
//! A database has one owner — LadybugDB locks the file — and the owner
//! publishes where it listens in `<db>.serve.json`, **atomically and only after
//! the lock is held**, so "the record exists" means "the owner is ready". The
//! record is format 1 and versioned; this module reads it and refuses anything
//! it does not understand.
//!
//! ```json
//! { "format": 1, "url": "http://127.0.0.1:58592", "pid": 75048,
//!   "db_path": "C:\\work\\.okfgraph\\okfgraph.db", "started_at": 1796131783,
//!   "version": "0.18.0", "contract": "okf-ops/1", "auth": true,
//!   "token_file": "C:\\work\\.okfgraph\\okfgraph.db.serve.token" }
//! ```
//!
//! The token itself is **not** in the record; it is in the file `token_file`
//! names (OKF-7), which only the user who started the owner can read. Silk never
//! reads it directly: `OkfClient::connect` does, so there is one reader of a
//! secret rather than two.
//!
//! A second `okf serve` on a locked database exits with code 3 and one JSON
//! line on stderr; [`LockedRefusal`] reads that line, and the manager connects
//! to `holder_url` instead of starting anything (OKF-6).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::paths;

/// The record format this crate understands.
pub const FORMAT: u32 = 1;

/// `okf serve`'s exit code for "another process owns this database" (OKF-6).
pub const LOCKED_EXIT: i32 = 3;

/// The record a live owner writes next to its database.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiscoveryRecord {
    /// Always [`FORMAT`] today; a newer owner is refused, not guessed at.
    pub format: u32,
    /// `http://127.0.0.1:<port>`: the address the owner actually bound.
    pub url: String,
    /// Provenance, not liveness: `/health` is the liveness check.
    pub pid: u32,
    /// The canonical database path the owner opened.
    pub db_path: PathBuf,
    /// Unix seconds.
    #[serde(default)]
    pub started_at: i64,
    /// The serving crate's version (`0.18.0`).
    #[serde(default)]
    pub version: Option<String>,
    /// The op contract (`okf-ops/1`); absent from okfgraph 0.16 and older.
    #[serde(default)]
    pub contract: Option<String>,
    /// Whether every route but `/health` wants the bearer token (OKF-7). A
    /// record written by 0.17 has no field, and reads `false` here; the token
    /// still comes from `okfgraph::client::token_for`.
    #[serde(default)]
    pub auth: bool,
    /// The file holding the token, when the owner names one.
    #[serde(default)]
    pub token_file: Option<PathBuf>,
}

impl DiscoveryRecord {
    /// Read `<db>.serve.json`, `Ok(None)` when there is no record.
    pub fn read(db: &Path) -> Result<Option<DiscoveryRecord>> {
        let path = paths::record_path(db);
        match std::fs::read_to_string(&path) {
            Ok(text) => DiscoveryRecord::parse(&text).map(Some).map_err(|err| match err {
                Error::BadRecord { detail, .. } => Error::BadRecord { path, detail },
                other => other,
            }),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(Error::io(format!("reading {}", path.display()), err)),
        }
    }

    /// Parse a record's text; a format this crate does not know is refused.
    pub fn parse(text: &str) -> Result<DiscoveryRecord> {
        let record: DiscoveryRecord = serde_json::from_str(text)
            .map_err(|err| Error::BadRecord { path: PathBuf::new(), detail: err.to_string() })?;
        if record.format != FORMAT {
            return Err(Error::BadRecord {
                path: PathBuf::new(),
                detail: format!(
                    "record format {}, and this Silk reads {FORMAT}; update Silk to talk to that owner",
                    record.format
                ),
            });
        }
        if record.url.is_empty() {
            return Err(Error::BadRecord { path: PathBuf::new(), detail: "the record names no URL".into() });
        }
        if record.pid == 0 {
            return Err(Error::BadRecord { path: PathBuf::new(), detail: "the record names no pid".into() });
        }
        Ok(record)
    }

    /// A record for an owner that answered while its file was gone.
    ///
    /// Two cases produce one: a record deleted under a running owner, and a
    /// holder named on `okf serve`'s stderr that had not published yet. It is
    /// for display and for [`serves`](Self::serves); the version and contract
    /// in it come from `/health`, not from here.
    pub fn synthetic(db: &Path, url: &str) -> DiscoveryRecord {
        DiscoveryRecord {
            format: FORMAT,
            url: url.to_string(),
            pid: 0,
            db_path: db.to_path_buf(),
            started_at: 0,
            version: None,
            contract: None,
            auth: true,
            token_file: Some(paths::token_path(db)),
        }
    }

    /// Whether this record is about the database at `db`.
    pub fn serves(&self, db: &Path) -> bool {
        paths::same_file(&self.db_path, db)
    }

    /// Whether the owner speaks the op contract this build sends (§12.2).
    pub fn contract_compatible(&self) -> bool {
        self.contract.as_deref().is_some_and(okfgraph::meta::ops::contract_compatible)
    }

    /// The version and contract as one line for a status field.
    pub fn describe(&self) -> String {
        let version = self.version.as_deref().unwrap_or("version unknown");
        let contract = self.contract.as_deref().unwrap_or("no contract");
        format!("okf {version} ({contract}) at {}", self.url)
    }
}

/// The JSON line `okf serve` prints when another process owns the database
/// (OKF-6, exit code 3).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LockedRefusal {
    #[serde(default)]
    pub code: Option<String>,
    #[serde(default)]
    pub db_path: Option<String>,
    /// The owner's pid, when it published a record.
    #[serde(default)]
    pub holder_pid: Option<u32>,
    /// The owner's URL: where to connect instead of retrying.
    #[serde(default)]
    pub holder_url: Option<String>,
    /// okf's own sentence: what to do about it.
    #[serde(default)]
    pub fix: Option<String>,
}

impl LockedRefusal {
    /// The refusal in `text`, if it holds one.
    ///
    /// The line is looked for rather than assumed: `okf serve` logs to stderr
    /// too, and a crash on the way to the lock may print anything.
    pub fn from_stderr(text: &str) -> Option<LockedRefusal> {
        for line in text.lines() {
            let line = line.trim();
            if !line.starts_with('{') {
                continue;
            }
            let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else { continue };
            if value.get("kind").and_then(|kind| kind.as_str()) != Some("locked") {
                continue;
            }
            let mut refusal: LockedRefusal = serde_json::from_value(value).ok()?;
            // `code` and `kind` are both in the object; `serde` ignores the
            // extra `kind`, and an owner that omits `code` still means locked.
            if refusal.code.is_none() {
                refusal.code = Some("DB_LOCKED".into());
            }
            return Some(refusal);
        }
        None
    }

    /// The holder's URL, when the holder had published one.
    pub fn url(&self) -> Option<&str> {
        self.holder_url.as_deref().filter(|url| !url.trim().is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECORD: &str = r#"{
        "format": 1,
        "url": "http://127.0.0.1:58592",
        "pid": 75048,
        "db_path": "C:\\work\\.okfgraph\\okfgraph.db",
        "started_at": 1796131783,
        "version": "0.18.0",
        "contract": "okf-ops/1",
        "auth": true,
        "token_file": "C:\\work\\.okfgraph\\okfgraph.db.serve.token"
    }"#;

    #[test]
    fn a_live_record_reads_whole() {
        let record = DiscoveryRecord::parse(RECORD).unwrap();
        assert_eq!(record.format, FORMAT);
        assert_eq!(record.url, "http://127.0.0.1:58592");
        assert_eq!(record.pid, 75048);
        assert_eq!(record.version.as_deref(), Some("0.18.0"));
        assert!(record.contract_compatible());
        assert!(record.auth);
        assert_eq!(
            record.token_file.as_deref(),
            Some(Path::new("C:\\work\\.okfgraph\\okfgraph.db.serve.token"))
        );
        assert!(record.describe().contains("okf-ops/1"));
    }

    #[test]
    fn another_format_is_refused_rather_than_guessed() {
        let err = DiscoveryRecord::parse(&RECORD.replace("\"format\": 1", "\"format\": 2")).unwrap_err();
        assert!(matches!(err, Error::BadRecord { .. }));
        assert!(err.to_string().contains("format 2"));
        assert!(err.fix().contains("rewritten on every start"));
    }

    #[test]
    fn a_half_written_record_is_not_a_record() {
        assert!(DiscoveryRecord::parse("{\"format\": 1}").is_err());
        assert!(DiscoveryRecord::parse("not json").is_err());
        let no_pid = RECORD.replace("\"pid\": 75048,", "");
        assert!(DiscoveryRecord::parse(&no_pid).is_err());
        let no_url = RECORD.replace("http://127.0.0.1:58592", "");
        assert!(DiscoveryRecord::parse(&no_url).is_err());
    }

    #[test]
    fn a_017_record_reads_without_a_contract_or_token() {
        let old = r#"{"format": 1, "url": "http://127.0.0.1:1", "pid": 7,
                      "db_path": "/work/g/okfgraph.db", "started_at": 1}"#;
        let record = DiscoveryRecord::parse(old).unwrap();
        assert!(!record.contract_compatible(), "no contract is another release, not a compatible one");
        assert!(!record.auth);
        assert!(record.token_file.is_none());
        assert!(record.describe().contains("no contract"));
    }

    #[test]
    fn a_record_serves_one_database() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join(".okfgraph").join("okfgraph.db");
        std::fs::create_dir_all(db.parent().unwrap()).unwrap();
        let text = RECORD.replace(
            "C:\\\\work\\\\.okfgraph\\\\okfgraph.db",
            &db.display().to_string().replace('\\', "\\\\"),
        );
        let record = DiscoveryRecord::parse(&text).unwrap();
        assert!(record.serves(&db));
        assert!(!record.serves(&db.with_file_name("other.db")));
    }

    #[test]
    fn the_locked_line_is_found_among_log_noise() {
        let text = "warning: something\n\
                    {\"kind\":\"locked\",\"code\":\"DB_LOCKED\",\"db_path\":\"g.db\",\"holder_pid\":42,\
                    \"holder_url\":\"http://127.0.0.1:9000\",\"fix\":\"connect to the owner already serving it\"}\n";
        let refusal = LockedRefusal::from_stderr(text).unwrap();
        assert_eq!(refusal.code.as_deref(), Some("DB_LOCKED"));
        assert_eq!(refusal.holder_pid, Some(42));
        assert_eq!(refusal.url(), Some("http://127.0.0.1:9000"));
        assert!(refusal.fix.unwrap().contains("connect to the owner"));
    }

    #[test]
    fn a_locked_line_without_a_holder_still_says_locked() {
        let refusal = LockedRefusal::from_stderr(r#"{"kind":"locked","db_path":"g.db"}"#).unwrap();
        assert_eq!(refusal.code.as_deref(), Some("DB_LOCKED"));
        assert!(refusal.url().is_none());
    }

    #[test]
    fn other_stderr_is_not_a_locked_refusal() {
        assert!(LockedRefusal::from_stderr("thread 'main' panicked").is_none());
        assert!(LockedRefusal::from_stderr(r#"{"kind":"crashed","fix":"x"}"#).is_none());
        assert!(LockedRefusal::from_stderr(r#"{"kind":"locked""#).is_none());
        assert!(LockedRefusal::from_stderr("").is_none());
    }
}
