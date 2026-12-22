// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What the OKF lane can go wrong, each saying what to do about it.
//!
//! Two families, kept apart on purpose:
//!
//! * **OKFgraph's own refusals** ([`Error::Okf`]): a pin mismatch, a busy
//!   write, a missing feature, a contract from another release. They already
//!   carry a stable `code`, a `fields` map and a `remedy` sentence a person can
//!   act on, so Silk forwards them rather than paraphrasing them — the model
//!   sees okf's words, and so does the node.
//! * **Silk's own** (no binary, a wrong release, a daemon that would not
//!   start, a record that does not parse): the transport around the daemon.
//!   They exist only here, and each one names the thing to change.

use std::path::PathBuf;
use std::time::Duration;

use okfgraph::error::{ErrorCategory, OkfError};

use crate::brocart::{BINARY, ENV, PACKAGE, PLUGIN_ID};
use crate::discovery::LockedRefusal;

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// One failure on the way to a served graph.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// No `okf` in any of the three places §12.2 looks.
    NoBinary { looked: Vec<PathBuf> },
    /// No `opticswolf/brocart` plugin binary in any place the client looks.
    BrocartMissing { looked: Vec<PathBuf> },
    /// The Brocart binary was found but would not start or announce itself.
    BrocartStart { exe: String, detail: String },
    /// Brocart answered a route with an HTTP refusal or could not be reached.
    BrocartUnavailable { detail: String },
    /// Brocart answered a `brocart.*` RPC with a JSON-RPC error object. `data` is boxed
    /// to keep every `Result` in this crate small (`clippy::result_large_err`).
    BrocartRpc { method: String, code: i64, message: String, data: Option<Box<serde_json::Value>> },
    /// The binary is there but would not say which release it is.
    VersionUnreadable { path: PathBuf, detail: String },
    /// Another okfgraph release than the one linked in: its ops are not the
    /// ones this crate sends (§12.2: major.minor must match).
    VersionMismatch { path: PathBuf, found: String, expected: &'static str },
    /// `okf serve` exited before it published a record.
    ServeFailed { db: PathBuf, status: Option<i32>, detail: String },
    /// `okf serve` stayed up but no usable record appeared in time.
    StartTimeout { db: PathBuf, waited: Duration, detail: String },
    /// The record is not format 1, or names no URL (§OKF-6).
    BadRecord { path: PathBuf, detail: String },
    /// Another process owns the database and nothing answered on its record.
    Locked { db: PathBuf, refusal: Box<LockedRefusal> },
    /// A session-mode server refused an op it does not serve (`FEATURE_DISABLED`
    /// with `fields.mode = "session"`). This is always a Silk bug — a
    /// non-session op was sent to the session database's server — never
    /// something to retry.
    SessionModeRefused { op: Option<String>, source: Box<OkfError> },
    /// OKFgraph refused: an op, a settings file, a pin, the contract.
    Okf(Box<OkfError>),
    /// A served response did not have the typed shape this crate expects.
    Decode { op: String, detail: String },
    /// A file Silk itself had to read or write.
    Io { what: String, source: std::io::Error },
}

impl Error {
    /// The category if OKFgraph answered, `None` for Silk's own failures.
    ///
    /// Branch on this, not on strings: it is the closed set `okf-ops/1`
    /// documents (`busy`, `space_mismatch`, `locked`, …).
    pub fn category(&self) -> Option<ErrorCategory> {
        match self {
            Error::Okf(err) => Some(err.category()),
            Error::SessionModeRefused { .. } => Some(ErrorCategory::FeatureDisabled),
            Error::Locked { .. } => Some(ErrorCategory::Locked),
            Error::NoBinary { .. }
            | Error::BrocartMissing { .. }
            | Error::VersionUnreadable { .. }
            | Error::VersionMismatch { .. } => Some(ErrorCategory::Unavailable),
            Error::ServeFailed { .. }
            | Error::StartTimeout { .. }
            | Error::BadRecord { .. }
            | Error::BrocartStart { .. }
            | Error::BrocartUnavailable { .. }
            | Error::BrocartRpc { .. } => Some(ErrorCategory::Unavailable),
            Error::Decode { .. } => Some(ErrorCategory::Unavailable),
            Error::Io { .. } => Some(ErrorCategory::Io),
        }
    }

    /// OKFgraph's remedy, or Silk's own sentence: what a person does next.
    pub fn fix(&self) -> String {
        match self {
            Error::Okf(err) => err.remedy.clone().unwrap_or_else(|| {
                "nothing to change: okfgraph answered, and its message says what it did".to_string()
            }),
            Error::SessionModeRefused { op, .. } => format!(
                "this is a Silk bug, not a retry: the session database's server only serves session ops, \
                 and Silk sent {} to it; report it with that op name",
                op.as_deref().map(|name| format!("`{name}`")).unwrap_or_else(|| "a non-session op".into())
            ),
            Error::NoBinary { looked } => format!(
                "install okf or canette (okfgraph's release binaries), or set SILK_OKF / SILK_CANETTE to its \
                 path; looked in {}",
                looked.iter().map(|path| path.display().to_string()).collect::<Vec<_>>().join(", ")
            ),
            Error::BrocartMissing { looked } => format!(
                "install the {PLUGIN_ID} plugin (package {PACKAGE}, binary {BINARY}) under \
                 ~/.weave/plugins/opticswolf/brocart/bin/, put {BINARY} on PATH, or set {ENV}; looked in {}",
                looked.iter().map(|path| path.display().to_string()).collect::<Vec<_>>().join(", ")
            ),
            Error::BrocartStart { exe, detail } => format!(
                "run `{exe} --listen 127.0.0.1:0` by hand to see why the {PLUGIN_ID} plugin will not start: \
                 {detail}"
            ),
            Error::BrocartUnavailable { detail } => format!(
                "check that the running {PLUGIN_ID} plugin answers /health, or restart it: {detail}"
            ),
            Error::BrocartRpc { data, .. } => match data {
                Some(data) if !data.is_null() => {
                    format!("Brocart returned details for the refusal: {data}")
                }
                _ => "check the arguments sent to Brocart and that the graph is open".to_string(),
            },
            Error::VersionUnreadable { path, .. } => format!(
                "run `{} --version` by hand; a binary that cannot say what it is cannot be trusted with a graph",
                path.display()
            ),
            Error::VersionMismatch { path, found, expected } => format!(
                "use an okf built from okfgraph {expected} (or a matching canette, the release Silk links), \
                 or update Silk to {found}; this binary is at {}",
                path.display()
            ),
            Error::ServeFailed { detail, .. } => {
                if detail.trim().is_empty() {
                    "run `canette serve --db-path <db>` (or `okf serve --mode session --db-path <db>`) by \
                     hand to see why it exits"
                        .to_string()
                } else {
                    detail.clone()
                }
            }
            Error::StartTimeout { db, .. } => format!(
                "check that {} is writable and that no other program holds it; `canette serve --db-path {}` \
                 (or `okf serve --mode session --db-path {}`) prints why it will not start",
                db.display(),
                db.display(),
                db.display()
            ),
            Error::BadRecord { path, .. } => format!(
                "delete {} if no session server (`canette` / `okf serve`) is running, or stop the owner and \
                 start it again; the record is rewritten on every start",
                path.display()
            ),
            Error::Locked { db, refusal } => refusal.fix.clone().unwrap_or_else(|| {
                format!(
                    "another process owns {}; close it, or let Silk connect to it through its record",
                    db.display()
                )
            }),
            Error::Decode { .. } => {
                "update Silk, canette or okf so the client and server speak the same okf-ops/1 fields"
                    .to_string()
            }
            Error::Io { .. } => "check that the path exists and is writable".to_string(),
        }
    }

    /// The daemon's `code`, when OKFgraph answered.
    pub fn code(&self) -> Option<&str> {
        match self {
            Error::Okf(err) => Some(err.code.as_str()),
            Error::SessionModeRefused { .. } => Some("FEATURE_DISABLED"),
            _ => None,
        }
    }

    /// Whether the database is held by another process (the manager retries by
    /// connecting to the holder, not by starting a second owner).
    pub fn is_locked(&self) -> bool {
        match self {
            Error::Locked { .. } => true,
            Error::Okf(err) => err.category() == ErrorCategory::Locked,
            _ => false,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NoBinary { .. } => write!(f, "no okf binary (or canette) found"),
            Error::BrocartMissing { .. } => write!(f, "no {PLUGIN_ID} plugin binary found"),
            Error::BrocartStart { exe, detail } => {
                write!(f, "the {PLUGIN_ID} plugin at {exe} would not start: {detail}")
            }
            Error::BrocartUnavailable { detail } => {
                write!(f, "the {PLUGIN_ID} plugin is unavailable: {detail}")
            }
            Error::BrocartRpc { method, code, message, data } => {
                write!(f, "{PLUGIN_ID} refused `{method}` ({code}): {message}")?;
                if let Some(data) = data.as_ref().filter(|data| !data.is_null()) {
                    write!(f, " (details: {data})")?;
                }
                Ok(())
            }
            Error::VersionUnreadable { path, detail } => {
                write!(f, "{} would not say which release it is: {detail}", path.display())
            }
            Error::VersionMismatch { found, expected, .. } => {
                write!(
                    f,
                    "session server (canette/okf) {found} speaks another okfgraph release than {expected}"
                )
            }
            Error::ServeFailed { db, status, detail } => {
                write!(f, "session server for {} exited (status {status:?})", db.display())?;
                if !detail.trim().is_empty() {
                    write!(f, ": {detail}")?;
                }
                Ok(())
            }
            Error::StartTimeout { db, waited, .. } => write!(
                f,
                "session server for {} published no record within {:.1}s",
                db.display(),
                waited.as_secs_f64()
            ),
            Error::BadRecord { path, detail } => {
                write!(f, "{} is not an okf discovery record: {detail}", path.display())
            }
            Error::Locked { db, .. } => write!(f, "{} is owned by another process", db.display()),
            Error::SessionModeRefused { op, source } => {
                write!(f, "the session server refused non-session ")?;
                match op {
                    Some(op) => write!(f, "op `{op}`")?,
                    None => write!(f, "op")?,
                }
                write!(f, " (FEATURE_DISABLED, mode session; a Silk bug, not a retry): {}", source.titles())
            }
            Error::Okf(err) => match &err.op {
                Some(op) => write!(f, "{op}: {}", err.titles()),
                None => f.write_str(&err.titles()),
            },
            Error::Decode { op, detail } => write!(f, "{op} answered with an unexpected shape: {detail}"),
            Error::Io { what, source } => write!(f, "{what}: {source}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Okf(err) | Error::SessionModeRefused { source: err, .. } => Some(err.as_ref()),
            Error::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<OkfError> for Error {
    fn from(err: OkfError) -> Self {
        // A session-mode server refusing a non-session op is a Silk wiring bug,
        // not a transient refusal: keep it typed so callers cannot mistake it
        // for something to retry.
        if err.code == "FEATURE_DISABLED"
            && err.fields.get("mode").and_then(|mode| mode.as_str()) == Some("session")
        {
            return Error::SessionModeRefused { op: err.op.clone(), source: Box::new(err) };
        }
        Error::Okf(Box::new(err))
    }
}

impl Error {
    pub(crate) fn io(what: impl Into<String>, source: std::io::Error) -> Self {
        Error::Io { what: what.into(), source }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_busy_write_keeps_okfs_remedy() {
        let busy = OkfError::new("JOB_IN_PROGRESS", "a reembed is running")
            .field("job", json!("6749a1b20001"))
            .remedy("wait for job 6749a1b20001, or cancel it");
        let err: Error = busy.into();
        assert_eq!(err.category(), Some(ErrorCategory::Busy));
        assert_eq!(err.fix(), "wait for job 6749a1b20001, or cancel it");
        assert_eq!(err.code(), Some("JOB_IN_PROGRESS"));
    }

    #[test]
    fn a_lock_is_recognised() {
        let err: Error = OkfError::new("DB_LOCKED", "could not set lock").into();
        assert!(err.is_locked());
        assert_eq!(err.category(), Some(ErrorCategory::Locked));
        // No remedy from okf: say something a person can do.
        assert!(err.fix().starts_with("nothing to change"));
    }

    #[test]
    fn a_feature_disabled_from_a_session_server_is_a_typed_bug_not_a_retry() {
        let refused = OkfError::new(
            "FEATURE_DISABLED",
            "op 'search' is not available in session mode: this server serves the session ops only",
        )
        .op("search")
        .field("mode", json!("session"))
        .field("ops", json!(["transcript_create"]))
        .remedy("use okf serve --mode full (the default) or connect to a full owner for graph ops");
        let err: Error = refused.into();
        assert!(matches!(err, Error::SessionModeRefused { .. }), "{err:?}");
        assert_eq!(err.category(), Some(ErrorCategory::FeatureDisabled));
        assert_eq!(err.code(), Some("FEATURE_DISABLED"));
        assert!(err.to_string().contains("`search`"), "{err}");
        assert!(err.to_string().contains("Silk bug"), "{err}");
        assert!(err.fix().contains("not a retry"), "{}", err.fix());
        assert!(!err.is_locked());

        // A build-feature FEATURE_DISABLED is still okfgraph's own refusal.
        let disabled = OkfError::new("FEATURE_DISABLED", "'produce' needs the 'producer-sqlite' feature")
            .op("produce")
            .field("feature", json!("producer-sqlite"));
        let plain: Error = disabled.into();
        assert!(matches!(plain, Error::Okf(_)), "{plain:?}");
        assert_eq!(plain.category(), Some(ErrorCategory::FeatureDisabled));
    }

    /// CI denies `clippy::result_large_err`, whose limit is 128 bytes: a new
    /// variant with large inline fields fails here, by name, on every platform.
    #[test]
    fn the_error_stays_small_enough_to_return_by_value() {
        let size = std::mem::size_of::<Error>();
        assert!(size < 128, "silk_okf::Error is {size} bytes; box the largest variant's fields");
    }

    #[test]
    fn silk_own_failures_say_where_to_look() {
        let err = Error::NoBinary { looked: vec![PathBuf::from("/usr/bin/okf")] };
        assert_eq!(err.category(), Some(ErrorCategory::Unavailable));
        assert!(err.to_string().contains("no okf binary"));
        assert!(err.fix().contains("SILK_OKF"));
        assert!(err.fix().contains("/usr/bin/okf"));
        assert!(err.code().is_none());

        let missing = Error::BrocartMissing { looked: vec![PathBuf::from("/opt/brocart")] };
        assert_eq!(missing.category(), Some(ErrorCategory::Unavailable));
        assert!(missing.to_string().contains(PLUGIN_ID));
        assert!(missing.fix().contains(ENV));
        assert!(missing.fix().contains("/opt/brocart"));

        let mismatch = Error::VersionMismatch {
            path: PathBuf::from("/usr/bin/okf"),
            found: "0.17.0".into(),
            expected: "0.18.0",
        };
        assert!(mismatch.fix().contains("okfgraph 0.18.0"));
        assert!(mismatch.to_string().contains("0.17.0"));
    }

    #[test]
    fn a_brocart_rpc_refusal_keeps_its_data_and_a_fix_that_adds_to_it() {
        let err = Error::BrocartRpc {
            method: "brocart.search".into(),
            code: -32602,
            message: "bad query".into(),
            data: Some(Box::new(json!({"field": "query"}))),
        };
        let shown = err.to_string();
        assert!(shown.contains("bad query"), "{shown}");
        assert!(shown.contains("query"), "the RPC data is shown: {shown}");
        let fix = err.fix();
        assert!(fix.contains("field"), "the fix adds the details: {fix}");
        assert!(!fix.contains("refused `brocart.search`"), "the fix does not repeat display: {fix}");
    }
}
