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

use crate::discovery::LockedRefusal;
use crate::lanes::Refusal;

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// One failure on the way to a served graph.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// No `okf` in any of the three places §12.2 looks.
    NoBinary { looked: Vec<PathBuf> },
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
    /// The lane Silk asked for disagrees with the space the graph holds.
    SpaceRefused(Box<Refusal>),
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
            Error::SpaceRefused(_) => Some(ErrorCategory::SpaceMismatch),
            Error::Locked { .. } => Some(ErrorCategory::Locked),
            Error::NoBinary { .. } | Error::VersionUnreadable { .. } | Error::VersionMismatch { .. } => {
                Some(ErrorCategory::Unavailable)
            }
            Error::ServeFailed { .. } | Error::StartTimeout { .. } | Error::BadRecord { .. } => {
                Some(ErrorCategory::Unavailable)
            }
            Error::Decode { .. } => Some(ErrorCategory::Unavailable),
            Error::Io { .. } => Some(ErrorCategory::Io),
        }
    }

    /// The lane-change refusal, when that is what this is (§12.3).
    ///
    /// A `space_mismatch` is the one failure the Knowledge Graph node turns
    /// into an offer — *Re-embed* — rather than a red field, so it is typed
    /// separately from every other refusal.
    pub fn refusal(&self) -> Option<Refusal> {
        match self {
            Error::SpaceRefused(refusal) => Some(refusal.as_ref().clone()),
            Error::Okf(err) => Refusal::from_error(err),
            _ => None,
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
            Error::SpaceRefused(refusal) => refusal.fix.clone(),
            Error::NoBinary { looked } => format!(
                "install okf or canette (okfgraph's release binaries), or set SILK_OKF / SILK_CANETTE to its \
                 path; looked in {}",
                looked.iter().map(|path| path.display().to_string()).collect::<Vec<_>>().join(", ")
            ),
            Error::VersionUnreadable { path, .. } => format!(
                "run `{} --version` by hand; a binary that cannot say what it is cannot be trusted with a graph",
                path.display()
            ),
            Error::VersionMismatch { path, found, expected } => format!(
                "use an okf built from okfgraph {expected} (the release Silk links), or update Silk to {found}; \
                 this binary is at {}",
                path.display()
            ),
            Error::ServeFailed { detail, .. } => {
                if detail.trim().is_empty() {
                    "run `okf serve --db-path <db>` by hand to see why it exits".to_string()
                } else {
                    detail.clone()
                }
            }
            Error::StartTimeout { db, .. } => format!(
                "check that {} is writable and that no other program holds it; `okf serve --db-path {}` \
                 prints why it will not start",
                db.display(),
                db.display()
            ),
            Error::BadRecord { path, .. } => format!(
                "delete {} if no `okf serve` is running, or stop the owner and start it again; the record \
                 is rewritten on every start",
                path.display()
            ),
            Error::Locked { db, refusal } => refusal.fix.clone().unwrap_or_else(|| {
                format!(
                    "another process owns {}; close it, or let Silk connect to it through its record",
                    db.display()
                )
            }),
            Error::Decode { .. } => {
                "update Silk or okf so the client and server speak the same okf-ops/1 fields".to_string()
            }
            Error::Io { .. } => "check that the path exists and is writable".to_string(),
        }
    }

    /// The daemon's `code`, when OKFgraph answered.
    pub fn code(&self) -> Option<&str> {
        match self {
            Error::Okf(err) => Some(err.code.as_str()),
            Error::SessionModeRefused { .. } => Some("FEATURE_DISABLED"),
            Error::SpaceRefused(refusal) => Some(refusal.code.as_str()),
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
            Error::VersionUnreadable { path, detail } => {
                write!(f, "{} would not say which release it is: {detail}", path.display())
            }
            Error::VersionMismatch { found, expected, .. } => {
                write!(f, "okf {found} speaks another okfgraph release than {expected}")
            }
            Error::ServeFailed { db, status, detail } => {
                write!(f, "okf serve for {} exited (status {status:?})", db.display())?;
                if !detail.trim().is_empty() {
                    write!(f, ": {detail}")?;
                }
                Ok(())
            }
            Error::StartTimeout { db, waited, .. } => write!(
                f,
                "okf serve for {} published no record within {:.1}s",
                db.display(),
                waited.as_secs_f64()
            ),
            Error::BadRecord { path, detail } => {
                write!(f, "{} is not an okf discovery record: {detail}", path.display())
            }
            Error::Locked { db, .. } => write!(f, "{} is owned by another process", db.display()),
            Error::SpaceRefused(refusal) => write!(f, "{}: {}", refusal.code, refusal.fix),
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
        // A pin refusal keeps its own type: the node needs the two pins and the
        // fix, and `Error::refusal` would otherwise re-derive them at every
        // call site.
        match Refusal::from_error(&err) {
            Some(refusal) => Error::SpaceRefused(Box::new(refusal)),
            None => Error::Okf(Box::new(err)),
        }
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

    fn refused(code: &str) -> OkfError {
        OkfError::new(code, "the graph is pinned to another space")
            .field("lane", json!("embed"))
            .field("db_pin", json!("embroider/google/embeddinggemma-2@fp32:512"))
            .field("engine_pin", json!("gguf/jina-v5-text-nano-f16+p2514fb:768"))
            .remedy(
                "switch back to embroider/google/embeddinggemma-2@fp32:512 or re-embed into \
                     gguf/jina-v5-text-nano-f16+p2514fb:768 with okf reembed",
            )
    }

    #[test]
    fn a_pin_mismatch_becomes_a_typed_lane_refusal_with_okfs_own_fix() {
        let err: Error = refused("SPACE_PIN_MISMATCH").into();
        assert_eq!(err.category(), Some(ErrorCategory::SpaceMismatch));
        let refusal = err.refusal().expect("a space mismatch is a lane refusal");
        assert_eq!(refusal.lane, "embed");
        assert_eq!(refusal.db_pin.as_deref(), Some("embroider/google/embeddinggemma-2@fp32:512"));
        assert_eq!(refusal.engine_pin.as_deref(), Some("gguf/jina-v5-text-nano-f16+p2514fb:768"));
        // The fix is okfgraph's sentence, verbatim: the node shows it and the
        // model reads it, so paraphrasing it would be a behaviour change.
        assert!(refusal.fix.starts_with("switch back to embroider/"));
        assert!(err.to_string().contains("SPACE_PIN_MISMATCH"));
        assert_eq!(err.code(), Some("SPACE_PIN_MISMATCH"));
        assert!(!err.is_locked());
    }

    #[test]
    fn a_busy_write_keeps_okfs_remedy_and_is_not_a_pin_refusal() {
        let busy = OkfError::new("JOB_IN_PROGRESS", "a reembed is running")
            .field("job", json!("6749a1b20001"))
            .remedy("wait for job 6749a1b20001, or cancel it");
        let err: Error = busy.into();
        assert_eq!(err.category(), Some(ErrorCategory::Busy));
        assert!(err.refusal().is_none());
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
        assert!(err.refusal().is_none());
        assert!(!err.is_locked());

        // A build-feature FEATURE_DISABLED is still okfgraph's own refusal.
        let disabled = OkfError::new("FEATURE_DISABLED", "'produce' needs the 'producer-sqlite' feature")
            .op("produce")
            .field("feature", json!("producer-sqlite"));
        let plain: Error = disabled.into();
        assert!(matches!(plain, Error::Okf(_)), "{plain:?}");
        assert_eq!(plain.category(), Some(ErrorCategory::FeatureDisabled));
    }

    #[test]
    fn silk_own_failures_say_where_to_look() {
        let err = Error::NoBinary { looked: vec![PathBuf::from("/usr/bin/okf")] };
        assert_eq!(err.category(), Some(ErrorCategory::Unavailable));
        assert!(err.to_string().contains("no okf binary"));
        assert!(err.fix().contains("SILK_OKF"));
        assert!(err.fix().contains("/usr/bin/okf"));
        assert!(err.refusal().is_none());
        assert!(err.code().is_none());

        let mismatch = Error::VersionMismatch {
            path: PathBuf::from("/usr/bin/okf"),
            found: "0.17.0".into(),
            expected: "0.18.0",
        };
        assert!(mismatch.fix().contains("okfgraph 0.18.0"));
        assert!(mismatch.to_string().contains("0.17.0"));
    }
}
