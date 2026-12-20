// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What a ledger can refuse, each saying what to do about it.

use std::path::PathBuf;

use crate::registry::LedgerKind;

#[derive(Debug)]
#[non_exhaustive]
pub enum LedgerError {
    /// The session database's server could not be reached or started (D4:
    /// refused, never silently dropped, never a fallback to a file).
    Session {
        path: PathBuf,
        source: Box<silk_okf::Error>,
    },
    /// The session server was reached, and the op failed.
    Okf {
        path: PathBuf,
        op: String,
        source: Box<silk_okf::Error>,
    },
    Io(std::io::Error),
    /// The handle is still shared, so it cannot be closed yet.
    InUse {
        path: PathBuf,
        holders: usize,
    },
    /// A refused request, in the words the callers already expect.
    Invalid(String),
}

pub type Result<T, E = LedgerError> = std::result::Result<T, E>;

impl LedgerError {
    /// What a person does next: the session server's remedy, or this crate's
    /// own sentence.
    pub fn fix(&self) -> String {
        match self {
            LedgerError::Session { source, .. } | LedgerError::Okf { source, .. } => source.fix(),
            LedgerError::Io(_) => "check that the path exists and is writable".to_string(),
            LedgerError::InUse { path, .. } => {
                format!("drop the other handles on {} before closing the session database", path.display())
            }
            LedgerError::Invalid(msg) => msg.clone(),
        }
    }

    /// The server's stable code, when one answered.
    pub fn code(&self) -> Option<&str> {
        match self {
            LedgerError::Session { source, .. } | LedgerError::Okf { source, .. } => source.code(),
            _ => None,
        }
    }

    /// The path of the session database this came from.
    pub fn path(&self) -> Option<&std::path::Path> {
        match self {
            LedgerError::Session { path, .. } | LedgerError::Okf { path, .. } => Some(path),
            LedgerError::InUse { path, .. } => Some(path),
            _ => None,
        }
    }
}

impl std::fmt::Display for LedgerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LedgerError::Session { path, source } => write!(
                f,
                "the session database at {} could not be opened: {source}; {}",
                path.display(),
                source.fix()
            ),
            LedgerError::Okf { path, op, source } => {
                write!(f, "{op} failed on {}: {source}; {}", path.display(), source.fix())
            }
            LedgerError::Io(e) => write!(f, "ledger: {e}"),
            LedgerError::InUse { path, holders } => write!(
                f,
                "{} is still held by {holders} other handle(s); drop them before closing it",
                path.display()
            ),
            LedgerError::Invalid(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for LedgerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LedgerError::Session { source, .. } | LedgerError::Okf { source, .. } => Some(source.as_ref()),
            LedgerError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for LedgerError {
    fn from(e: std::io::Error) -> Self {
        LedgerError::Io(e)
    }
}

/// Used by callers that only need the kind for a message; kept so a caller
/// can name the ledger a path belongs to.
pub fn ledger_kind_label(kind: LedgerKind) -> &'static str {
    kind.as_str()
}
