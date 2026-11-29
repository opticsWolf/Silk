// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What a ledger can refuse, each saying what to do about it.

use std::path::PathBuf;

use crate::registry::LedgerKind;

#[derive(Debug)]
#[non_exhaustive]
pub enum LedgerError {
    /// Macrame refused or failed.
    Db(macrame::DbError),
    Io(std::io::Error),
    /// The file is marked as another kind of ledger.
    WrongKind {
        path: PathBuf,
        found: String,
        wanted: LedgerKind,
    },
    /// The file was written by a newer Silk.
    Schema {
        path: PathBuf,
        found: u32,
        supported: u32,
    },
    /// The handle is still shared, so it cannot be closed yet.
    InUse {
        path: PathBuf,
        holders: usize,
    },
    /// A refused request, in the words Python uses.
    Invalid(String),
}

pub type Result<T, E = LedgerError> = std::result::Result<T, E>;

impl std::fmt::Display for LedgerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LedgerError::Db(e) => write!(f, "ledger: {e}"),
            LedgerError::Io(e) => write!(f, "ledger: {e}"),
            LedgerError::WrongKind { path, found, wanted } => write!(
                f,
                "{} is a {found} ledger, not a {wanted} ledger; open it as a {found} ledger, \
                 or give the {wanted} ledger its own file ({})",
                path.display(),
                wanted.file_name()
            ),
            LedgerError::Schema { path, found, supported } => write!(
                f,
                "{} has ledger schema {found}, and this Silk reads up to {supported}; \
                 update Silk to open it",
                path.display()
            ),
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
            LedgerError::Db(e) => Some(e),
            LedgerError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<macrame::DbError> for LedgerError {
    fn from(e: macrame::DbError) -> Self {
        LedgerError::Db(e)
    }
}

impl From<std::io::Error> for LedgerError {
    fn from(e: std::io::Error) -> Self {
        LedgerError::Io(e)
    }
}
