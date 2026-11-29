// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! One open handle per ledger file, for the life of the process (D62).
//!
//! Python's `LedgerRegistry`: refcounted rather than opened and closed per
//! user, because several agents in one sandbox root share one task ledger
//! and Macrame's write actor is one per file. Closing is never automatic
//! when the count reaches zero; the owner (graph close, plugin unload)
//! calls [`LedgerRegistry::close_all`], which writes each file's final
//! snapshot.
//!
//! Each file is stamped with what it is (`silk.ledger.kind`) and the schema
//! that wrote it (`silk.ledger.schema`), so opening a history file as a task
//! ledger fails saying so instead of reading as an empty plan. Python does
//! not stamp its files; an unstamped file is taken to be what it is opened
//! as, and stamped then.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use macrame::Database;
use tokio::sync::Mutex;

use crate::error::{LedgerError, Result};

/// The kv key naming what a file is.
pub const KIND_KEY: &str = "silk.ledger.kind";
/// The kv key naming the schema that wrote it.
pub const SCHEMA_KEY: &str = "silk.ledger.schema";
/// The schema this crate writes and reads: Python's model (`ledger.py`).
pub const SCHEMA: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LedgerKind {
    Tasks,
    History,
    Transcript,
}

impl LedgerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            LedgerKind::Tasks => "tasks",
            LedgerKind::History => "history",
            LedgerKind::Transcript => "transcript",
        }
    }

    /// The file under a sandbox root, as Python names it (`ledger_path`,
    /// `history_path`, T11 §4).
    pub fn file_name(self) -> &'static str {
        match self {
            LedgerKind::Tasks => "ledger.macrame",
            LedgerKind::History => "history.macrame",
            LedgerKind::Transcript => "transcript.macrame",
        }
    }

    pub fn path_in(self, root: impl AsRef<Path>) -> PathBuf {
        root.as_ref().join(self.file_name())
    }
}

impl std::fmt::Display for LedgerKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One open file: the database, and the decision lock every adapter on it
/// shares (D64: read-check-assert is one decision per file).
pub struct Ledger {
    db: Database,
    path: PathBuf,
    kind: LedgerKind,
    refs: AtomicUsize,
    decision: Mutex<()>,
}

impl Ledger {
    pub fn db(&self) -> &Database {
        &self.db
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn kind(&self) -> LedgerKind {
        self.kind
    }

    /// Take the per-file decision lock.
    pub async fn decide(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.decision.lock().await
    }

    /// Adapters holding a share (Python's `refs`); not a lifetime.
    pub fn refs(&self) -> usize {
        self.refs.load(Ordering::Relaxed)
    }
}

impl std::fmt::Debug for Ledger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ledger").field("path", &self.path).field("kind", &self.kind).finish()
    }
}

pub type LedgerHandle = Arc<Ledger>;

#[derive(Default)]
pub struct LedgerRegistry {
    open: Mutex<HashMap<String, LedgerHandle>>,
}

static GLOBAL: OnceLock<LedgerRegistry> = OnceLock::new();

impl LedgerRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// The process's registry (Python's module-level `REGISTRY`).
    pub fn global() -> &'static LedgerRegistry {
        GLOBAL.get_or_init(LedgerRegistry::new)
    }

    /// One canonical string per file: two spellings of one file are one
    /// entry, case folded on Windows as `os.path.normcase` does.
    pub fn key(path: impl AsRef<Path>) -> String {
        let path = path.as_ref();
        let abs = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir().map(|d| d.join(path)).unwrap_or_else(|_| path.to_path_buf())
        };
        // The file may not exist yet; its directory usually does.
        let resolved = match (abs.parent(), abs.file_name()) {
            (Some(dir), Some(name)) => {
                std::fs::canonicalize(dir).map(|d| d.join(name)).unwrap_or_else(|_| abs.clone())
            }
            _ => abs.clone(),
        };
        let text = resolved.to_string_lossy().into_owned();
        let text = text.strip_prefix(r"\\?\").map(str::to_string).unwrap_or(text);
        if cfg!(windows) {
            text.replace('/', "\\").to_lowercase()
        } else {
            text
        }
    }

    /// The shared handle for `path`, opening it once if needed and checking
    /// it is a `kind` ledger.
    pub async fn acquire(&self, path: impl AsRef<Path>, kind: LedgerKind) -> Result<LedgerHandle> {
        let path = path.as_ref();
        let key = Self::key(path);
        let mut open = self.open.lock().await;
        if let Some(l) = open.get(&key) {
            if l.kind != kind {
                return Err(LedgerError::WrongKind {
                    path: l.path.clone(),
                    found: l.kind.as_str().into(),
                    wanted: kind,
                });
            }
            l.refs.fetch_add(1, Ordering::Relaxed);
            return Ok(l.clone());
        }
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let db = Database::open(path).await?;
        if let Err(e) = stamp(&db, path, kind).await {
            let _ = db.close().await;
            return Err(e);
        }
        let ledger = Arc::new(Ledger {
            db,
            path: path.to_path_buf(),
            kind,
            refs: AtomicUsize::new(1),
            decision: Mutex::new(()),
        });
        open.insert(key, ledger.clone());
        Ok(ledger)
    }

    /// Give up one share. The handle stays open (see the module doc).
    pub async fn release(&self, path: impl AsRef<Path>) -> usize {
        let open = self.open.lock().await;
        match open.get(&Self::key(path)) {
            Some(l) => {
                // Under the map lock, so nothing races this read-modify-write.
                let n = l.refs().saturating_sub(1);
                l.refs.store(n, Ordering::Relaxed);
                n
            }
            None => 0,
        }
    }

    /// The handle for `path` if this process already has it open.
    pub async fn get(&self, path: impl AsRef<Path>) -> Option<LedgerHandle> {
        self.open.lock().await.get(&Self::key(path)).cloned()
    }

    pub async fn is_open(&self, path: impl AsRef<Path>) -> bool {
        self.get(path).await.is_some()
    }

    pub async fn paths(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.open.lock().await.keys().cloned().collect();
        keys.sort();
        keys
    }

    pub async fn len(&self) -> usize {
        self.open.lock().await.len()
    }

    pub async fn is_empty(&self) -> bool {
        self.len().await == 0
    }

    /// Close one ledger, writing its final snapshot. Owner only.
    ///
    /// Python closes regardless of who still holds the handle; here a handle
    /// still shared by a live adapter cannot be closed under it, so the file
    /// stays registered and the refusal says how many hold it.
    pub async fn close(&self, path: impl AsRef<Path>) -> Result<bool> {
        let key = Self::key(path);
        let mut open = self.open.lock().await;
        let Some(ledger) = open.remove(&key) else {
            return Ok(false);
        };
        match Arc::try_unwrap(ledger) {
            Ok(l) => {
                l.db.close().await?;
                Ok(true)
            }
            Err(shared) => {
                let holders = Arc::strong_count(&shared) - 1;
                let path = shared.path.clone();
                open.insert(key, shared);
                Err(LedgerError::InUse { path, holders })
            }
        }
    }

    /// Close every ledger nobody else holds; returns how many closed. The
    /// first refusal is returned after the rest have been tried.
    pub async fn close_all(&self) -> Result<usize> {
        let keys: Vec<String> = self.open.lock().await.keys().cloned().collect();
        let mut closed = 0;
        let mut first_err = None;
        for key in keys {
            match self.close(&key).await {
                Ok(true) => closed += 1,
                Ok(false) => {}
                Err(e) => {
                    first_err.get_or_insert(e);
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(closed),
        }
    }
}

/// Check the file's marks, or make them on a file that has none.
async fn stamp(db: &Database, path: &Path, kind: LedgerKind) -> Result<()> {
    match db.kv_get(KIND_KEY).await? {
        Some(found) if found != kind.as_str() => {
            return Err(LedgerError::WrongKind { path: path.to_path_buf(), found, wanted: kind });
        }
        Some(_) => {}
        None => db.kv_put(KIND_KEY, kind.as_str()).await?,
    }
    match db.kv_get(SCHEMA_KEY).await? {
        Some(v) => {
            let found = v.trim().parse::<u32>().unwrap_or(u32::MAX);
            if found > SCHEMA {
                return Err(LedgerError::Schema { path: path.to_path_buf(), found, supported: SCHEMA });
            }
        }
        None => db.kv_put(SCHEMA_KEY, SCHEMA.to_string()).await?,
    }
    Ok(())
}
