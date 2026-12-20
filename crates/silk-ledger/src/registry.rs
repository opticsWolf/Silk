// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! One open session database per workspace, for the life of the process.
//!
//! There is one session database (`<workspace>/.silk/session.okf`, D3), so the
//! old per-kind stamps are gone (D62): a workspace has one path, one
//! [`SessionStore`], and one daemon lease. The registry still refcounts the
//! shared handle so several agents in one workspace use one connection, and
//! closing is explicit: releasing the last handle returns the daemon lease,
//! and the server flushes and exits on its own idle timer.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use silk_okf::{DaemonOptions, OkfDaemonManager};

use tokio::sync::Mutex;

use crate::error::{LedgerError, Result};
use crate::session::SessionStore;

/// The folder under a workspace root that holds its session database.
pub const SESSION_DIR: &str = ".silk";
/// The session database's file name inside [`SESSION_DIR`].
pub const SESSION_FILE: &str = "session.okf";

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

    /// One session database now serves every ledger; the old per-kind file
    /// names all resolve to `session.okf`.
    pub fn file_name(self) -> &'static str {
        SESSION_FILE
    }

    /// The workspace's session database: `<root>/.silk/session.okf`.
    pub fn path_in(self, root: impl AsRef<Path>) -> PathBuf {
        root.as_ref().join(SESSION_DIR).join(self.file_name())
    }
}

impl std::fmt::Display for LedgerKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One open session database: its [`SessionStore`], its canonical path and
/// the refcount every adapter in this process shares.
pub struct Ledger {
    store: SessionStore,
    kind: LedgerKind,
    refs: AtomicUsize,
}

impl Ledger {
    pub fn path(&self) -> &Path {
        self.store.path()
    }

    pub fn kind(&self) -> LedgerKind {
        self.kind
    }

    /// Adapters holding a share of this handle; not a lifetime.
    pub fn refs(&self) -> usize {
        self.refs.load(Ordering::Relaxed)
    }

    /// The session store under this handle.
    pub fn store(&self) -> &SessionStore {
        &self.store
    }

    /// Give the daemon's lease back and wait for its acknowledgement.
    pub async fn release(&self) {
        let _ = self.store.release().await;
    }
}

impl std::fmt::Debug for Ledger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ledger").field("path", &self.store.path()).field("kind", &self.kind).finish()
    }
}

pub type LedgerHandle = Arc<Ledger>;

pub struct LedgerRegistry {
    open: Mutex<HashMap<String, LedgerHandle>>,
    daemon: OkfDaemonManager,
}

impl Default for LedgerRegistry {
    fn default() -> Self {
        Self::new()
    }
}

static GLOBAL: OnceLock<LedgerRegistry> = OnceLock::new();

impl LedgerRegistry {
    pub fn new() -> Self {
        LedgerRegistry { open: Mutex::new(HashMap::new()), daemon: OkfDaemonManager::new() }
    }

    /// A registry whose daemon manager uses *options* (idle exit, timeouts,
    /// a specific `okf` binary).
    pub fn with_options(options: DaemonOptions) -> Self {
        LedgerRegistry { open: Mutex::new(HashMap::new()), daemon: OkfDaemonManager::with_options(options) }
    }

    pub fn with_manager(daemon: OkfDaemonManager) -> Self {
        LedgerRegistry { open: Mutex::new(HashMap::new()), daemon }
    }

    /// The process's registry.
    pub fn global() -> &'static LedgerRegistry {
        GLOBAL.get_or_init(LedgerRegistry::new)
    }

    /// The daemon manager this registry opens session databases through.
    pub fn daemon(&self) -> &OkfDaemonManager {
        &self.daemon
    }

    /// One canonical string per file: two spellings of one path are one
    /// entry, case folded on Windows as `os.path.normcase` does.
    pub fn key(path: impl AsRef<Path>) -> String {
        let path = path.as_ref();
        let abs = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir().map(|d| d.join(path)).unwrap_or_else(|_| path.to_path_buf())
        };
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

    /// The shared handle for *path*, opening the session database if needed.
    ///
    /// The kind is kept for callers' labels; there is only one session
    /// database, so it no longer selects or stamps a file.
    pub async fn acquire(&self, path: impl AsRef<Path>, kind: LedgerKind) -> Result<LedgerHandle> {
        let path = path.as_ref();
        let key = Self::key(path);
        let mut open = self.open.lock().await;
        if let Some(l) = open.get(&key) {
            l.refs.fetch_add(1, Ordering::Relaxed);
            return Ok(l.clone());
        }
        let store = SessionStore::open_path_with_manager(path, &self.daemon).await?;
        let ledger = Arc::new(Ledger { store, kind, refs: AtomicUsize::new(1) });
        open.insert(key, ledger.clone());
        Ok(ledger)
    }

    /// Give up one share. The handle stays open (see the module doc).
    pub async fn release(&self, path: impl AsRef<Path>) -> usize {
        let open = self.open.lock().await;
        match open.get(&Self::key(path)) {
            Some(l) => {
                let n = l.refs().saturating_sub(1);
                l.refs.store(n, Ordering::Relaxed);
                n
            }
            None => 0,
        }
    }

    /// The handle for *path* if this process already has it open.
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

    /// Close one session database: release its lease and forget the handle.
    ///
    /// A handle still shared by a live adapter cannot be closed under it, so
    /// the refusal says how many hold it and the database stays registered.
    pub async fn close(&self, path: impl AsRef<Path>) -> Result<bool> {
        let key = Self::key(path);
        let ledger = self.open.lock().await.remove(&key);
        let Some(ledger) = ledger else {
            return Ok(false);
        };
        match Arc::try_unwrap(ledger) {
            Ok(l) => {
                l.store.release().await;
                Ok(true)
            }
            Err(shared) => {
                let holders = Arc::strong_count(&shared) - 1;
                let path = shared.path().to_path_buf();
                self.open.lock().await.insert(key, shared);
                Err(LedgerError::InUse { path, holders })
            }
        }
    }

    /// Close every database nobody else holds; returns how many closed. The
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
