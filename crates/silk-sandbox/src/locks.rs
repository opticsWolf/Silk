// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Process-wide file locks in two tiers (§8.2, D67; Python `file_locks.py`).
//!
//! * **Per path**: a read-modify-write (`edit_file`, `insert_text`) holds
//!   the path's mutex, so two parallel edits of one file run one after the
//!   other and neither update is lost. Edits of different files run side
//!   by side. Mutexes are made on demand and dropped when unused.
//! * **Per root**: a readers-writer gate per registered sandbox root. File
//!   tools take the gates of the roots containing their paths *shared*; a
//!   child process that may write anywhere (a formatter, `cargo`,
//!   `run_python`) takes its root, and every registered root nested in it
//!   or containing it, *exclusively* for its whole run (G19). Tokio's
//!   gate is fair, so a waiting writer holds back new readers.
//!
//! Order, always: root gates before path locks, each in sorted key order,
//! so nothing deadlocks. The locks are advisory and per process (D68):
//! they bind cooperating tools, not an editor or another process.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use tokio::sync::{
    Mutex as AsyncMutex, OwnedMutexGuard, OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock,
};

use crate::grants::key;

fn key_of(p: &Path) -> String {
    key(p).join("/")
}

/// The lock registry. [`PathLocks::global`] is the one file tools share.
#[derive(Default)]
pub struct PathLocks {
    paths: Mutex<HashMap<String, Weak<AsyncMutex<()>>>>,
    roots: Mutex<BTreeMap<String, Arc<RwLock<()>>>>,
}

/// Held by a file write: shared root gates and the paths' mutexes.
pub struct WriteGuard {
    _roots: Vec<OwnedRwLockReadGuard<()>>,
    _paths: Vec<OwnedMutexGuard<()>>,
}

/// Held by a child process that may write: its roots, exclusively.
pub struct RootGuard {
    _roots: Vec<OwnedRwLockWriteGuard<()>>,
}

fn is_under(path: &str, root: &str) -> bool {
    path == root || path.starts_with(&format!("{root}/"))
}

impl PathLocks {
    pub fn new() -> Self {
        Self::default()
    }

    /// The registry every sandbox in the process shares.
    pub fn global() -> &'static PathLocks {
        static G: OnceLock<PathLocks> = OnceLock::new();
        G.get_or_init(PathLocks::new)
    }

    /// Make *root* gateable. Idempotent; a sandbox registers its root when
    /// it is made, before anything under it is written.
    pub fn register_root(&self, root: &Path) -> String {
        let k = key_of(root);
        self.roots.lock().unwrap_or_else(|e| e.into_inner()).entry(k.clone()).or_default();
        k
    }

    pub fn registered_roots(&self) -> Vec<String> {
        self.roots.lock().unwrap_or_else(|e| e.into_inner()).keys().cloned().collect()
    }

    fn gate(&self, k: &str) -> Arc<RwLock<()>> {
        self.roots.lock().unwrap_or_else(|e| e.into_inner()).entry(k.to_string()).or_default().clone()
    }

    fn mutex(&self, k: &str) -> Arc<AsyncMutex<()>> {
        let mut map = self.paths.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = map.get(k).and_then(Weak::upgrade) {
            return m;
        }
        map.retain(|_, w| w.strong_count() > 0);
        let m = Arc::new(AsyncMutex::new(()));
        map.insert(k.to_string(), Arc::downgrade(&m));
        m
    }

    /// Lock *paths* for a write: their roots shared, then each path.
    pub async fn write(&self, paths: &[&Path]) -> WriteGuard {
        let keys: BTreeSet<String> = paths.iter().map(|p| key_of(p)).collect();
        let roots: BTreeSet<String> =
            self.registered_roots().into_iter().filter(|r| keys.iter().any(|k| is_under(k, r))).collect();
        let mut held = Vec::new();
        for r in roots {
            held.push(self.gate(&r).read_owned().await);
        }
        let mut locks = Vec::new();
        for k in keys {
            locks.push(self.mutex(&k).lock_owned().await);
        }
        WriteGuard { _roots: held, _paths: locks }
    }

    /// Hold *root* exclusively, with every registered root nested in it or
    /// containing it, so a writer under `/p` and one under `/p/sub` never
    /// run at once.
    pub async fn exclusive(&self, root: &Path) -> RootGuard {
        let k = self.register_root(root);
        let related: BTreeSet<String> =
            self.registered_roots().into_iter().filter(|r| is_under(r, &k) || is_under(&k, r)).collect();
        let mut held = Vec::new();
        for r in related {
            held.push(self.gate(&r).write_owned().await);
        }
        RootGuard { _roots: held }
    }

    /// How many path mutexes are alive (for the tests).
    pub fn live_paths(&self) -> usize {
        self.paths.lock().unwrap_or_else(|e| e.into_inner()).values().filter(|w| w.strong_count() > 0).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_writer_root_waits_for_file_writes_and_holds_them_back() {
        let locks = Arc::new(PathLocks::new());
        let root = std::env::temp_dir().join("silk-locks-root");
        locks.register_root(&root);
        let file = root.join("a.txt");
        let w = locks.write(&[&file]).await;
        let l2 = locks.clone();
        let r2 = root.clone();
        let ex = tokio::spawn(async move {
            let _g = l2.exclusive(&r2).await;
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!ex.is_finished(), "the exclusive gate waits for the shared holder");
        drop(w);
        tokio::time::timeout(Duration::from_secs(2), ex).await.unwrap().unwrap();
        assert_eq!(locks.live_paths(), 0, "unused path mutexes are dropped");
    }
}
