// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The workspace's one session database, served by `canette` (or `okf serve
//! --mode session` when `canette` is not found) (D3, D4, M1b).
//!
//! `<workspace>/.silk/session.okf` holds the transcript, the plan and the run
//! history together. Silk never opens the LadybugDB file itself: it finds or
//! starts the database's session server through [`OkfDaemonManager`], takes a
//! lease so the daemon knows Silk needs it, and asks it for its typed ops. A
//! server that cannot start is a typed refusal carrying the fix text (D4),
//! never a silent drop and never a fallback file.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use silk_okf::contract::{HistoryReapParams, HistoryRunsParams};
use silk_okf::{pid_alive, Daemon, DaemonOptions, OkfDaemonManager, Ops, Stop};

use crate::error::{LedgerError, Result};
use crate::registry::LedgerKind;

static NEXT_OWNER: AtomicU64 = AtomicU64::new(0);

/// The pid from a `silk:<pid>:<counter>` owner tag; `None` for any other
/// shape, which this store leaves alone.
fn silk_owner_pid(owner: &str) -> Option<u32> {
    let mut parts = owner.split(':');
    if parts.next()? != "silk" {
        return None;
    }
    let pid = parts.next()?.parse::<u32>().ok().filter(|pid| *pid != 0)?;
    let counter = parts.next()?;
    if counter.is_empty() || !counter.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    if parts.next().is_some() {
        return None;
    }
    Some(pid)
}

/// A workspace's session database: the attached `okf serve` handle, its lease,
/// and the owner tag this store puts on the runs it starts.
pub struct SessionStore {
    path: PathBuf,
    daemon: Daemon,
    owner: String,
}

impl SessionStore {
    /// Open `<workspace>/.silk/session.okf` with §12.2's daemon defaults.
    pub async fn open(workspace: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_options(workspace, DaemonOptions::default()).await
    }

    /// Open `workspace`'s session database with explicit daemon options.
    pub async fn open_with_options(workspace: impl AsRef<Path>, options: DaemonOptions) -> Result<Self> {
        let manager = OkfDaemonManager::with_options(options);
        Self::open_with_manager(workspace, &manager).await
    }

    /// Open `workspace`'s session database through a manager shared with the
    /// rest of the process (the `LedgerRegistry`'s).
    pub async fn open_with_manager(workspace: impl AsRef<Path>, manager: &OkfDaemonManager) -> Result<Self> {
        let path = LedgerKind::Tasks.path_in(workspace);
        Self::open_path_with_manager(&path, manager).await
    }

    /// Open the session database at *path* through *manager*.
    pub async fn open_path_with_manager(path: &Path, manager: &OkfDaemonManager) -> Result<Self> {
        // D4: a server that cannot start refuses and writes nothing. The
        // server runs from the database's folder, so the folder must exist
        // before the spawn — but only once a usable session server binary is
        // known to be there, or a failed open would leave an empty `.silk/`
        // behind.
        if let Some(parent) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
            if !parent.exists() {
                let server = silk_okf::binary::find_session_server(
                    manager.options().canette.as_deref(),
                    manager.options().exe.as_deref(),
                )
                .map_err(|source| LedgerError::Session {
                    path: path.to_path_buf(),
                    source: Box::new(source),
                })?;
                let exe = server.path().to_path_buf();
                silk_okf::binary::probe(&exe).await.map_err(|source| LedgerError::Session {
                    path: path.to_path_buf(),
                    source: Box::new(source),
                })?;
                std::fs::create_dir_all(parent)?;
            }
        }
        let daemon = manager
            .ensure_session(path)
            .await
            .map_err(|source| LedgerError::Session { path: path.to_path_buf(), source: Box::new(source) })?;
        let owner = format!("silk:{}:{}", std::process::id(), NEXT_OWNER.fetch_add(1, Ordering::Relaxed));
        let store = SessionStore { path: path.to_path_buf(), daemon, owner };
        store.reap_foreign_owners().await?;
        Ok(store)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The owner tag this store puts on the runs it starts.
    pub fn owner(&self) -> &str {
        &self.owner
    }

    pub fn daemon(&self) -> &Daemon {
        &self.daemon
    }

    pub fn ops(&self) -> Ops {
        self.daemon.ops()
    }

    /// Reap running runs whose owner is a dead Silk process (a crashed
    /// window, a dead CLI): their claims are released so the workspace is not
    /// stuck behind them. Live Silk processes, this process's own stores and
    /// owners of any other shape are left alone. `history_reap` takes one
    /// owner at a time.
    async fn reap_foreign_owners(&self) -> Result<()> {
        let ops = self.ops();
        let runs = ops
            .history_runs(&HistoryRunsParams {
                status: Some("running".into()),
                limit: Some(100_000),
                ..Default::default()
            })
            .await
            .map_err(|source| self.op_error("history_runs", source))?;
        let me = std::process::id();
        let owners: BTreeSet<String> = runs
            .into_iter()
            .filter_map(|run| run.owner)
            .filter(|owner| !owner.is_empty() && owner != &self.owner)
            .filter(|owner| match silk_owner_pid(owner) {
                Some(pid) => pid != me && !pid_alive(pid),
                None => false,
            })
            .collect();
        for owner in owners {
            ops.history_reap(&HistoryReapParams { owner, ..Default::default() })
                .await
                .map_err(|source| self.op_error("history_reap", source))?;
        }
        Ok(())
    }

    fn op_error(&self, op: &str, source: silk_okf::Error) -> LedgerError {
        LedgerError::Okf { path: self.path.clone(), op: op.to_string(), source: Box::new(source) }
    }

    /// Give the lease back; the daemon exits on its idle timer.
    pub async fn release(&self) -> Stop {
        self.daemon.release().await
    }

    /// A typed error for an op that failed against this store.
    pub fn error(&self, op: &str, source: silk_okf::Error) -> LedgerError {
        self.op_error(op, source)
    }
}
