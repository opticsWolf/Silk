// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The record of the worktrees Silk made, kept in `<container>/.silk/`.
//!
//! It remembers which worktrees are Silk's (removal never touches one that is
//! not), the base branch each was made from, and whether it is the shared one.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};

use super::path_key;

/// The folder inside a container that holds Silk's own bookkeeping.
pub const STATE_DIR: &str = ".silk";
/// The file that lists the worktrees Silk made in that container.
pub const STATE_FILE: &str = "workspaces.json";

/// What Silk remembers about one worktree it made.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorktreeRecord {
    /// The project checkout the worktree branches from.
    pub project: String,
    /// The worktree folder.
    pub folder: String,
    /// The branch the project was on, or its commit when detached.
    pub base: String,
    /// The full commit the worktree was made from.
    pub base_commit: String,
    /// Whether this is the shared worktree (`Work in parallel` off).
    pub shared: bool,
    /// The branch this folder was made for. Empty for records written before
    /// the field existed.
    #[serde(default)]
    pub branch: String,
}

/// One lock for every metadata file in this process.
fn lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn map() -> std::sync::MutexGuard<'static, ()> {
    lock().lock().unwrap_or_else(|error| error.into_inner())
}

fn file_of(container: &Path) -> std::path::PathBuf {
    container.join(STATE_DIR).join(STATE_FILE)
}

fn read(container: &Path) -> Result<BTreeMap<String, WorktreeRecord>, String> {
    let path = file_of(container);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(error) => return Err(format!("{}: {error}", path.display())),
    };
    serde_json::from_str(&text).map_err(|error| format!("{} is not valid: {error}", path.display()))
}

fn write(container: &Path, map: &BTreeMap<String, WorktreeRecord>) -> Result<(), String> {
    let path = file_of(container);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
    }
    let text = serde_json::to_string_pretty(map).map_err(|error| error.to_string())?;
    std::fs::write(&path, format!("{text}\n")).map_err(|error| format!("{}: {error}", path.display()))
}

/// The record for *folder* in *container*, if Silk made it.
pub fn record(container: &Path, folder: &Path) -> Result<Option<WorktreeRecord>, String> {
    let _held = map();
    Ok(read(container)?.get(&path_key(folder)).cloned())
}

/// The record for *folder* beside its container (`folder` is one level below).
pub fn record_beside(folder: &Path) -> Result<Option<WorktreeRecord>, String> {
    match folder.parent() {
        Some(container) => record(container, folder),
        None => Ok(None),
    }
}

/// Remember a worktree.
pub fn put(container: &Path, folder: &Path, record: WorktreeRecord) -> Result<(), String> {
    let _held = map();
    let mut all = read(container)?;
    all.insert(path_key(folder), record);
    write(container, &all)
}

/// Forget a worktree and hand back what was recorded for it.
pub fn remove(container: &Path, folder: &Path) -> Result<Option<WorktreeRecord>, String> {
    let _held = map();
    let mut all = read(container)?;
    let previous = all.remove(&path_key(folder));
    if previous.is_some() {
        write(container, &all)?;
    }
    Ok(previous)
}
