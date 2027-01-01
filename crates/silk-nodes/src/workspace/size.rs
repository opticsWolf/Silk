// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Size on disk, measured away from the UI and from any run.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// How old a measurement may be before another look is taken.
pub const FRESH: std::time::Duration = std::time::Duration::from_secs(3);

#[derive(Default)]
struct Inner {
    key: Option<String>,
    bytes: Option<u64>,
    at: Option<Instant>,
    measuring: bool,
}

/// A background folder-size measurement.
#[derive(Clone, Default)]
pub struct SizeMeter {
    inner: Arc<Mutex<Inner>>,
}

impl std::fmt::Debug for SizeMeter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SizeMeter").finish_non_exhaustive()
    }
}

/// What the node can show right now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shown {
    Measuring,
    Bytes(u64),
}

impl SizeMeter {
    /// Look at *folder*; answer the last measurement and start another one in
    /// the background when there is none or it is stale. Never blocks.
    pub fn shown(&self, folder: &Path, refresh: bool) -> Shown {
        let key = super::path_key(folder);
        let start = {
            let mut inner = self.inner.lock().unwrap_or_else(|error| error.into_inner());
            let same = inner.key.as_deref() == Some(key.as_str());
            let current = (same && !refresh).then_some(inner.bytes).flatten();
            let stale = !same || refresh || inner.at.is_none_or(|at| at.elapsed() >= FRESH);
            let show = match current {
                Some(bytes) => Shown::Bytes(bytes),
                None => Shown::Measuring,
            };
            let spawn = stale && !inner.measuring;
            if spawn {
                inner.measuring = true;
                if !same {
                    inner.key = Some(key.clone());
                    inner.bytes = None;
                    inner.at = None;
                }
            }
            (spawn, show)
        };
        if start.0 {
            let inner = Arc::clone(&self.inner);
            let path = folder.to_path_buf();
            let measured_key = key;
            let _ = std::thread::Builder::new().name("silk-workspace-size".to_string()).spawn(move || {
                let bytes = directory_size(&path);
                let mut inner = inner.lock().unwrap_or_else(|error| error.into_inner());
                if inner.key.as_deref() == Some(measured_key.as_str()) {
                    inner.bytes = Some(bytes);
                    inner.at = Some(Instant::now());
                }
                inner.measuring = false;
            });
        }
        start.1
    }
}

/// The bytes of every file under *root*, following no symbolic links. Errors
/// on one entry are skipped: a folder being changed while measured still has
/// a size.
pub fn directory_size(root: &Path) -> u64 {
    let mut total: u64 = 0;
    let mut stack = vec![root.to_path_buf()];
    while let Some(folder) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&folder) else { continue };
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else { continue };
            if kind.is_symlink() {
                continue;
            }
            if kind.is_dir() {
                stack.push(entry.path());
            } else if kind.is_file() {
                if let Ok(meta) = entry.metadata() {
                    total = total.saturating_add(meta.len());
                }
            }
        }
    }
    total
}

/// Short, friendly size text.
pub fn format_bytes(bytes: u64) -> String {
    silk_models::hf::describe_size(bytes)
}
