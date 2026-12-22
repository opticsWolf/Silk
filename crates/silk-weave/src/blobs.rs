// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The plugin's own blob store (OKFGRAPH plan §9.3).
//!
//! A live transcript entry larger than weave-agent-ui's inline limit (a long
//! tool result while the run is still going) is offloaded here, addressed by
//! its BLAKE3 hash, and served by `silk.blob.get` exactly as a ledger blob is.
//! The store is bounded: past [`BlobStore::CAPACITY`] bytes the oldest blobs go.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use weave_contracts::agent_ui::BlobHash;

#[derive(Default)]
struct Inner {
    blobs: HashMap<String, Arc<Vec<u8>>>,
    order: VecDeque<String>,
    bytes: usize,
}

/// Content-addressed bytes, by BLAKE3 hash.
#[derive(Default)]
pub struct BlobStore {
    inner: Mutex<Inner>,
}

impl BlobStore {
    /// How many bytes the store keeps before it drops the oldest blobs.
    pub const CAPACITY: usize = 64 * 1024 * 1024;

    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Keep *bytes*; their hash.
    pub fn put(&self, bytes: &[u8]) -> BlobHash {
        let hash = BlobHash::from_bytes(*blake3::hash(bytes).as_bytes());
        let key = hash.as_str().to_string();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !inner.blobs.contains_key(&key) {
            inner.bytes += bytes.len();
            inner.blobs.insert(key.clone(), Arc::new(bytes.to_vec()));
            inner.order.push_back(key);
            while inner.bytes > Self::CAPACITY && inner.order.len() > 1 {
                if let Some(old) = inner.order.pop_front() {
                    if let Some(gone) = inner.blobs.remove(&old) {
                        inner.bytes -= gone.len();
                    }
                }
            }
        }
        hash
    }

    /// The whole blob *hash*, when it is here.
    pub fn get(&self, hash: &str) -> Option<Arc<Vec<u8>>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).blobs.get(hash).cloned()
    }

    /// How many blobs are kept.
    pub fn len(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).blobs.len()
    }

    /// Whether nothing is kept.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blob_is_kept_under_its_blake3_hash() {
        let store = BlobStore::new();
        let hash = store.put(b"hello");
        assert_eq!(hash.as_str(), blake3::hash(b"hello").to_hex().as_str());
        assert_eq!(store.get(hash.as_str()).unwrap().as_slice(), b"hello");
        assert_eq!(store.put(b"hello"), hash);
        assert_eq!(store.len(), 1);
    }
}
