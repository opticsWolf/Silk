// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Previews of offloaded transcript bodies (OKFGRAPH plan §9.3).
//!
//! A body larger than the inline limit lives in the session database as a
//! blob, and a transcript surface shows only its head. The head is one ranged
//! `blob_get {hash, offset: 0, len: 4096}`, cut back to the last whole UTF-8
//! character, and **cached by the blob's hash**: a blob is content-addressed,
//! so a preview never goes stale, and scrolling a long transcript back and forth
//! never fetches the same head twice.
//!
//! [`BlobRange`] is the one call the helper needs, so a test (or a store other
//! than the session database) can stand in for [`TranscriptLedger`].

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Mutex;

use base64::Engine as _;
use silk_okf::contract::BlobGetParams;

use crate::error::{LedgerError, Result};
use crate::transcript::TranscriptLedger;

/// How many bytes a preview reads: weave-agent-ui's `PREVIEW_BYTES`.
pub const PREVIEW_BYTES: usize = 4 * 1024;

/// The largest range one [`BlobRange::blob_range`] call is asked for by a
/// transcript surface: weave-agent-ui's `MAX_BLOB_CHUNK`.
pub const MAX_RANGE: usize = 256 * 1024;

/// How many previews a [`PreviewCache`] keeps before it starts over.
const CACHE_LIMIT: usize = 1024;

/// One range of a blob: its bytes, and the whole blob's size.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub bytes: Vec<u8>,
    pub size: u64,
}

/// The future a [`BlobRange`] answers with.
pub type RangeFuture<'a> = Pin<Box<dyn Future<Output = Result<Range>> + Send + 'a>>;

/// Something that serves ranged reads of a content-addressed blob.
pub trait BlobRange: Send + Sync {
    /// `len` bytes of blob *hash* from *offset* (fewer at its end).
    fn blob_range<'a>(&'a self, hash: &'a str, offset: u64, len: u64) -> RangeFuture<'a>;
}

impl BlobRange for TranscriptLedger {
    fn blob_range<'a>(&'a self, hash: &'a str, offset: u64, len: u64) -> RangeFuture<'a> {
        Box::pin(async move {
            let len = len.min(MAX_RANGE as u64);
            let chunk = self
                .handle()
                .store()
                .ops()
                .blob_get(&BlobGetParams {
                    hash: hash.to_string(),
                    offset: Some(offset as i64),
                    len: Some(len as i64),
                    ..Default::default()
                })
                .await
                .map_err(|e| LedgerError::Invalid(format!("blob_get {hash}: {e}")))?;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(chunk.data.as_bytes())
                .map_err(|e| LedgerError::Invalid(format!("blob {hash} is not base64: {e}")))?;
            Ok(Range { bytes, size: chunk.size.max(0) as u64 })
        })
    }
}

/// The longest prefix of *bytes*, at most *max* long, that is whole UTF-8.
pub fn utf8_prefix(bytes: &[u8], max: usize) -> &str {
    let head = &bytes[..bytes.len().min(max)];
    match std::str::from_utf8(head) {
        Ok(text) => text,
        Err(e) => std::str::from_utf8(&head[..e.valid_up_to()]).unwrap_or_default(),
    }
}

/// Previews by blob hash: one ranged read per blob, ever.
#[derive(Debug, Default)]
pub struct PreviewCache {
    previews: Mutex<HashMap<String, (String, u64)>>,
}

impl PreviewCache {
    /// An empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// The cached preview of *hash* and the blob's size, without a read.
    pub fn cached(&self, hash: &str) -> Option<(String, u64)> {
        self.previews.lock().unwrap_or_else(|e| e.into_inner()).get(hash).cloned()
    }

    /// How many previews are held.
    pub fn len(&self) -> usize {
        self.previews.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Whether nothing is held.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The preview of *hash* (at most [`PREVIEW_BYTES`], whole characters)
    /// and the blob's size: from the cache, or one
    /// `blob_get {hash, offset: 0, len: 4096}` through *source*.
    pub async fn preview(&self, source: &dyn BlobRange, hash: &str) -> Result<(String, u64)> {
        if let Some(hit) = self.cached(hash) {
            return Ok(hit);
        }
        let range = source.blob_range(hash, 0, PREVIEW_BYTES as u64).await?;
        let preview = utf8_prefix(&range.bytes, PREVIEW_BYTES).to_string();
        let size = range.size.max(range.bytes.len() as u64);
        let mut previews = self.previews.lock().unwrap_or_else(|e| e.into_inner());
        if previews.len() >= CACHE_LIMIT {
            previews.clear();
        }
        previews.insert(hash.to_string(), (preview.clone(), size));
        Ok((preview, size))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Fixed {
        body: Vec<u8>,
        calls: AtomicUsize,
        asked: Mutex<Vec<(u64, u64)>>,
    }

    impl BlobRange for Fixed {
        fn blob_range<'a>(&'a self, _hash: &'a str, offset: u64, len: u64) -> RangeFuture<'a> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.asked.lock().unwrap().push((offset, len));
            let start = (offset as usize).min(self.body.len());
            let end = (start + len as usize).min(self.body.len());
            let range = Range { bytes: self.body[start..end].to_vec(), size: self.body.len() as u64 };
            Box::pin(async move { Ok(range) })
        }
    }

    fn block_on<F: Future>(future: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(future)
    }

    #[test]
    fn a_preview_is_one_4k_read_cut_to_whole_characters_and_cached() {
        // 4095 ASCII bytes and then a three-byte character straddling 4096.
        let mut body = vec![b'a'; 4095];
        body.extend_from_slice("€ and more".as_bytes());
        body.extend(std::iter::repeat_n(b'z', 10_000));
        let source = Fixed { body: body.clone(), calls: AtomicUsize::new(0), asked: Mutex::new(Vec::new()) };
        let cache = PreviewCache::new();
        let (preview, size) = block_on(cache.preview(&source, "h")).unwrap();
        assert_eq!(preview.len(), 4095, "the split character is dropped, not mangled");
        assert_eq!(size, body.len() as u64);
        assert_eq!(*source.asked.lock().unwrap(), vec![(0, 4096)]);
        let again = block_on(cache.preview(&source, "h")).unwrap();
        assert_eq!(again.0, preview);
        assert_eq!(source.calls.load(Ordering::SeqCst), 1, "the second preview is the cache's");
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn a_short_blob_previews_whole() {
        let source =
            Fixed { body: b"short".to_vec(), calls: AtomicUsize::new(0), asked: Mutex::new(Vec::new()) };
        let cache = PreviewCache::new();
        assert_eq!(block_on(cache.preview(&source, "s")).unwrap(), ("short".to_string(), 5));
    }
}
