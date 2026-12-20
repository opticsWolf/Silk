// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The full context as a tree, over the session database's `transcript_*`
//! ops (T11, `docs/TRANSCRIPT_LEDGER_PLAN.md`; SILK_RUST_PLAN §7.4, R6).
//!
//! One session database per workspace (`<root>/.silk/session.okf`, D3). The
//! server keeps each entry as a row with a parent, a conversation's head as
//! a versioned row, and large message content as a content-addressed blob:
//!
//! | entry | id | |
//! |---|---|---|
//! | message | `msg:<conv>:<seq>` | the turn as the caller holds it |
//! | compaction | `cmp:<conv>:<seq>` | a summary + `first_kept` |
//! | branch summary | `bsum:<conv>:<seq>` | a summary + `from_leaf` |
//!
//! Nothing is deleted: a rewind moves the head and the abandoned branch stays
//! readable. A compaction is an entry *on the path*, after what it
//! summarizes: the newest compaction on the path stands for every entry
//! before its `first_kept` (T11 §5.2).
//!
//! `message` is the turn as the caller holds it (silk-core's `Message`
//! serialized), returned by [`TranscriptLedger::build_context`] exactly.
//! Content over [`BLOB_THRESHOLD`] bytes, and every non-empty tool result, is
//! stored by the server as a blob and read back through chunked `blob_get`.

use std::path::Path;

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value as J};
use silk_okf::contract::{
    BlobGetParams, TranscriptAppendParams, TranscriptCompactParams, TranscriptContextParams,
    TranscriptCreateParams, TranscriptEntryParams, TranscriptForkParams, TranscriptHeadParams,
    TranscriptPathParams, TranscriptRedactParams, TranscriptRewindParams,
};
use silk_okf::ops::SessionEntry;

use crate::error::{LedgerError, Result};
use crate::registry::{LedgerHandle, LedgerKind, LedgerRegistry};
use crate::time;
use crate::Payload;

pub const EDGE_PARENT: &str = "PARENT";
pub const EDGE_IN_CONV: &str = "INCONV";
pub const EDGE_IN_RUN: &str = "INRUN";
pub const EDGE_TOUCHED: &str = "TOUCHED";
pub const EDGE_REPLACES: &str = "REPLACES";

/// Content above this many bytes is a blob (R6: over 4 KiB).
pub const BLOB_THRESHOLD: usize = 4096;
/// `blob_get` reads one MiB at a time; the server's largest chunk is 4 MiB.
const BLOB_CHUNK: i64 = 1 << 20;

/// Hidden keys the client folds into a compaction's `meta` so the summary
/// message the caller passed comes back exactly as it was given, while the
/// op's own `summary` stays plain text.
const META_SUMMARY_KEY: &str = "__silk_summary_message";
const META_VALUE_KEY: &str = "__silk_meta_value";

pub fn conv_cid(conv: &str) -> String {
    format!("conv:{conv}")
}

pub fn head_cid(conv: &str) -> String {
    format!("head:{conv}")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryKind {
    Message,
    Compaction,
    BranchSummary,
}

impl EntryKind {
    fn as_str(self) -> &'static str {
        match self {
            EntryKind::Message => "message",
            EntryKind::Compaction => "compaction",
            EntryKind::BranchSummary => "branch_summary",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "message" => Some(EntryKind::Message),
            "compaction" => Some(EntryKind::Compaction),
            "branch_summary" => Some(EntryKind::BranchSummary),
            _ => None,
        }
    }
}

/// One node of the tree, as stored (content still a blob reference).
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub id: String,
    pub kind: EntryKind,
    pub conv: String,
    pub seq: i64,
    pub parent: Option<String>,
    pub at: String,
    pub message: Payload,
    /// A compaction's oldest kept entry.
    pub first_kept: Option<String>,
    pub payload: Payload,
}

/// Where a conversation stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Head {
    pub leaf: Option<String>,
    pub seq: i64,
    valid_from: String,
}

impl Head {
    /// The server timestamp of this head version, for `as_of` reads.
    pub fn valid_from(&self) -> &str {
        &self.valid_from
    }
}

/// What an append also says about the message.
#[derive(Clone, Debug, Default)]
pub struct Links<'a> {
    pub run_id: Option<&'a str>,
    pub files: &'a [String],
}

pub struct TranscriptLedger {
    ledger: LedgerHandle,
    blob_threshold: usize,
}

fn summary_text(summary: &Payload) -> String {
    match summary.get("content") {
        Some(J::String(text)) => text.clone(),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

fn build_meta(meta: J, summary: &Payload) -> J {
    match meta {
        J::Object(mut m) => {
            m.insert(META_SUMMARY_KEY.into(), J::Object(summary.clone()));
            J::Object(m)
        }
        other => {
            let mut m = Map::new();
            m.insert(META_SUMMARY_KEY.into(), J::Object(summary.clone()));
            m.insert(META_VALUE_KEY.into(), other);
            J::Object(m)
        }
    }
}

/// Split a compaction's server `meta` into the caller's original meta and
/// the hidden summary message, when one was stored.
fn split_meta(meta: Option<J>) -> (J, Option<Payload>) {
    match meta {
        Some(J::Object(mut m)) => {
            let hidden = match m.remove(META_SUMMARY_KEY) {
                Some(J::Object(summary)) => Some(summary),
                _ => None,
            };
            let original = match m.remove(META_VALUE_KEY) {
                Some(value) => value,
                None => J::Object(m),
            };
            (original, hidden)
        }
        Some(other) => (other, None),
        None => (J::Null, None),
    }
}

/// One server entry as the shape this crate's callers expect.
fn entry_from_session(e: SessionEntry) -> Option<Entry> {
    let kind = EntryKind::parse(&e.kind)?;
    let (meta_original, hidden_summary) = split_meta(e.meta.clone());

    let mut message = Map::new();
    match kind {
        EntryKind::Message => {
            if let Some(J::Object(m)) = e.message.clone() {
                message = m;
            }
            if let Some(blob) = e.content_blob.as_deref().filter(|b| !b.is_empty()) {
                message.insert("content_blob".into(), json!(blob));
            }
        }
        EntryKind::Compaction => {
            if let Some(summary) = hidden_summary {
                message = summary;
            } else {
                message.insert("role".into(), json!("user"));
                message.insert("content".into(), json!(e.summary.clone().unwrap_or_default()));
            }
        }
        EntryKind::BranchSummary => {
            message.insert("role".into(), json!("user"));
            message.insert("content".into(), json!(e.summary.clone().unwrap_or_default()));
        }
    }

    let mut payload = Map::new();
    payload.insert("kind".into(), json!(kind.as_str()));
    payload.insert("conv".into(), json!(e.conv_id));
    payload.insert("seq".into(), json!(e.seq));
    payload.insert("parent".into(), e.parent.clone().map(J::String).unwrap_or(J::Null));
    payload.insert("at".into(), json!(e.at));
    payload.insert("message".into(), J::Object(message.clone()));
    payload.insert("run_id".into(), e.run_id.clone().map(J::String).unwrap_or(J::Null));
    match kind {
        EntryKind::Compaction => {
            payload.insert(
                "first_kept".into(),
                e.first_kept.clone().map(J::String).unwrap_or_else(|| json!("")),
            );
            payload.insert("meta".into(), meta_original);
        }
        EntryKind::BranchSummary => {
            payload.insert("from_leaf".into(), e.from_leaf.clone().map(J::String).unwrap_or(J::Null));
        }
        EntryKind::Message => {}
    }
    if e.redacted == Some(true) {
        payload.insert("redacted".into(), json!(true));
    }

    Some(Entry {
        id: e.id,
        kind,
        conv: e.conv_id,
        seq: e.seq,
        parent: e.parent,
        at: e.at,
        message,
        first_kept: e.first_kept,
        payload,
    })
}

fn unknown_code(err: &silk_okf::Error, code: &str) -> bool {
    err.code() == Some(code)
}

impl TranscriptLedger {
    /// `root`'s transcript in its session database
    /// (`<root>/.silk/session.okf`).
    pub async fn open(root: impl AsRef<Path>) -> Result<Self> {
        Self::open_at(LedgerRegistry::global(), LedgerKind::Transcript.path_in(root)).await
    }

    pub async fn open_at(registry: &LedgerRegistry, path: impl AsRef<Path>) -> Result<Self> {
        Ok(TranscriptLedger {
            ledger: registry.acquire(path, LedgerKind::Transcript).await?,
            blob_threshold: BLOB_THRESHOLD,
        })
    }

    /// Store content over `bytes` as a blob (tool results always are).
    pub fn blob_threshold(mut self, bytes: usize) -> Self {
        self.blob_threshold = bytes;
        self
    }

    pub fn handle(&self) -> &LedgerHandle {
        &self.ledger
    }

    fn error(&self, op: &str, source: silk_okf::Error) -> LedgerError {
        self.ledger.store().error(op, source)
    }

    /// A new, empty conversation; its id.
    pub async fn create(&self, title: &str, agent: &str) -> Result<String> {
        let ops = self.ledger.store().ops();
        let out = ops
            .transcript_create(&TranscriptCreateParams {
                title: Some(title.to_string()),
                agent: Some(agent.to_string()),
                ..Default::default()
            })
            .await
            .map_err(|e| self.error("transcript_create", e))?;
        Ok(out.conv_id)
    }

    /// The conversation's head now, or as it stood at `as_of`.
    pub async fn head(&self, conv: &str, as_of: Option<&str>) -> Result<Option<Head>> {
        let ops = self.ledger.store().ops();
        let out = match ops
            .transcript_head(&TranscriptHeadParams {
                conv_id: conv.to_string(),
                as_of: as_of.map(|ts| json!(ts)),
                ..Default::default()
            })
            .await
        {
            Ok(head) => head,
            Err(e) if unknown_code(&e, "UNKNOWN_CONVERSATION") => return Ok(None),
            Err(e) => return Err(self.error("transcript_head", e)),
        };
        Ok(Some(Head {
            leaf: out.leaf.filter(|leaf| !leaf.is_empty()),
            seq: out.seq,
            valid_from: out.valid_from.unwrap_or_default(),
        }))
    }

    /// One entry, as stored.
    pub async fn entry(&self, id: &str, as_of: Option<&str>) -> Result<Option<Entry>> {
        let ops = self.ledger.store().ops();
        let e = match ops
            .transcript_entry(&TranscriptEntryParams {
                id: id.to_string(),
                inline_blobs: Some(false),
                ..Default::default()
            })
            .await
        {
            Ok(e) => e,
            Err(e) if unknown_code(&e, "UNKNOWN_ENTRY") => return Ok(None),
            Err(e) => return Err(self.error("transcript_entry", e)),
        };
        if let Some(ts) = as_of {
            if !time::at_or_before(&e.at, ts) {
                return Ok(None);
            }
        }
        Ok(entry_from_session(e))
    }

    /// Append a message at the head; its id.
    pub async fn append(&self, conv: &str, message: Payload, links: Links<'_>) -> Result<String> {
        let ops = self.ledger.store().ops();
        let files = if links.files.is_empty() { None } else { Some(links.files.to_vec()) };
        let out = ops
            .transcript_append(&TranscriptAppendParams {
                conv_id: conv.to_string(),
                message: Some(J::Object(message)),
                run_id: links.run_id.filter(|r| !r.is_empty()).map(str::to_string),
                files,
                blob_threshold: Some(self.blob_threshold as i64),
                ..Default::default()
            })
            .await
            .map_err(|e| self.error("transcript_append", e))?;
        out.ids
            .into_iter()
            .next()
            .ok_or_else(|| LedgerError::Invalid("transcript_append returned no entry id".into()))
    }

    /// Record a compaction at the head: `summary` stands for every entry on
    /// the path before `first_kept`, which must be on the path and not
    /// itself a compaction.
    pub async fn compact(&self, conv: &str, summary: Payload, first_kept: &str, meta: J) -> Result<String> {
        let ops = self.ledger.store().ops();
        let text = summary_text(&summary);
        let out = ops
            .transcript_compact(&TranscriptCompactParams {
                conv_id: conv.to_string(),
                summary: text,
                first_kept: first_kept.to_string(),
                meta: Some(build_meta(meta, &summary)),
                ..Default::default()
            })
            .await
            .map_err(|e| self.error("transcript_compact", e))?;
        Ok(out.id)
    }

    /// Move the head to `to` (an entry id, or `None` for the empty start).
    /// With `summary`, a branch summary of what was left is written as the
    /// new head's child, so the next run is not blind to it. Returns the
    /// new leaf.
    pub async fn rewind(
        &self,
        conv: &str,
        to: Option<&str>,
        summary: Option<Payload>,
    ) -> Result<Option<String>> {
        let ops = self.ledger.store().ops();
        let text = summary.as_ref().map(summary_text);
        let out = ops
            .transcript_rewind(&TranscriptRewindParams {
                conv_id: conv.to_string(),
                to: to.map(str::to_string),
                summary: text,
                ..Default::default()
            })
            .await
            .map_err(|e| self.error("transcript_rewind", e))?;
        Ok(out.head.leaf.filter(|leaf| !leaf.is_empty()))
    }

    /// A new conversation that continues from `at` in this one, without
    /// copying anything: building its context walks across the boundary.
    pub async fn fork_in_place(&self, conv: &str, at: Option<&str>, title: &str) -> Result<String> {
        let ops = self.ledger.store().ops();
        let out = ops
            .transcript_fork(&TranscriptForkParams {
                conv_id: conv.to_string(),
                at: Some(at.unwrap_or("").to_string()),
                title: Some(title.to_string()),
                ..Default::default()
            })
            .await
            .map_err(|e| self.error("transcript_fork", e))?;
        Ok(out.conv_id)
    }

    /// Supersede an entry's content with nothing, keeping the fact that it
    /// existed.
    pub async fn redact(&self, id: &str) -> Result<()> {
        let ops = self.ledger.store().ops();
        match ops
            .transcript_redact(&TranscriptRedactParams { id: id.to_string(), ..Default::default() })
            .await
        {
            Ok(_) => Ok(()),
            Err(e) if unknown_code(&e, "UNKNOWN_ENTRY") => {
                Err(LedgerError::Invalid(format!("no transcript entry '{id}'")))
            }
            Err(e) => Err(self.error("transcript_redact", e)),
        }
    }

    /// The path from the root to the head, oldest first.
    pub async fn path(&self, conv: &str, as_of: Option<&str>) -> Result<Vec<Entry>> {
        let ops = self.ledger.store().ops();
        let out = match ops
            .transcript_path(&TranscriptPathParams {
                conv_id: conv.to_string(),
                as_of: as_of.map(|ts| json!(ts)),
                inline_blobs: Some(false),
                ..Default::default()
            })
            .await
        {
            Ok(out) => out,
            Err(e) if unknown_code(&e, "UNKNOWN_CONVERSATION") => return Ok(Vec::new()),
            Err(e) => return Err(self.error("transcript_path", e)),
        };
        let mut path = Vec::with_capacity(out.entries.len());
        for e in out.entries {
            if let Some(entry) = entry_from_session(e) {
                path.push(entry);
            }
        }
        Ok(path)
    }

    /// The messages the model sees: the newest compaction's summary, then
    /// the entries it keeps, blobs read back.
    pub async fn build_context(&self, conv: &str, as_of: Option<&str>) -> Result<Vec<Payload>> {
        let ops = self.ledger.store().ops();
        let ctx = match ops
            .transcript_context(&TranscriptContextParams {
                conv_id: conv.to_string(),
                as_of: as_of.map(|ts| json!(ts)),
                inline_blobs: Some(false),
                ..Default::default()
            })
            .await
        {
            Ok(ctx) => ctx,
            Err(e) if unknown_code(&e, "UNKNOWN_CONVERSATION") => return Ok(Vec::new()),
            Err(e) => return Err(self.error("transcript_context", e)),
        };
        let mut out = Vec::new();
        if let Some(compaction) = ctx.compaction {
            if let Some(entry) = entry_from_session(compaction) {
                out.push(self.hydrate(entry.message).await?);
            }
        }
        for e in ctx.entries {
            if let Some(entry) = entry_from_session(e) {
                out.push(self.hydrate(entry.message).await?);
            }
        }
        Ok(out)
    }

    /// Read a blob whole through chunked `blob_get` calls.
    async fn read_blob(&self, sha: &str) -> Result<Vec<u8>> {
        let ops = self.ledger.store().ops();
        let mut out = Vec::new();
        loop {
            let chunk = ops
                .blob_get(&BlobGetParams {
                    hash: sha.to_string(),
                    offset: Some(out.len() as i64),
                    len: Some(BLOB_CHUNK),
                    ..Default::default()
                })
                .await
                .map_err(|e| self.error("blob_get", e))?;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(chunk.data.as_bytes())
                .map_err(|e| LedgerError::Invalid(format!("transcript blob {sha} is not base64: {e}")))?;
            if bytes.is_empty() {
                break;
            }
            out.extend_from_slice(&bytes);
            if chunk.eof {
                break;
            }
        }
        Ok(out)
    }

    async fn hydrate(&self, mut m: Payload) -> Result<Payload> {
        if let Some(sha) = m.get("content_blob").and_then(J::as_str).map(str::to_string) {
            let bytes = self.read_blob(&sha).await?;
            let value = match m.get("content") {
                Some(J::String(_)) => J::String(String::from_utf8_lossy(&bytes).into_owned()),
                _ => serde_json::from_slice(&bytes).map_err(|e| {
                    LedgerError::Invalid(format!("transcript blob {sha} is not valid JSON: {e}"))
                })?,
            };
            m.insert("content".into(), value);
            m.remove("content_blob");
        }
        Ok(m)
    }
}
