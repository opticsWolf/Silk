// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The full context as a tree (T11, `docs/TRANSCRIPT_LEDGER_PLAN.md`;
//! SILK_RUST_PLAN §7.4, R6).
//!
//! One file per sandbox root, `<root>/transcript.macrame`. Every entry is a
//! concept that names its parent; a conversation's `head` names the leaf
//! and is superseded on every append, rewind and fork, never edited, so its
//! history is the conversation's navigation log. Nothing is deleted: a
//! rewind moves the head and the abandoned branch stays readable.
//!
//! | concept | id | payload |
//! |---|---|---|
//! | conversation | `conv:<id>` | `{kind, title, created_at, agent, parent_conv, fork_point}` |
//! | head | `head:<id>` | `{conv, leaf, seq}` |
//! | message | `msg:<id>:<seq>` | `{kind, conv, seq, parent, at, message, run_id}` |
//! | compaction | `cmp:<id>:<seq>` | the same, plus `first_kept` and `meta` |
//! | branch summary | `bsum:<id>:<seq>` | the same, plus `from_leaf` |
//!
//! Edges: `PARENT` (entry → parent), `INCONV` (entry → conversation),
//! `INRUN` (message → `run:<id>`, the history ledger's key), `TOUCHED`
//! (message → `file:<path>`), `REPLACES` (compaction → each entry it
//! stands for). An append is one atomic [`WriteBatch`]: the entry, its
//! edges and the new head land together or not at all.
//!
//! `message` is the turn as the caller holds it (silk-core's `Message`
//! serialized), returned by [`TranscriptLedger::build_context`] exactly.
//! A `content` over [`BLOB_THRESHOLD`] bytes, and every tool result, is
//! stored once as a Macrame blob and referenced by hash.
//!
//! A compaction is an entry *on the path*, after what it summarizes: the
//! newest compaction on the path stands for every entry before its
//! `first_kept` (T11 §5.2). T11 §5.4 hangs it off the last dropped message
//! instead, which would put it on a branch the head never walks.

use std::path::Path;

use macrame::graph::EdgeAssertion;
use macrame::{Database, WriteBatch};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value as J};

use crate::error::{LedgerError, Result};
use crate::history::{file_cid, run_cid};
use crate::registry::{LedgerHandle, LedgerKind, LedgerRegistry};
use crate::store::{self, Payload};

pub const EDGE_PARENT: &str = "PARENT";
pub const EDGE_IN_CONV: &str = "INCONV";
pub const EDGE_IN_RUN: &str = "INRUN";
pub const EDGE_TOUCHED: &str = "TOUCHED";
pub const EDGE_REPLACES: &str = "REPLACES";

/// Content above this many bytes is a blob (R6: over 4 KiB).
pub const BLOB_THRESHOLD: usize = 4096;
/// A path longer than this is a cycle, not a conversation.
const MAX_DEPTH: usize = 1_000_000;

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
    fn prefix(self) -> &'static str {
        match self {
            EntryKind::Message => "msg",
            EntryKind::Compaction => "cmp",
            EntryKind::BranchSummary => "bsum",
        }
    }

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

impl Entry {
    fn from_payload(id: &str, p: Payload) -> Option<Self> {
        let kind = EntryKind::parse(p.get("kind")?.as_str()?)?;
        let get = |k: &str| p.get(k).and_then(J::as_str).map(str::to_string);
        Some(Entry {
            id: id.to_string(),
            kind,
            conv: get("conv").unwrap_or_default(),
            seq: p.get("seq").and_then(J::as_i64).unwrap_or(0),
            parent: get("parent"),
            at: get("at").unwrap_or_default(),
            message: p.get("message").and_then(J::as_object).cloned().unwrap_or_default(),
            first_kept: get("first_kept"),
            payload: p,
        })
    }
}

/// Where a conversation stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Head {
    pub leaf: Option<String>,
    pub seq: i64,
    valid_from: String,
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

impl TranscriptLedger {
    /// `root`'s transcript (`<root>/transcript.macrame`).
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

    fn db(&self) -> &Database {
        self.ledger.db()
    }

    /// A new, empty conversation; its id.
    pub async fn create(&self, title: &str, agent: &str) -> Result<String> {
        self.new_conversation(title, agent, None, None).await
    }

    async fn new_conversation(
        &self,
        title: &str,
        agent: &str,
        parent_conv: Option<&str>,
        fork_point: Option<&str>,
    ) -> Result<String> {
        let db = self.db();
        let conv = macrame::util::generate_id();
        let start = store::now(db);
        let batch = WriteBatch::new()
            .concept(store::version(
                &conv_cid(&conv),
                title,
                &json!({
                    "kind": "conversation", "title": title, "created_at": store::now_iso(),
                    "agent": agent, "parent_conv": parent_conv, "fork_point": fork_point,
                }),
                &start,
            ))
            .concept(store::version(
                &head_cid(&conv),
                "head",
                &json!({"conv": conv, "leaf": fork_point, "seq": 0}),
                &start,
            ));
        db.write_batch(batch).await?;
        Ok(conv)
    }

    /// The conversation's head now, or as it stood at `as_of`.
    pub async fn head(&self, conv: &str, as_of: Option<&str>) -> Result<Option<Head>> {
        let Some(node) = store::concept(self.db(), &head_cid(conv), as_of).await? else {
            return Ok(None);
        };
        let p = store::payload(&node);
        Ok(Some(Head {
            leaf: p.get("leaf").and_then(J::as_str).map(str::to_string),
            seq: p.get("seq").and_then(J::as_i64).unwrap_or(0),
            valid_from: node.valid_from.clone().unwrap_or_default(),
        }))
    }

    async fn head_or_err(&self, conv: &str) -> Result<Head> {
        self.head(conv, None).await?.ok_or_else(|| LedgerError::Invalid(format!("no conversation '{conv}'")))
    }

    /// One entry, as stored.
    pub async fn entry(&self, id: &str, as_of: Option<&str>) -> Result<Option<Entry>> {
        Ok(store::concept(self.db(), id, as_of)
            .await?
            .and_then(|n| Entry::from_payload(id, store::payload(&n))))
    }

    /// Append a message at the head; its id.
    pub async fn append(&self, conv: &str, message: Payload, links: Links<'_>) -> Result<String> {
        let _decision = self.ledger.decide().await;
        let head = self.head_or_err(conv).await?;
        self.write_entry(conv, &head, EntryKind::Message, message, Map::new(), &[], links).await
    }

    /// Record a compaction at the head: `summary` stands for every entry on
    /// the path before `first_kept`, which must be on the path and not
    /// itself a compaction.
    pub async fn compact(&self, conv: &str, summary: Payload, first_kept: &str, meta: J) -> Result<String> {
        let _decision = self.ledger.decide().await;
        let head = self.head_or_err(conv).await?;
        let path = self.walk(head.leaf.as_deref(), None).await?;
        let window = context_window(&path);
        let Some(pos) = window.iter().position(|e| e.id == first_kept && e.kind != EntryKind::Compaction)
        else {
            return Err(LedgerError::Invalid(format!(
                "'{first_kept}' is not a message in the conversation's current context"
            )));
        };
        let replaced: Vec<String> = window[..pos].iter().map(|e| e.id.clone()).collect();
        let mut extra = Map::new();
        extra.insert("first_kept".into(), json!(first_kept));
        extra.insert("meta".into(), meta);
        self.write_entry(conv, &head, EntryKind::Compaction, summary, extra, &replaced, Links::default())
            .await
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
        let _decision = self.ledger.decide().await;
        let head = self.head_or_err(conv).await?;
        if let Some(id) = to {
            if self.entry(id, None).await?.is_none() {
                return Err(LedgerError::Invalid(format!("no transcript entry '{id}'")));
            }
        }
        let db = self.db();
        let start = self.start_after(&head)?;
        let moved = Head { leaf: to.map(str::to_string), seq: head.seq, valid_from: start.clone() };
        db.write_batch(WriteBatch::new().concept(head_version(conv, &moved, &start))).await?;
        let Some(summary) = summary else {
            return Ok(moved.leaf);
        };
        let mut extra = Map::new();
        extra.insert("from_leaf".into(), json!(head.leaf));
        let id = self
            .write_entry(conv, &moved, EntryKind::BranchSummary, summary, extra, &[], Links::default())
            .await?;
        Ok(Some(id))
    }

    /// A new conversation that continues from `at` in this one, without
    /// copying anything: building its context walks across the boundary.
    pub async fn fork_in_place(&self, conv: &str, at: Option<&str>, title: &str) -> Result<String> {
        let _decision = self.ledger.decide().await;
        let source = store::concept(self.db(), &conv_cid(conv), None)
            .await?
            .ok_or_else(|| LedgerError::Invalid(format!("no conversation '{conv}'")))?;
        if let Some(id) = at {
            if self.entry(id, None).await?.is_none() {
                return Err(LedgerError::Invalid(format!("no transcript entry '{id}'")));
            }
        }
        let agent = store::payload(&source).get("agent").and_then(J::as_str).unwrap_or("").to_string();
        self.new_conversation(title, &agent, Some(conv), at).await
    }

    /// Supersede an entry's content with nothing, keeping the fact that it
    /// existed. A blob it named stays in the file until Macrame can drop
    /// history; that is said here rather than promised away.
    pub async fn redact(&self, id: &str) -> Result<()> {
        let _decision = self.ledger.decide().await;
        let db = self.db();
        let node = store::concept(db, id, None)
            .await?
            .ok_or_else(|| LedgerError::Invalid(format!("no transcript entry '{id}'")))?;
        let mut p = store::payload(&node);
        if let Some(J::Object(m)) = p.get_mut("message") {
            m.insert("content".into(), json!(""));
            m.remove("content_blob");
        }
        p.insert("redacted".into(), json!(true));
        store::put(db, id, &node.title, &J::Object(p)).await?;
        Ok(())
    }

    /// The path from the root to the head, oldest first.
    pub async fn path(&self, conv: &str, as_of: Option<&str>) -> Result<Vec<Entry>> {
        let Some(head) = self.head(conv, as_of).await? else {
            return Ok(Vec::new());
        };
        self.walk(head.leaf.as_deref(), as_of).await
    }

    /// The messages the model sees: the path, with the newest compaction on
    /// it standing for everything before its `first_kept`, blobs read back.
    pub async fn build_context(&self, conv: &str, as_of: Option<&str>) -> Result<Vec<Payload>> {
        let path = self.path(conv, as_of).await?;
        let mut out = Vec::new();
        for e in context_window(&path) {
            out.push(self.hydrate(e.message.clone()).await?);
        }
        Ok(out)
    }

    async fn walk(&self, leaf: Option<&str>, as_of: Option<&str>) -> Result<Vec<Entry>> {
        let mut path = Vec::new();
        let mut next = leaf.map(str::to_string);
        while let Some(id) = next {
            if path.len() > MAX_DEPTH {
                return Err(LedgerError::Invalid(format!("transcript path through '{id}' does not end")));
            }
            let Some(e) = self.entry(&id, as_of).await? else {
                break;
            };
            next = e.parent.clone();
            path.push(e);
        }
        path.reverse();
        Ok(path)
    }

    async fn hydrate(&self, mut m: Payload) -> Result<Payload> {
        if let Some(sha) = m.get("content_blob").and_then(J::as_str).map(str::to_string) {
            let bytes = self
                .db()
                .blob_get(&sha)
                .await?
                .ok_or_else(|| LedgerError::Invalid(format!("transcript blob {sha} is missing")))?;
            m.insert("content".into(), json!(String::from_utf8_lossy(&bytes)));
            m.remove("content_blob");
        }
        Ok(m)
    }

    /// The head's next version must start after its open one.
    fn start_after(&self, head: &Head) -> Result<String> {
        let now = store::now(self.db());
        Ok(if head.valid_from.is_empty() { now } else { store::later(now, &store::after(&head.valid_from)?) })
    }

    #[allow(clippy::too_many_arguments)]
    async fn write_entry(
        &self,
        conv: &str,
        head: &Head,
        kind: EntryKind,
        mut message: Payload,
        extra: Payload,
        replaces: &[String],
        links: Links<'_>,
    ) -> Result<String> {
        let db = self.db();
        let seq = head.seq + 1;
        let id = format!("{}:{conv}:{seq}", kind.prefix());
        let start = self.start_after(head)?;

        let role = message.get("role").and_then(J::as_str).unwrap_or("").to_string();
        if let Some(J::String(content)) = message.get("content") {
            if content.len() > self.blob_threshold || (role == "tool" && !content.is_empty()) {
                let sha = db.blob_put(content.as_bytes()).await?;
                message.insert("content".into(), json!(""));
                message.insert("content_blob".into(), json!(sha));
            }
        }

        let mut payload = Map::new();
        payload.insert("kind".into(), json!(kind.as_str()));
        payload.insert("conv".into(), json!(conv));
        payload.insert("seq".into(), json!(seq));
        payload.insert("parent".into(), json!(head.leaf));
        payload.insert("at".into(), json!(store::now_iso()));
        payload.insert("message".into(), J::Object(message));
        payload.insert("run_id".into(), json!(links.run_id));
        payload.extend(extra);

        let title = format!("{} {seq}", if role.is_empty() { kind.as_str() } else { &role });
        let moved = Head { leaf: Some(id.clone()), seq, valid_from: start.clone() };
        let mut batch = WriteBatch::new()
            .concept(store::version(&id, &title, &J::Object(payload), &start))
            .concept(head_version(conv, &moved, &start));

        let mut edges: Vec<EdgeAssertion> = vec![store::edge(&id, &conv_cid(conv), EDGE_IN_CONV, &start)];
        if let Some(parent) = &head.leaf {
            edges.push(store::edge(&id, parent, EDGE_PARENT, &start));
        }
        for target in replaces {
            edges.push(store::edge(&id, target, EDGE_REPLACES, &start));
        }
        let mut stubs: Vec<(String, String, J)> = Vec::new();
        if let Some(run) = links.run_id.filter(|r| !r.is_empty()) {
            stubs.push((run_cid(run), run.to_string(), json!({"kind": "run", "run_id": run})));
            edges.push(store::edge(&id, &run_cid(run), EDGE_IN_RUN, &start));
        }
        for f in links.files {
            if stubs.iter().any(|(cid, _, _)| *cid == file_cid(f)) {
                continue;
            }
            stubs.push((file_cid(f), f.clone(), json!({"kind": "file", "path": f})));
            edges.push(store::edge(&id, &file_cid(f), EDGE_TOUCHED, &start));
        }
        let wanted: Vec<String> = stubs.iter().map(|(cid, _, _)| cid.clone()).collect();
        let present: Vec<String> =
            store::concepts(db, &wanted, None).await?.into_iter().map(|c| c.id).collect();
        for (cid, title, body) in stubs {
            if !present.contains(&cid) {
                batch = batch.concept(store::version(&cid, &title, &body, &start));
            }
        }
        for e in edges {
            batch = batch.edge(e);
        }
        db.write_batch(batch).await?;
        Ok(id)
    }
}

fn head_version(conv: &str, head: &Head, start: &str) -> macrame::ConceptUpsert {
    store::version(&head_cid(conv), "head", &json!({"conv": conv, "leaf": head.leaf, "seq": head.seq}), start)
}

/// The entries the model sees from a path: after the newest compaction,
/// its summary then everything from its `first_kept` on, compactions left
/// out.
fn context_window(path: &[Entry]) -> Vec<&Entry> {
    let Some(c) = path.iter().rposition(|e| e.kind == EntryKind::Compaction) else {
        return path.iter().collect();
    };
    let cmp = &path[c];
    let from =
        cmp.first_kept.as_deref().and_then(|fk| path[..c].iter().position(|e| e.id == fk)).unwrap_or(c);
    std::iter::once(cmp).chain(path[from..].iter().filter(|e| e.kind != EntryKind::Compaction)).collect()
}
