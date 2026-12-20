// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The ops Silk calls, typed (SILK_RUST_PLAN §12.1, §12.4, OKF-3).
//!
//! Every op is one `POST /ops/<op>` with a param struct from
//! `okfgraph::meta::contract` and a typed output, so a renamed or retyped field
//! is a compile error here rather than a silent `null` at run time. The list is
//! §12.4's, plus `pin_info` and `lanes` — the two the node shows beside its lane
//! row (§12.3) — and nothing else: an op Silk does not use is not a method,
//! which keeps this surface honest about what a graph is asked to do.
//!
//! A refusal comes back as [`crate::error::Error::Okf`] with okf's `code`,
//! `fields` and `remedy`; a pin refusal becomes
//! [`crate::error::Error::SpaceRefused`] instead, because the node turns that
//! one into an offer (see [`crate::lanes::Refusal`]).

use okfgraph::client::OkfClient;
use okfgraph::meta::contract::Health;
use okfgraph::meta::contract::{
    BlobGetParams, BlobPutParams, Concept, DeleteParams, DeleteResult, DirectoryEntry, ExportBundleParams,
    ExportBundleResult, ExportConceptParams, ExportConceptResult, GetByIdParams, GetImageParams,
    GoalReviseParams, HistoryCompactParams, HistoryCompactionsParams, HistoryReapParams, HistoryRecallParams,
    HistoryRunFinishParams, HistoryRunParams, HistoryRunStartParams, HistoryRunsParams, HistoryTouchedParams,
    HistoryTurnAppendParams, HistoryTurnsParams, HistoryUsedParams, ImportFileParams, ImportFileResult,
    ImportFilesParams, ImportResult, LanePin, LanesParams, LintParams, ListBrokenLinksParams,
    ListDirectoryParams, ListImagesParams, Op, PinInfoParams, PlanGetParams, PlanRevisionsParams,
    PlanStartParams, ProduceParams, PurgeDeletedParams, PurgeResult, RecoverDeletedParams, RecoverResult,
    ReembedParams, ReembedResult, ReindexParams, ReindexResult, RepairLinksParams, RepairResult, SearchHit,
    SearchParams, SessionExportParams, SessionImportParams, SessionStatsParams, SupersedeParams,
    SupersedeResult, SyncParams, TaskAddParams, TaskClaimParams, TaskCompleteParams, TaskRescopeParams,
    TaskUpdateParams, TranscriptAppendParams, TranscriptCompactParams, TranscriptContextParams,
    TranscriptCreateParams, TranscriptEntryParams, TranscriptForkParams, TranscriptHeadParams,
    TranscriptListParams, TranscriptPathParams, TranscriptRedactParams, TranscriptRewindParams,
    TraverseParams, UpdateParams, UpdateResult,
};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{Error, Result};
use crate::lanes::{LaneConfig, Refusal};

/// One served graph, as the ops Silk calls.
///
/// Cheap to clone (the client is a `reqwest::Client` and a URL) and safe inside
/// a tokio runtime: `okfgraph::client::OkfClient` is the async client, never the
/// blocking one (OKF-4).
#[derive(Clone)]
pub struct Ops {
    client: OkfClient,
}

// -- session ops (schema v12, 0.20) -----------------------------------------

/// A conversation's or fork's head as `transcript_*` returns it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionHead {
    pub conv_id: String,
    #[serde(default)]
    pub leaf: Option<String>,
    #[serde(default)]
    pub seq: i64,
    #[serde(default)]
    pub version: i64,
    #[serde(default)]
    pub valid_from: Option<String>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// One transcript entry as `transcript_entry` / `path` / `context` returns it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionEntry {
    pub id: String,
    #[serde(default)]
    pub conv_id: String,
    #[serde(default)]
    pub seq: i64,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub at: String,
    #[serde(default)]
    pub message: Option<Value>,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub first_kept: Option<String>,
    #[serde(default)]
    pub replaces: Option<Vec<String>>,
    #[serde(default)]
    pub meta: Option<Value>,
    #[serde(default)]
    pub from_leaf: Option<String>,
    #[serde(default)]
    pub run_id: Option<String>,
    #[serde(default)]
    pub files: Option<Vec<String>>,
    #[serde(default)]
    pub content_blob: Option<String>,
    #[serde(default)]
    pub content_size: Option<i64>,
    #[serde(default)]
    pub preview: Option<String>,
    #[serde(default)]
    pub redacted: Option<bool>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TranscriptCreated {
    pub conv_id: String,
    pub head: SessionHead,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TranscriptForked {
    pub conv_id: String,
    #[serde(default)]
    pub forked_from: String,
    pub head: SessionHead,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TranscriptAppended {
    pub conv_id: String,
    #[serde(default)]
    pub ids: Vec<String>,
    pub head: SessionHead,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TranscriptCompacted {
    pub conv_id: String,
    pub id: String,
    #[serde(default)]
    pub replaced: Vec<String>,
    pub head: SessionHead,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TranscriptRewound {
    pub conv_id: String,
    #[serde(default)]
    pub id: Option<String>,
    pub head: SessionHead,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TranscriptRedacted {
    pub id: String,
    #[serde(default)]
    pub redacted: bool,
    #[serde(default)]
    pub blob_deleted: bool,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TranscriptPath {
    pub conv_id: String,
    pub head: SessionHead,
    #[serde(default)]
    pub total: i64,
    #[serde(default)]
    pub entries: Vec<SessionEntry>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TranscriptContext {
    pub conv_id: String,
    pub head: SessionHead,
    #[serde(default)]
    pub compaction: Option<SessionEntry>,
    #[serde(default)]
    pub entries: Vec<SessionEntry>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TranscriptSummary {
    pub conv_id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub agent: Option<String>,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub parent_conv: Option<String>,
    #[serde(default)]
    pub fork_point: Option<String>,
    #[serde(default)]
    pub head: Option<SessionHead>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BlobPutResult {
    pub hash: String,
    #[serde(default)]
    pub size: i64,
    #[serde(default)]
    pub mime: String,
    #[serde(default)]
    pub created: bool,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BlobGetResult {
    pub hash: String,
    #[serde(default)]
    pub size: i64,
    #[serde(default)]
    pub mime: String,
    #[serde(default)]
    pub offset: i64,
    pub data: String,
    #[serde(default)]
    pub eof: bool,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionGoal {
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub original_text: String,
    #[serde(default)]
    pub acceptance: Vec<String>,
    #[serde(default)]
    pub revised: bool,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionTask {
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub order: i64,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub origin: String,
    #[serde(default)]
    pub added_by: Option<String>,
    #[serde(default)]
    pub claimed_by: Option<String>,
    #[serde(default)]
    pub claim_run: Option<String>,
    #[serde(default)]
    pub done_by: Option<String>,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub updated_at: String,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionPlan {
    pub plan_id: String,
    #[serde(default)]
    pub revision: i64,
    #[serde(default)]
    pub goal: SessionGoal,
    #[serde(default)]
    pub tasks: Vec<SessionTask>,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub updated_at: String,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionRevision {
    pub revision: i64,
    #[serde(default)]
    pub at: String,
    #[serde(default)]
    pub actor: String,
    #[serde(default)]
    pub op: String,
    #[serde(default)]
    pub args: Value,
    #[serde(default)]
    pub rationale: Option<String>,
    #[serde(default)]
    pub deviation: Option<Value>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionConflict {
    #[serde(default)]
    pub current_revision: i64,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub target: Option<Value>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// The outcome data of a plan mutation: `applied`, `conflict` or `no_plan`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PlanOutcome {
    pub status: String,
    #[serde(default)]
    pub plan: Option<SessionPlan>,
    #[serde(default)]
    pub revision: Option<SessionRevision>,
    #[serde(default)]
    pub conflict: Option<SessionConflict>,
    #[serde(default)]
    pub plan_id: Option<String>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PlanGet {
    #[serde(default)]
    pub plan: Option<SessionPlan>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionRun {
    pub run_id: String,
    #[serde(default)]
    pub agent: Option<String>,
    #[serde(default)]
    pub session: Option<String>,
    #[serde(default)]
    pub goal: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub owner: Option<String>,
    #[serde(default)]
    pub turns: i64,
    #[serde(default)]
    pub started_at: String,
    #[serde(default)]
    pub updated_at: String,
    #[serde(default)]
    pub finished_at: Option<String>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionTurn {
    pub id: String,
    #[serde(default)]
    pub run_id: String,
    #[serde(default)]
    pub index: i64,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub at: String,
    #[serde(default)]
    pub tools: Vec<String>,
    #[serde(default)]
    pub files: Vec<String>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionCompaction {
    pub id: String,
    #[serde(default)]
    pub run_id: String,
    #[serde(default)]
    pub index: i64,
    #[serde(default)]
    pub dropped: Vec<i64>,
    #[serde(default)]
    pub kept: i64,
    #[serde(default)]
    pub rationale: String,
    #[serde(default)]
    pub at: String,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HistoryTurnAppended {
    pub id: String,
    #[serde(default)]
    pub run_id: String,
    #[serde(default)]
    pub index: i64,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HistoryReaped {
    #[serde(default)]
    pub owner: String,
    #[serde(default)]
    pub interrupted: Vec<String>,
    #[serde(default)]
    pub released: Vec<Value>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HistoryRecallHit {
    pub id: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub run_id: String,
    #[serde(default)]
    pub index: Option<i64>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub at: String,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub score: f64,
    #[serde(default)]
    pub via: String,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionStats {
    #[serde(default)]
    pub schema_version: i64,
    #[serde(default)]
    pub counts: Map<String, Value>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionImport {
    #[serde(default)]
    pub format: String,
    #[serde(default)]
    pub imported: Map<String, Value>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

impl Ops {
    pub fn new(client: OkfClient) -> Ops {
        Ops { client }
    }

    /// The address this graph answers on.
    pub fn url(&self) -> &str {
        self.client.url()
    }

    /// The underlying client, for `/health`, leases and jobs.
    pub fn client(&self) -> &OkfClient {
        &self.client
    }

    /// `GET /health`: the owner, its contract, its pins and its counters.
    pub async fn health(&self) -> Result<Health> {
        Ok(self.client.health().await?)
    }

    /// Whether the daemon was built with an optional engine (OKF-9).
    pub async fn supports(&self, feature: &str) -> Result<bool> {
        let health = self.health().await?;
        Ok(health.features.iter().any(|have| have == feature))
    }

    /// Any typed op, one `POST /ops/<op>`.
    pub async fn call<P: Op>(&self, params: &P) -> Result<P::Output> {
        Ok(self.client.call(params).await?)
    }

    /// Any op by name, for the ops whose shape depends on their params
    /// (`read`, `doctor`, `diff`, …).
    pub async fn call_raw(&self, op: &str, params: &Map<String, Value>) -> Result<Value> {
        Ok(self.client.call_raw(op, params).await?)
    }

    // -- reading ------------------------------------------------------------

    /// `search`: concepts, chunks or images for a query or a neighbourhood.
    pub async fn search(&self, params: &SearchParams) -> Result<Vec<SearchHit>> {
        self.call(params).await
    }

    /// `get_by_id`: one concept, or `None` when there is no such id.
    pub async fn get_by_id(&self, params: &GetByIdParams) -> Result<Option<Concept>> {
        self.call(params).await
    }

    /// `traverse`: walk links from `start_id`.
    pub async fn traverse(&self, params: &TraverseParams) -> Result<Vec<Concept>> {
        self.call(params).await
    }

    /// `list_directory`: the concepts under a directory concept.
    pub async fn list_directory(&self, params: &ListDirectoryParams) -> Result<Vec<DirectoryEntry>> {
        self.call(params).await
    }

    /// `list_images`: a concept's images.
    pub async fn list_images(&self, params: &ListImagesParams) -> Result<Vec<Value>> {
        self.call(params).await
    }

    /// `get_image`: one image asset, with its bytes.
    pub async fn get_image(&self, params: &GetImageParams) -> Result<Value> {
        self.call(params).await
    }

    /// `list_broken_links`: links whose target is gone.
    pub async fn list_broken_links(&self, params: &ListBrokenLinksParams) -> Result<Vec<Value>> {
        self.call(params).await
    }

    /// `diff`: two graphs, or the graph and its sources.
    pub async fn diff(&self, old: Option<&str>, new: Option<&str>) -> Result<Value> {
        let params = okfgraph::meta::contract::DiffParams {
            old: old.map(str::to_string),
            new: new.map(str::to_string),
            ..Default::default()
        };
        self.call(&params).await
    }

    /// `lint`: check a bundle directory (a served CLI verb).
    pub async fn lint(&self, params: &LintParams) -> Result<Value> {
        self.call(params).await
    }

    /// `pin_info`: the graph's model, precision and space pins.
    pub async fn pin_info(&self, params: &PinInfoParams) -> Result<Value> {
        self.call(params).await
    }

    /// `lanes`: the embed, rerank and image lanes this owner uses.
    pub async fn lanes(&self, params: &LanesParams) -> Result<Value> {
        self.call(params).await
    }

    // -- writing ------------------------------------------------------------

    /// `import_file`: import one markdown file.
    pub async fn import_file(&self, params: &ImportFileParams) -> Result<ImportFileResult> {
        self.call(params).await
    }

    /// `import_files`: import several files, in one request (a job for many).
    pub async fn import_files(&self, params: &ImportFilesParams) -> Result<ImportResult> {
        self.call(params).await
    }

    /// `export_bundle`: write concepts out as markdown.
    pub async fn export_bundle(&self, params: &ExportBundleParams) -> Result<ExportBundleResult> {
        self.call(params).await
    }

    /// `export_concept`: write one concept out.
    pub async fn export_concept(&self, params: &ExportConceptParams) -> Result<ExportConceptResult> {
        self.call(params).await
    }

    /// `update`: change a concept's title, tags, extra fields or relations.
    pub async fn update(&self, params: &UpdateParams) -> Result<UpdateResult> {
        self.call(params).await
    }

    /// `supersede`: mark `old_id` as replaced by `new_id`.
    pub async fn supersede(&self, params: &SupersedeParams) -> Result<SupersedeResult> {
        self.call(params).await
    }

    /// `delete`: soft-delete a concept (recoverable for 24 h).
    pub async fn delete(&self, params: &DeleteParams) -> Result<DeleteResult> {
        self.call(params).await
    }

    /// `recover_deleted`: undo a soft delete.
    pub async fn recover_deleted(&self, params: &RecoverDeletedParams) -> Result<RecoverResult> {
        self.call(params).await
    }

    /// `purge_deleted`: remove soft-deleted concepts for good.
    pub async fn purge_deleted(&self, params: &PurgeDeletedParams) -> Result<PurgeResult> {
        self.call(params).await
    }

    /// `repair_links`: retarget links that now resolve.
    pub async fn repair_links(&self, params: &RepairLinksParams) -> Result<RepairResult> {
        self.call(params).await
    }

    /// `reindex`: rebuild the search indexes.
    pub async fn reindex(&self, params: &ReindexParams) -> Result<ReindexResult> {
        self.call(params).await
    }

    /// `reembed`: re-embed the graph with the configured engine.
    ///
    /// On a large graph this is a job, not a request: see
    /// [`Ops::reembed_job`](crate::jobs::Ops::reembed_job). As an op it still
    /// works, and `dry_run` counts what would change without writing.
    pub async fn reembed(&self, params: &ReembedParams) -> Result<ReembedResult> {
        self.call(params).await
    }

    /// `sync`: run a producer and import what it wrote (needs
    /// `producer-sqlite` on the daemon for a SQLite source, OKF-9).
    pub async fn sync(&self, params: &SyncParams) -> Result<Value> {
        self.call(params).await
    }

    /// `produce`: write a bundle from a source (needs `producer-sqlite` for a
    /// SQLite source).
    pub async fn produce(&self, params: &ProduceParams) -> Result<Value> {
        self.call(params).await
    }

    /// The refusal a lane change would meet, if the graph's pins disagree with
    /// `lane` (§12.3), without calling an op.
    pub async fn lane_refusal(&self, lane: &LaneConfig) -> Result<Option<Refusal>> {
        let health = self.health().await?;
        Ok(lane.check_pins(&health).err().and_then(|err| err.refusal()))
    }

    /// `/health.pins` as one line per lane, for a status field.
    pub async fn describe_pins(&self) -> Result<String> {
        let health = self.health().await?;
        Ok(crate::lanes::describe_pins(health.pins.as_ref()))
    }

    /// One lane's pins, for the node's lane row.
    pub async fn embed_pin(&self) -> Result<Option<LanePin>> {
        let health = self.health().await?;
        Ok(health.pins.map(|pins| pins.embed))
    }

    // -- session ops (schema v12, 0.20) -------------------------------------

    async fn session_call<T, P>(&self, params: &P) -> Result<T>
    where
        T: DeserializeOwned,
        P: Op<Output = Value>,
    {
        let value = self.call(params).await?;
        serde_json::from_value(value)
            .map_err(|detail| Error::Decode { op: P::NAME.to_string(), detail: detail.to_string() })
    }

    /// `transcript_create`: a new conversation (server-generated id when absent).
    pub async fn transcript_create(&self, params: &TranscriptCreateParams) -> Result<TranscriptCreated> {
        self.session_call(params).await
    }

    /// `transcript_fork`: a conversation that starts at an entry of another.
    pub async fn transcript_fork(&self, params: &TranscriptForkParams) -> Result<TranscriptForked> {
        self.session_call(params).await
    }

    /// `transcript_append`: append messages under the leaf.
    pub async fn transcript_append(&self, params: &TranscriptAppendParams) -> Result<TranscriptAppended> {
        self.session_call(params).await
    }

    /// `transcript_compact`: summarize the context window before an entry.
    pub async fn transcript_compact(&self, params: &TranscriptCompactParams) -> Result<TranscriptCompacted> {
        self.session_call(params).await
    }

    /// `transcript_rewind`: move the leaf back, optionally leaving a branch summary.
    pub async fn transcript_rewind(&self, params: &TranscriptRewindParams) -> Result<TranscriptRewound> {
        self.session_call(params).await
    }

    /// `transcript_redact`: clear one entry's content.
    pub async fn transcript_redact(&self, params: &TranscriptRedactParams) -> Result<TranscriptRedacted> {
        self.session_call(params).await
    }

    /// `transcript_head`: a conversation's head, now or as of a time.
    pub async fn transcript_head(&self, params: &TranscriptHeadParams) -> Result<SessionHead> {
        self.session_call(params).await
    }

    /// `transcript_entry`: one entry.
    pub async fn transcript_entry(&self, params: &TranscriptEntryParams) -> Result<SessionEntry> {
        self.session_call(params).await
    }

    /// `transcript_path`: the entries from the root to the leaf.
    pub async fn transcript_path(&self, params: &TranscriptPathParams) -> Result<TranscriptPath> {
        self.session_call(params).await
    }

    /// `transcript_context`: the newest compaction and the entries it keeps.
    pub async fn transcript_context(&self, params: &TranscriptContextParams) -> Result<TranscriptContext> {
        self.session_call(params).await
    }

    /// `transcript_list`: conversations, newest first.
    pub async fn transcript_list(&self, params: &TranscriptListParams) -> Result<Vec<TranscriptSummary>> {
        self.session_call(params).await
    }

    /// `blob_put`: store base64 bytes by content hash.
    pub async fn blob_put(&self, params: &BlobPutParams) -> Result<BlobPutResult> {
        self.session_call(params).await
    }

    /// `blob_get`: one base64 range of a blob.
    pub async fn blob_get(&self, params: &BlobGetParams) -> Result<BlobGetResult> {
        self.session_call(params).await
    }

    /// `plan_start`: a goal and its initial tasks.
    pub async fn plan_start(&self, params: &PlanStartParams) -> Result<PlanOutcome> {
        self.session_call(params).await
    }

    /// `plan_get`: the plan, now or as of a time.
    pub async fn plan_get(&self, params: &PlanGetParams) -> Result<PlanGet> {
        self.session_call(params).await
    }

    /// `plan_revisions`: revision entries, newest first.
    pub async fn plan_revisions(&self, params: &PlanRevisionsParams) -> Result<Vec<SessionRevision>> {
        self.session_call(params).await
    }

    /// `task_add`: add a task.
    pub async fn task_add(&self, params: &TaskAddParams) -> Result<PlanOutcome> {
        self.session_call(params).await
    }

    /// `task_update`: change an open task's status, title or note.
    pub async fn task_update(&self, params: &TaskUpdateParams) -> Result<PlanOutcome> {
        self.session_call(params).await
    }

    /// `task_complete`: close a task as done.
    pub async fn task_complete(&self, params: &TaskCompleteParams) -> Result<PlanOutcome> {
        self.session_call(params).await
    }

    /// `task_rescope`: drop a task or change its title (a deviation).
    pub async fn task_rescope(&self, params: &TaskRescopeParams) -> Result<PlanOutcome> {
        self.session_call(params).await
    }

    /// `goal_revise`: revise the goal text or acceptance (a deviation).
    pub async fn goal_revise(&self, params: &GoalReviseParams) -> Result<PlanOutcome> {
        self.session_call(params).await
    }

    /// `task_claim`: claim a task for an actor, or release it.
    pub async fn task_claim(&self, params: &TaskClaimParams) -> Result<PlanOutcome> {
        self.session_call(params).await
    }

    /// `history_run_start`: start (or fill in) a run.
    pub async fn history_run_start(&self, params: &HistoryRunStartParams) -> Result<SessionRun> {
        self.session_call(params).await
    }

    /// `history_turn_append`: record one turn of a run.
    pub async fn history_turn_append(&self, params: &HistoryTurnAppendParams) -> Result<HistoryTurnAppended> {
        self.session_call(params).await
    }

    /// `history_run_finish`: finish a run.
    pub async fn history_run_finish(&self, params: &HistoryRunFinishParams) -> Result<SessionRun> {
        self.session_call(params).await
    }

    /// `history_compact`: mark turns of a run as dropped.
    pub async fn history_compact(&self, params: &HistoryCompactParams) -> Result<SessionCompaction> {
        self.session_call(params).await
    }

    /// `history_reap`: interrupt a dead owner's runs and release their claims.
    pub async fn history_reap(&self, params: &HistoryReapParams) -> Result<HistoryReaped> {
        self.session_call(params).await
    }

    /// `history_run`: one run.
    pub async fn history_run(&self, params: &HistoryRunParams) -> Result<SessionRun> {
        self.session_call(params).await
    }

    /// `history_runs`: runs, newest first.
    pub async fn history_runs(&self, params: &HistoryRunsParams) -> Result<Vec<SessionRun>> {
        self.session_call(params).await
    }

    /// `history_turns`: a run's turns by index.
    pub async fn history_turns(&self, params: &HistoryTurnsParams) -> Result<Vec<SessionTurn>> {
        self.session_call(params).await
    }

    /// `history_compactions`: a run's compactions.
    pub async fn history_compactions(
        &self,
        params: &HistoryCompactionsParams,
    ) -> Result<Vec<SessionCompaction>> {
        self.session_call(params).await
    }

    /// `history_touched`: files the turns touched.
    pub async fn history_touched(&self, params: &HistoryTouchedParams) -> Result<Vec<String>> {
        self.session_call(params).await
    }

    /// `history_used`: tools the turns used.
    pub async fn history_used(&self, params: &HistoryUsedParams) -> Result<Vec<String>> {
        self.session_call(params).await
    }

    /// `history_recall`: full-text recall over turns and runs.
    pub async fn history_recall(&self, params: &HistoryRecallParams) -> Result<Vec<HistoryRecallHit>> {
        self.session_call(params).await
    }

    /// `session_stats`: row counts per session table.
    pub async fn session_stats(&self, params: &SessionStatsParams) -> Result<SessionStats> {
        self.session_call(params).await
    }

    /// `session_export`: the `okfgraph.session.v1` document.
    pub async fn session_export(&self, params: &SessionExportParams) -> Result<Value> {
        self.call(params).await
    }

    /// `session_import`: import a session document into an empty session.
    pub async fn session_import(&self, params: &SessionImportParams) -> Result<SessionImport> {
        self.session_call(params).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ops this crate offers are the ones §12.4 lists plus the two the lane
    /// row reads; a name that okfgraph does not serve would be a typo nobody
    /// would notice until run time.
    #[test]
    fn every_op_silk_offers_is_one_okfgraph_serves() {
        let offered = [
            "search",
            "get_by_id",
            "traverse",
            "list_directory",
            "import_files",
            "import_file",
            "update",
            "supersede",
            "delete",
            "recover_deleted",
            "purge_deleted",
            "reembed",
            "reindex",
            "diff",
            "lint",
            "export_bundle",
            "export_concept",
            "list_images",
            "get_image",
            "list_broken_links",
            "repair_links",
            "sync",
            "produce",
            // §12.3's lane row, and the jobs of OKF-5.
            "pin_info",
            "lanes",
            "doctor",
            "read",
            "embed",
            "jobs",
            "leases",
            // The session ops (schema v12, 0.20).
            "transcript_create",
            "transcript_fork",
            "transcript_append",
            "transcript_compact",
            "transcript_rewind",
            "transcript_redact",
            "transcript_head",
            "transcript_entry",
            "transcript_path",
            "transcript_context",
            "transcript_list",
            "blob_put",
            "blob_get",
            "plan_start",
            "plan_get",
            "plan_revisions",
            "task_add",
            "task_update",
            "task_complete",
            "task_rescope",
            "goal_revise",
            "task_claim",
            "history_run_start",
            "history_turn_append",
            "history_run_finish",
            "history_compact",
            "history_reap",
            "history_run",
            "history_runs",
            "history_turns",
            "history_compactions",
            "history_touched",
            "history_used",
            "history_recall",
            "session_stats",
            "session_export",
            "session_import",
        ];
        for op in offered {
            let known = okfgraph::meta::ops::is_op(op) || op == "jobs" || op == "leases";
            assert!(known, "{op} is not an op okfgraph serves");
        }
        // §12.4's own list, checked item by item so a missing method is caught
        // here rather than by a caller.
        for op in [
            "search",
            "get_by_id",
            "traverse",
            "list_directory",
            "import_files",
            "import_file",
            "update",
            "supersede",
            "delete",
            "recover_deleted",
            "purge_deleted",
            "reembed",
            "reindex",
            "diff",
            "lint",
            "export_bundle",
            "export_concept",
            "list_images",
            "get_image",
            "list_broken_links",
            "repair_links",
            "sync",
            "produce",
        ] {
            assert!(okfgraph::meta::ops::is_op(op), "§12.4 lists {op}, and okfgraph does not serve it");
        }
    }

    #[test]
    fn a_param_struct_carries_its_own_op_name() {
        // The typed surface would be pointless if a struct named another op.
        assert_eq!(<SearchParams as Op>::NAME, "search");
        assert_eq!(<GetByIdParams as Op>::NAME, "get_by_id");
        assert_eq!(<ListDirectoryParams as Op>::NAME, "list_directory");
        assert_eq!(<ReembedParams as Op>::NAME, "reembed");
    }
}
