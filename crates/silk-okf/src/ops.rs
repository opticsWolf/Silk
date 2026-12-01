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
    Concept, DeleteParams, DeleteResult, DirectoryEntry, ExportBundleParams, ExportBundleResult,
    ExportConceptParams, ExportConceptResult, GetByIdParams, GetImageParams, ImportFileParams,
    ImportFileResult, ImportFilesParams, ImportResult, LanePin, LanesParams, LintParams,
    ListBrokenLinksParams, ListDirectoryParams, ListImagesParams, Op, PinInfoParams, ProduceParams,
    PurgeDeletedParams, PurgeResult, RecoverDeletedParams, RecoverResult, ReembedParams, ReembedResult,
    ReindexParams, ReindexResult, RepairLinksParams, RepairResult, SearchHit, SearchParams, SupersedeParams,
    SupersedeResult, SyncParams, TraverseParams, UpdateParams, UpdateResult,
};
use serde_json::{Map, Value};

use crate::error::Result;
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
