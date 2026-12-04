// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The kind registry (§15.1): kind id → declaration, constructor, migration and
//! the V6 classes it replaces.
//!
//! One table, [`catalog`], because three readers need the same answer and must
//! not disagree: `weave-silk` registers every kind with Weave's `Catalog`,
//! `silk-cli` lists them, and the V6 fixture harness resolves a saved class to
//! the kind that replaces it. A kind is one [`KindEntry`] declared in its own
//! module (`kinds::task::ENTRY`), and its `supersedes` list is held to its
//! declaration's `meta.supersedes` by a test, so the two cannot drift.
//!
//! ## The two aliases (§15.1 rows 28-29)
//!
//! `SilkOnnxEmbedderNode` and `SilkOnnxRerankerNode` are the two deprecated
//! ONNX classes. They do not become kinds of their own: they load as
//! `silk.onnx_loader` with the `role` control set by migration. That is a
//! different question from `supersedes` — a class that *becomes* a kind needs no
//! extra state, a class that becomes one *role* of a kind does — so the aliases
//! sit in their own table, [`ALIASES`], and
//! [`migrate_for_class`](crate::registry::migrate_for_class) applies the role
//! after the kind's own migration.

use serde_json::{Map, Value};

use crate::kernel::SilkKernel;

/// One node kind.
pub struct KindEntry {
    /// The kind id, `silk.<name>`.
    pub id: &'static str,
    /// The `weave-declaration-1` JSON text (`declarations/<kind>.json`).
    pub declaration: &'static str,
    /// A new kernel for one node of this kind.
    pub make: fn() -> Box<dyn SilkKernel>,
    /// §18's V6 state migration: `(from_version, state)` → this kind's state.
    pub migrate: fn(u32, Value) -> Value,
    /// The V6 classes this kind replaces; `== meta.supersedes` of the
    /// declaration, held by a test.
    pub supersedes: &'static [&'static str],
    /// V6 ports the migration drops (Python's `migrate_state` removing them
    /// from `state.inputs`), for the fixture harness.
    pub dropped_ports: &'static [&'static str],
    /// V6 ports the migration renames: `(from, to)`.
    pub renamed_ports: &'static [(&'static str, &'static str)],
}

impl KindEntry {
    /// The declaration, parsed.
    pub fn declaration(&self) -> Value {
        crate::kinds::parse_declaration(self.declaration)
    }
}

impl std::fmt::Debug for KindEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KindEntry")
            .field("id", &self.id)
            .field("supersedes", &self.supersedes)
            .finish_non_exhaustive()
    }
}

/// What a V6 class loads as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassKind {
    /// The V6 class name, as a `.weave` file saves it.
    pub class: &'static str,
    /// The kind id it loads as.
    pub kind: &'static str,
    /// The `role` the migration sets, for an alias (§15.1 rows 28-29).
    pub role: Option<&'static str>,
}

/// Every kind, in **§15.1's row order** — which is [`INVENTORY`]'s order.
///
/// One order for the whole file, because [`catalog`] is what `silk-cli` lists
/// and what a person compares against the plan: a registration order that grew
/// group by group reads like three half-lists interleaved, and the row number is
/// the one handle §15.1 gives every kind. A test holds the two tables to the
/// same order.
pub const KINDS: &[KindEntry] = &[
    crate::kinds::agent::ENTRY,
    crate::kinds::orchestrator::ENTRY,
    crate::kinds::worker::ENTRY,
    crate::kinds::prompt::ENTRY,
    crate::kinds::chat_display::ENTRY,
    crate::kinds::toolbox::ENTRY,
    crate::kinds::toolset::ENTRY,
    crate::kinds::role::ENTRY,
    crate::kinds::toolchain::ENTRY,
    crate::kinds::task::ENTRY,
    crate::kinds::task_hub::ENTRY,
    crate::kinds::plan_viewer::ENTRY,
    crate::kinds::hook_monitor::ENTRY,
    crate::kinds::gguf_loader::ENTRY,
    crate::kinds::pool_monitor::ENTRY,
    crate::kinds::inference_settings::ENTRY,
    crate::kinds::endpoint::ENTRY,
    crate::kinds::model::ENTRY,
    crate::kinds::model_endpoint::ENTRY,
    crate::kinds::opencode::ZEN_ENTRY,
    crate::kinds::opencode::GO_ENTRY,
    crate::kinds::model_fallback::ENTRY,
    crate::kinds::hf_cache::ENTRY,
    crate::kinds::hf_download::ENTRY,
    crate::kinds::embedder_loader::ENTRY,
    crate::kinds::reranker_loader::ENTRY,
    crate::kinds::onnx_loader::ENTRY,
    crate::kinds::classifier_loader::ENTRY,
    crate::kinds::jev_loader::ENTRY,
    crate::kinds::classifier::ENTRY,
    crate::kinds::ensemble::ENTRY,
    crate::kinds::knowledge_graph::ENTRY,
    crate::kinds::mcp_server::ENTRY,
    crate::kinds::mcp_aggregator::ENTRY,
    crate::kinds::document_nodes::DOCUMENT_ENTRY,
    crate::kinds::document_nodes::EXCEL_ENTRY,
    crate::kinds::document_nodes::JATS_ENTRY,
    crate::kinds::converter_settings::ENTRY,
];

/// §15.1's whole inventory: the 40 V6 classes and the 38 kinds they become.
///
/// It is here, and not only in the written kinds, because it is V6's contract
/// with us rather than a list of what exists: a saved graph names one of these
/// classes, and the loader has to say which kind it *should* be even when that
/// kind is still pending (the fixture harness reports exactly that). Three
/// classes share `silk.onnx_loader` — the loader itself and two deprecated
/// one-role aliases (rows 27–29).
pub const INVENTORY: &[ClassKind] = &[
    ClassKind { class: "SilkAgentNode", kind: "silk.agent", role: None },
    ClassKind { class: "SilkOrchestratorNode", kind: "silk.orchestrator", role: None },
    ClassKind { class: "SilkWorkerNode", kind: "silk.worker", role: None },
    ClassKind { class: "SilkPromptNode", kind: "silk.prompt", role: None },
    ClassKind { class: "ChatDisplayNode", kind: "silk.chat_display", role: None },
    ClassKind { class: "SilkToolBoxNode", kind: "silk.toolbox", role: None },
    ClassKind { class: "SilkToolSetNode", kind: "silk.toolset", role: None },
    ClassKind { class: "SilkRoleNode", kind: "silk.role", role: None },
    ClassKind { class: "ToolchainNode", kind: "silk.toolchain", role: None },
    ClassKind { class: "SilkTaskNode", kind: "silk.task", role: None },
    ClassKind { class: "SilkTaskHubNode", kind: "silk.task_hub", role: None },
    ClassKind { class: "SilkPlanViewerNode", kind: "silk.plan_viewer", role: None },
    ClassKind { class: "SilkHookMonitorNode", kind: "silk.hook_monitor", role: None },
    ClassKind { class: "GGUFLNode", kind: "silk.gguf_loader", role: None },
    ClassKind { class: "PoolMonitorNode", kind: "silk.pool_monitor", role: None },
    ClassKind { class: "AgentInferenceSettingsNode", kind: "silk.inference_settings", role: None },
    ClassKind { class: "SilkEndpointNode", kind: "silk.endpoint", role: None },
    ClassKind { class: "SilkModelNode", kind: "silk.model", role: None },
    ClassKind { class: "SilkModelEndpointNode", kind: "silk.model_endpoint", role: None },
    ClassKind { class: "SilkOpenCodeZenNode", kind: "silk.opencode_zen", role: None },
    ClassKind { class: "SilkOpenCodeGoNode", kind: "silk.opencode_go", role: None },
    ClassKind { class: "SilkModelFallbackNode", kind: "silk.model_fallback", role: None },
    ClassKind { class: "SilkHFCacheNode", kind: "silk.hf_cache", role: None },
    ClassKind { class: "SilkHFDownloadNode", kind: "silk.hf_download", role: None },
    ClassKind { class: "EmbedderLoaderNode", kind: "silk.embedder_loader", role: None },
    ClassKind { class: "RerankerLoaderNode", kind: "silk.reranker_loader", role: None },
    ClassKind { class: "OnnxLoaderNode", kind: "silk.onnx_loader", role: None },
    ClassKind { class: "SilkOnnxEmbedderNode", kind: "silk.onnx_loader", role: Some("embedding") },
    ClassKind { class: "SilkOnnxRerankerNode", kind: "silk.onnx_loader", role: Some("reranker") },
    ClassKind { class: "ClassifierLoaderNode", kind: "silk.classifier_loader", role: None },
    ClassKind { class: "JevLoaderNode", kind: "silk.jev_loader", role: None },
    ClassKind { class: "SilkClassifierNode", kind: "silk.classifier", role: None },
    ClassKind { class: "SilkEnsembleNode", kind: "silk.ensemble", role: None },
    ClassKind { class: "SilkKnowledgeGraphNode", kind: "silk.knowledge_graph", role: None },
    ClassKind { class: "SilkMCPServerNode", kind: "silk.mcp_server", role: None },
    ClassKind { class: "SilkMCPAggregatorNode", kind: "silk.mcp_aggregator", role: None },
    ClassKind { class: "SilkDocumentConverterNode", kind: "silk.document_converter", role: None },
    ClassKind { class: "SilkExcelConverterNode", kind: "silk.excel_converter", role: None },
    ClassKind { class: "SilkJatsConverterNode", kind: "silk.jats_converter", role: None },
    ClassKind { class: "SilkConverterSettingsNode", kind: "silk.converter_settings", role: None },
];

/// The two deprecated ONNX classes: one kind, two roles (§15.1 rows 28-29).
pub const ALIASES: &[ClassKind] = &[
    ClassKind { class: "SilkOnnxEmbedderNode", kind: "silk.onnx_loader", role: Some("embedding") },
    ClassKind { class: "SilkOnnxRerankerNode", kind: "silk.onnx_loader", role: Some("reranker") },
];

/// Every kind, for a catalog listing.
pub fn catalog() -> &'static [KindEntry] {
    KINDS
}

/// The kind called *id*, if it is written yet.
pub fn kind(id: &str) -> Option<&'static KindEntry> {
    KINDS.iter().find(|entry| entry.id == id)
}

/// §15.1's inventory: every V6 class and the kind it loads as.
pub fn class_kinds() -> Vec<ClassKind> {
    INVENTORY.to_vec()
}

/// What the V6 class *class* loads as: its kind, and the role an alias pins.
pub fn kind_for_class(class: &str) -> Option<ClassKind> {
    class_kinds().into_iter().find(|found| found.class == class)
}

/// A V6 class's state, migrated to the kind that replaces it (§18).
///
/// The kind's own [`KindEntry::migrate`] runs first — a class that becomes a
/// kind needs nothing else — and then, for an alias, the `role` the class
/// pinned is set on the migrated state: `SilkOnnxEmbedderNode` becomes
/// `silk.onnx_loader` with `role: embedding`, `SilkOnnxRerankerNode` with
/// `role: reranker`. A class whose kind is not written yet keeps its state as it
/// came, with the role applied if it has one, so the caller can still report it.
pub fn migrate_for_class(class: &str, from_version: u32, state: Value) -> Option<(ClassKind, Value)> {
    let found = kind_for_class(class)?;
    let mut state = match kind(found.kind) {
        Some(entry) => (entry.migrate)(from_version, state),
        None => state,
    };
    if let Some(role) = found.role {
        if !state.is_object() {
            state = Value::Object(Map::new());
        }
        if let Some(map) = state.as_object_mut() {
            map.insert("role".to_string(), Value::String(role.to_string()));
        }
    }
    Some((found, state))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract;
    use crate::declaration;
    use serde_json::json;
    use std::collections::BTreeSet;

    #[test]
    fn every_kind_declares_the_classes_the_registry_says_it_replaces() {
        for entry in catalog() {
            assert_eq!(
                declaration::supersedes(&entry.declaration()),
                entry.supersedes,
                "{}: meta.supersedes and KindEntry.supersedes disagree",
                entry.id
            );
            assert_eq!(declaration::kind(&entry.declaration()), Some(entry.id));
            assert_eq!(contract::violations(&entry.declaration()), Vec::<String>::new());
        }
    }

    #[test]
    fn a_kind_id_is_found_and_an_unknown_one_is_not() {
        assert!(kind("silk.task").is_some());
        assert!(kind("silk.nonsense").is_none());
        for entry in catalog() {
            assert!(entry.id.starts_with("silk."), "{}", entry.id);
        }
    }

    #[test]
    fn no_v6_class_loads_as_two_kinds() {
        let mut seen = BTreeSet::new();
        for found in class_kinds() {
            assert!(
                seen.insert(found.class),
                "{} is claimed twice; a V6 class must load as one kind",
                found.class
            );
        }
    }

    #[test]
    fn the_inventory_is_forty_classes_and_thirty_eight_kinds() {
        let classes = class_kinds();
        assert_eq!(classes.len(), 40, "§15.1: 40 V6 classes");
        let kinds: BTreeSet<&str> = classes.iter().map(|found| found.kind).collect();
        assert_eq!(kinds.len(), 38, "§15.1: 38 kinds, plus 2 aliases on one of them");
        let roles: Vec<ClassKind> = classes.into_iter().filter(|found| found.role.is_some()).collect();
        assert_eq!(roles, ALIASES, "the two role rows are the aliases");
    }

    #[test]
    fn every_written_kind_is_a_row_of_the_inventory() {
        for entry in catalog() {
            let claimed: Vec<&str> = class_kinds()
                .into_iter()
                .filter(|found| found.kind == entry.id && found.role.is_none())
                .map(|found| found.class)
                .collect();
            assert_eq!(
                claimed, entry.supersedes,
                "{}: KindEntry.supersedes and §15.1's inventory disagree",
                entry.id
            );
        }
    }

    /// §15.1's rows are numbered, and `INVENTORY` follows them: so does
    /// `KINDS`, which makes `catalog()` a reading of the plan rather than of the
    /// order the kinds happened to be written in.
    #[test]
    fn the_catalog_follows_the_row_order_of_the_inventory() {
        let row_of = |kind_id: &str| {
            class_kinds()
                .into_iter()
                .position(|found| found.kind == kind_id && found.role.is_none())
                .unwrap_or_else(|| panic!("{kind_id} is not a row of §15.1's inventory"))
        };
        let rows: Vec<usize> = catalog().iter().map(|entry| row_of(entry.id)).collect();
        let mut sorted = rows.clone();
        sorted.sort_unstable();
        assert_eq!(rows, sorted, "KINDS follows §15.1's row order, which is INVENTORY's");
    }

    #[test]
    fn the_onnx_aliases_map_to_one_kind_with_a_role() {
        let embedder = kind_for_class("SilkOnnxEmbedderNode").unwrap();
        assert_eq!(embedder.kind, "silk.onnx_loader");
        assert_eq!(embedder.role, Some("embedding"));
        let reranker = kind_for_class("SilkOnnxRerankerNode").unwrap();
        assert_eq!(reranker.kind, "silk.onnx_loader");
        assert_eq!(reranker.role, Some("reranker"));
        assert!(kind_for_class("FolderPathInputNode").is_none());
    }

    #[test]
    fn an_alias_role_is_set_after_the_kinds_own_migration() {
        // `silk.onnx_loader` is written, so the alias's widget_data lands on the
        // loader's controls first, and the role the class pinned is set on top.
        let (_found, state) =
            migrate_for_class("SilkOnnxEmbedderNode", 3, json!({"widget_data": {"model_id": "bge-m3"}}))
                .unwrap();
        assert_eq!(state["role"], "embedding");
        assert_eq!(state["model_id"], "bge-m3");
        // A written kind runs its own migration first.
        let (_found, state) = migrate_for_class(
            "SilkTaskNode",
            1,
            json!({"widget_data": {"plan_choice": "", "plan_name": "x"}}),
        )
        .unwrap();
        assert_eq!(state, json!({"plan_choice": "", "plan_name": "x"}));
        assert!(migrate_for_class("FolderPathInputNode", 1, json!({})).is_none());
    }

    #[test]
    fn a_kind_builds_a_kernel_and_runs_its_migration() {
        let entry = kind("silk.task").unwrap();
        let kernel = (entry.make)();
        assert_eq!(kernel.get_state(), Value::Null);
        assert_eq!((entry.migrate)(1, json!({"widget_data": {"plan_name": "x"}})), json!({"plan_name": "x"}));
    }
}
