// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The kind registry (§15.1): kind id → declaration and constructor, and the V6
//! classes that are **not** kinds any more.
//!
//! Two tables, one question each:
//!
//! * [`KINDS`] — every v7 kind, in §15.1's row order. `weave-silk` registers
//!   each row with Weave's `Catalog`, `silk-cli` lists them, and one [`KindEntry`]
//!   holds a kind's declaration text and its constructor.
//! * [`LEGACY_V6_CLASSES`] — the 40 V6 Silk class names and the kind that
//!   replaces each. A v6 `.weave` file names one of these, and Weave's Silk
//!   version guard refuses it by name ([`is_legacy_v6_class`]) saying what to
//!   make instead ([`legacy_v6_replacement`]). One replacement is a Brocart kind
//!   (`brocart.knowledge_graph`): the knowledge-graph node kinds moved to the
//!   `opticswolf/brocart` plugin (§10.8, D12).
//!
//! ## Why the two are separate
//!
//! A v7 kind does not *alias* a V6 class. An alias would let a V6 node load as a
//! kind whose ports, controls and state are different, and the graph would open
//! with wires dropped and not a word said about it. So a declaration carries no
//! `meta.supersedes` any more: Weave's `Catalog::add` has nothing to alias, and a
//! V6 class reaches this crate only through [`LEGACY_V6_CLASSES`], where the
//! answer is a refusal a person can act on rather than a half-load.

use crate::kernel::SilkKernel;

/// One node kind.
pub struct KindEntry {
    /// The kind id, `silk.<name>`.
    pub id: &'static str,
    /// The `weave-declaration-2` JSON text (`declarations/<kind>.json`).
    pub declaration: &'static str,
    /// A new kernel for one node of this kind.
    pub make: fn() -> Box<dyn SilkKernel>,
}

impl KindEntry {
    /// The declaration, parsed.
    pub fn declaration(&self) -> serde_json::Value {
        crate::kinds::parse_declaration(self.declaration)
    }
}

impl std::fmt::Debug for KindEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KindEntry").field("id", &self.id).finish_non_exhaustive()
    }
}

/// One V6 Silk class, and the v7 kind that replaces it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LegacyV6Class {
    /// The class name a V6 `.weave` file saves.
    pub class: &'static str,
    /// The kind id that replaces it.
    pub replacement: &'static str,
}

/// Every kind, in **§15.1's row order**.
///
/// One order for the whole file, because [`catalog`] is what `silk-cli` lists
/// and what a person compares against the plan: a registration order that grew
/// group by group reads like three half-lists interleaved, and the row number is
/// the one handle §15.1 gives every kind.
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
    crate::kinds::mcp_server::ENTRY,
    crate::kinds::mcp_aggregator::ENTRY,
    crate::kinds::document_nodes::DOCUMENT_ENTRY,
    crate::kinds::document_nodes::EXCEL_ENTRY,
    crate::kinds::document_nodes::JATS_ENTRY,
    crate::kinds::converter_settings::ENTRY,
    // §20's VRAM manager is the one kind no V6 class replaces: M8 is new work,
    // so it sits after §15.1's rows rather than inside them.
    crate::kinds::vram_manager::ENTRY,
    // §20's M-S10 group: the knowledge tools, the persistent memory,
    // the WASM tool loader, the eight multi-agent topologies and model router,
    // and the external ACP worker. They are new work like the VRAM manager, so
    // they follow §15.1's rows rather than being threaded through them.
    // The knowledge-graph node kinds moved to `opticswolf/brocart` (§10.8, D12).
    crate::kinds::okf_tools::ENTRY,
    crate::kinds::memory::ENTRY,
    crate::kinds::tool_loader::ENTRY,
    crate::kinds::sub_agent::ENTRY,
    crate::kinds::graph_invoke::ENTRY,
    crate::kinds::map::ENTRY,
    crate::kinds::verify_gate::ENTRY,
    crate::kinds::human_gate::ENTRY,
    crate::kinds::debate::ENTRY,
    crate::kinds::contract_net::ENTRY,
    crate::kinds::model_router::ENTRY,
    crate::kinds::acp_agent::ENTRY,
];

/// §15.1's 40 V6 classes, each with the kind that replaces it.
///
/// It is here, and not in the written kinds, because it is V6's contract with us
/// rather than a list of what exists: a saved graph names one of these classes,
/// and a loader has to say which kind it *should* be. Three classes share
/// `silk.onnx_loader` — the loader itself and the two deprecated one-role aliases
/// (§15.1 rows 27–29), which a v7 graph spells with the loader's `role` control
/// instead.
pub const LEGACY_V6_CLASSES: &[LegacyV6Class] = &[
    LegacyV6Class { class: "SilkAgentNode", replacement: "silk.agent" },
    LegacyV6Class { class: "SilkOrchestratorNode", replacement: "silk.orchestrator" },
    LegacyV6Class { class: "SilkWorkerNode", replacement: "silk.worker" },
    LegacyV6Class { class: "SilkPromptNode", replacement: "silk.prompt" },
    LegacyV6Class { class: "ChatDisplayNode", replacement: "silk.chat_display" },
    LegacyV6Class { class: "SilkToolBoxNode", replacement: "silk.toolbox" },
    LegacyV6Class { class: "SilkToolSetNode", replacement: "silk.toolset" },
    LegacyV6Class { class: "SilkRoleNode", replacement: "silk.role" },
    LegacyV6Class { class: "ToolchainNode", replacement: "silk.toolchain" },
    LegacyV6Class { class: "SilkTaskNode", replacement: "silk.task" },
    LegacyV6Class { class: "SilkTaskHubNode", replacement: "silk.task_hub" },
    LegacyV6Class { class: "SilkPlanViewerNode", replacement: "silk.plan_viewer" },
    LegacyV6Class { class: "SilkHookMonitorNode", replacement: "silk.hook_monitor" },
    LegacyV6Class { class: "GGUFLNode", replacement: "silk.gguf_loader" },
    LegacyV6Class { class: "PoolMonitorNode", replacement: "silk.pool_monitor" },
    LegacyV6Class { class: "AgentInferenceSettingsNode", replacement: "silk.inference_settings" },
    LegacyV6Class { class: "SilkEndpointNode", replacement: "silk.endpoint" },
    LegacyV6Class { class: "SilkModelNode", replacement: "silk.model" },
    LegacyV6Class { class: "SilkModelEndpointNode", replacement: "silk.model_endpoint" },
    LegacyV6Class { class: "SilkOpenCodeZenNode", replacement: "silk.opencode_zen" },
    LegacyV6Class { class: "SilkOpenCodeGoNode", replacement: "silk.opencode_go" },
    LegacyV6Class { class: "SilkModelFallbackNode", replacement: "silk.model_fallback" },
    LegacyV6Class { class: "SilkHFCacheNode", replacement: "silk.hf_cache" },
    LegacyV6Class { class: "SilkHFDownloadNode", replacement: "silk.hf_download" },
    LegacyV6Class { class: "EmbedderLoaderNode", replacement: "silk.embedder_loader" },
    LegacyV6Class { class: "RerankerLoaderNode", replacement: "silk.reranker_loader" },
    LegacyV6Class { class: "OnnxLoaderNode", replacement: "silk.onnx_loader" },
    LegacyV6Class { class: "SilkOnnxEmbedderNode", replacement: "silk.onnx_loader" },
    LegacyV6Class { class: "SilkOnnxRerankerNode", replacement: "silk.onnx_loader" },
    LegacyV6Class { class: "ClassifierLoaderNode", replacement: "silk.classifier_loader" },
    LegacyV6Class { class: "JevLoaderNode", replacement: "silk.jev_loader" },
    LegacyV6Class { class: "SilkClassifierNode", replacement: "silk.classifier" },
    LegacyV6Class { class: "SilkEnsembleNode", replacement: "silk.ensemble" },
    LegacyV6Class { class: "SilkKnowledgeGraphNode", replacement: "brocart.knowledge_graph" },
    LegacyV6Class { class: "SilkMCPServerNode", replacement: "silk.mcp_server" },
    LegacyV6Class { class: "SilkMCPAggregatorNode", replacement: "silk.mcp_aggregator" },
    LegacyV6Class { class: "SilkDocumentConverterNode", replacement: "silk.document_converter" },
    LegacyV6Class { class: "SilkExcelConverterNode", replacement: "silk.excel_converter" },
    LegacyV6Class { class: "SilkJatsConverterNode", replacement: "silk.jats_converter" },
    LegacyV6Class { class: "SilkConverterSettingsNode", replacement: "silk.converter_settings" },
];

/// Every kind, for a catalog listing.
pub fn catalog() -> &'static [KindEntry] {
    KINDS
}

/// The kind called *id*, if there is one.
pub fn kind(id: &str) -> Option<&'static KindEntry> {
    KINDS.iter().find(|entry| entry.id == id)
}

/// Whether *class* is a V6 Silk class a v7 graph cannot load.
pub fn is_legacy_v6_class(class: &str) -> bool {
    LEGACY_V6_CLASSES.iter().any(|legacy| legacy.class == class)
}

/// The v7 kind that replaces the V6 class *class*: `silk.task` for
/// `SilkTaskNode`, `None` for a class this crate never had.
pub fn legacy_v6_replacement(class: &str) -> Option<&'static str> {
    LEGACY_V6_CLASSES.iter().find(|legacy| legacy.class == class).map(|legacy| legacy.replacement)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract;
    use crate::declaration;
    use std::collections::BTreeSet;

    #[test]
    fn the_catalog_is_fifty_kinds_in_plan_order() {
        let kinds = catalog();
        // §15.1's 38 rows, plus §20's 15 new kinds: M8's VRAM manager and
        // M-S10's 14 kinds (five knowledge/memory/tool-loader, eight
        // topologies/router, and the external ACP worker), minus the three
        // knowledge-graph kinds that moved to `opticswolf/brocart`.
        assert_eq!(kinds.len(), 50, "§15.1's 37 kinds + M8 vram_manager + 12 M-S10 kinds");
        for entry in kinds {
            assert!(entry.id.starts_with("silk."), "{}: not a Silk kind id", entry.id);
            assert_eq!(declaration::kind(&entry.declaration()), Some(entry.id));
            assert_eq!(
                contract::violations(&entry.declaration()),
                Vec::<String>::new(),
                "{}: the declaration breaks the contract",
                entry.id
            );
        }
        let ids: Vec<&str> = kinds.iter().map(|entry| entry.id).collect();
        let unique: BTreeSet<&str> = ids.iter().copied().collect();
        assert_eq!(unique.len(), ids.len(), "a kind id is registered twice");
    }

    #[test]
    fn no_kind_declares_the_v6_classes_it_replaces() {
        for entry in catalog() {
            assert_eq!(
                declaration::supersedes(&entry.declaration()),
                Vec::<&str>::new(),
                "{}: meta.supersedes would alias a V6 class onto a v7 kind",
                entry.id
            );
        }
    }

    #[test]
    fn a_kind_id_is_found_and_an_unknown_one_is_not() {
        assert!(kind("silk.task").is_some());
        assert!(kind("silk.nonsense").is_none());
        assert!(kind("SilkTaskNode").is_none(), "a V6 class is not a kind");
    }

    #[test]
    fn the_legacy_table_is_forty_classes_with_no_duplicates() {
        let classes: BTreeSet<&str> = LEGACY_V6_CLASSES.iter().map(|legacy| legacy.class).collect();
        assert_eq!(LEGACY_V6_CLASSES.len(), 40, "§15.1: 40 V6 classes");
        assert_eq!(classes.len(), 40, "a V6 class is listed twice");
    }

    #[test]
    fn every_legacy_class_names_a_registered_kind_or_a_brocart_kind() {
        for legacy in LEGACY_V6_CLASSES {
            assert!(
                kind(legacy.replacement).is_some() || legacy.replacement.starts_with("brocart."),
                "{}: replacement {} is not a registered kind",
                legacy.class,
                legacy.replacement
            );
        }
    }

    #[test]
    fn the_legacy_table_follows_the_catalogs_order() {
        // The non-alias rows are the 37 kinds in §15.1 order: the two
        // deprecated ONNX classes share `silk.onnx_loader` and sit beside it,
        // and `SilkKnowledgeGraphNode`'s replacement is Brocart's kind rather
        // than a registered `silk.*` one. A kind that replaces no V6 class —
        // §20's `silk.vram_manager` — has no row here, and is left out of the
        // comparison rather than added to the table.
        let mut seen = BTreeSet::new();
        let rows: Vec<&str> = LEGACY_V6_CLASSES
            .iter()
            .map(|legacy| legacy.replacement)
            .filter(|replacement| replacement.starts_with("silk."))
            .filter(|replacement| seen.insert(*replacement))
            .collect();
        let kinds: Vec<&str> = catalog()
            .iter()
            .map(|entry| entry.id)
            .filter(|id| LEGACY_V6_CLASSES.iter().any(|legacy| legacy.replacement == *id))
            .collect();
        assert_eq!(rows, kinds, "the legacy table and the catalog disagree about §15.1's order");
    }

    #[test]
    fn a_v6_class_is_refused_by_name() {
        assert!(is_legacy_v6_class("SilkAgentNode"));
        assert!(is_legacy_v6_class("GGUFLNode"));
        assert!(is_legacy_v6_class("SilkOnnxEmbedderNode"));
        assert_eq!(legacy_v6_replacement("SilkTaskNode"), Some("silk.task"));
        assert_eq!(legacy_v6_replacement("SilkOnnxEmbedderNode"), Some("silk.onnx_loader"));
        assert_eq!(legacy_v6_replacement("SilkOnnxRerankerNode"), Some("silk.onnx_loader"));
        assert_eq!(legacy_v6_replacement("SilkKnowledgeGraphNode"), Some("brocart.knowledge_graph"));
    }

    #[test]
    fn a_weave_library_class_is_not_a_silk_one() {
        for class in ["Constant", "FolderPathInputNode", "PythonArithmeticNode"] {
            assert!(!is_legacy_v6_class(class), "{class}: a Weave library class");
            assert_eq!(legacy_v6_replacement(class), None, "{class}: a Weave library class");
        }
    }
}
