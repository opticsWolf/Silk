// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The kind registry (§15.1): kind id → declaration and constructor.
//!
//! [`KINDS`] is every v7 kind, in §15.1's row order. `silk-weave` serves each
//! row to Weave, `silk-cli` lists them, and one [`KindEntry`] holds a kind's
//! declaration text and its constructor.
//!
//! A v7 kind does not alias a V6 class, and a declaration carries no
//! `meta.supersedes`: an alias would let a V6 node load as a kind whose ports,
//! controls and state are different. A V6 class name is simply not a kind, so a
//! graph that names one fails to load as an unknown kind.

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
    // and the external ACP agent and worker. They are new work like the VRAM
    // manager, so they follow §15.1's rows rather than being threaded through
    // them.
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
    crate::kinds::acp_worker::ENTRY,
    crate::kinds::workspace::ENTRY,
];

/// Every kind, for a catalog listing.
pub fn catalog() -> &'static [KindEntry] {
    KINDS
}

/// The kind called *id*, if there is one.
pub fn kind(id: &str) -> Option<&'static KindEntry> {
    KINDS.iter().find(|entry| entry.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract;
    use crate::declaration;
    use std::collections::BTreeSet;

    #[test]
    fn the_catalog_is_fifty_two_kinds_in_plan_order() {
        let kinds = catalog();
        // §15.1's 37 rows + M8's `vram_manager` (1) + 12 M-S10 kinds + the
        // ACP worker (1) (the knowledge-graph kinds moved to
        // `opticswolf/brocart`) + workspace (1).
        assert_eq!(
            kinds.len(),
            52,
            "§15.1's 37 kinds + M8 vram_manager + 12 M-S10 kinds + acp_worker + workspace"
        );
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
    fn a_v6_class_name_is_an_unknown_kind() {
        for class in ["SilkAgentNode", "GGUFLNode", "SilkOnnxEmbedderNode", "SilkKnowledgeGraphNode"] {
            assert!(kind(class).is_none(), "{class}: a V6 class is not a kind");
        }
    }
}
