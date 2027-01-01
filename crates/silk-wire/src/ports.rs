// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The port types Silk registers with Weave (SILK_RUST_PLAN §5.1).
//!
//! Python's `nodes/silk_ports.py` registers 19 custom types; three more
//! (`events`, `gen_params`, `pool_info`) are plain `dict` wires there and get
//! a real type in Rust, `embedder_model` splits one Python type in two, and
//! `silk_workspace` is the worktree a Workspace node hands on.
//! Names and colours are kept exactly, so a V6 graph's wires keep their type
//! and their colour.
//!
//! ## Why `embedder_model` is its own type
//!
//! `model_handle` is a chat model: `silk-models`' `ModelHandle` — a route, an
//! alias, capabilities, a window, a price, a successor — and every generator
//! wired downstream of it reads exactly those. An embedder is not that: it is
//! named by its `backend` (`onnx` or `gguf`) and it exists to fill a vector
//! space, which is why its loaders describe a `pool` lease instead of a model
//! route. Keeping the two on one port meant the Knowledge Graph had to sniff
//! what it was handed; one type each says it on the canvas instead.

/// One port type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortType {
    /// The datatype name ports declare and graph files save.
    pub name: &'static str,
    /// The canvas colour index, as Python registers it. `None` for the types
    /// that were plain `dict` wires there, and for `embedder_model`, which
    /// Python never had.
    pub color: Option<u16>,
    /// What the wire carries, in one line.
    pub summary: &'static str,
}

const fn port(name: &'static str, color: Option<u16>, summary: &'static str) -> PortType {
    PortType { name, color, summary }
}

/// Every Silk port type, in the order Python registers them, then the five
/// that were plain dicts there, that `v7` splits out of one, or that are Silk's
/// own worktree handle.
pub const PORT_TYPES: [PortType; 24] = [
    port(
        "model_handle",
        Some(232),
        "a model to generate with: a local pool, an endpoint or a fallback chain",
    ),
    port("silk_toolbox", Some(201), "the full tool catalog, as a build recipe"),
    port("silk_toolset", Some(205), "the tools one agent may use, with grants, approval floor and hooks"),
    port("file_permissions", Some(214), "file grants: paths with blocked, read or read-write access"),
    port("dirpath_list", Some(150), "sandbox roots"),
    port("toolchains", Some(226), "compilers and interpreters the agent may run"),
    port("silk_role", Some(237), "instructions, tools and limits for one agent"),
    port("agent_message", Some(141), "one message between agents"),
    port("silk_workers", Some(99), "the workers an orchestrator may delegate to"),
    port("mcp_servers", Some(45), "MCP server sessions owned by their nodes"),
    port("silk_plan", Some(178), "a task plan, named by ledger and id"),
    port("silk_classifier", Some(118), "a classifier chain with its question, bands and thresholds"),
    port("okf_graph", Some(104), "a knowledge graph: database path, embedding space and lane"),
    port("onnx_embedder", Some(122), "an ONNX model, described and never loaded in Weave's process"),
    port("reranker_model", Some(126), "a reranker: ONNX, GGUF or external"),
    port("bobine_settings", Some(158), "document conversion settings"),
    port("image_model", Some(241), "an image embedding model and its text partner"),
    port("endpoint", Some(81), "a model endpoint: provider, base url and credential name"),
    port("classifier_model", Some(172), "a decision model that answers typed questions"),
    port("events", None, "the run's stream events"),
    port("gen_params", None, "generation parameters"),
    port("pool_info", None, "the status of the local model pools"),
    port("embedder_model", None, "an embedding model: its backend, its pool and the space it fills"),
    port(
        "silk_workspace",
        Some(154),
        "a git worktree: its project, folder, branch and whether agents take turns in it",
    ),
];

/// The port type called `name`.
pub fn port_type(name: &str) -> Option<&'static PortType> {
    PORT_TYPES.iter().find(|p| p.name == name)
}
