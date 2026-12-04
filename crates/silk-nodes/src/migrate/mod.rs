// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! V6 migration tables, one module per kind (§18).
//!
//! A V6 `.weave` file saves a node's state, not a kind's: `state.widget_data` is
//! the widget layer's own map, and the names in it are the V6 node's, not the
//! declaration's. So each kind that a V6 class becomes owns a table in a module
//! here — `migrate::task` for `silk.task` — that says what each V6 name becomes,
//! and a [`super::KindEntry::migrate`] function that runs it. There is no module
//! for a kind that is not written yet: the table is written with the kind, and a
//! kind with an empty table is one whose fixture said there was nothing to carry
//! over.
//!
//! What the shared helper does *not* do is guess. A V6 name the table does not
//! list is dropped, because V6 saved values for widgets the kind no longer has:
//! a button's label that is now an `action` control's text, a splitter's sizes, a
//! status label. Dropping is visible — the fixture harness reports every name a
//! migration produced and fails one that is not a control — where guessing would
//! put a stale value under a live control's name.
//!
//! Kind-specific blobs outside `widget_data` (`SilkToolBoxNode.seen_tools`,
//! `SilkAgentNode.silk_agent.history`) are the kind's own business: §18 imports
//! agent history as a transcript conversation, which needs the ledger and so
//! lands with that kind in M-S9b, not in the generic helper.

use serde_json::{Map, Value};

pub mod agent;
pub mod chat_display;
pub mod classifier;
pub mod classifier_loader;
pub mod converter_settings;
pub mod document_converter;
pub mod embedder_loader;
pub mod endpoint;
pub mod ensemble;
pub mod excel_converter;
pub mod gguf_loader;
pub mod hf_cache;
pub mod hf_download;
pub mod hook_monitor;
pub mod inference_settings;
pub mod jats_converter;
pub mod jev_loader;
pub mod knowledge_graph;
pub mod mcp_aggregator;
pub mod mcp_server;
pub mod model;
pub mod model_endpoint;
pub mod model_fallback;
pub mod onnx_loader;
pub mod opencode;
pub mod orchestrator;
pub mod plan_viewer;
pub mod pool_monitor;
pub mod prompt;
pub mod reranker_loader;
pub mod role;
pub mod task;
pub mod task_hub;
pub mod toolbox;
pub mod toolchain;
pub mod toolset;
pub mod worker;

/// One kind's V6 `widget_data` table: `(saved name, control name)`.
///
/// Every V6 name the kind keeps is listed, including the ones that keep their
/// name; a name that is not listed is dropped.
pub type WidgetTable = &'static [(&'static str, &'static str)];

/// *state*'s `widget_data`, renamed through *table*, in table order.
///
/// Missing names are skipped, and a `state` with no `widget_data` (a node that
/// was never recorded) gives an empty map rather than an error — the fixture
/// files hold one such node.
pub fn migrate_widgets(state: &Value, table: WidgetTable) -> Map<String, Value> {
    let mut out = Map::new();
    let Some(widgets) = state.get("widget_data").and_then(Value::as_object) else {
        return out;
    };
    for (saved, control) in table {
        if let Some(value) = widgets.get(*saved) {
            out.insert((*control).to_string(), value.clone());
        }
    }
    out
}

/// Every control name a table produces, for a kind's own checks.
pub fn control_names(table: WidgetTable) -> Vec<&'static str> {
    table.iter().map(|(_, control)| *control).collect()
}

/// A chat input's logic state: `{sent, history, draft}`, as both `silk.prompt`
/// and the V6 `state.silk_prompt` wrapper spell it.
///
/// The wrapper is V6's, not this kind's: Python kept a widget-layer state map
/// beside the three values and so nested them. Unwrapping is shared because it
/// happens twice — once in [`prompt::migrate_logic_state`] for a saved graph,
/// once when a node restores what the kernel last wrote (`set_state`), which may
/// be either spelling. The history keeps the newest *max* entries and drops
/// blanks, as Python's `restore_state` did.
pub fn prompt_state(sent: String, history: Option<&Value>, draft: String, max: usize) -> Map<String, Value> {
    let mut kept: Vec<Value> = match history {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| item.as_str())
            .filter(|text| !text.trim().is_empty())
            .map(|text| Value::String(text.to_string()))
            .collect(),
        _ => Vec::new(),
    };
    if kept.len() > max {
        kept.drain(..kept.len() - max);
    }
    let mut out = Map::new();
    out.insert("sent".to_string(), Value::String(sent));
    out.insert("history".to_string(), Value::Array(kept));
    out.insert("draft".to_string(), Value::String(draft));
    out
}
