// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.okf_tools` (§20, M-S10; M4b): form **D** — a declaration and a kernel.
//!
//! The knowledge graph as an *agent* sees it: three tools, three toggles, one
//! approval floor, and a `silk_toolset` descriptor on the wire a toolbox and an
//! agent already accept. §15.1's rule holds here as everywhere — *agents accept
//! only toolsets, never the raw toolbox* — so this node never hands out a
//! registry, only a description of which calls are offered over which database.
//!
//! ## Brocart owns the graph
//!
//! The knowledge-graph node kinds moved to the `opticswolf/brocart` plugin
//! (§10.8, D12). Silk keeps this kind and the agent tools it describes; every
//! operation ([`knowledge_tools`]) goes through [`silk_okf::Brocart`]'s
//! `brocart.*` JSON-RPC: the client finds a running Brocart (discovery record,
//! pid and `/health`) or starts the installed plugin, `/graphs/ensure`s the
//! graph, and calls `brocart.search`, `brocart.read`, `brocart.import` or
//! `brocart.ingest`.
//!
//! ## The one decision this kernel makes
//!
//! `allow_ingest` **raises the floor**. A search reads, a read reads, and an
//! ingest writes; a toolset that offered `okf_ingest` at a `read` floor would be
//! a descriptor whose own words contradict it, and the honest fix is not a
//! refusal at run time but a floor that says `write` from the moment the toggle
//! is on. So the node reports the floor it *emitted*, and its status line says
//! when it raised one a person set lower.
//!
//! `allow_ingest` is off by default for the same reason: a node that appears on a
//! canvas must not quietly give a model write access to a knowledge graph.
//!
//! ## Nothing here needs a process
//!
//! A toolset is data. This kernel asks no daemon, starts nothing and holds no
//! lease: it describes the graph the handle names and lets the toolbox decide who
//! may call it. That is why it answers in a context with no runtime at all.

use std::sync::Arc;

use serde_json::{json, Map, Value};
use silk_core::{Floor, FnTool, Tool};
use silk_okf::brocart::{Brocart, GraphOptions};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::ports;
use crate::registry::KindEntry;

use super::controls;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.okf_tools.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.okf_tools.json");

/// The wired handle's port, as the declaration spells it.
pub const HANDLE: &str = "knowledge_graph";

/// The control that names a database when no graph is wired.
pub const DB_PATH: &str = "db_path";

/// The display control the outcome is shown in.
pub const STATUS: &str = "status";

/// What a node says with nothing wired and no path named.
pub const NO_GRAPH: &str = "No knowledge graph connected: wire a brocart.knowledge_graph handle into \
                            'knowledge_graph', or name a database in 'db_path'.";

/// The three toggles and the floor, as the declaration spells them.
pub const ALLOW_SEARCH: &str = "allow_search";
pub const ALLOW_READ: &str = "allow_read";
pub const ALLOW_INGEST: &str = "allow_ingest";
pub const FLOOR: &str = "approval_floor";

/// The two floors a person may set.
pub const READ: &str = "read";
pub const WRITE: &str = "write";

/// The tool names the emitted toolset offers, by the toggle that offers them.
///
/// `okf_` prefixed because a toolbox is one namespace: a bare `search` would
/// collide with the file tools' own, and a model reading two toolsets would have
/// to guess which `search` it is calling.
pub const TOOL_SEARCH: &str = "okf_search";
pub const TOOL_READ: &str = "okf_read";
pub const TOOL_INGEST: &str = "okf_ingest";

/// `silk.okf_tools`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.okf_tools", declaration: DECLARATION, make: new_kernel };

/// A new `silk.okf_tools` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(OkfToolsKernel)
}

/// The `silk.okf_tools` kernel. Stateless: the toggles are controls and the
/// descriptor is rebuilt from them on every evaluation.
#[derive(Debug, Default)]
pub struct OkfToolsKernel;

impl SilkKernel for OkfToolsKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let Some(db) = graph_db(inputs)? else {
            cx.display(STATUS, json!(NO_GRAPH));
            return Ok(Outputs::new().with("toolset", Value::Null).with("tools", json!([])));
        };
        let search = controls::flag(inputs, ALLOW_SEARCH, true)?;
        let read = controls::flag(inputs, ALLOW_READ, true)?;
        let ingest = controls::flag(inputs, ALLOW_INGEST, false)?;
        let asked = controls::text_trimmed(inputs, FLOOR, READ)?;
        let floor = floor_of(&asked)?;
        let (floor, raised) = raise_for_ingest(floor, ingest);

        let tools = offered(search, read, ingest);
        cx.display(STATUS, json!(status(&tools, floor, raised, &db)));
        let descriptor = toolset(&db, &tools, floor, search, read, ingest);
        Ok(Outputs::new().with("tools", json!(tools)).with("toolset", descriptor))
    }
}

/// The database one evaluation acts on: the wired graph's `db_path`, else the
/// control, else nothing.
///
/// The handle is checked against `okf_graph` **here**, so a wiring that is not a
/// graph is refused in one sentence naming the port rather than inside the
/// plugin (D17).
pub fn graph_db(inputs: &PortValues) -> Result<Option<String>, NodeError> {
    if let Some(value) = inputs.get(HANDLE) {
        if !is_absent(value) {
            ports::validate("okf_graph", value).map_err(|error| {
                NodeError::new(format!("'{HANDLE}' is not a knowledge graph: {}", error.message))
            })?;
            let db = value.get("db_path").and_then(Value::as_str).unwrap_or_default().trim().to_string();
            if !db.is_empty() {
                return Ok(Some(db));
            }
        }
    }
    let asked = controls::text_trimmed(inputs, DB_PATH, "")?;
    Ok(if asked.is_empty() { None } else { Some(asked) })
}

/// Whether *value* carries nothing: an unwired port, or an empty map.
fn is_absent(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Object(map) => map.is_empty(),
        _ => false,
    }
}

/// The floor a control asked for, refused by name when it is neither.
pub fn floor_of(asked: &str) -> Result<&'static str, NodeError> {
    match asked.to_ascii_lowercase().as_str() {
        READ | "" => Ok(READ),
        WRITE => Ok(WRITE),
        _ => Err(NodeError::new(format!("'{FLOOR}' is '{READ}' or '{WRITE}', not '{asked}'"))),
    }
}

/// The floor the descriptor carries, and whether it had to be raised.
///
/// A floor a person set to `write` is never lowered, and an ingest offered at
/// `read` is the one case that has an answer other than "refuse": the floor
/// moves up to what the tool actually costs.
pub fn raise_for_ingest(floor: &'static str, ingest: bool) -> (&'static str, bool) {
    if ingest && floor == READ {
        return (WRITE, true);
    }
    (floor, false)
}

/// The tool names the toggles offer, in the order a model reads them.
pub fn offered(search: bool, read: bool, ingest: bool) -> Vec<&'static str> {
    let mut tools = Vec::new();
    if search {
        tools.push(TOOL_SEARCH);
    }
    if read {
        tools.push(TOOL_READ);
    }
    if ingest {
        tools.push(TOOL_INGEST);
    }
    tools
}

/// The `silk_toolset` descriptor this node emits.
///
/// A recipe entry style the toolbox already reads, one entry, plus the facts the
/// entry was built from — the same shape [`super::toolbox::descriptor`] and
/// [`super::toolset`] use, so a reader has one thing to parse rather than three.
pub fn toolset(
    db: &str,
    tools: &[&'static str],
    floor: &str,
    search: bool,
    read: bool,
    ingest: bool,
) -> Value {
    json!({
        "recipe": [{
            "source": "knowledge",
            "db_path": db,
            "tools": tools,
            "approval_floor": floor,
        }],
        "db_path": db,
        "tools": tools,
        "offered": tools,
        "approval_floor": floor,
        "toggles": {"search": search, "read": read, "ingest": ingest},
    })
}

/// The status line: what is offered, at which floor, over which graph.
pub fn status(tools: &[&'static str], floor: &str, raised: bool, db: &str) -> String {
    let offered = if tools.is_empty() {
        "no tools offered".to_string()
    } else {
        format!("{} tool(s): {}", tools.len(), tools.join(", "))
    };
    let raised =
        if raised { format!(" · floor raised to {floor} for ingest") } else { format!(" · {floor}") };
    format!("{offered}{raised} · {db}")
}

/// The Brocart-backed tools this node's toggles describe.
///
/// Each tool ensures the graph through Brocart (`/graphs/ensure`) and calls
/// one `brocart.*` RPC: `okf_search` → `brocart.search`, `okf_read` →
/// `brocart.read`, `okf_ingest` → `brocart.import` (a file path) or
/// `brocart.ingest` (text). A caller that has no runtime still gets the
/// descriptor from the kernel; these are what an agent actually calls.
pub fn knowledge_tools(
    brocart: Brocart,
    graph: GraphOptions,
    search: bool,
    read: bool,
    ingest: bool,
) -> Vec<Arc<dyn Tool>> {
    let mut tools: Vec<Arc<dyn Tool>> = Vec::new();
    if search {
        let brocart = brocart.clone();
        let graph = graph.clone();
        tools.push(
            FnTool::new(
                TOOL_SEARCH,
                "Search the connected knowledge graph through Brocart. Returns the graph's own hits for the query.",
                json!({
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "What to look for."},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 8},
                        "target": {"type": "string", "enum": ["chunks", "concepts", "images"]},
                        "rank": {
                            "type": "string",
                            "enum": ["none", "hub", "ppr", "cross"],
                            "default": "none"
                        }
                    },
                    "required": ["query"]
                }),
                move |args, _ctx| {
                    let brocart = brocart.clone();
                    let graph = graph.clone();
                    async move {
                        let result = brocart
                            .search(&graph, Value::Object(args))
                            .await
                            .map_err(|err| format!("{err} ({})", err.fix()))?;
                        serde_json::to_string(&result).map_err(|err| err.to_string())
                    }
                },
            )
            .arc(),
        );
    }
    if read {
        let brocart = brocart.clone();
        let graph = graph.clone();
        tools.push(
            FnTool::new(
                TOOL_READ,
                "Read one concept from the connected knowledge graph through Brocart, by concept id.",
                json!({
                    "type": "object",
                    "properties": {
                        "concept_id": {"type": "string", "description": "The concept id to read."},
                        "include": {
                            "type": "string",
                            "enum": ["body", "chunks", "document", "context"],
                            "default": "body",
                            "description": "What to include: body, chunks, document or context."
                        }
                    },
                    "required": ["concept_id"]
                }),
                move |args, _ctx| {
                    let brocart = brocart.clone();
                    let graph = graph.clone();
                    async move {
                        let result = brocart
                            .read(&graph, Value::Object(args))
                            .await
                            .map_err(|err| format!("{err} ({})", err.fix()))?;
                        serde_json::to_string(&result).map_err(|err| err.to_string())
                    }
                },
            )
            .arc(),
        );
    }
    if ingest {
        let brocart = brocart.clone();
        let graph = graph.clone();
        tools.push(
            FnTool::new(
                TOOL_INGEST,
                "Write to the connected knowledge graph through Brocart: import a file path, or store text as a concept.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "A file path to import."},
                        "text": {"type": "string", "description": "Text to store as a concept."},
                        "title": {"type": "string", "description": "Title for the stored text."},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "namespace": {"type": "string", "description": "Topic folder for the concept."}
                    }
                }),
                move |args, _ctx| {
                    let brocart = brocart.clone();
                    let graph = graph.clone();
                    async move {
                        let result = ingest_call(&brocart, &graph, args)
                            .await
                            .map_err(|err| format!("{err} ({})", err.fix()))?;
                        serde_json::to_string(&result).map_err(|err| err.to_string())
                    }
                },
            )
            .floor(Floor::Mutating)
            .arc(),
        );
    }
    tools
}

async fn ingest_call(
    brocart: &Brocart,
    graph: &GraphOptions,
    args: Map<String, Value>,
) -> silk_okf::Result<Value> {
    let path = args.get("path").and_then(Value::as_str).map(str::trim).filter(|path| !path.is_empty());
    if let Some(path) = path {
        let mut params = Map::new();
        params.insert("file_path".into(), json!(path));
        return brocart.import(graph, Value::Object(params)).await;
    }
    let text = ["text", "content", "value"]
        .iter()
        .find_map(|key| args.get(*key).and_then(Value::as_str))
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| silk_okf::Error::BrocartRpc {
            method: "brocart.ingest".to_string(),
            code: -32602,
            message: "okf_ingest needs 'path' or 'text'".to_string(),
        })?;
    let title = args
        .get("title")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|title| !title.is_empty())
        .unwrap_or_else(|| text.lines().next().unwrap_or("Untitled"));
    let topic = args
        .get("namespace")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|topic| !topic.is_empty())
        .unwrap_or("inbox");
    let tags: Vec<String> = match args.get("tags") {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_string)
            .collect(),
        Some(Value::String(text)) => {
            text.split(',').map(str::trim).filter(|t| !t.is_empty()).map(str::to_string).collect()
        }
        _ => Vec::new(),
    };
    let mut params = Map::new();
    params.insert("kind".into(), json!("thoughts"));
    params.insert("thoughts".into(), json!(text));
    params.insert("title".into(), json!(title));
    params.insert("topic".into(), json!(topic));
    params.insert("tags".into(), json!(tags));
    brocart.ingest(graph, Value::Object(params)).await
}
