// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.okf_query` (§20, M-S10): form **D** — a declaration and a kernel.
//!
//! Asks one OKFgraph knowledge graph a question and hands back both the hits and
//! the block an agent reads. The graph is the one a Knowledge Graph node wired in
//! (its `okf_graph` handle carries `db_path`), or the database this node names
//! itself; the seam is [`super::okf_ingest::graph_db`] and
//! [`super::okf_ingest::open`], one home for all three graph kinds.
//!
//! ## What `mode` really asks for
//!
//! OKF's `search` is **one fused arm**: it encodes the query, ranks with the
//! graph's own reranker and fuses the two. There is no keyword-only index to
//! switch on and no vector-only switch beside it, so a `mode` control that
//! pretended otherwise would be a dropdown that changes nothing. Each mode is
//! therefore a *different call*, named for what it does:
//!
//! | mode | the call | what comes back |
//! |---|---|---|
//! | `hybrid` | `search`, nothing overridden | the graph's own fused answer |
//! | `vector` | `search` on `chunks`, `rank: none` | the chunk vectors, without the graph rerank |
//! | `keyword` | `search` on `concepts`, `rank: none` | concepts matched on their own title and description |
//! | `graph` | `search`, then `traverse` from the best hit | the neighbourhood around what the query found |
//!
//! The status line names the mode that answered, so a person reading a saved run
//! can tell a hybrid answer from a walk; the hits themselves are the graph's, as
//! it sent them.
//!
//! ## The two bounds
//!
//! `top_k` is clamped to what the graph will honour (1–100), and the context
//! block is capped at [`MAX_CONTEXT_CHARS`]: one long chunk can be a whole
//! prompt, and a node that silently hands a model 40 kB of prose is a node whose
//! context window is decided by whoever ingested the note.
//!
//! ## No runtime is a dry run
//!
//! A graph is a process, so a context with no [`SilkCx::runtime`] has nobody to
//! ask. It answers with what it *would* have asked — [`DRY_RUN`], `count` 0 —
//! rather than failing an evaluation or inventing hits.

use std::collections::BTreeSet;
use std::time::Duration;

use serde_json::{json, Map, Value};
use silk_okf::Ops;

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::okf_ingest::{graph_db, open, NO_GRAPH, STATUS};
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.okf_query.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.okf_query.json");

/// The port the question arrives on.
pub const QUERY: &str = "query";

/// The two controls that decide the ask.
pub const MODE: &str = "mode";
pub const TOP_K: &str = "top_k";

/// How many hits to ask for when nobody said otherwise.
pub const DEFAULT_TOP_K: i64 = 8;

/// The most the graph will honour, so a spinner cannot ask for a whole graph.
pub const MAX_TOP_K: i64 = 100;

/// How much of the hits the context block carries, in characters.
pub const MAX_CONTEXT_CHARS: usize = 4000;

/// What [`SilkCx::wait`] names for one query.
pub const ASKING: &str = "asking this knowledge graph";

/// How long one ask gets: an encode plus a search over a database whose vectors
/// are already on disk.
pub const ASK_TIMEOUT: Duration = Duration::from_secs(120);

/// The four modes, in the order the declaration lists them.
pub const MODES: [&str; 4] = ["hybrid", "vector", "keyword", "graph"];

/// `silk.okf_query`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.okf_query", declaration: DECLARATION, make: new_kernel };

/// A new `silk.okf_query` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(OkfQueryKernel)
}

/// The `silk.okf_query` kernel.
///
/// Stateless: the manager caches the `okf serve` owner per canonical database, so
/// a query attaches to the daemon the Knowledge Graph node started and holds no
/// lease of its own.
#[derive(Debug, Default)]
pub struct OkfQueryKernel;

impl SilkKernel for OkfQueryKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let query = controls::text_trimmed(inputs, QUERY, "")?;
        let mode = mode_of(inputs)?;
        let top_k = controls::int(inputs, TOP_K, DEFAULT_TOP_K)?.clamp(1, MAX_TOP_K) as usize;
        let Some(db) = graph_db(inputs)? else {
            cx.display(STATUS, json!(NO_GRAPH));
            return Ok(nothing());
        };
        if cx.runtime().is_none() {
            cx.display(STATUS, json!(dry_run_status(&query, &mode, &db)));
            return Ok(nothing());
        }

        let ops = open(cx, &db)?;
        let asked = ask_params(&query, &mode, top_k);
        let hits = call(cx, &ops, "search", &asked)?;
        let results = if mode == "graph" { walk(cx, &ops, &hits, top_k)? } else { hits };
        let count = results.len();
        let context = context_text(&results);
        cx.display(STATUS, json!(status(count, &mode, &db)));
        Ok(Outputs::new()
            .with("results", Value::Array(results))
            .with("context_text", context)
            .with("count", json!(count)))
    }
}

/// Nothing was asked, so nothing came back.
fn nothing() -> Outputs {
    Outputs::new().with("results", json!([])).with("context_text", "").with("count", json!(0))
}

/// The `mode` control, refused by name when it is not one of [`MODES`].
pub fn mode_of(inputs: &PortValues) -> Result<String, NodeError> {
    let asked = controls::text_trimmed(inputs, MODE, "hybrid")?;
    let mode = asked.to_ascii_lowercase();
    if MODES.contains(&mode.as_str()) {
        return Ok(mode);
    }
    Err(NodeError::new(format!("'{MODE}' is one of {}, not '{asked}'", MODES.join(", "))))
}

/// The `search` params one mode asks with.
///
/// `hybrid` overrides nothing, which is the point: the graph's own defaults are
/// the fused answer a person expects from "just search". The other arms name the
/// target and stop the graph rerank, and `graph` asks the same question a person
/// would before walking out from the best hit.
pub fn ask_params(query: &str, mode: &str, top_k: usize) -> Map<String, Value> {
    let mut params = Map::new();
    params.insert("query".into(), json!(query));
    params.insert("limit".into(), json!(top_k));
    match mode {
        "vector" => {
            params.insert("target".into(), json!("chunks"));
            params.insert("rank".into(), json!("none"));
        }
        "keyword" => {
            params.insert("target".into(), json!("concepts"));
            params.insert("rank".into(), json!("none"));
        }
        "graph" => {
            params.insert("target".into(), json!("chunks"));
        }
        _ => {}
    }
    params
}

/// The arm a mode used, as the report names it.
pub fn arm_of(mode: &str) -> &'static str {
    match mode {
        "vector" => "search:chunks",
        "keyword" => "search:concepts",
        "graph" => "search+traverse",
        _ => "search:hybrid",
    }
}

/// One raw op, as the array of rows it answers with.
fn call(cx: &SilkCx<'_>, ops: &Ops, op: &str, params: &Map<String, Value>) -> Result<Vec<Value>, NodeError> {
    let ops = ops.clone();
    let name = op.to_string();
    let asked = params.clone();
    let answer = cx.wait(ASKING, ASK_TIMEOUT, async move { ops.call_raw(&name, &asked).await })?;
    let value = answer.map_err(|error| NodeError::new(format!("{op} was refused: {error}")))?;
    Ok(match value {
        Value::Array(rows) => rows,
        Value::Null => Vec::new(),
        other => vec![other],
    })
}

/// Walk out from the best hit of *hits*, one hop, and answer with what is there.
///
/// A walk starts from a concept id: a chunk hit carries the concept it belongs to
/// (`concept_id`), which is the handle `traverse` takes. No hit means no
/// neighbourhood, not an error — a query that found nothing has nowhere to walk
/// from.
fn walk(cx: &SilkCx<'_>, ops: &Ops, hits: &[Value], top_k: usize) -> Result<Vec<Value>, NodeError> {
    let Some(start) = hits.iter().find_map(start_id) else {
        return Ok(Vec::new());
    };
    let mut params = Map::new();
    params.insert("start_id".into(), json!(start));
    params.insert("depth".into(), json!(1));
    let mut walked = call(cx, ops, "traverse", &params)?;
    walked.truncate(top_k);
    Ok(walked)
}

/// The concept id a record names, whichever field carried it.
fn start_id(value: &Value) -> Option<String> {
    ["concept_id", "id"]
        .iter()
        .find_map(|field| value.get(*field).and_then(Value::as_str))
        .map(str::to_string)
        .filter(|id| !id.is_empty())
}

/// The hits as the block an agent reads.
///
/// One hit per line, `- <title>: <text>`, and nothing but prose: a score in the
/// context is a number a model will try to reason about. The block stops at
/// [`MAX_CONTEXT_CHARS`], on a line boundary, so a long tail is dropped rather
/// than cut mid-word.
pub fn context_text(results: &[Value]) -> String {
    let mut text = String::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for result in results {
        let title = field(result, &["title", "id", "concept_id"]).unwrap_or_else(|| "untitled".to_string());
        let body = field(result, &["chunk_text", "description", "text", "body"]).unwrap_or_default();
        let line = if body.is_empty() { format!("- {title}") } else { format!("- {title}: {body}") };
        // One concept's several chunks are one thing to read: the same body twice
        // is context a model spends without learning anything.
        if !seen.insert(line.clone()) {
            continue;
        }
        if text.len() + line.len() + 1 > MAX_CONTEXT_CHARS && !text.is_empty() {
            break;
        }
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(&line);
    }
    text
}

/// The first of *fields* the record carries as non-empty text.
fn field(value: &Value, fields: &[&str]) -> Option<String> {
    fields
        .iter()
        .find_map(|name| value.get(*name).and_then(Value::as_str))
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
}

/// The status line: what came back, and which arm answered.
pub fn status(count: usize, mode: &str, db: &str) -> String {
    format!("{count} hit(s) · {mode} · {db}")
}

/// The status line a context with no runtime shows.
pub fn dry_run_status(query: &str, mode: &str, db: &str) -> String {
    let asked = if query.is_empty() { "(newest)" } else { query };
    format!("dry run: '{asked}' would be asked in {mode}, nothing read · {db}")
}
