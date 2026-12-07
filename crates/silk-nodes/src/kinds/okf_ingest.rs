// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.okf_ingest` (§20, M-S10): form **D** — a declaration and a kernel.
//!
//! Puts sources into one OKFgraph knowledge graph: a **file** that exists is
//! imported as it is, **text** becomes a concept, and a path that does not exist
//! is *reported*, never quietly remembered as prose. The graph is the one a
//! Knowledge Graph node wired in (its `okf_graph` handle carries `db_path`), or
//! the database this node names itself.
//!
//! ## One home for the three graph kinds' seam
//!
//! This module also owns what [`super::okf_query`] and [`super::okf_tools`] use:
//! [`graph_db`] (which database an evaluation acts on), [`open`] (ask the
//! runtime's `OkfDaemonManager` for the live owner of that database), and the two
//! timeout sentences. Three copies of "wire a handle or name a path, then ask the
//! manager" is how one of the three ends up attaching without a bound, which
//! `silk.knowledge_graph` spent M-S9b getting right — [`SilkCx::wait`] is the one
//! bridge, and `OkfDaemonManager::ensure_with` is the one call.
//!
//! ## Why a context with no runtime writes nothing
//!
//! A graph *is* a process: `okf serve` owns a database, and writing to it means
//! asking that process. A node computed without [`SilkCx::runtime`] has no
//! manager to ask, so it answers with the report it *would* have sent —
//! [`DRY_RUN`] — rather than either failing an evaluation that only wanted to
//! look, or claiming a write that never happened. `ingested_count` is 0 in that
//! mode, because 0 is how many sources the graph took.
//!
//! ## One row per source, and why a bad one does not stop the batch
//!
//! `job_report` carries every source with what became of it. A source the graph
//! refuses (a missing file, a concept id it already holds, a converter that
//! cannot read the format) is one row with its own sentence: a batch of forty
//! notes where one is unreadable is thirty-nine notes ingested, not a failed
//! evaluation. The *daemon* being unreachable is the case that fails the node,
//! because then nothing was written and saying otherwise would be a lie.

use std::path::Path;
use std::time::Duration;

use serde_json::{json, Map, Value};
use silk_okf::Ops;

use crate::kernel::{kind_of, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::ports;
use crate::registry::KindEntry;

use super::controls;
use super::file_path;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.okf_ingest.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.okf_ingest.json");

/// The wired handle's port, as the declaration spells it.
pub const HANDLE: &str = "knowledge_graph";

/// The control that names a database when no graph is wired.
pub const DB_PATH: &str = "db_path";

/// The port the sources arrive on.
pub const SOURCES: &str = "sources";

/// The two controls every source from this node carries.
pub const TAGS: &str = "tags";
pub const NAMESPACE: &str = "namespace";

/// The display control the outcome is shown in.
pub const STATUS: &str = "status";

/// What [`SilkCx::wait`] names for the attach, in both of its errors.
pub const SERVING: &str = "serving this knowledge graph";

/// How long the daemon manager gets to attach to or start an `okf serve`.
/// The manager's own start timeout is 60 s; this catches a manager that stopped
/// answering, not a cold database.
pub const SERVE_TIMEOUT: Duration = Duration::from_secs(120);

/// What [`SilkCx::wait`] names for one source's write.
pub const INGESTING: &str = "ingesting into this knowledge graph";

/// How long one source gets. Embedding a long note is the slow part, and a
/// conversion that needs a model has no bound of its own here.
pub const INGEST_TIMEOUT: Duration = Duration::from_secs(300);

/// The report's mode when the graph answered: it was written to.
pub const LIVE: &str = "live";

/// The report's mode when there was no runtime: nothing was written.
pub const DRY_RUN: &str = "dry_run";

/// What a node says with nothing wired and no path named.
pub const NO_GRAPH: &str = "No knowledge graph connected: wire a Knowledge Graph node's handle into \
                            'knowledge_graph', or name a database in 'db_path'.";

/// The suffixes a string is read as a *path* by, rather than as text.
///
/// A source that names one of these is a file, whether or not it is there — the
/// difference between "this note moved" and "remember this sentence" has to be a
/// spelling, not a filesystem call, or a typo becomes memory.
pub const PATH_SUFFIXES: [&str; 6] = ["md", "markdown", "pdf", "bib", "txt", "text"];

/// `silk.okf_ingest`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.okf_ingest", declaration: DECLARATION, make: new_kernel };

/// A new `silk.okf_ingest` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(OkfIngestKernel)
}

/// The `silk.okf_ingest` kernel.
///
/// Stateless: the manager caches the `okf serve` owner per canonical database,
/// so a second evaluation attaches to the daemon the first one started — there is
/// no lease for a node to hold, and nothing here has to be saved with the graph.
#[derive(Debug, Default)]
pub struct OkfIngestKernel;

impl SilkKernel for OkfIngestKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let Some(db) = graph_db(inputs)? else {
            cx.display(STATUS, json!(NO_GRAPH));
            return Ok(Outputs::new()
                .with("ingested_count", json!(0))
                .with("job_report", json!({"mode": DRY_RUN, "sources": [], "note": NO_GRAPH}))
                .with(HANDLE, Value::Null));
        };
        let tags = split_list(&controls::text_trimmed(inputs, TAGS, "")?);
        let namespace = controls::text_trimmed(inputs, NAMESPACE, "")?;
        let sources = sources_of(inputs.get(SOURCES))?;

        let mut rows: Vec<Value> = Vec::with_capacity(sources.len());
        let mut ingested = 0;
        let mode = if sources.is_empty() {
            // An empty batch starts nothing: a node with nothing to write must not
            // launch an `okf serve` to write it to.
            if cx.runtime().is_some() {
                LIVE
            } else {
                DRY_RUN
            }
        } else if cx.runtime().is_some() {
            let ops = open(cx, &db)?;
            for source in &sources {
                let row = ingest_one(&ops, cx, source, &tags, &namespace);
                if row["ok"] == json!(true) {
                    ingested += 1;
                }
                rows.push(row);
            }
            LIVE
        } else {
            for source in &sources {
                rows.push(source.would());
            }
            DRY_RUN
        };

        let refused = rows.iter().filter(|row| row["ok"] != json!(true)).count();
        let report = json!({
            "mode": mode,
            "db_path": db,
            "namespace": namespace,
            "tags": tags,
            "ingested": ingested,
            "refused": refused,
            "sources": rows,
        });
        cx.display(STATUS, json!(status(mode, ingested, refused, sources.len(), &db)));
        Ok(Outputs::new()
            .with("ingested_count", json!(ingested))
            .with("job_report", report)
            .with(HANDLE, json!({"db_path": db})))
    }
}

/// One source, as the `sources` port spelled it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// A file the graph should import.
    File(String),
    /// Text to store as a concept, with the title and tags it carried.
    Text { text: String, title: String, tags: Vec<String> },
    /// A path that is not there: named in the report, never written as prose.
    Missing { path: String, why: String },
}

impl Source {
    /// The row this source produces when nothing is written (a dry run).
    pub fn would(&self) -> Value {
        match self {
            Source::File(path) => json!({"kind": "file", "path": path, "ok": true, "would": "import"}),
            Source::Text { text, title, tags } => json!({
                "kind": "text",
                "title": title,
                "chars": text.chars().count(),
                "tags": tags,
                "ok": true,
                "would": "ingest",
            }),
            Source::Missing { path, why } => {
                json!({"kind": "missing", "path": path, "ok": false, "why": why, "would": "refuse"})
            }
        }
    }
}

/// The sources the port carries, in the order they arrived.
///
/// A list is what a wire carries; one string or one map is what a hand-built
/// node carries, and both mean the same thing.
pub fn sources_of(value: Option<&Value>) -> Result<Vec<Source>, NodeError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    match value {
        Value::Null => Ok(Vec::new()),
        Value::String(text) => Ok(one_text(text)),
        Value::Object(map) => Ok(vec![from_map(map)?]),
        Value::Array(items) => {
            let mut sources = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                match item {
                    Value::String(text) => sources.extend(one_text(text)),
                    Value::Object(map) => sources.push(from_map(map)?),
                    other => {
                        return Err(NodeError::new(format!(
                            "sources[{index}] needs a path, text or a map, got {}",
                            kind_of(other)
                        )));
                    }
                }
            }
            Ok(sources)
        }
        other => {
            Err(NodeError::new(format!("'{SOURCES}' needs a list of paths or text, got {}", kind_of(other))))
        }
    }
}

/// One string source: a file when it exists, a named refusal when it looks like
/// a path and is not there, and text otherwise.
fn one_text(text: &str) -> Vec<Source> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let path = file_path::absolute(&file_path::expand_home(text.trim()));
    if path.is_file() {
        return vec![Source::File(text.trim().to_string())];
    }
    if looks_like_a_path(text) {
        return vec![Source::Missing {
            path: text.trim().to_string(),
            why: format!("{} is not a file", path.display()),
        }];
    }
    vec![Source::Text { text: text.trim().to_string(), title: title_of(text), tags: Vec::new() }]
}

/// Whether *text* is spelt like a path rather than like a sentence.
///
/// Two things make it a path: a separator, or one of [`PATH_SUFFIXES`]. A
/// sentence with a comma or a full stop is neither, which is what keeps
/// "remember this, please" out of the file arm.
pub fn looks_like_a_path(text: &str) -> bool {
    let text = text.trim();
    if text.lines().count() > 1 {
        return false;
    }
    if text.contains('/') || text.contains('\\') {
        return true;
    }
    let suffix = Path::new(text).extension().and_then(|ext| ext.to_str()).unwrap_or_default();
    PATH_SUFFIXES.iter().any(|known| known.eq_ignore_ascii_case(suffix))
}

/// A map source: `path`, or `text` with an optional `title` and `tags`.
fn from_map(map: &Map<String, Value>) -> Result<Source, NodeError> {
    if let Some(path) = map.get("path").and_then(Value::as_str).map(str::trim).filter(|p| !p.is_empty()) {
        let sources = one_text(path);
        return sources
            .into_iter()
            .next()
            .map(Ok)
            .unwrap_or_else(|| Err(NodeError::new("a source map's 'path' is empty")));
    }
    let text = ["text", "content", "value"]
        .iter()
        .find_map(|field| map.get(*field).and_then(Value::as_str))
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| NodeError::new("a source map needs 'path', or 'text' to remember"))?;
    let title = map
        .get("title")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|title| !title.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| title_of(text));
    Ok(Source::Text { text: text.to_string(), title, tags: strings_of(map.get("tags")) })
}

/// The title a text source from a string is filed under: its first sentence, cut
/// to something a concept tree can draw.
pub fn title_of(text: &str) -> String {
    let first = text.lines().map(str::trim).find(|line| !line.is_empty()).unwrap_or_default();
    let short: String = first.chars().take(80).collect();
    if short.trim().is_empty() {
        "Untitled".to_string()
    } else {
        short
    }
}

/// A comma-separated control as a list, or a list as itself.
pub fn split_list(text: &str) -> Vec<String> {
    text.split(',').map(str::trim).filter(|part| !part.is_empty()).map(str::to_string).collect()
}

/// A `tags` value as a list: an array, or one comma-separated string.
pub fn strings_of(value: Option<&Value>) -> Vec<String> {
    match value {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_string)
            .collect(),
        Some(Value::String(text)) => split_list(text),
        _ => Vec::new(),
    }
}

/// The database one evaluation acts on: the wired graph's `db_path`, else the
/// control, else nothing.
///
/// The handle is checked against `okf_graph` **here**, so a wiring that is not a
/// graph is refused in one sentence naming the port rather than three nodes later
/// inside a daemon (D17).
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

/// The live owner of *db*, as the typed ops of its graph.
///
/// One `ensure_with` through [`SilkCx::wait`]: the manager attaches to whoever
/// already serves that database or starts an `okf serve` for it, and the lane is
/// the graph's own (`None`) — naming one here would re-embed a graph somebody
/// else embedded at their width.
pub fn open(cx: &SilkCx<'_>, db: &str) -> Result<Ops, NodeError> {
    let Some(runtime) = cx.runtime_arc().cloned() else {
        return Err(NodeError::new(
            "this knowledge graph needs Silk's runtime and this node was computed without one",
        ));
    };
    let path = std::path::PathBuf::from(db);
    let shown = db.to_string();
    let opened =
        cx.wait(SERVING, SERVE_TIMEOUT, async move { runtime.okf.ensure_with(&path, None).await })?;
    let daemon = opened
        .map_err(|error| NodeError::new(format!("cannot serve the knowledge graph at {shown}: {error}")))?;
    Ok(daemon.ops())
}

/// One source, written and reported.
fn ingest_one(ops: &Ops, cx: &SilkCx<'_>, source: &Source, tags: &[String], namespace: &str) -> Value {
    let (op, params) = match source {
        Source::File(path) => ("import_file", import_params(path)),
        Source::Text { text, title, tags: own } => {
            ("ingest", concept_params(text, title, own, tags, namespace))
        }
        Source::Missing { .. } => return source.would(),
    };
    let ops = ops.clone();
    let op_name = op.to_string();
    let asked = params.clone();
    let answer = cx.wait(INGESTING, INGEST_TIMEOUT, async move { ops.call_raw(&op_name, &asked).await });
    let mut row = source.would();
    let object = row.as_object_mut().expect("a row is a map");
    object.insert("op".into(), json!(op));
    match answer {
        Ok(Ok(value)) => {
            object.insert("ok".into(), json!(true));
            object.insert("answer".into(), value);
        }
        Ok(Err(error)) => {
            object.insert("ok".into(), json!(false));
            object.insert("error".into(), json!(error.to_string()));
        }
        Err(error) => {
            object.insert("ok".into(), json!(false));
            object.insert("error".into(), json!(error.message));
        }
    }
    row
}

/// The params `import_file` takes (OKF's typed op).
fn import_params(path: &str) -> Map<String, Value> {
    let mut params = Map::new();
    params.insert("file_path".into(), json!(path));
    params
}

/// The params `ingest` takes for text: `kind: "thoughts"`, which is how OKF
/// stores a body somebody wrote rather than a file it converted.
///
/// The graph's own `tags` and the source's are merged once, so a concept filed by
/// this node carries both and neither twice.
fn concept_params(
    text: &str,
    title: &str,
    own: &[String],
    tags: &[String],
    namespace: &str,
) -> Map<String, Value> {
    let mut all: Vec<String> = tags.to_vec();
    for tag in own {
        if !all.contains(tag) {
            all.push(tag.clone());
        }
    }
    let mut params = Map::new();
    params.insert("kind".into(), json!("thoughts"));
    params.insert("thoughts".into(), json!(text));
    params.insert("title".into(), json!(title));
    // OKF files a thought under a topic; an empty namespace means the graph's
    // own inbox rather than a folder called "".
    params.insert("topic".into(), json!(if namespace.is_empty() { "inbox" } else { namespace }));
    params.insert("tags".into(), json!(all));
    params
}

/// Whether *value* carries nothing: an unwired port, or an empty map.
fn is_absent(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Object(map) => map.is_empty(),
        _ => false,
    }
}

/// The status line: how much of the batch the graph took.
pub fn status(mode: &str, ingested: usize, refused: usize, total: usize, db: &str) -> String {
    if mode == DRY_RUN {
        return format!("dry run: {total} source(s) ready, nothing written · {db}");
    }
    if total == 0 {
        return format!("nothing to ingest · {db}");
    }
    format!("{ingested} of {total} ingested · {refused} refused · {db}")
}
