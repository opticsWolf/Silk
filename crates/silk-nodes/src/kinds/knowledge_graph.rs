// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.knowledge_graph` (§15.1 row 34): `SilkKnowledgeGraphNode`, form **D**.
//!
//! One OKFgraph knowledge graph, served once and shared: search, read, traverse
//! and ingest for every ToolBox the `knowledge` wire reaches. Python's node owned
//! an `OkfGraph` (a client to a live `okf serve`) and re-embedded it when the
//! settings changed; this kernel ports everything that can be decided **from the
//! form and the wires** — the paths, the lane, the space, and every refusal that
//! can be read off a handle — and then asks the runtime for the daemon:
//!
//! > `OkfDaemonManager::ensure_with` is `async`, and a `SilkKernel::compute` is
//! > not.
//!
//! [`SilkCx::wait`] is the seam's one answer to that, so a ready graph is served
//! through it: the manager attaches to the owner of that database or starts one,
//! and the node emits the `okf_graph` wire it built. §5.1's rule still holds —
//! a wiring that would be refused never launches a server, because every refusal
//! is decided before the call. A context with no runtime is the one case that
//! answers instead of serving, in [`SERVING`]'s own sentence.
//!
//! **What the node hands over:** the lane's settings. `ensure` would serve on
//! okfgraph's defaults — its own model, its own bundle root — which for a graph
//! embedded at Silk's width or model is a re-embed to undo, so the graph is
//! served through `OkfDaemonManager::ensure_with` with a lane this node builds:
//!
//! * lane A — the plan's model, width, device, precision and bundle root
//!   ([`lane_config`]);
//! * lane B — a lease on the wired `silk-onnx-serve` host, and the scoped
//!   endpoint it answered ([`lane_b`], `Runtime::onnx`);
//! * lane C — a lease on the wired `llama-server` (`LlamaPoolManager::ensure`),
//!   plus the family, pooling and prefixes only the file knows ([`lane_c`]);
//! * the rerank and image halves, each a host of its own ([`rerank_half`],
//!   [`image_half`]).
//!
//! Every one of those is a **pin**: an `OnnxModelLease` releases on drop, so the
//! kernel holds the leases it took ([`KnowledgeGraphKernel`]'s `pins`) and
//! replaces them only when the wiring that asked for them changes. What is left
//! of the run layer is one thing — a custom `executable`
//! ([`EXECUTABLE_HANDOVER`]), whose override lives on `DaemonOptions::exe` —
//! and it is refused before the runtime is asked rather than served without the
//! binary the wiring named. The lane still travels on the `okf_graph` wire.
//!
//! ## The three lanes (§12.3), as this node picks them
//!
//! | Lane | When | What the vectors come from |
//! |---|---|---|
//! | **A — unwired** | nothing on `embedder` | `okf serve` loads the model itself, on the graph's own row (or Silk's default) |
//! | **B — shared ONNX** | the ONNX Loader's embedding handle | the wired `silk-onnx-serve` host, identity `auto` |
//! | **C — GGUF** | the Embedder Loader's handle and `embed_source = gguf` | the wired `llama-server`, with the file's family, pooling and width |
//!
//! A reranker follows the same three (`rerank_*`), and so do images
//! (`image_*`): a wired ONNX vision host is lane B's image half. The lane letter
//! and the space are what the `okf_graph` wire carries, so a downstream node can
//! tell a graph on the daemon's own model from one on a loader's.
//!
//! ## What is not ported, and why it is not a third thing
//!
//! * **Serving, pins and re-embedding.** All three are calls to the daemon
//!   (`ensure`, `health`, `pins`, `check_pins`, `reembed`), and all three are
//!   async. The `applied` record Python kept (`_changed_here`, `_embed_key`) is
//!   *about* those pins, so it belongs with them.
//! * **The prefix table.** Python resolved the Prefixes row through
//!   `functions/embed_prefixes.py` and folded the answer into the model id as a
//!   `+p<tag>` pin. The row's own word (`auto`, `none`, `Query=…|Document=…`)
//!   travels on the wire, and the pin is the lane builder's: okf's `Settings`
//!   takes `embed_prefixes` as a declaration and pins from the identity it reads
//!   at boot (§12.3, OKF-8).

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{json, Value};
use silk_models::gguf::read_embedding_meta;
use silk_okf::LaneConfig;

use crate::kernel::{detached_error, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::file_path;
use super::onnx_roles;
use super::parse_declaration;
use crate::migrate::knowledge_graph as migrate;

/// The kind's declaration (`declarations/silk.knowledge_graph.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.knowledge_graph.json");

/// What [`SilkCx::wait`] names for the serve, in both of its errors.
pub const SERVING: &str = "serving this graph";

/// How long the daemon manager gets to attach or start an `okf serve`.
///
/// Longer than the manager's own start timeout (60 s), so its report arrives
/// first: this is the bound for a manager that stopped answering, not for a
/// cold database.
pub const SERVE_TIMEOUT: Duration = Duration::from_secs(120);

/// What [`SilkCx::wait`] names for a wired ONNX host's lease, in both of its
/// errors: lane B and the rerank/image halves all take one.
pub const LEASING: &str = "leasing the wired silk-onnx-serve host";

/// How long a lease gets. A cold host starts (its own 60 s), probes its binary
/// and then `POST /admin/load`s a model that may be downloaded: the lease's own
/// bound is `LOAD_TIMEOUT` (600 s), so this only catches a manager that stopped
/// answering.
pub const LEASE_TIMEOUT: Duration = Duration::from_secs(660);

/// What [`SilkCx::wait`] names for a wired GGUF embedder's pool.
pub const POOLING: &str = "starting the wired llama-server pool";

/// How long the pool gets: `LlamaPoolManager::ensure` waits for readiness (180 s
/// by default) plus its own reserve, and a cold 30 GB model off a slow disk is
/// minutes rather than seconds.
pub const POOL_TIMEOUT: Duration = Duration::from_secs(300);

/// Why a lane C graph with a *GGUF* reranker is not served: the handle names a
/// pool by id, and only a started pool has an address — so a reranker whose
/// loader has not run yet is a wiring to finish, not an address to invent.
pub const RERANK_POOL_MISSING: &str = "the wired GGUF reranker's pool is not running yet: evaluate \
     its loader first (a pool's address comes from the server it started), or wire the ONNX \
     Loader's rerank handle instead";

/// Why a graph with its own `okf` binary is not served yet: the override lives
/// on `DaemonOptions::exe`, which is the manager's, not the lane's.
pub const EXECUTABLE_HANDOVER: &str = "a custom `executable` is not handed to OkfDaemonManager \
     yet (`DaemonOptions::exe` is the manager's, not the lane's), so serving would use the \
     discovered `okf` binary instead; unwire it";

/// The model a graph is embedded with when nothing is wired: Silk's own default
/// embedder — the Model row's first entry — so a blank description names what
/// the ONNX Loader would pick rather than whatever okf's table prefers.
pub const DEFAULT_EMBED_MODEL: &str = onnx_roles::DEFAULT_EMBED_MODEL;

/// The widths a graph may be built at (`LADDER_DIMS`).
pub const LADDER_DIMS: &[i64] = &[32, 64, 128, 256, 512, 768, 1024];

/// The width no image search can go past (`VISION_MAX_DIM`).
pub const VISION_MAX_DIM: i64 = 768;

/// The widths okf stores at all (`DIM_RANGE`): a ladder step is a recommendation,
/// this is the rule.
pub const DIM_RANGE: (i64, i64) = (32, 1024);

/// The folder, directly under a root, that holds a project's graph.
pub const GRAPH_DIR: &str = ".okfgraph";

/// OKFgraph's default database name.
pub const DB_NAME: &str = "okfgraph.db";

/// The families okf brings its own prefix table for; any other family name is
/// legal and embeds without prefixes.
pub const FAMILY_PREFIXES: &[&str] = &["nomic-v1.5"];

/// The Matryoshka steps okf knows for a family on the external lane; any other
/// family is served at its model's own width.
pub const FAMILY_LADDERS: &[(&str, &[i64])] = &[("nomic-v1.5", &[64, 128, 256, 512, 768])];

/// `silk.knowledge_graph`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.knowledge_graph",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["SilkKnowledgeGraphNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.knowledge_graph` kernel.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(KnowledgeGraphKernel::new())
}

/// §18's V6 migration for this kind, in `migrate::knowledge_graph`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// Which of §12.3's three lanes a node runs on, and what the vectors come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Lane {
    /// Lane A: `okf serve` loads the model itself.
    Unwired {
        /// The model row: the ONNX description's id, or Silk's default.
        model_id: String,
        /// Where it runs (`auto`, `cpu`, `cuda`).
        device: String,
        /// `auto` follows the device.
        precision: String,
    },
    /// Lane B: the wired `silk-onnx-serve` host, identity `auto`.
    SharedOnnx {
        /// The model the host serves — okf is told it must be exactly this.
        model_id: String,
        /// The width the host was opened at.
        dim: i64,
        /// The precision it will land on.
        precision: String,
    },
    /// Lane C: a wired `llama-server`, declared family and server-side counting.
    Gguf {
        /// `gguf/<stem>`, the pin's model half.
        model_id: String,
        /// okf's family label for the file.
        family: String,
        /// What the server pools by (`mean`, `last`, `cls`).
        pooling: String,
        /// The width to store.
        dim: i64,
        /// What the Embedder Loader's Prefixes row said.
        prefixes: String,
    },
}

impl Lane {
    /// `A`, `B` or `C`: the letter the node's lane row shows.
    pub fn letter(&self) -> &'static str {
        match self {
            Lane::Unwired { .. } => "A",
            Lane::SharedOnnx { .. } => "B",
            Lane::Gguf { .. } => "C",
        }
    }

    /// The lane in a sentence.
    pub fn describe(&self) -> String {
        match self {
            Lane::Unwired { .. } => "lane A (okfgraph's own model, in the daemon)".to_string(),
            Lane::SharedOnnx { .. } => "lane B (the wired ONNX host)".to_string(),
            Lane::Gguf { .. } => "lane C (the wired GGUF embedder)".to_string(),
        }
    }

    /// The model the graph's vectors are filed under.
    ///
    /// Lane A with no description names Silk's default, which is what okf would
    /// load (Python’s `_text_model`: `spec.model_id or DEFAULT_EMBED_MODEL`).
    pub fn model_id(&self) -> &str {
        match self {
            Lane::Unwired { model_id, .. } if model_id.is_empty() => DEFAULT_EMBED_MODEL,
            Lane::Unwired { model_id, .. } | Lane::SharedOnnx { model_id, .. } => model_id,
            Lane::Gguf { model_id, .. } => model_id,
        }
    }

    /// The space as the `okf_graph` wire carries it: what the vectors are.
    pub fn space(&self, dim: i64) -> Value {
        match self {
            Lane::Unwired { model_id, device, precision } => json!({
                "model_id": if model_id.is_empty() { DEFAULT_EMBED_MODEL } else { model_id },
                "dim": dim,
                "device": device,
                "precision": precision,
            }),
            Lane::SharedOnnx { model_id, dim, precision } => json!({
                "model_id": model_id,
                "dim": dim,
                "precision": precision,
            }),
            Lane::Gguf { model_id, family, pooling, dim, prefixes } => json!({
                "model_id": model_id,
                "dim": dim,
                "family": family,
                "pooling": pooling,
                "precision": "gguf",
                "prefixes": prefixes,
            }),
        }
    }
}

/// What a graph that is ready to be served would be.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// The database the graph lives in.
    pub db_path: PathBuf,
    /// Where its markdown bundle goes.
    pub bundle_root: PathBuf,
    /// The `okf` binary, or `""` for the discovered one.
    pub executable: String,
    /// The width the graph is built at.
    pub dim: i64,
    /// Where the vectors come from.
    pub lane: Lane,
    /// The reranker rows, when one is wired.
    pub reranker: Option<Value>,
    /// The image rows, when one is wired.
    pub image: Option<Value>,
}

impl Plan {
    /// The `okf_graph` value: `{db_path, space, lane, bundle_root}`.
    pub fn handle(&self) -> Value {
        json!({
            "db_path": self.db_path.display().to_string(),
            "space": self.lane.space(self.dim),
            "lane": self.lane.letter(),
            "bundle_root": self.bundle_root.display().to_string(),
        })
    }

    /// The status lines: the lane, then what embeds, reranks and embeds images.
    pub fn status(&self) -> Vec<String> {
        let mut lines = vec![
            self.lane.describe(),
            format!("{} on {} ({} dims)", self.lane.model_id(), self.bundle_root.display(), self.dim),
        ];
        lines.extend(self.model_lines());
        lines
    }

    /// Python's `_model_lines`: what embeds, what reranks, how images are found.
    fn model_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        match &self.lane {
            Lane::Unwired { model_id, device, .. } => lines.push(format!(
                "No embedder wired: okf loads {} itself, on {device}. Wire an ONNX Loader \
                 (Embedding role) or an Embedder Loader to change it.",
                if model_id.is_empty() { DEFAULT_EMBED_MODEL } else { model_id }
            )),
            Lane::SharedOnnx { model_id, dim, .. } => lines.push(format!(
                "Embedding through the wired ONNX host {model_id} ({dim} dims): it names its own \
                 precision and vector space, and must stay loaded for search and ingest to work."
            )),
            Lane::Gguf { model_id, family, pooling, dim, .. } => lines.push(format!(
                "Embedding through the wired GGUF embedder {model_id} (from its file: family \
                 {family}, {pooling} pooling, {dim} dims); it must stay loaded for search and \
                 ingest to work."
            )),
        }
        match &self.image {
            Some(image) => {
                lines.push(format!("Embedding images with {}.", image["model_id"].as_str().unwrap_or("")))
            }
            None => lines.push(image_line(&self.lane)),
        }
        match &self.reranker {
            Some(reranker) => lines.push(format!(
                "Reranking every search with {}.",
                reranker["model_id"].as_str().unwrap_or("")
            )),
            None => lines.push("No reranker wired: searches are not reranked.".to_string()),
        }
        lines
    }
}

/// How images are found on a graph with no image model wired (Python's
/// `_image_line`).
fn image_line(lane: &Lane) -> String {
    let text = lane.model_id();
    let image = onnx_roles::vision_partner(text);
    if image.is_empty() {
        return format!("No image model pairs with {text}: images are searched by their captions.");
    }
    format!("Embedding images with {image} (auto).")
}

/// Every graph database under *roots*, first root first (Python's
/// `find_databases`).
///
/// Two places per root and no deeper: OKFgraph's own `<root>/okfgraph.db`, and
/// any `*.db` inside `<root>/.okfgraph/` — that folder is the graph's, so
/// whatever database it holds is one. Other `*.db` files at the root are the
/// project's (SQLite and the like) and are left alone.
pub fn find_databases(roots: &[String]) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = Vec::new();
    for root in roots {
        let base = file_path::expand_home(root);
        let mut candidates = vec![base.join(DB_NAME)];
        if let Ok(entries) = std::fs::read_dir(base.join(GRAPH_DIR)) {
            let mut graphs: Vec<PathBuf> = entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| path.is_file() && file_path::has_suffix(path, &["db"]))
                .collect();
            graphs.sort();
            candidates.extend(graphs);
        }
        for candidate in candidates {
            if candidate.exists() && !found.contains(&candidate) {
                found.push(candidate);
            }
        }
    }
    found
}

/// `(db_path, bundle_root)` with the roots' defaults applied (Python's
/// `resolve_paths`).
///
/// A database typed or wired in wins. Otherwise the first graph found in the
/// roots, otherwise a new one in the first root's `.okfgraph`. The bundle root,
/// left empty, is `.okfgraph/bundle` beside whichever database that is.
pub fn resolve_paths(inputs: &PortValues) -> Result<(PathBuf, PathBuf), NodeError> {
    let roots = inputs.paths("roots")?;
    let found = find_databases(&roots);
    let typed = inputs.text("db_path")?;
    let db_path = if !typed.is_empty() {
        file_path::absolute(&file_path::expand_home(&typed))
    } else if let Some(first) = found.first() {
        first.clone()
    } else {
        match roots.first() {
            Some(root) => file_path::absolute(&file_path::expand_home(root)).join(GRAPH_DIR).join(DB_NAME),
            None => PathBuf::new(),
        }
    };
    let typed_bundle = inputs.text("bundle_root")?;
    let bundle_root = if !typed_bundle.is_empty() {
        file_path::absolute(&file_path::expand_home(&typed_bundle))
    } else if db_path.as_os_str().is_empty() {
        PathBuf::new()
    } else {
        bundle_root_for(&db_path)
    };
    Ok((db_path, bundle_root))
}

/// `<graph>/.okfgraph/bundle` for the graph at *db*: the project is the
/// database's folder, or the one above it when the database already sits in
/// `.okfgraph`.
fn bundle_root_for(db: &Path) -> PathBuf {
    let parent = db.parent().unwrap_or_else(|| Path::new("."));
    let graph_dir = if parent.file_name().is_some_and(|name| name == GRAPH_DIR) {
        parent.to_path_buf()
    } else {
        parent.join(GRAPH_DIR)
    };
    graph_dir.join("bundle")
}

/// `gguf` or `onnx`: the lane the Embedder row picks (`embed_source`), with
/// anything else read as `onnx`.
pub fn embed_source(inputs: &PortValues) -> Result<&'static str, NodeError> {
    Ok(match inputs.text("embed_source")?.as_str() {
        "gguf" => "gguf",
        _ => "onnx",
    })
}

/// The graph's vector width, as the node's row spells it: a ladder step, or 512.
pub fn graph_dim(inputs: &PortValues) -> Result<i64, NodeError> {
    let raw = inputs.text("embedding_dim")?;
    let dim: i64 = raw.parse().unwrap_or(512);
    Ok(if LADDER_DIMS.contains(&dim) { dim } else { 512 })
}

/// Whether *handle* is the ONNX Loader's embedding handle (read off the map
/// alone: nothing starts).
pub fn is_onnx_embedder(handle: Option<&Value>) -> bool {
    handle.is_some_and(|handle| {
        handle["backend"] == "onnx" && handle["role"] == "embedding" && !handle["pool"].is_null()
    })
}

/// Whether *handle* is the Embedder Loader's handle.
pub fn is_gguf_embedder(handle: Option<&Value>) -> bool {
    handle.is_some_and(|handle| {
        handle["backend"] == "gguf" && handle["role"] == "embedding" && !handle["pool"].is_null()
    })
}

/// Whether *handle* is the ONNX Loader's vision handle.
pub fn is_onnx_vision(handle: Option<&Value>) -> bool {
    handle.is_some_and(|handle| handle["role"] == "vision" && !handle["pool"].is_null())
}

/// An `onnx_embedder` description (`runtime: embroider`), or `None`.
fn onnx_description(value: Option<&Value>) -> Option<Value> {
    let value = value?;
    (value["runtime"] == "embroider").then(|| value.clone())
}

/// okf's family label for a GGUF: `nomic-v1.5` when it is one (okf has its
/// prefixes and its ladder), else the model's own name, made a legal label.
pub fn gguf_family(name: Option<&str>, path: &Path) -> String {
    let text = match name {
        Some(name) if !name.is_empty() => name.to_lowercase().replace('_', "-"),
        _ => file_path::stem(path).to_lowercase().replace('_', "-"),
    };
    if text.contains("nomic-embed-text-v1.5") || text.contains("nomic-embed-text-v1-5") {
        return "nomic-v1.5".to_string();
    }
    sanitise_label(&text, "gguf")
}

/// The label rule the three family helpers share: `[a-z0-9.-]` kept, every other
/// run one `-`, trimmed, at most 64 characters, and *fallback* when empty.
fn sanitise_label(text: &str, fallback: &str) -> String {
    let mut out = String::new();
    let mut dash = false;
    for character in text.chars() {
        if character.is_ascii_alphanumeric() || character == '.' || character == '-' {
            out.push(character);
            dash = false;
        } else if !dash {
            out.push('-');
            dash = true;
        }
    }
    let cleaned = out.trim_matches(['-', '.']);
    match &cleaned[..cleaned.len().min(64)] {
        "" => fallback.to_string(),
        label => label.to_string(),
    }
}

/// The width to store for a GGUF family: the row's step where the family has a
/// ladder, else the model's own width (okf cannot shorten it).
fn gguf_dim(family: &str, width: i64, dim: i64) -> i64 {
    let ladder = FAMILY_LADDERS.iter().find(|(name, _)| *name == family).map(|(_, ladder)| *ladder);
    match ladder {
        Some(ladder) => {
            if ladder.contains(&dim) {
                dim
            } else {
                ladder.last().copied().unwrap_or(dim)
            }
        }
        None => {
            if width != 0 {
                width
            } else {
                dim
            }
        }
    }
}

/// Why the wired image model cannot serve this graph, or `""` (Python's
/// `_image_problem`).
///
/// Read off the handle: nothing starts. okf checks the same rules at boot on the
/// host's own `text_partner` and fusion space; saying it here turns the node red
/// instead of the server.
fn image_problem(image: &Value, text: &str, dim: i64, graph_precision: &str) -> String {
    let model = image["model_id"].as_str().unwrap_or("");
    let partner = image["text_partner"].as_str().unwrap_or("");
    let host_dim = image["dim"].as_i64().unwrap_or(0);
    if partner.is_empty() {
        return format!("{model} names no text partner: image vectors would compare against nothing.");
    }
    if partner != text {
        return format!(
            "{model} shares vectors with {partner}, not {text}: wire {partner}'s embedder, or pick \
             the vision model paired with {text}."
        );
    }
    if dim > VISION_MAX_DIM {
        return format!(
            "Image search needs a vector width of at most {VISION_MAX_DIM} ({dim} here): images are \
             searched by their captions. Unwire image_model, or rebuild the graph narrower."
        );
    }
    if host_dim != 0 && host_dim != dim {
        return format!(
            "The vision host would open at {host_dim} dims but the graph is {dim}: set the loader's \
             Width to {dim}."
        );
    }
    if model.starts_with("google/embeddinggemma-2-vision") && !graph_precision.is_empty() {
        let device = image["device"].as_str().unwrap_or("cpu");
        let precision = image["precision"].as_str().unwrap_or("auto");
        let lands = onnx_roles::landing_precision(model, device, precision);
        if !lands.is_empty() && lands != graph_precision {
            let fix = if graph_precision == "fp16" && device == "cpu" {
                "set the image loader's Device to cuda".to_string()
            } else {
                format!("set the image loader's Precision to {graph_precision}")
            };
            return format!(
                "The graph's text vectors are {graph_precision}; {model} would fuse image vectors \
                 at {lands} on {device} (Gemma text and image precision must match): {fix}."
            );
        }
    }
    String::new()
}

/// What a ready graph would be, or the sentence saying why it is not.
///
/// Every refusal here is Python's own, in its words: they are states of the form
/// (a row on the wrong lane, a loader that would open at another width), not
/// failures of the node.
pub fn plan(inputs: &PortValues) -> Result<Plan, NodeError> {
    let (db_path, bundle_root) = resolve_paths(inputs)?;
    if db_path.as_os_str().is_empty() {
        return Err(NodeError::new(
            "Choose a database file for the graph, or wire roots to find (or create) one in \
             <root>/.okfgraph.",
        ));
    }
    let dim = graph_dim(inputs)?;
    let source = embed_source(inputs)?;
    let embedder = inputs.get("embedder");
    let description = onnx_description(inputs.get("onnx_embedder"));
    let lane = if is_onnx_embedder(embedder) {
        let handle = embedder.expect("checked a moment ago");
        let width = handle["dim"].as_i64().unwrap_or(0);
        let model_id = handle["model_id"].as_str().unwrap_or("").to_string();
        if width != 0 && width != dim {
            return Err(NodeError::new(format!(
                "The ONNX host would open at {width} dims ({model_id}) but the graph is {dim}: set \
                 the loader's Width to {dim}, or the graph's Vector dim to {width}."
            )));
        }
        Lane::SharedOnnx {
            model_id: model_id.clone(),
            dim: if width == 0 { dim } else { width },
            precision: onnx_roles::landing_precision(
                &model_id,
                handle["device"].as_str().unwrap_or("cpu"),
                handle["precision"].as_str().unwrap_or("auto"),
            ),
        }
    } else if source == "gguf" {
        if !is_gguf_embedder(embedder) {
            return Err(NodeError::new(
                "The Embedder row is gguf: wire the Embedder Loader's model_obj into embedder.",
            ));
        }
        let handle = embedder.expect("checked a moment ago");
        let path = PathBuf::from(handle["model_path"].as_str().unwrap_or(""));
        let meta = read_embedding_meta(&path).unwrap_or_default();
        let family = gguf_family(meta.name.as_deref(), &path);
        let width = meta.width.unwrap_or(0) as i64;
        let stored = gguf_dim(&family, width, dim);
        if !FAMILY_LADDERS.iter().any(|(name, _)| *name == family)
            && width != 0
            && !(DIM_RANGE.0 <= width && width <= DIM_RANGE.1)
        {
            return Err(NodeError::new(format!(
                "gguf/{} makes {width}-dim vectors; okf stores {} to {}. Load a smaller embedding \
                 model.",
                file_path::stem(&path),
                DIM_RANGE.0,
                DIM_RANGE.1
            )));
        }
        Lane::Gguf {
            model_id: format!("gguf/{}", file_path::stem(&path)),
            family,
            pooling: meta
                .pooling
                .map(|pooling| pooling.as_str().to_string())
                .unwrap_or_else(|| "mean".to_string()),
            dim: stored,
            prefixes: handle["prefixes"].as_str().unwrap_or("").to_string(),
        }
    } else if is_gguf_embedder(embedder) && description.is_none() {
        // With a spec node on onnx_embedder too, the row is choosing between two
        // wires; alone, the GGUF wire would be ignored silently.
        return Err(NodeError::new(
            "A GGUF embedder is wired on embedder, but the Embedder row is onnx: set the row to \
             gguf to embed with it, or unwire it.",
        ));
    } else if embedder.is_some()
        && !is_onnx_embedder(embedder)
        && !is_gguf_embedder(embedder)
        && !embedder.expect("present").is_null()
    {
        return Err(NodeError::new(
            "The embedder input takes an embedding model: the Embedder Loader's model_obj (a GGUF \
             model on Silk's llama.cpp server) or the ONNX Loader's (embroider's own host); this \
             model handle is not one.",
        ));
    } else {
        let described = description.unwrap_or(Value::Null);
        Lane::Unwired {
            model_id: described["model_id"].as_str().unwrap_or("").to_string(),
            device: described["device"].as_str().unwrap_or("cpu").to_string(),
            precision: described["precision"].as_str().unwrap_or("auto").to_string(),
        }
    };

    // The text precision the image vectors must match: where the wired text
    // loader lands (never one remembered from another graph — a kernel has no
    // `applied` record; that is the daemon's).
    let graph_precision = match &lane {
        Lane::SharedOnnx { precision, .. } => precision.clone(),
        _ => String::new(),
    };
    let image = inputs.get("image_model").filter(|_| is_onnx_vision(inputs.get("image_model")));
    if let Some(image) = image {
        let problem = image_problem(image, lane.model_id(), dim, &graph_precision);
        if !problem.is_empty() {
            return Err(NodeError::new(problem));
        }
    }
    let reranker = inputs.get("reranker").filter(|reranker| reranker["role"] == "rerank").cloned();
    Ok(Plan {
        db_path,
        bundle_root,
        executable: inputs.text("executable")?,
        dim: match &lane {
            Lane::Gguf { dim, .. } => *dim,
            _ => dim,
        },
        lane,
        reranker,
        image: image.cloned(),
    })
}

/// The lane settings a lane A plan hands to `OkfDaemonManager::ensure_with`.
///
/// The plan's own half is the model (Silk's default when the row is blank, not
/// okf's), the width, the device, the precision and the bundle root: exactly
/// what okfgraph's defaults would otherwise decide, which for this node's graph
/// would embed into another space. Lanes B and C are [`lane_b`] and [`lane_c`],
/// which also need the address their lease answered; the rerank and image
/// halves are attached afterwards by [`attach_halves`].
pub fn lane_config(plan: &Plan) -> Result<LaneConfig, NodeError> {
    let (device, precision) = match &plan.lane {
        Lane::Unwired { device, precision, .. } => (device.clone(), precision.clone()),
        Lane::SharedOnnx { .. } | Lane::Gguf { .. } => {
            return Err(NodeError::new(
                "a lane B or C graph is served from its wired host's address, which only a lease \
                 answers (lane_config is the lane A half)",
            ))
        }
    };
    if !plan.executable.is_empty() {
        return Err(NodeError::new(EXECUTABLE_HANDOVER));
    }
    Ok(LaneConfig::unwired()
        .with_bundle_root(plan.bundle_root.clone())
        .with_embedding_dim(lane_dim(plan)?)
        .with_model(plan.lane.model_id())
        .with_device(device)
        .with_precision(precision))
}

/// Lane B: the wired host's scoped endpoint, and nothing else.
///
/// Identity is `auto` (the `LaneConfig::shared_onnx` constructor's own choice):
/// okf asks the host `GET {endpoint}/v1/models` and pins the space it names,
/// which is what makes a lane B graph pin exactly what a lane A one would. The
/// model, device and precision are the *host's* then, so they are not written
/// into the settings — `LaneConfig::settings` only emits them for lane A's own
/// loader.
pub fn lane_b(plan: &Plan, endpoint: &str) -> Result<LaneConfig, NodeError> {
    let Lane::SharedOnnx { .. } = plan.lane else {
        return Err(NodeError::new("lane_b needs a plan whose lane is B (a wired ONNX host)"));
    };
    Ok(LaneConfig::shared_onnx(endpoint)
        .with_bundle_root(plan.bundle_root.clone())
        .with_embedding_dim(lane_dim(plan)?))
}

/// Lane C: the wired `llama-server`'s `/v1`, declared family, server counting.
///
/// `LaneConfig::gguf` is the constructor — it is the one that sets
/// `Identity::Declared` (a GGUF host answers any model name with the model it
/// loaded, so okf trusts this config instead of asking) and
/// `Counter::ServerTokenize` (the file's vocabulary is the server's, so its own
/// `POST /tokenize` is the only exact count). The plan then overrides what only
/// the *file* knows: okf's family label, the pooling the GGUF header asked for,
/// the prefixes row, and the pin label `gguf/<stem>`.
pub fn lane_c(plan: &Plan, endpoint: &str, gguf: &Path) -> Result<LaneConfig, NodeError> {
    let Lane::Gguf { model_id, family, pooling, prefixes, .. } = &plan.lane else {
        return Err(NodeError::new("lane_c needs a plan whose lane is C (a wired GGUF embedder)"));
    };
    let mut config = LaneConfig::gguf(endpoint, gguf)
        .with_bundle_root(plan.bundle_root.clone())
        .with_embedding_dim(lane_dim(plan)?);
    if let silk_okf::Lane::Gguf(host) = &mut config.lane {
        host.model_id = Some(model_id.clone());
        host.family = Some(family.clone());
        host.pooling = Some(pooling.clone());
        if !prefixes.is_empty() {
            host.prefixes = Some(prefixes.clone());
        }
    }
    Ok(config)
}

/// The rerank half: a host at `endpoint`, told which family and how many tokens
/// it may take.
///
/// The rerank keys are `rerank_*` (`silk_okf::LaneConfig::settings`), and okf
/// reads the *first* model the endpoint lists — so the address has to be the
/// scoped one (`/views/<handle>/v1`), exactly as lane B's is.
pub fn rerank_half(handle: &Value, endpoint: &str) -> silk_okf::External {
    let mut host = silk_okf::External::at(endpoint)
        .count(silk_okf::Counter::ServerTokenize)
        .model(handle_text(handle, "model_id"));
    let family = handle_text(handle, "family");
    if !family.is_empty() {
        host = host.family(family);
    }
    if let Some(max_tokens) = handle.get("max_tokens").and_then(Value::as_u64) {
        if let Ok(max_tokens) = u32::try_from(max_tokens) {
            host = host.max_tokens(max_tokens);
        }
    }
    host
}

/// The image half: a vision host at `endpoint`, named by the model it serves.
pub fn image_half(image: &Value, endpoint: &str) -> silk_okf::External {
    silk_okf::External::at(endpoint).model(handle_text(image, "model_id"))
}

/// Attach the wired halves to a lane.
pub fn attach_halves(
    config: LaneConfig,
    rerank: Option<silk_okf::External>,
    image: Option<silk_okf::External>,
) -> LaneConfig {
    let config = match rerank {
        Some(rerank) => config.with_rerank(rerank),
        None => config,
    };
    match image {
        Some(image) => config.with_image(image),
        None => config,
    }
}

/// The graph's width, as okf counts vectors.
fn lane_dim(plan: &Plan) -> Result<u32, NodeError> {
    u32::try_from(plan.dim).map_err(|_| {
        NodeError::new(format!(
            "A vector width of {} dims is not one okf stores ({} to {}).",
            plan.dim, DIM_RANGE.0, DIM_RANGE.1
        ))
    })
}

/// The lease a wired ONNX handle asks for: everything its `pool` map decided.
///
/// The handle is a *description* (§5.1): `pool` is
/// `{runtime, model_id, kind, device, precision, cache_dir, dim}` as the ONNX
/// Loader wrote it, and the top level carries the opened `model_id`, `device`,
/// `precision` and `dim`. Both are read, the map first, so a handle from a
/// hand-written graph works as long as it names a model.
pub fn onnx_request(handle: &Value) -> Result<silk_runtime::OnnxModelRequest, NodeError> {
    let lease = handle.get("pool").filter(|pool| pool.is_object());
    let field = |name: &str| -> String {
        lease
            .and_then(|pool| pool.get(name))
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| handle_text(handle, name))
    };
    let model_id = field("model_id");
    if model_id.is_empty() {
        return Err(NodeError::new(
            "the wired ONNX handle names no model: wire the ONNX Loader's model_obj, whose `pool` \
             map carries the model the host must serve",
        ));
    }
    let mut request = silk_runtime::OnnxModelRequest::new(model_id);
    let device = field("device");
    request = request.device(
        silk_runtime::OnnxDevicePolicy::parse(&device).unwrap_or(silk_runtime::OnnxDevicePolicy::Auto),
    );
    let precision = field("precision");
    if !precision.is_empty() {
        request = request.precision(precision);
    }
    let dim = lease
        .and_then(|pool| pool.get("dim"))
        .or_else(|| handle.get("dim"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if dim > 0 {
        request = request.dim(dim as usize);
    }
    Ok(request)
}

/// The pool a wired GGUF handle asks for: its file and the rows it was saved
/// with (`LlamaSpec`'s own arguments, not a second description).
pub fn gguf_spec(handle: &Value) -> Result<silk_models::llama_pool::LlamaSpec, NodeError> {
    let path = handle_text(handle, "model_path");
    if path.is_empty() {
        return Err(NodeError::new(
            "the wired GGUF handle names no model file: wire the Embedder Loader's model_obj",
        ));
    }
    let mut spec = silk_models::llama_pool::LlamaSpec::new(&path).embedding(true);
    let settings = handle.get("settings");
    if let Some(context) = settings.and_then(|settings| settings.get("n_ctx")).and_then(Value::as_u64) {
        spec = spec.with_context(context);
    }
    // The Device row as the handle carries it: a GGUF on the GPU offloads every
    // layer, a CPU one none (`gguf_pool::gpu_layers`).
    spec.gpu_layers = Some(if handle_text(handle, "device").eq_ignore_ascii_case("gpu") { -1 } else { 0 });
    Ok(spec)
}

/// What an ONNX lease is held for: the wiring it pins.
///
/// A re-compute with the same wiring must **not** re-lease — a released lease
/// unloads the view the graph is about to use, so leasing on every evaluation
/// would unload and reload a model per run. A different wiring must, or the
/// graph would keep a pin nobody serves any more.
#[derive(Debug)]
struct Pinned {
    key: String,
    lease: silk_runtime::OnnxModelLease,
}

impl Pinned {
    fn endpoint(&self) -> &str {
        &self.lease.endpoint
    }
}

/// The ONNX views one graph holds open, by role.
#[derive(Debug, Default)]
struct OnnxPins {
    embed: Option<Pinned>,
    rerank: Option<Pinned>,
    image: Option<Pinned>,
}

impl OnnxPins {
    fn slot(&mut self, role: Role) -> &mut Option<Pinned> {
        match role {
            Role::Embed => &mut self.embed,
            Role::Rerank => &mut self.rerank,
            Role::Image => &mut self.image,
        }
    }

    /// The endpoint already pinned for `role`, when it is still the one `key`
    /// describes.
    fn endpoint(&self, role: Role, key: &str) -> Option<String> {
        let pinned = match role {
            Role::Embed => self.embed.as_ref(),
            Role::Rerank => self.rerank.as_ref(),
            Role::Image => self.image.as_ref(),
        }?;
        (pinned.key == key).then(|| pinned.endpoint().to_string())
    }

    fn hold(&mut self, role: Role, key: String, lease: silk_runtime::OnnxModelLease) {
        // The pin this replaces is dropped here, which releases it — so an old
        // view unloads as the new one arrives, and never both.
        *self.slot(role) = Some(Pinned { key, lease });
    }

    /// Drop any lease held for `role` (e.g. when a user unwires that role or
    /// switches away from lane B).
    fn release(&mut self, role: Role) {
        *self.slot(role) = None;
    }
}

/// The three hosts a graph can pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Embed,
    Rerank,
    Image,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Role::Embed => "embed",
            Role::Rerank => "rerank",
            Role::Image => "image",
        }
    }
}

/// One handle as the key its lease is held under: a change of model, width,
/// device or precision is a different view and a different pin.
fn lease_key(role: Role, handle: &Value) -> String {
    let lease = handle.get("pool").filter(|pool| pool.is_object());
    let field = |name: &str| -> String {
        lease
            .and_then(|pool| pool.get(name))
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| handle_text(handle, name))
    };
    let dim = lease
        .and_then(|pool| pool.get("dim"))
        .or_else(|| handle.get("dim"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    format!(
        "{}:{}:{}:{}:{}:{dim}",
        role.name(),
        field("model_id"),
        field("device"),
        field("precision"),
        field("kind")
    )
}

/// A JSON string field, or the empty string.
fn handle_text(handle: &Value, name: &str) -> String {
    handle.get(name).and_then(Value::as_str).unwrap_or_default().to_string()
}

/// The `silk.knowledge_graph` kernel.
///
/// The one field is the pins: an [`silk_runtime::OnnxModelLease`] releases on
/// drop, so a lane B graph has to **hold** the lease that answers its endpoint
/// for as long as it serves — a lease dropped at the end of `compute` would
/// unload the view the graph was just handed.
#[derive(Debug, Default)]
pub struct KnowledgeGraphKernel {
    pins: OnnxPins,
}

impl KnowledgeGraphKernel {
    /// A fresh kernel with nothing pinned.
    pub fn new() -> Self {
        Self::default()
    }

    /// The endpoint a role is pinned at, leasing it when the wiring is new.
    ///
    /// One `cx.wait` per lease: the manager starts a host, `POST /admin/load`s
    /// the model (which may download weights) and hands back the scoped
    /// endpoint, and none of that belongs on the compute thread.
    fn endpoint(&mut self, role: Role, handle: &Value, cx: &mut SilkCx<'_>) -> Result<String, NodeError> {
        let key = lease_key(role, handle);
        if let Some(endpoint) = self.pins.endpoint(role, &key) {
            return Ok(endpoint);
        }
        let request = onnx_request(handle)?;
        let Some(manager) = cx.runtime().map(|runtime| runtime.onnx.clone()) else {
            return Err(detached_error(LEASING));
        };
        let leased = cx.wait(LEASING, LEASE_TIMEOUT, async move { manager.ensure_model(request).await });
        let lease = match leased {
            Ok(Ok(lease)) => lease,
            Ok(Err(error)) => {
                cx.display("status", json!(format!("{LEASING} failed: {error}")));
                return Err(NodeError::new(format!("{LEASING} failed: {error}")));
            }
            Err(error) => return Err(error),
        };
        let endpoint = lease.endpoint.clone();
        self.pins.hold(role, key, lease);
        Ok(endpoint)
    }

    /// The `/v1` address of a wired GGUF embedder's pool, started when it is not
    /// up.
    fn gguf_endpoint(&self, handle: &Value, cx: &mut SilkCx<'_>) -> Result<String, NodeError> {
        let spec = gguf_spec(handle)?;
        let Some(pools) = cx.runtime().and_then(|runtime| runtime.models.pools().cloned()) else {
            return Err(detached_error(POOLING));
        };
        match cx.wait(POOLING, POOL_TIMEOUT, async move { pools.ensure(spec).await }) {
            Ok(Ok(pool)) => Ok(pool.base_url.clone()),
            Ok(Err(error)) => {
                cx.display("status", json!(format!("{POOLING} failed: {error}")));
                Err(NodeError::new(format!("{POOLING} failed: {error}")))
            }
            Err(error) => Err(error),
        }
    }

    /// The lane's settings, with every wired half attached: the plan's own half
    /// (lane A's rows, or lane B's and C's leases) and then rerank and image.
    fn settings_for(
        &mut self,
        plan: &Plan,
        inputs: &PortValues,
        cx: &mut SilkCx<'_>,
    ) -> Result<LaneConfig, NodeError> {
        if !plan.executable.is_empty() {
            return Err(NodeError::new(EXECUTABLE_HANDOVER));
        }
        let config = match &plan.lane {
            Lane::Unwired { .. } => {
                self.pins.release(Role::Embed);
                lane_config(plan)?
            }
            Lane::SharedOnnx { .. } => {
                let handle = inputs.get("embedder").cloned().unwrap_or(Value::Null);
                let endpoint = self.endpoint(Role::Embed, &handle, cx)?;
                lane_b(plan, &endpoint)?
            }
            Lane::Gguf { .. } => {
                self.pins.release(Role::Embed);
                let handle = inputs.get("embedder").cloned().unwrap_or(Value::Null);
                let endpoint = self.gguf_endpoint(&handle, cx)?;
                let path = PathBuf::from(handle_text(&handle, "model_path"));
                lane_c(plan, &endpoint, &path)?
            }
        };
        let rerank = match plan.reranker.clone() {
            Some(handle) => Some(self.rerank_half(&handle, cx)?),
            None => {
                self.pins.release(Role::Rerank);
                None
            }
        };
        let image = match plan.image.clone() {
            Some(handle) => {
                let endpoint = self.endpoint(Role::Image, &handle, cx)?;
                Some(image_half(&handle, &endpoint))
            }
            None => {
                self.pins.release(Role::Image);
                None
            }
        };
        Ok(attach_halves(config, rerank, image))
    }

    /// The rerank half of a plan: an ONNX handle is leased, a GGUF one is the
    /// pool its loader started.
    fn rerank_half(&mut self, handle: &Value, cx: &mut SilkCx<'_>) -> Result<silk_okf::External, NodeError> {
        let pool = handle.get("pool");
        let backend = handle_text(handle, "backend");
        let is_gguf = backend == "gguf"
            || pool.is_some_and(|pool| pool.as_str().is_some_and(|pool| pool.starts_with("gguf:")));
        if !is_gguf {
            let endpoint = self.endpoint(Role::Rerank, handle, cx)?;
            return Ok(rerank_half(handle, &endpoint));
        }
        self.pins.release(Role::Rerank);
        let id = match pool.and_then(Value::as_str) {
            Some(id) if !id.is_empty() => id.to_string(),
            _ => {
                let path = handle_text(handle, "model_path");
                if path.is_empty() {
                    return Err(NodeError::new(RERANK_POOL_MISSING));
                }
                silk_models::llama_pool::LlamaSpec::new(&path).id
            }
        };
        let Some(pools) = cx.runtime().and_then(|runtime| runtime.models.pools().cloned()) else {
            return Err(detached_error(RERANK_POOL_MISSING));
        };
        let looked = cx.wait(RERANK_POOL_MISSING, POOL_TIMEOUT, async move { pools.url(&id).await });
        match looked {
            Ok(Some(url)) => Ok(rerank_half(handle, &url)),
            Ok(None) => {
                cx.display("status", json!(RERANK_POOL_MISSING));
                Err(NodeError::new(RERANK_POOL_MISSING))
            }
            Err(error) => Err(error),
        }
    }
}

impl SilkKernel for KnowledgeGraphKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let plan = match plan(inputs) {
            Ok(plan) => plan,
            Err(refusal) => {
                // Python showed the refusal and emitted nothing: a graph is not
                // served on a guess, and a wrong model is a re-embed to undo.
                cx.display("status", json!(refusal.message));
                return Ok(Outputs::new().with("knowledge", Value::Null));
            }
        };
        cx.display(
            "status",
            json!(plan.status().join(
                "
"
            )),
        );
        // The lane's settings: the plan's own half — lane A's rows, or the host
        // a lane B/C lease answered — plus the wired rerank and image halves.
        let lane = match self.settings_for(&plan, inputs, cx) {
            Ok(lane) => lane,
            Err(refusal) => {
                cx.display("status", json!(refusal.message));
                return Err(refusal);
            }
        };
        // okf's own validator, before a daemon is started: a settings file it
        // would refuse is this node's failure, not a server to boot into it.
        if let Err(refusal) = lane.validate() {
            let message = format!("{SERVING} would refuse this lane: {refusal}");
            cx.display("status", json!(message));
            return Err(NodeError::new(message));
        }
        // Everything decidable is decided; serving is the runtime's call, and
        // `OkfDaemonManager::ensure_with` is `async` — so [`SilkCx::wait`] is
        // the seam's one answer, and a context with no runtime gets its
        // sentence.
        let Some(manager) = cx.runtime().map(|runtime| runtime.okf.clone()) else {
            return Err(detached_error(SERVING));
        };
        let db = plan.db_path.clone();
        let started =
            cx.wait(SERVING, SERVE_TIMEOUT, async move { manager.ensure_with(&db, Some(&lane)).await });
        let daemon = match started {
            Ok(Ok(daemon)) => daemon,
            // The manager's own refusal — no `okf` binary, a database another
            // process holds, a graph that will not boot — is this node's
            // failure: a graph nothing serves is not a graph to wire.
            Ok(Err(error)) => {
                let message = format!("{SERVING} failed: {error}");
                cx.display("status", json!(message));
                return Err(NodeError::new(message));
            }
            Err(error) => return Err(error),
        };
        cx.display("status", json!(format!("Serving at {}", daemon.url())));
        Ok(Outputs::new().with("knowledge", plan.handle()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports;
    use crate::sinks::RecordingSink;
    use silk_models::gguf::{pack_header, pack_kv_int, pack_kv_str};
    use std::io::Write;

    fn embedder(path: Option<&Path>) -> Value {
        let path = path.map(|path| path.display().to_string()).unwrap_or_default();
        json!({
            "backend": "gguf", "role": "embedding",
            "pool": format!("gguf:{}", if path.is_empty() { "x".to_string() } else { file_path::stem(Path::new(&path)) }),
            "prefixes": "auto", "model_path": path, "settings": {"n_ctx": 2048},
        })
    }

    fn onnx_embedder(model_id: &str, dim: i64, precision: &str) -> Value {
        json!({
            "backend": "onnx", "role": "embedding",
            "pool": {"runtime": "silk-onnx-serve", "model_id": model_id},
            "model": model_id, "model_id": model_id,
            "device": "cpu", "precision": precision, "dim": dim,
        })
    }

    fn gguf_file(kvs: &[Vec<u8>]) -> tempfile::NamedTempFile {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&pack_header(0, kvs.len() as u64, 3)).unwrap();
        for kv in kvs {
            file.write_all(kv).unwrap();
        }
        file.flush().unwrap();
        file
    }

    fn nomic() -> tempfile::NamedTempFile {
        gguf_file(&[
            pack_kv_str("general.architecture", "bert"),
            pack_kv_str("general.basename", "nomic-embed-text-v1.5"),
            pack_kv_int("bert.embedding_length", 768),
            pack_kv_int("bert.pooling_type", 1),
        ])
    }

    /// The database the tests name: absolute on any platform, so the plan's own
    /// absolute form is the same value.
    fn db() -> String {
        std::env::temp_dir().join("silk-kg-tests").join("g.db").display().to_string()
    }

    fn form() -> PortValues {
        PortValues::new().with("db_path", db()).with("embedding_dim", "512")
    }

    fn run(inputs: PortValues) -> (Outputs, Result<(), NodeError>, String) {
        let mut sink = RecordingSink::new();
        let (outputs, result) = {
            let mut cx = SilkCx::detached("uid-kg", &mut sink);
            match KnowledgeGraphKernel::default().compute(&inputs, &mut cx) {
                Ok(outputs) => (outputs, Ok(())),
                Err(error) => (Outputs::new(), Err(error)),
            }
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (outputs, result, status)
    }

    #[test]
    fn a_ready_graph_is_described_and_then_asks_for_the_runtime_that_serves_it() {
        let (outputs, result, status) = run(form());
        assert!(outputs.is_empty(), "a graph nothing serves is not on the wire");
        // Serving is the daemon manager's call, and a detached context has no
        // manager: the refusal is now the bridge's one sentence, not "async".
        let error = result.expect_err("serving needs the runtime it names");
        assert_eq!(error.message, detached_error(SERVING).message);
        assert_eq!(
            error.message,
            "serving this graph needs Silk's runtime and this node was computed without one"
        );
        assert!(status.starts_with("lane A (okfgraph's own model, in the daemon)\n"), "{status}");
        assert!(status.contains("No embedder wired: okf loads google/embeddinggemma-2 itself"), "{status}");
        assert!(status.contains("No reranker wired: searches are not reranked."), "{status}");
        // The default model has a vision partner, so images are found by it.
        assert!(status.contains("Embedding images with google/embeddinggemma-2-vision (auto)."), "{status}");
    }

    #[test]
    fn the_plan_carries_the_okf_graph_wire() {
        let plan = plan(&form()).expect("a fresh form");
        assert_eq!(plan.lane.letter(), "A");
        assert_eq!(plan.dim, 512);
        let db = file_path::absolute(Path::new(&db()));
        assert_eq!(plan.db_path, db);
        assert_eq!(plan.bundle_root, db.parent().unwrap().join(GRAPH_DIR).join("bundle"));
        let handle = plan.handle();
        assert_eq!(handle["db_path"], json!(db.display().to_string()));
        assert_eq!(handle["lane"], "A");
        assert_eq!(handle["space"]["model_id"], "google/embeddinggemma-2");
        ports::validate("okf_graph", &handle).expect("an okf_graph");
    }

    #[test]
    fn an_onnx_host_is_lane_b_at_the_width_it_was_opened_at() {
        let inputs = form()
            .with("embedding_dim", "768")
            .with("embedder", onnx_embedder("google/embeddinggemma-2", 768, "auto"));
        let plan = plan(&inputs).expect("a wired host");
        assert_eq!(plan.lane.letter(), "B");
        assert_eq!(plan.lane.space(768)["precision"], "fp32", "auto on the CPU lands fp32");
        // ... and a host opened at another width is refused, in Python's words.
        let inputs = form()
            .with("embedding_dim", "512")
            .with("embedder", onnx_embedder("google/embeddinggemma-2", 768, "auto"));
        assert_eq!(
            plan_error(&inputs),
            "The ONNX host would open at 768 dims (google/embeddinggemma-2) but the graph is 512: \
             set the loader's Width to 512, or the graph's Vector dim to 768."
        );
    }

    #[test]
    fn a_gguf_embedder_is_lane_c_with_the_files_own_family() {
        let file = nomic();
        let inputs = form().with("embed_source", "gguf").with("embedder", embedder(Some(file.path())));
        let plan = plan(&inputs).expect("lane C");
        assert_eq!(plan.lane.letter(), "C");
        let space = plan.lane.space(plan.dim);
        assert_eq!(space["model_id"], format!("gguf/{}", file_path::stem(file.path())));
        assert_eq!(space["family"], "nomic-v1.5");
        assert_eq!(space["pooling"], "mean", "pooling_type 1 is llama.cpp's mean");
        assert_eq!(space["dim"], 512, "the nomic ladder has 512");
        assert_eq!(plan.dim, 512);
        assert_eq!(plan.handle()["lane"], "C");
        ports::validate("okf_graph", &plan.handle()).expect("an okf_graph");

        // The lane's host is a lease: without a runtime the node names the
        // call it needs, before any address is invented.
        let mut sink = RecordingSink::new();
        let error = {
            let mut cx = SilkCx::detached("uid-kg", &mut sink);
            KnowledgeGraphKernel::default().compute(&inputs, &mut cx).unwrap_err()
        };
        assert_eq!(error.message, detached_error(POOLING).message);
    }

    /// Lane B's settings: the wired host's scoped endpoint and `identity auto`.
    ///
    /// Nothing about the *model* is written for lane B — the host owns it, and
    /// `embed_identity = auto` is what makes okf ask (`GET /v1/models` on that
    /// endpoint answers exactly the view). `device` and `precision` are lane A's
    /// own loader, so they must not leak into a lane B settings file.
    #[test]
    fn a_lane_b_plan_builds_the_shared_onnx_lane() {
        let inputs = form()
            .with("embedding_dim", "768")
            .with("embedder", onnx_embedder("google/embeddinggemma-2", 768, "auto"));
        let plan = plan(&inputs).expect("a wired host");
        let endpoint = "http://127.0.0.1:8931/views/view-1/v1";
        let lane = lane_b(&plan, endpoint).expect("a lane B plan is handed over");
        lane.validate().expect("okf accepts the lane this node builds");
        assert_eq!(lane.lane, silk_okf::Lane::SharedOnnx(silk_okf::External::at(endpoint)));
        assert_eq!(lane.embedding_dim, Some(768));
        assert_eq!(lane.bundle_root.as_deref(), Some(plan.bundle_root.as_path()));
        assert!(lane.rerank.is_none() && lane.image.is_none());
        let settings = lane.settings();
        assert_eq!(settings["backend"], "external");
        assert_eq!(settings["endpoint_url"], endpoint);
        assert_eq!(settings["embed_identity"], "auto", "lane B asks the host what it serves");
        assert!(settings.get("model_id").is_none(), "the host's model is the host's");
        assert!(settings.get("device").is_none(), "a device row is lane A's own loader");
        assert!(settings.get("precision").is_none());
        // A lane A plan is not a lane B one: the builder refuses rather than
        // inventing a host.
        assert!(lane_b(&super::plan(&form()).expect("lane A"), endpoint).is_err());
    }

    /// Lane C's settings: the declared family and pooling from the file, the
    /// server's own tokenizer for counting, and the GGUF as provenance.
    #[test]
    fn a_lane_c_plan_builds_the_gguf_lane() {
        let file = nomic();
        let inputs = form().with("embed_source", "gguf").with("embedder", embedder(Some(file.path())));
        let plan = plan(&inputs).expect("lane C");
        let endpoint = "http://127.0.0.1:8080/v1";
        let lane = lane_c(&plan, endpoint, file.path()).expect("a lane C plan is handed over");
        lane.validate().expect("okf accepts the lane this node builds");
        let silk_okf::Lane::Gguf(host) = &lane.lane else { panic!("lane C is a GGUF host") };
        assert_eq!(host.endpoint_url, endpoint);
        assert_eq!(host.model_id.as_deref(), Some(format!("gguf/{}", file_path::stem(file.path())).as_str()));
        assert_eq!(host.family.as_deref(), Some("nomic-v1.5"));
        assert_eq!(host.pooling.as_deref(), Some("mean"));
        assert_eq!(host.prefixes.as_deref(), Some("auto"), "the loader's Prefixes row");
        assert_eq!(
            host.counter,
            silk_okf::Counter::ServerTokenize,
            "the server's own count is the exact one"
        );
        assert_eq!(host.gguf.as_deref(), Some(file.path()));
        assert_eq!(lane.embedding_dim, Some(512));
        let settings = lane.settings();
        assert_eq!(settings["embed_identity"], "declared", "a GGUF host answers any name with its model");
        assert_eq!(settings["embed_counter"], "server-tokenize");
        assert_eq!(settings["embed_family"], "nomic-v1.5");
        assert_eq!(settings["embed_pooling"], "mean");
        assert_eq!(settings["embed_prefixes"], "auto");
        assert_eq!(
            settings["embed_counter_gguf"],
            json!(file.path().display().to_string()),
            "the file stays as provenance"
        );
        assert!(lane_c(&super::plan(&form()).expect("lane A"), endpoint, file.path()).is_err());
    }

    /// The rerank and image halves are hosts too, and they attach to whichever
    /// lane the graph runs on.
    #[test]
    fn a_wired_reranker_and_image_model_attach_to_the_lane() {
        let plan = plan(&form().with("embedding_dim", "768")).expect("lane A");
        let reranker = json!({
            "role": "rerank", "runtime": "onnx", "pool": {"runtime": "silk-onnx-serve"},
            "model_id": "onnx/cross-encoder/x", "family": "cross-encoder", "max_tokens": 512
        });
        let rerank = rerank_half(&reranker, "http://127.0.0.1:8931/views/view-2/v1");
        assert_eq!(rerank.endpoint_url, "http://127.0.0.1:8931/views/view-2/v1");
        assert_eq!(rerank.model_id.as_deref(), Some("onnx/cross-encoder/x"));
        assert_eq!(rerank.max_tokens, Some(512));
        assert_eq!(rerank.counter, silk_okf::Counter::ServerTokenize);
        let image = json!({
            "role": "vision", "model_id": "google/embeddinggemma-2-vision",
            "text_partner": "google/embeddinggemma-2", "pool": {"runtime": "silk-onnx-serve"}
        });
        let image = image_half(&image, "http://127.0.0.1:8931/views/view-3/v1");
        assert_eq!(image.model_id.as_deref(), Some("google/embeddinggemma-2-vision"));
        let lane = attach_halves(lane_config(&plan).expect("lane A"), Some(rerank), Some(image));
        lane.validate().expect("okf accepts a lane with both halves wired");
        let settings = lane.settings();
        assert_eq!(settings["rerank_backend"], "external");
        assert_eq!(settings["rerank_endpoint_url"], "http://127.0.0.1:8931/views/view-2/v1");
        assert_eq!(settings["rerank_max_tokens"], json!(512));
        assert_eq!(settings["image_backend"], "external");
        assert_eq!(settings["image_endpoint_url"], "http://127.0.0.1:8931/views/view-3/v1");
        assert_eq!(settings["image_model_id"], "google/embeddinggemma-2-vision");
    }

    /// A handle is a description, and its lease is read out of it: `pool` first
    /// (what the ONNX Loader wrote), the top level after.
    #[test]
    fn an_onnx_handle_is_the_lease_it_asks_for() {
        let handle = onnx_embedder("google/embeddinggemma-2", 768, "fp16");
        let request = onnx_request(&handle).expect("a model to lease");
        assert_eq!(request.model_id, "google/embeddinggemma-2");
        assert_eq!(request.device, silk_runtime::OnnxDevicePolicy::Cpu);
        assert_eq!(request.precision.as_deref(), Some("fp16"));
        assert_eq!(request.dim, Some(768));
        // A hand-written handle with no `pool` map still names its model.
        let bare = json!({"model_id": "jinaai/jina-embeddings-v5-text-small-retrieval", "device": "cuda"});
        let request = onnx_request(&bare).expect("a model to lease");
        assert_eq!(request.model_id, "jinaai/jina-embeddings-v5-text-small-retrieval");
        assert_eq!(request.device, silk_runtime::OnnxDevicePolicy::Cuda);
        assert_eq!(request.dim, None, "no width is not width zero");
        // Nothing names a model: the sentence says which wire to fix.
        let error = onnx_request(&json!({"backend": "onnx"})).unwrap_err();
        assert!(error.message.contains("names no model"), "{}", error.message);
    }

    /// A GGUF handle is the pool it asks for: its file and the rows it was
    /// saved with, never a second description of the server.
    #[test]
    fn a_gguf_handle_is_the_pool_it_asks_for() {
        let file = nomic();
        let spec = gguf_spec(&embedder(Some(file.path()))).expect("a pool to start");
        assert_eq!(spec.model_path, file.path());
        assert!(spec.embedding, "an embedder serves /v1/embeddings");
        assert_eq!(spec.context_length, Some(2048), "the loader's n_ctx");
        assert_eq!(spec.gpu_layers, Some(0), "a CPU row offloads nothing");
        let gpu = json!({"backend": "gguf", "role": "embedding", "pool": "gguf:x",
                         "model_path": file.path().display().to_string(), "device": "gpu"});
        assert_eq!(gguf_spec(&gpu).unwrap().gpu_layers, Some(-1));
        assert!(gguf_spec(&json!({"backend": "gguf"})).is_err(), "no file is no pool");
    }

    /// The pin's key: a change of model, width, device, precision or kind is a
    /// different view, and a re-compute with the same wiring must not re-lease.
    #[test]
    fn a_pin_is_held_for_the_wiring_that_asked_for_it() {
        let first = onnx_embedder("google/embeddinggemma-2", 768, "auto");
        let pins = OnnxPins::default();
        assert_eq!(pins.endpoint(Role::Embed, &lease_key(Role::Embed, &first)), None);
        // A pin nobody could lease is not a pin: the key alone answers nothing.
        let key = lease_key(Role::Embed, &first);
        assert_ne!(key, lease_key(Role::Embed, &onnx_embedder("google/embeddinggemma-2", 512, "auto")));
        assert_ne!(key, lease_key(Role::Rerank, &first), "one host per role");
        // The map is per role, so a reranker never displaces an embedder.
        assert!(pins.endpoint(Role::Rerank, &key).is_none());
    }

    /// Lane A hands its own model, width, device, precision and bundle root to
    /// `ensure_with`: okfgraph's defaults would embed the graph into another
    /// space, which is a re-embed to undo.
    #[test]
    fn lane_a_hands_its_model_width_and_bundle_to_the_manager() {
        let plan = plan(&form()).expect("lane A");
        let lane = lane_config(&plan).expect("a lane A plan is handed over");
        lane.validate().expect("okf accepts the lane this node builds");
        assert_eq!(lane.lane, silk_okf::Lane::Unwired);
        assert_eq!(lane.model_id.as_deref(), Some(DEFAULT_EMBED_MODEL));
        assert_eq!(lane.embedding_dim, Some(512));
        assert_eq!(lane.device.as_deref(), Some("cpu"));
        assert_eq!(lane.precision.as_deref(), Some("auto"));
        assert_eq!(lane.bundle_root.as_deref(), Some(plan.bundle_root.as_path()));
        assert!(lane.rerank.is_none() && lane.image.is_none());
        // A bundle root of its own is the plan's to hand over now, not the
        // run layer's to withhold.
        let own = super::plan(&form().with("bundle_root", "D:/elsewhere/bundle")).expect("lane A");
        let lane = lane_config(&own).expect("a bundle root of its own is served");
        assert_eq!(own.bundle_root, PathBuf::from("D:/elsewhere/bundle"));
        assert_eq!(lane.bundle_root.as_deref(), Some(own.bundle_root.as_path()));
        lane.validate().expect("a bundle root is not a lane change");
    }

    #[test]
    fn lane_a_hands_over_any_ladder_width_and_the_forms_own_model() {
        for dim in ["256", "768"] {
            let plan = plan(&form().with("embedding_dim", dim)).expect("lane A");
            let lane = lane_config(&plan).expect("a ladder width is handed over");
            assert_eq!(lane.embedding_dim, Some(dim.parse().unwrap()), "{dim}");
            lane.validate().expect("every ladder step is one okf stores");
        }
        // A described ONNX loader is lane A too, and its model, device and
        // precision are what the daemon is asked for — not okfgraph's default.
        let described = json!({
            "runtime": "embroider", "role": "embedding",
            "model_id": "jinaai/jina-embeddings-v5-text-small-retrieval",
            "device": "cuda", "precision": "fp16"
        });
        let plan = plan(&form().with("onnx_embedder", described)).expect("lane A on a description");
        let lane = lane_config(&plan).expect("a described lane A is handed over");
        assert_eq!(lane.model_id.as_deref(), Some("jinaai/jina-embeddings-v5-text-small-retrieval"));
        assert_eq!(lane.device.as_deref(), Some("cuda"));
        assert_eq!(lane.precision.as_deref(), Some("fp16"));
        lane.validate().expect("okf accepts cuda at fp16");
    }

    /// A custom `okf` binary is still the one thing the plan cannot hand over:
    /// it lives on `DaemonOptions::exe`, which is the manager's. It is refused
    /// before any runtime is asked, so nothing starts on half a wiring.
    #[test]
    fn a_custom_binary_is_refused_before_the_runtime() {
        let custom = form().with("executable", "D:/tools/okf.exe");
        assert_eq!(refusal(&custom), EXECUTABLE_HANDOVER);
        // Lane B and lane C too: the refusal is the plan's, not the lane's.
        let host = form()
            .with("embedding_dim", "768")
            .with("executable", "D:/tools/okf.exe")
            .with("embedder", onnx_embedder("google/embeddinggemma-2", 768, "auto"));
        assert_eq!(refusal(&host), EXECUTABLE_HANDOVER);
    }

    /// A GGUF reranker whose loader never ran has no address: the node says
    /// which wiring to finish rather than inventing one.
    #[test]
    fn a_gguf_reranker_without_a_running_pool_names_the_loader() {
        let inputs = form().with(
            "reranker",
            json!({"role": "rerank", "runtime": "gguf", "model_id": "gguf/bge-reranker",
                   "pool": "gguf:bge-reranker", "max_tokens": 512}),
        );
        let plan = plan(&inputs).expect("a wired reranker");
        let mut sink = RecordingSink::new();
        let mut kernel = KnowledgeGraphKernel::default();
        let mut cx = SilkCx::detached("uid-kg", &mut sink);
        let error = kernel.settings_for(&plan, &inputs, &mut cx).unwrap_err();
        assert_eq!(error.message, detached_error(RERANK_POOL_MISSING).message);
    }

    #[test]
    fn the_gguf_row_without_a_gguf_embedder_is_refused() {
        let inputs = form().with("embed_source", "gguf");
        assert_eq!(
            plan_error(&inputs),
            "The Embedder row is gguf: wire the Embedder Loader's model_obj into embedder."
        );
        // A GGUF wire on the onnx row is refused too, but only when nothing
        // describes the ONNX lane on onnx_embedder.
        let file = nomic();
        let inputs = form().with("embedder", embedder(Some(file.path())));
        assert_eq!(
            plan_error(&inputs),
            "A GGUF embedder is wired on embedder, but the Embedder row is onnx: set the row to gguf \
             to embed with it, or unwire it."
        );
        let described = json!({"runtime": "embroider", "role": "embedding", "model_id": "jina/x"});
        assert!(plan(&inputs.with("onnx_embedder", described)).is_ok(), "the row picks between two wires");
    }

    #[test]
    fn a_chat_handle_on_the_embedder_port_is_refused() {
        let inputs = form().with("embedder", json!({"backend": "gguf", "pool": "gguf:qwen3"}));
        assert_eq!(
            plan_error(&inputs),
            "The embedder input takes an embedding model: the Embedder Loader's model_obj (a GGUF \
             model on Silk's llama.cpp server) or the ONNX Loader's (embroider's own host); this \
             model handle is not one."
        );
    }

    #[test]
    fn an_image_model_must_share_the_text_models_vectors() {
        let inputs = form().with("embedding_dim", "768").with(
            "image_model",
            json!({"role": "vision", "model_id": "google/embeddinggemma-2-vision",
                   "text_partner": "jinaai/jina-embeddings-v5-text-small-retrieval",
                   "pool": {"runtime": "silk-onnx-serve"}, "dim": 768, "device": "cpu",
                   "precision": "auto"}),
        );
        assert_eq!(
            plan_error(&inputs),
            "google/embeddinggemma-2-vision shares vectors with \
             jinaai/jina-embeddings-v5-text-small-retrieval, not google/embeddinggemma-2: wire \
             jinaai/jina-embeddings-v5-text-small-retrieval's embedder, or pick the vision model \
             paired with google/embeddinggemma-2."
        );
        // The partner's own graph accepts it.
        let inputs = form().with("embedding_dim", "768").with(
            "image_model",
            json!({"role": "vision", "model_id": "google/embeddinggemma-2-vision",
                   "text_partner": "google/embeddinggemma-2", "pool": {"runtime": "silk-onnx-serve"},
                   "dim": 768, "device": "cpu", "precision": "auto"}),
        );
        let plan = plan(&inputs).expect("the paired image model");
        assert_eq!(plan.image.as_ref().unwrap()["model_id"], "google/embeddinggemma-2-vision");
        assert!(plan
            .status()
            .iter()
            .any(|line| line.contains("Embedding images with google/embeddinggemma-2-vision.")));
    }

    #[test]
    fn a_graph_wider_than_image_search_allows_says_so() {
        let inputs = form()
            .with("embedding_dim", "1024")
            .with("embedder", onnx_embedder("jinaai/jina-embeddings-v5-text-small-retrieval", 1024, "fp32"))
            .with(
                "image_model",
                json!({"role": "vision", "model_id": "jina-v5-omni-nano-retrieval-vision",
                       "text_partner": "jinaai/jina-embeddings-v5-text-small-retrieval",
                       "pool": {"runtime": "silk-onnx-serve"}, "dim": 0, "device": "cpu",
                       "precision": "auto"}),
            );
        assert_eq!(
            plan_error(&inputs),
            "Image search needs a vector width of at most 768 (1024 here): images are searched by \
             their captions. Unwire image_model, or rebuild the graph narrower."
        );
    }

    #[test]
    fn a_root_finds_or_creates_the_graph_and_its_bundle_beside_it() {
        let root = tempfile::tempdir().unwrap();
        let root_text = root.path().display().to_string();
        let inputs = PortValues::new().with("roots", json!([root_text]));
        let (db_path, bundle_root) = resolve_paths(&inputs).unwrap();
        let expected = root.path().join(GRAPH_DIR).join(DB_NAME);
        assert_eq!(db_path, expected);
        assert_eq!(bundle_root, root.path().join(GRAPH_DIR).join("bundle"));
        // An existing database in the roots wins over the default path.
        std::fs::create_dir_all(root.path().join(GRAPH_DIR)).unwrap();
        std::fs::write(root.path().join(GRAPH_DIR).join("project.db"), b"").unwrap();
        let found = find_databases(std::slice::from_ref(&root_text));
        assert_eq!(found, vec![root.path().join(GRAPH_DIR).join("project.db")], "the first root first");
        let (db_path, _bundle) = resolve_paths(&inputs).unwrap();
        assert!(db_path.ends_with("project.db"), "{db_path:?}");
    }

    #[test]
    fn no_database_and_no_root_is_the_python_refusal() {
        let (_outputs, result, status) = run(PortValues::new().with("embedding_dim", "512"));
        assert!(result.is_ok(), "a new node is not a broken one");
        assert_eq!(
            status,
            "Choose a database file for the graph, or wire roots to find (or create) one in \
             <root>/.okfgraph."
        );
    }

    #[test]
    fn a_text_model_with_no_image_partner_searches_images_by_caption() {
        // The jina small text model has no partner: its graphs caption images.
        let described = json!({
            "runtime": "embroider", "role": "embedding",
            "model_id": "jinaai/jina-embeddings-v5-text-small-retrieval",
            "device": "cpu", "precision": "auto"
        });
        let plan = plan(&form().with("onnx_embedder", described)).expect("lane A on a wired description");
        assert!(
            plan.status().iter().any(|line| line.starts_with("No image model pairs with")
                && line.ends_with("images are searched by their captions.")),
            "{:#?}",
            plan.status()
        );
    }

    #[test]
    fn the_width_row_is_a_ladder_step_or_the_default() {
        assert_eq!(graph_dim(&form().with("embedding_dim", "256")).unwrap(), 256);
        assert_eq!(graph_dim(&form().with("embedding_dim", "999")).unwrap(), 512);
        assert_eq!(graph_dim(&form().with("embedding_dim", "wide")).unwrap(), 512);
        assert_eq!(graph_dim(&PortValues::new()).unwrap(), 512);
    }

    #[test]
    fn a_family_label_is_legal_and_nomic_keeps_okfs_own_name() {
        assert_eq!(gguf_family(Some("nomic-embed-text-v1.5"), Path::new("x.gguf")), "nomic-v1.5");
        assert_eq!(
            gguf_family(Some("nomic_embed_text_v1_5"), Path::new("x.gguf")),
            "nomic-v1.5",
            "a file that spells its name with underscores"
        );
        assert_eq!(
            gguf_family(Some("BAAI / bge_m3"), Path::new("x.gguf")),
            "baai-bge-m3",
            "every run of illegal characters is one -” (Python’s _family_for)"
        );
        assert_eq!(gguf_family(None, Path::new("C:/models/Qwen3 Embedding.gguf")), "qwen3-embedding");
        assert_eq!(gguf_family(Some("***"), Path::new("x.gguf")), "gguf");
    }

    #[test]
    fn a_familys_ladder_decides_the_stored_width() {
        assert_eq!(gguf_dim("nomic-v1.5", 768, 512), 512);
        assert_eq!(gguf_dim("nomic-v1.5", 768, 99), 768, "not a step: the widest one");
        assert_eq!(gguf_dim("other", 1024, 512), 1024, "okf cannot shorten an unknown family");
        assert_eq!(gguf_dim("other", 0, 512), 512, "a file that does not say keeps the row");
    }

    #[test]
    fn a_reranker_is_carried_and_named_in_the_status() {
        let inputs = form().with(
            "reranker",
            json!({"role": "rerank", "runtime": "gguf", "model_id": "gguf/bge-reranker",
                   "pool": "gguf:bge-reranker", "max_tokens": 512}),
        );
        let plan = plan(&inputs).expect("a wired reranker");
        assert_eq!(plan.reranker.as_ref().unwrap()["model_id"], "gguf/bge-reranker");
        assert!(plan.status().iter().any(|line| line == "Reranking every search with gguf/bge-reranker."));
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = KnowledgeGraphKernel::declaration();
        assert_eq!(declaration["kind"], "silk.knowledge_graph");
        assert_eq!(declaration["meta"]["supersedes"][0], "SilkKnowledgeGraphNode");
        assert_eq!(declaration["state"]["api"], 7);
    }

    fn plan_error(inputs: &PortValues) -> String {
        plan(inputs).expect_err("a refused wiring").message
    }

    /// The sentence a *serveable* plan is refused with, read from a compute with
    /// **no runtime at all**: a detached context answering with the plan's own
    /// refusal is the proof that it comes before the runtime is asked.
    ///
    /// Lane A only, because lanes B and C *are* served through the runtime: the
    /// plan they refuse for is the executable, which `plan` cannot see.
    fn refusal(inputs: &PortValues) -> String {
        let mut sink = RecordingSink::new();
        let from_compute = {
            let mut cx = SilkCx::detached("uid-kg", &mut sink);
            KnowledgeGraphKernel::default()
                .compute(inputs, &mut cx)
                .expect_err("a wiring that cannot be handed over is not served")
                .message
        };
        assert_eq!(sink.last_display("status"), Some(&json!(from_compute)));
        from_compute
    }
}
