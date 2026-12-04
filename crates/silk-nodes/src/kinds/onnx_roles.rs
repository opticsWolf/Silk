// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What an embroider model is *for*: the ONNX Loader's four roles, as data
//! (§15.1 row 27, Python's `functions/onnx_roles.py`).
//!
//! One table per question, so the node, the Knowledge Graph and the tests read
//! the same answers: which models each role offers, the precisions a model
//! ships, the Matryoshka widths it can be opened at, the precision `auto` lands
//! on, and the handle the role puts on its wire.
//!
//! ## Where the answers come from
//!
//! okfgraph's model registry ([`silk_okf::models`], OKF-2), which reads
//! embroider's own tables: the models, their native widths, ladders, precision
//! tiers, rerank limits and text partners. Silk adds what is Silk's — which
//! model a row offers **first** (its default embedder and cross-encoder, not
//! the registry's order), the image lane's narrower precision row, and
//! [`DECIDE_MODELS`], the classifier deciders okfgraph does not own. A model
//! embroider adds therefore appears in these rows without a Silk release, and
//! `the_role_rows_agree_with_okfgraphs_registry` holds the two together.
//!
//! ## The four roles and their one output each
//!
//! | Role | Output port | Wire | Read by |
//! |---|---|---|---|
//! | `embedding` | `model_obj` (`model_handle`) | `backend: onnx`, `/v1/embeddings` | a ToolSet's embedding model, memory, any node |
//! | `reranker` | `reranker` (`reranker_model`) | `runtime: onnx`, `/v1/rerank` | the Knowledge Graph's search |
//! | `vision` | `image_model` (`image_model`) | `runtime: onnx`, `/v1/images/embeddings` | the Knowledge Graph's image lane |
//! | `decider` | `classifier` (`classifier_model`) | `backend: systemone`, `/systemone` | the Classifier and Ensemble nodes |
//!
//! **Described, never loaded** (§11.2, and the plan's own words for
//! `onnx_embedder`): an ONNX Runtime in Weave's process is the thing `§3.3`
//! forbids, so the wire names the model, the device, the precision and the
//! cache, and `silk-onnx-serve` loads it in its own process when a run asks.
//! Python's handle carried a live pool object; here the `pool` key carries the
//! *lease request* — the same four fields `OnnxModelRequest` is built from — and
//! no address, because an address only exists once a sidecar is up
//! (`OnnxSidecarManager::ensure_model` — a call a kernel *could* make through
//! `SilkCx::wait`, and one that starts a process, which is the run layer's
//! decision and not a descriptor's, §5.1).
//!
//! ## Two rows a static declaration has to widen
//!
//! Python rebuilt the Precision and Width rows every time the model or the role
//! changed (`_on_role_changed`, `_sync_choices`): an embedder offers
//! `auto/fp32/fp16/int8`, a reranker `auto/fp32/q8`, a decision model
//! `auto/fp32/q8`, and the widths are the chosen model's own ladder. A
//! `weave-declaration-1` control has one option list, so the declaration carries
//! the **union** of both and this module still holds each role to its own
//! ([`shipped`]): the rows show a few values a particular role will refuse, and
//! `compute` refuses them with the same sentence Python raised. `tests/contract.rs`
//! records that as the one deliberate difference (`PARITY_EXCEPTIONS`).

use serde_json::{json, Map, Value};

use crate::kernel::{NodeError, PortValues};

/// The Width row's first entry: the model's own width.
pub const NATIVE: &str = "native";

/// The Role row's value for the typed decision models.
pub const DECISION: &str = "decider";

/// The devices a model may run on (`okfgraph`'s vocabulary, kept).
pub const DEVICES: &[&str] = &["auto", "cpu", "cuda"];

/// The model the Model row offers first, and what a blank row means: Silk's
/// default embedder, which is not the registry's first entry (§12: Python's
/// `ROLE_MODELS["embedding"][0]`).
pub const DEFAULT_EMBED_MODEL: &str = "google/embeddinggemma-2";

/// The cross-encoder the Reranker row offers first: the multilingual MiniLMv2.
pub const DEFAULT_RERANK_MODEL: &str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1";

/// The image model the Vision row offers first: the gemma-2 vision slot, whose
/// text partner is [`DEFAULT_EMBED_MODEL`].
pub const DEFAULT_VISION_MODEL: &str = "google/embeddinggemma-2-vision";

/// The precisions an embedding host may be asked for.
pub const EMBED_PRECISIONS: &[&str] = &["auto", "fp32", "fp16", "int8"];
/// The precisions a cross-encoder may be asked for.
pub const RERANK_PRECISIONS: &[&str] = &["auto", "fp32", "q8"];
/// The precisions an image model may be asked for (no int8 artifact ships).
///
/// A row that asks for `int8` lands on `auto`: the image lane offers no quantized
/// tier, even though okfgraph's registry can download a gemma-2 vision int8
/// artifact.
pub const IMAGE_PRECISIONS: &[&str] = &["auto", "fp32", "fp16"];
/// The precisions a decision model may be asked for.
pub const DECIDE_PRECISIONS: &[&str] = &["auto", "fp32", "q8"];

/// Every precision any role offers: what the declaration's one row lists.
pub const ALL_PRECISIONS: &[&str] = &["auto", "fp32", "fp16", "int8", "q8"];

/// Each decision model and embroider's kind for it (`decide` is GLiClass,
/// `decide-laya` the Laya family, `decide-2b` Mapika's 2B decider).
///
/// Silk's own table: okfgraph's registry carries no classifier deciders, so
/// this is the one row no other crate can answer.
pub const DECIDE_MODELS: &[(&str, &str)] = &[
    ("convaiinnovations/laya", "decide-laya"),
    ("convaiinnovations/laya-multilingual", "decide-laya"),
    ("convaiinnovations/laya-typed-decisions", "decide-laya"),
    ("knowledgator/gliclass-v4-edge", "decide"),
    ("knowledgator/gliclass-small-v1.0", "decide"),
    ("Mapika/decider-2b", "decide-2b"),
];

/// What the status line calls the model, per role.
pub fn noun(role: &str) -> &'static str {
    match role {
        "reranker" => "reranker",
        "vision" => "image model",
        DECISION => "decision model",
        _ => "embedder",
    }
}

/// The Role row's value as this module's role: anything unknown is `embedding`
/// (Python's `if role not in ROLE_MODELS: role = "embedding"`).
pub fn role(raw: &str) -> &'static str {
    match raw.trim() {
        "reranker" => "reranker",
        "vision" => "vision",
        DECISION => DECISION,
        _ => "embedding",
    }
}

/// The models the Model row offers for *role*, Silk's default first.
pub fn models(role: &str) -> Vec<&'static str> {
    match role {
        "reranker" => default_first(
            silk_okf::models::rerank_models().iter().map(|model| model.id).collect(),
            DEFAULT_RERANK_MODEL,
        ),
        "vision" => default_first(
            silk_okf::models::vision_models().iter().map(|model| model.id).collect(),
            DEFAULT_VISION_MODEL,
        ),
        DECISION => DECIDE_MODELS.iter().map(|(model, _)| *model).collect(),
        _ => default_first(
            silk_okf::models::embed_models().iter().map(|model| model.id).collect(),
            DEFAULT_EMBED_MODEL,
        ),
    }
}

/// The precisions the Precision row offers for *role*: `auto`, then every tier
/// the role's models ship.
///
/// The image and decision rows are Silk's own (see [`IMAGE_PRECISIONS`] and
/// [`DECIDE_PRECISIONS`]); the embedding and rerank rows are the registry's.
pub fn role_precisions(role: &str) -> Vec<&'static str> {
    match role {
        "reranker" => tiers(silk_okf::models::rerank_models().iter().map(|model| model.precisions)),
        "vision" => IMAGE_PRECISIONS.to_vec(),
        DECISION => DECIDE_PRECISIONS.to_vec(),
        _ => tiers(silk_okf::models::embed_models().iter().map(|model| model.precisions)),
    }
}

/// The precisions an embedding *model* can be asked for, `auto` first.
pub fn precisions_for(model_id: &str) -> Vec<&'static str> {
    let explicit = silk_okf::models::embed_model(model_id.trim())
        .map(|model| model.precisions)
        .unwrap_or(&EMBED_PRECISIONS[1..]);
    std::iter::once("auto").chain(explicit.iter().copied()).collect()
}

/// The precisions *model_id* can be asked for in *role*.
pub fn shipped(role: &str, model_id: &str) -> Vec<&'static str> {
    if role == "embedding" {
        precisions_for(model_id)
    } else {
        role_precisions(role)
    }
}

/// embroider's host kind for *model_id* in *role*.
pub fn kind_for(role: &str, model_id: &str) -> &'static str {
    if role == DECISION {
        return DECIDE_MODELS
            .iter()
            .find(|(model, _)| *model == model_id.trim())
            .map(|(_, kind)| *kind)
            .unwrap_or("decide");
    }
    match role {
        "reranker" => "rerank",
        "vision" => "vision",
        _ => "embed",
    }
}

/// The widths *model_id* can be opened at in *role*, native last.
///
/// A vision model shares its text partner's space, and with it the partner's
/// ladder, so a vision host can be opened at the graph's width. Empty for a
/// model the registry does not list, and for the roles without a width.
pub fn width_ladder(role: &str, model_id: &str) -> Vec<i64> {
    let text = match role {
        "embedding" => model_id.trim(),
        "vision" => text_partner(model_id.trim()),
        _ => "",
    };
    ladder(text)
}

/// Every Matryoshka step any text model offers, ascending.
///
/// A declaration's control has one option list where Python's row held the
/// chosen model's ladder, so `silk.onnx_loader` lists this union after `native`
/// and `compute` still opens a model at a width it has ([`opened_width`]).
pub fn ladder_steps() -> Vec<i64> {
    let steps: Vec<i64> = silk_okf::models::embed_models()
        .iter()
        .flat_map(|model| model.ladder.iter().map(|step| *step as i64))
        .collect();
    let mut sorted = steps;
    sorted.sort_unstable();
    sorted.dedup();
    sorted
}

/// The width the host will serve: *dim*, or the model's native width for `0`.
pub fn opened_width(role: &str, model_id: &str, dim: i64) -> i64 {
    if dim != 0 {
        return dim;
    }
    width_ladder(role, model_id).last().copied().unwrap_or(0)
}

/// The text model an image model shares vectors with, or `""`.
pub fn text_partner(image_model_id: &str) -> &'static str {
    vision(image_model_id).map(|model| model.text_partner).unwrap_or("")
}

/// The image model that shares *text_model_id*'s vectors, or `""`.
pub fn vision_partner(text_model_id: &str) -> &'static str {
    silk_okf::models::vision_models()
        .into_iter()
        .find(|model| model.text_partner == text_model_id)
        .map(|model| model.id)
        .unwrap_or("")
}

/// One image model from the registry, by id.
fn vision(model_id: &str) -> Option<silk_okf::models::VisionModelInfo> {
    silk_okf::models::vision_models().into_iter().find(|model| model.id == model_id.trim())
}

/// The Matryoshka ladder of one text model, native last; empty when the
/// registry does not list it.
fn ladder(model_id: &str) -> Vec<i64> {
    silk_okf::models::embed_model(model_id)
        .map(|model| model.ladder.iter().map(|step| *step as i64).collect())
        .unwrap_or_default()
}

/// [`models`] with *first* moved to the front: a stable sort, so everything
/// else keeps okfgraph's registry order.
fn default_first(mut ids: Vec<&'static str>, first: &str) -> Vec<&'static str> {
    ids.sort_by_key(|id| u8::from(*id != first));
    ids
}

/// `auto`, then every tier *tiers* lists, in first-seen order.
fn tiers<'a>(tiers: impl Iterator<Item = &'a [&'static str]>) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = vec!["auto"];
    for tier in tiers.flatten().copied() {
        if !out.contains(&tier) {
            out.push(tier);
        }
    }
    out
}

/// The precision an embedding host lands on, or `""` when that cannot be told
/// before it opens.
///
/// An explicit precision is what it says. `auto` is FP32 on the CPU and FP16 on
/// CUDA where the model ships FP16 weights. `auto` on the `auto` device depends
/// on whether a GPU answers, so it is unknown.
pub fn landing_precision(model_id: &str, device: &str, precision: &str) -> String {
    let precision = if precision.trim().is_empty() { "auto" } else { precision.trim() };
    if !precision.eq_ignore_ascii_case("auto") {
        return precision.to_lowercase();
    }
    match device.trim().to_lowercase().as_str() {
        "cpu" => "fp32".to_string(),
        "cuda" => {
            if precisions_for(model_id).contains(&"fp16") {
                "fp16".to_string()
            } else {
                "fp32".to_string()
            }
        }
        _ => String::new(),
    }
}

/// Tokens per query + candidate pair a cross-encoder reads: the registry's
/// ceiling, or `512` for a model it does not list.
fn rerank_max_tokens(model_id: &str) -> usize {
    silk_okf::models::rerank_models()
        .into_iter()
        .find(|model| model.id == model_id.trim())
        .map(|model| model.max_tokens)
        .unwrap_or(512)
}

/// okf's family label for an embroider model: its name, made legal.
///
/// Python's `onnx_family`: the part after the last `/`, lower-cased, every run
/// of characters outside `[a-z0-9.-]` one `-`, trimmed of `-`/`.`, at most 64
/// characters, and `onnx-reranker` when nothing is left.
pub fn family(model_id: &str) -> String {
    let tail = model_id.rsplit('/').next().unwrap_or("").to_lowercase();
    let mut out = String::new();
    let mut dash = false;
    for character in tail.chars() {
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
        "" => "onnx-reranker".to_string(),
        label => label.to_string(),
    }
}

/// What the loader is asked for, as one value: Python's `_settings`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    /// embroider's host kind (`embed`, `rerank`, `vision`, `decide*`).
    pub kind: &'static str,
    /// `auto`, `cpu` or `cuda`.
    pub device: String,
    /// One of [`ALL_PRECISIONS`] — held to the role's own list by [`read`].
    pub precision: String,
    /// The Matryoshka width, `0` for the model's own; only the roles with a width.
    pub dim: Option<i64>,
    /// Where embroider keeps downloaded models; empty is its default.
    pub cache_dir: String,
}

impl Settings {
    /// The lease request for this model: what a sidecar is asked for.
    ///
    /// This is the `pool` key of every handle below — a *description* of the
    /// host a run must get, never an address (§5.1: the daemon's url is not
    /// stored, it changes per process).
    pub fn lease(&self, model_id: &str) -> Value {
        let mut lease = Map::new();
        lease.insert("runtime".to_string(), json!("silk-onnx-serve"));
        lease.insert("model_id".to_string(), json!(model_id));
        lease.insert("kind".to_string(), json!(self.kind));
        lease.insert("device".to_string(), json!(self.device));
        lease.insert("precision".to_string(), json!(self.precision));
        lease.insert("cache_dir".to_string(), json!(self.cache_dir));
        if let Some(dim) = self.dim {
            lease.insert("dim".to_string(), json!(dim));
        }
        Value::Object(lease)
    }
}

/// The loader's rows as [`Settings`], with Python's two refusals.
///
/// The precision falls back to `auto` when the role does not offer it
/// (`_settings`'s first rule) and is then `Err` when the *model* ships no
/// weights for it — the sentence Python raised:
/// `"<model> ships no <precision> weights; pick one of <…>."`
pub fn read(role: &str, model_id: &str, inputs: &PortValues) -> Result<Settings, NodeError> {
    let device = inputs.text("device")?;
    let device = if DEVICES.contains(&device.as_str()) { device } else { "cpu".to_string() };
    let mut precision = inputs.text("precision")?;
    if precision.is_empty() {
        precision = "auto".to_string();
    }
    if !role_precisions(role).contains(&precision.as_str()) {
        precision = "auto".to_string();
    }
    let offered = shipped(role, model_id);
    if !offered.contains(&precision.as_str()) {
        return Err(NodeError::new(format!(
            "{model_id} ships no {precision} weights; pick one of {}.",
            offered.join(", ")
        )));
    }
    let dim = if matches!(role, "embedding" | "vision") {
        let width = inputs.text("dim")?;
        Some(if width.is_empty() { 0 } else { width.parse::<i64>().unwrap_or(0) })
    } else {
        None
    };
    Ok(Settings {
        kind: kind_for(role, model_id),
        device,
        precision,
        dim,
        cache_dir: inputs.text("cache_dir")?,
    })
}

/// The wire value for *role*: Python's `handle_for`.
///
/// Embedding and reranker keep their old shapes (the first is what
/// `functions.embeddings.embedder_for` reads, the second what the Knowledge
/// Graph hands okf's external rerank lane). Embedding and vision also carry the
/// **opened** device, precision and width, so the Knowledge Graph can predict a
/// mismatch before the host starts. Vision names its text partner. Decision
/// models use the `classifier_model` shape the Classifier and Ensemble read.
pub fn handle(role: &str, model_id: &str, settings: &Settings) -> Value {
    let lease = settings.lease(model_id);
    let dim = settings.dim.unwrap_or(0);
    match role {
        "reranker" => json!({
            "role": "rerank",
            "runtime": "onnx",
            "pool": lease,
            "model_id": format!("onnx/{model_id}"),
            "family": family(model_id),
            "max_tokens": rerank_max_tokens(model_id),
        }),
        "vision" => json!({
            "role": "vision",
            "runtime": "onnx",
            "pool": lease,
            "model_id": model_id,
            "text_partner": text_partner(model_id),
            "device": settings.device,
            "precision": settings.precision,
            "dim": opened_width(role, model_id, dim),
        }),
        DECISION => json!({
            "backend": "systemone",
            "role": "decision",
            "pool": lease,
            "model": model_id,
        }),
        _ => json!({
            "backend": "onnx",
            "role": "embedding",
            "pool": lease,
            "model": model_id,
            "model_id": model_id,
            "device": settings.device,
            "precision": settings.precision,
            "dim": opened_width(role, model_id, dim),
        }),
    }
}

/// The status line: what the role found, and that nothing is loaded yet.
pub fn status(role: &str, model_id: &str, settings: &Settings) -> String {
    format!("{} {model_id} on {}: loads when a node uses it.", capitalised(noun(role)), settings.device)
}

/// Python's `str.capitalize`: the first character up, the rest down.
fn capitalised(text: &str) -> String {
    let mut characters = text.chars();
    match characters.next() {
        Some(first) => first.to_uppercase().chain(characters.flat_map(char::to_lowercase)).collect(),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs() -> PortValues {
        PortValues::new()
            .with("model_id", "google/embeddinggemma-2")
            .with("device", "cpu")
            .with("precision", "auto")
            .with("dim", NATIVE)
            .with("cache_dir", "")
    }

    #[test]
    fn the_role_row_decides_what_the_model_is_called() {
        assert_eq!(role("reranker"), "reranker");
        assert_eq!(role(" decider "), DECISION);
        assert_eq!(role("nonsense"), "embedding", "unknown roles load as an embedder");
        assert_eq!(noun("vision"), "image model");
        assert_eq!(capitalised(noun("vision")), "Image model");
        assert_eq!(capitalised(noun("embedding")), "Embedder");
    }

    #[test]
    fn the_tables_answer_per_role() {
        assert_eq!(
            models("reranker"),
            vec![DEFAULT_RERANK_MODEL, "cross-encoder/ms-marco-MiniLM-L-6-v2"],
            "Silk's own cross-encoder first, then the registry's"
        );
        assert_eq!(models("vision").len(), 2);
        assert_eq!(models(DECISION)[0], "convaiinnovations/laya");
        assert_eq!(role_precisions("reranker"), RERANK_PRECISIONS.to_vec());
        assert_eq!(precisions_for("google/embeddinggemma-2"), vec!["auto", "fp32", "fp16", "int8"]);
        assert_eq!(
            precisions_for("jinaai/jina-embeddings-v5-text-small-retrieval"),
            vec!["auto", "fp32", "fp16"]
        );
        assert_eq!(precisions_for("nobody/knows-me"), vec!["auto", "fp32", "fp16", "int8"]);
        assert_eq!(kind_for(DECISION, "Mapika/decider-2b"), "decide-2b");
        assert_eq!(kind_for(DECISION, "unknown/model"), "decide");
        assert_eq!(kind_for("reranker", "x"), "rerank");
    }

    /// The registry is the source and Silk adds only its own order: the two
    /// rows the vocabulary consts describe still hold.
    #[test]
    fn the_role_rows_agree_with_okfgraphs_registry() {
        assert_eq!(role_precisions("embedding"), EMBED_PRECISIONS.to_vec());
        assert_eq!(role_precisions("reranker"), RERANK_PRECISIONS.to_vec());
        assert_eq!(role_precisions("vision"), IMAGE_PRECISIONS.to_vec());
        assert_eq!(role_precisions(DECISION), DECIDE_PRECISIONS.to_vec());
        assert_eq!(
            models("embedding"),
            vec![
                DEFAULT_EMBED_MODEL,
                "jinaai/jina-embeddings-v5-text-small-retrieval",
                "jinaai/jina-embeddings-v5-text-nano-retrieval",
            ],
            "Silk's default embedder first, then the registry's order"
        );
        assert_eq!(
            ladder_steps(),
            vec![32, 64, 128, 256, 512, 768, 1024],
            "the Width row's union, ascending"
        );
    }

    /// The image lane offers no `int8`, and a row that asks for it lands on
    /// `auto` rather than opening an image host at a tier Silk does not serve.
    #[test]
    fn an_image_host_is_never_opened_at_int8() {
        assert!(!role_precisions("vision").contains(&"int8"));
        assert!(!shipped("vision", "google/embeddinggemma-2-vision").contains(&"int8"));
        let settings = read("vision", "google/embeddinggemma-2-vision", &inputs().with("precision", "int8"))
            .expect("a vision host on auto");
        assert_eq!(settings.precision, "auto", "int8 is not a tier the image role serves");
        // The text half still takes int8 where the model ships it.
        let settings = read("embedding", "google/embeddinggemma-2", &inputs().with("precision", "int8"))
            .expect("gemma ships int8 text weights");
        assert_eq!(settings.precision, "int8");
    }

    #[test]
    fn a_width_ladder_is_the_models_and_a_vision_model_gets_its_partners() {
        assert_eq!(width_ladder("embedding", "google/embeddinggemma-2"), vec![128, 256, 512, 768]);
        assert_eq!(
            width_ladder("vision", "google/embeddinggemma-2-vision"),
            vec![128, 256, 512, 768],
            "a vision host shares its text partner's ladder"
        );
        assert!(width_ladder("reranker", "cross-encoder/x").is_empty());
        assert_eq!(opened_width("embedding", "google/embeddinggemma-2", 0), 768);
        assert_eq!(opened_width("embedding", "google/embeddinggemma-2", 512), 512);
        assert_eq!(opened_width("embedding", "unknown/model", 0), 0);
        assert_eq!(text_partner("google/embeddinggemma-2-vision"), "google/embeddinggemma-2");
        assert_eq!(vision_partner("google/embeddinggemma-2"), "google/embeddinggemma-2-vision");
    }

    #[test]
    fn auto_lands_where_the_device_says() {
        assert_eq!(landing_precision("google/embeddinggemma-2", "cpu", "auto"), "fp32");
        assert_eq!(landing_precision("google/embeddinggemma-2", "cuda", "auto"), "fp16");
        assert_eq!(landing_precision("nobody/knows-me", "cuda", "auto"), "fp16");
        assert_eq!(landing_precision("google/embeddinggemma-2", "cuda", "fp32"), "fp32");
        assert_eq!(landing_precision("google/embeddinggemma-2", "auto", "auto"), "");
        assert_eq!(landing_precision("google/embeddinggemma-2", "cuda", "int8"), "int8");
    }

    #[test]
    fn a_family_label_is_the_model_name_made_legal() {
        assert_eq!(family("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"), "mmarco-mminilmv2-l12-h384-v1");
        assert_eq!(family("google/embedding gemma_v2"), "embedding-gemma-v2");
        assert_eq!(family(""), "onnx-reranker");
    }

    #[test]
    fn the_rows_are_read_with_the_roles_own_rules() {
        let settings = read("embedding", "google/embeddinggemma-2", &inputs()).expect("a fresh form");
        assert_eq!(settings.kind, "embed");
        assert_eq!(settings.device, "cpu");
        assert_eq!(settings.precision, "auto");
        assert_eq!(settings.dim, Some(0), "native is the model's own width");
        // A row that no role offers falls back to auto.
        let settings =
            read("embedding", "google/embeddinggemma-2", &inputs().with("precision", "q8")).expect("auto");
        assert_eq!(settings.precision, "auto");
        // ... and a precision the model does not ship is the Python sentence.
        let nano = "jinaai/jina-embeddings-v5-text-nano-retrieval";
        let settings =
            read("embedding", nano, &inputs().with("precision", "fp16")).expect("that model ships fp16");
        assert_eq!(settings.precision, "fp16");
        let small = "jinaai/jina-embeddings-v5-text-small-retrieval";
        let error = read("embedding", small, &inputs().with("precision", "int8")).unwrap_err();
        assert_eq!(
            error.message,
            "jinaai/jina-embeddings-v5-text-small-retrieval ships no int8 weights; pick one of auto, \
             fp32, fp16."
        );
        // The reranker's list has q8 and no fp16.
        let reranker =
            read("reranker", "cross-encoder/ms-marco-MiniLM-L-6-v2", &inputs().with("precision", "q8"))
                .expect("q8 is the reranker's own");
        assert_eq!(reranker.precision, "q8");
        assert_eq!(reranker.dim, None, "no width for a cross-encoder");
    }

    #[test]
    fn a_device_the_table_does_not_list_is_the_cpu() {
        let settings =
            read("embedding", "google/embeddinggemma-2", &inputs().with("device", "rocm")).expect("cpu");
        assert_eq!(settings.device, "cpu");
        let settings =
            read("embedding", "google/embeddinggemma-2", &inputs().with("device", "cuda")).expect("cuda");
        assert_eq!(settings.device, "cuda");
    }

    #[test]
    fn each_role_puts_its_own_handle_on_its_own_port_type() {
        let settings = read("embedding", "google/embeddinggemma-2", &inputs()).expect("a fresh form");
        let embedding = handle("embedding", "google/embeddinggemma-2", &settings);
        assert_eq!(embedding["backend"], "onnx");
        assert_eq!(embedding["dim"], 768, "the opened width, not the row's word");
        assert_eq!(embedding["pool"]["kind"], "embed");
        assert_eq!(embedding["pool"]["runtime"], "silk-onnx-serve");

        let reranker = handle("reranker", "cross-encoder/ms-marco-MiniLM-L-6-v2", &settings);
        assert_eq!(reranker["role"], "rerank");
        assert_eq!(reranker["model_id"], "onnx/cross-encoder/ms-marco-MiniLM-L-6-v2");
        assert_eq!(reranker["max_tokens"], 512);

        let vision = handle("vision", "google/embeddinggemma-2-vision", &settings);
        assert_eq!(vision["text_partner"], "google/embeddinggemma-2");

        let decision = handle(DECISION, "convaiinnovations/laya", &settings);
        assert_eq!(decision["backend"], "systemone");
        assert_eq!(decision["model"], "convaiinnovations/laya");
    }

    #[test]
    fn the_status_line_says_what_it_is_and_that_nothing_is_loaded() {
        let settings = read("embedding", "google/embeddinggemma-2", &inputs()).expect("a fresh form");
        assert_eq!(
            status("embedding", "google/embeddinggemma-2", &settings),
            "Embedder google/embeddinggemma-2 on cpu: loads when a node uses it."
        );
    }
}
