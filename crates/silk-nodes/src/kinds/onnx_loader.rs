// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.onnx_loader` (§15.1 row 27): `OnnxLoaderNode`, form **D**, plus the two
//! deprecated classes that load as it — `SilkOnnxEmbedderNode` (rows 28) and
//! `SilkOnnxRerankerNode` (row 29).
//!
//! One ONNX model, four possible things to be for, one output port each: an
//! embedder on `model_obj`, a cross-encoder on `reranker`, an image model on
//! `image_model`, a typed decision model on `classifier`. The Role row picks
//! which, and the roles' tables are [`super::onnx_roles`] — the same tables the
//! Knowledge Graph reads, so a width or a text partner cannot disagree between
//! the two nodes.
//!
//! **Described, never loaded.** An ONNX Runtime in Weave's process is what §3.3
//! forbids, so the handle names the model, the device, the precision, the width
//! and the cache folder, and the `embroider` plugin loads it in its own process
//! when a run asks (§11.2, §10.6). Python's handle carried a live `EmbroiderPool`; the `pool`
//! key here carries the lease request `OnnxModelRequest` is built from, because
//! an address only exists once a sidecar is up and `ensure_model` is async.
//!
//! ## The two aliases
//!
//! `SilkOnnxEmbedderNode` and `SilkOnnxRerankerNode` do not become kinds of
//! their own: a V6 graph that saved one loads as this kind with `role` set to
//! `embedding` or `reranker` (§15.1 rows 28–29, and `registry::ALIASES` applies
//! the role after this kind's own migration). That is why
//! `migrate::onnx_loader`'s table covers the aliases' `widget_data` too — and why
//! the two deprecated nodes' *own* shapes matter: the embedder alias saved
//! `image_model_id`/`image_precision`, which this kind has no row for, and the
//! reranker alias saved `precision: q8`, which the one Precision row carries
//! because it lists the union of the roles' precisions (see [`super::onnx_roles`]).
//!
//! The aliases' deprecation notices are Python's own and are not repeated here:
//! there is nothing left to deprecate in a kind that is the replacement.

use serde_json::{json, Value};

use crate::kernel::{ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::onnx_roles::{self, DECISION, NATIVE};
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.onnx_loader.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.onnx_loader.json");

/// The action control that Python called Unload (a `SyncButton` on the form).
pub const UNLOAD: &str = "btn_unload";

/// What Unload says here: the model is not this node's to stop.
///
/// Python's button stopped an in-process `EmbroiderPool` — the ONNX Runtime §3.3
/// keeps out of this process. The model now lives in the `embroider` plugin,
/// loaded for the run that leases it and given back when that run ends, so
/// there is no pool in this node to close and no handle to re-emit. Naming that
/// is the honest answer; silence would be a button that does nothing.
pub const UNLOAD_NOTE: &str =
    "Nothing to unload here: silk.onnx_loader describes its model, and the embroider plugin loads \
     it for the run that leases it and gives it back when that run ends.";

/// The output port each role fills.
///
/// Python's `output = {"embedding": "model_obj", "reranker": "reranker",
/// "vision": "image_model", DECISION: "classifier"}[role]`: one of the four, and
/// the other three carry nothing.
pub fn output_port(role: &str) -> &'static str {
    match role {
        "reranker" => "reranker",
        "vision" => "image_model",
        DECISION => "classifier",
        _ => "model_obj",
    }
}

/// `silk.onnx_loader`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.onnx_loader", declaration: DECLARATION, make: new_kernel };

/// A new `silk.onnx_loader` kernel.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(OnnxLoaderKernel)
}

/// The Model row's stable tokens and the model IDs they stand for.
///
/// Kept beside the kernel rather than read from the declaration at run time:
/// a missing or renamed option is a compile-visible table edit and a test
/// holds [`MODEL_TOKENS`] to the declaration's options.
pub const MODEL_TOKENS: &[(&str, &str)] = &[
    ("google_embeddinggemma_2", "google/embeddinggemma-2"),
    ("jinaai_jina_embeddings_v5_text_small_retrieval", "jinaai/jina-embeddings-v5-text-small-retrieval"),
    ("jinaai_jina_embeddings_v5_text_nano_retrieval", "jinaai/jina-embeddings-v5-text-nano-retrieval"),
    ("cross_encoder_mmarco_mminilmv2_l12_h384_v1", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"),
    ("cross_encoder_ms_marco_minilm_l_6_v2", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
    ("google_embeddinggemma_2_vision", "google/embeddinggemma-2-vision"),
    ("jina_v5_omni_nano_retrieval_vision", "jina-v5-omni-nano-retrieval-vision"),
    ("convaiinnovations_laya", "convaiinnovations/laya"),
    ("convaiinnovations_laya_multilingual", "convaiinnovations/laya-multilingual"),
    ("convaiinnovations_laya_typed_decisions", "convaiinnovations/laya-typed-decisions"),
    ("knowledgator_gliclass_v4_edge", "knowledgator/gliclass-v4-edge"),
    ("knowledgator_gliclass_small_v1_0", "knowledgator/gliclass-small-v1.0"),
    ("mapika_decider_2b", "Mapika/decider-2b"),
];

/// Resolve a Model row token to its model ID; an unknown or hand-typed value
/// passes through unchanged.
pub fn model_label(token: &str) -> String {
    MODEL_TOKENS
        .iter()
        .find(|(value, _)| *value == token)
        .map(|(_, label)| (*label).to_string())
        .unwrap_or_else(|| token.to_string())
}

/// The role's model id: the Model row, or the role's first model when the row
/// is blank (Python's `model_id or ROLE_MODELS[role][0]`).
pub fn model_id(role: &str, inputs: &PortValues) -> Result<String, NodeError> {
    let read = inputs.text("model_id")?;
    if !read.is_empty() {
        return Ok(model_label(&read));
    }
    Ok(onnx_roles::models(role).first().copied().unwrap_or_default().to_string())
}

/// The `silk.onnx_loader` kernel.
#[derive(Debug, Default)]
pub struct OnnxLoaderKernel;

impl SilkKernel for OnnxLoaderKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let role = onnx_roles::role(&inputs.text("role")?);
        let model_id = model_id(role, inputs)?;
        let settings = onnx_roles::read(role, &model_id, inputs)?;
        cx.display("status", json!(onnx_roles::status(role, &model_id, &settings)));
        Ok(Outputs::new().with(output_port(role), onnx_roles::handle(role, &model_id, &settings)))
    }

    fn on_action(&mut self, action: &str, cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        if action != UNLOAD {
            return Ok(ActionOutcome::Continue);
        }
        // Nothing changed, so nothing is re-evaluated: Python's `set_dirty`
        // re-emitted a handle whose pool address it had just closed, and this
        // kind's handle carries a lease request rather than an address.
        cx.display("status", json!(UNLOAD_NOTE));
        Ok(ActionOutcome::Continue)
    }
}

/// The Width row's values: `native`, then every ladder step any model offers.
///
/// Python rebuilt this row from the chosen model's ladder; a declaration has one
/// list, so it holds the union and `compute` still opens the model at a width it
/// has ([onnx_roles::opened_width]). `tests/contract.rs` records the difference.
pub fn dim_values() -> Vec<String> {
    let mut out = vec![NATIVE.to_string()];
    out.extend(onnx_roles::ladder_steps().into_iter().map(|step| step.to_string()));
    out
}

/// The Model row's values: every role's models, in role order.
///
/// The same widening as the Width row: Python offered the chosen role's models,
/// and the role's own list still decides which of them `compute` will use
/// ([onnx_roles::models]).
pub fn model_values() -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    for role in ["embedding", "reranker", "vision", onnx_roles::DECISION] {
        for model in onnx_roles::models(role) {
            if !out.contains(&model) {
                out.push(model);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports;
    use crate::sinks::RecordingSink;

    fn compute(inputs: PortValues) -> (Outputs, String) {
        let mut sink = RecordingSink::new();
        let outputs = {
            let mut cx = SilkCx::detached("uid-onnx", &mut sink);
            OnnxLoaderKernel.compute(&inputs, &mut cx).expect("a fresh form")
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (outputs, status)
    }

    fn form() -> PortValues {
        PortValues::new()
            .with("role", "embedding")
            .with("device", "cpu")
            .with("precision", "auto")
            .with("dim", NATIVE)
    }

    #[test]
    fn the_embedding_role_fills_model_obj_and_nothing_else() {
        let (outputs, status) = compute(form());
        assert_eq!(outputs.len(), 1, "one output, the role's own: {outputs:?}");
        let embedding = outputs.get("model_obj").expect("model_obj");
        assert_eq!(embedding["role"], "embedding");
        assert_eq!(embedding["model_id"], "google/embeddinggemma-2");
        assert_eq!(embedding["dim"], 768);
        ports::validate("embedder_model", embedding).expect("an embedder_model");
        assert_eq!(status, "Embedder google/embeddinggemma-2 on cpu: loads when a node uses it.");
    }

    #[test]
    fn each_role_fills_its_own_port_with_its_own_type() {
        let (outputs, _status) = compute(form().with("role", "reranker").with("model_id", ""));
        let reranker = outputs.get("reranker").expect("the reranker role's port");
        assert_eq!(reranker["role"], "rerank");
        assert_eq!(reranker["model_id"], "onnx/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1");
        ports::validate("reranker_model", reranker).expect("a reranker_model");

        let (outputs, _status) = compute(form().with("role", "vision").with("model_id", ""));
        ports::validate("image_model", outputs.get("image_model").unwrap()).expect("an image_model");
        assert_eq!(outputs.get("image_model").unwrap()["text_partner"], "google/embeddinggemma-2");

        let (outputs, _status) = compute(form().with("role", DECISION).with("model_id", ""));
        let classifier = outputs.get("classifier").expect("the decision role's port");
        assert_eq!(classifier["backend"], "systemone");
        ports::validate("classifier_model", classifier).expect("a classifier_model");
    }

    #[test]
    fn a_choice_token_names_the_model_it_stands_for() {
        let (outputs, status) = compute(form().with("model_id", "google_embeddinggemma_2"));
        assert_eq!(outputs.get("model_obj").unwrap()["model_id"], "google/embeddinggemma-2");
        assert_eq!(status, "Embedder google/embeddinggemma-2 on cpu: loads when a node uses it.");
        assert_eq!(model_label("unknown_or_explicit/model"), "unknown_or_explicit/model");
    }

    #[test]
    fn the_model_token_table_matches_the_declaration_options() {
        let declaration: Value = serde_json::from_str(DECLARATION).expect("the declaration parses");
        let options = declaration["controls"]
            .as_array()
            .unwrap()
            .iter()
            .find(|control| control["name"] == "model_id")
            .and_then(|control| control["options"].as_array())
            .expect("the Model row has options");
        let declared: Vec<(&str, &str)> = options
            .iter()
            .map(|option| (option["value"].as_str().unwrap(), option["label"].as_str().unwrap()))
            .collect();
        assert_eq!(MODEL_TOKENS, declared.as_slice());
    }

    #[test]
    fn an_unknown_role_loads_as_an_embedder() {
        let (outputs, status) = compute(form().with("role", "nonsense"));
        assert!(outputs.get("model_obj").is_some());
        assert!(status.starts_with("Embedder "), "{status}");
    }

    #[test]
    fn a_precision_the_model_does_not_ship_is_refused_with_pythons_sentence() {
        let error = {
            let mut sink = RecordingSink::new();
            let mut cx = SilkCx::detached("uid-onnx", &mut sink);
            OnnxLoaderKernel
                .compute(
                    &form()
                        .with("precision", "int8")
                        .with("model_id", "jinaai/jina-embeddings-v5-text-small-retrieval"),
                    &mut cx,
                )
                .unwrap_err()
        };
        assert_eq!(
            error.message,
            "jinaai/jina-embeddings-v5-text-small-retrieval ships no int8 weights; pick one of auto, \
             fp32, fp16."
        );
    }

    #[test]
    fn the_declaration_lists_the_union_of_the_roles_rows() {
        let declaration = OnnxLoaderKernel::declaration();
        let controls = crate::declaration::controls(&declaration);
        let precision = controls.iter().find(|control| control.name == Some("precision")).unwrap();
        let options: Vec<&str> = precision.options.iter().filter_map(|option| option.as_str()).collect();
        assert_eq!(options, onnx_roles::ALL_PRECISIONS.to_vec());
        let dim = controls.iter().find(|control| control.name == Some("dim")).unwrap();
        let dims: Vec<&str> = dim.options.iter().filter_map(|option| option.as_str()).collect();
        assert_eq!(dims, dim_values().iter().map(String::as_str).collect::<Vec<_>>());
    }

    #[test]
    fn the_unload_button_names_where_the_model_actually_is() {
        let mut sink = RecordingSink::new();
        {
            let mut cx = SilkCx::detached("uid-onnx", &mut sink);
            assert_eq!(OnnxLoaderKernel.on_action(UNLOAD, &mut cx).unwrap(), ActionOutcome::Continue);
        }
        assert_eq!(sink.last_display("status"), Some(&json!(UNLOAD_NOTE)));
        assert!(
            UNLOAD_NOTE.contains("embroider"),
            "the sentence names the process the model lives in: {UNLOAD_NOTE}"
        );
        let mut cx = SilkCx::detached("uid-onnx", &mut sink);
        assert_eq!(OnnxLoaderKernel.on_action("nope", &mut cx).unwrap(), ActionOutcome::Continue);
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = OnnxLoaderKernel::declaration();
        assert_eq!(declaration["kind"], "silk.onnx_loader");
        assert!(declaration["meta"].get("supersedes").is_none(), "a v7 declaration aliases no V6 class");
        assert_eq!(declaration["state"]["api"], 2);
        assert_eq!(ENTRY.id, "silk.onnx_loader");
    }
}
