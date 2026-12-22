// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.hf_cache` (§15.1 row 23): `SilkHFCacheNode`, form **D** — a
//! declaration and a kernel, no renderer.
//!
//! Lists the models already in the local HuggingFace cache, filters them by
//! search, and emits the chosen weight file's path — straight into a loader's
//! `model_path`. **Local reads only, never a download**: that is the sentence
//! Python's docstring leads with, and it is why this kind is fully portable
//! with no runtime at all.
//!
//! ## The rules, in Python's order
//!
//! 1. **Which cache.** `cache_path` when it is set, else the Hub's own
//!    precedence — `HF_HOME/hub`, the XDG cache, `~/.cache/huggingface/hub` —
//!    with the source named either way (`silk_models::hf::default_cache_dir`).
//! 2. **Not there** is the first status line: `Cache not found: <path>
//!    (<source>) -- set the path.`, and `cache_dir` is empty because there is no
//!    directory to name.
//! 3. **The scan**, then `<n> repos (<source>). ` plus either `Pick a model.`
//!    or `<model> is not in the cache.` — the two different problems, told
//!    apart, which is Python's `repo is None` branch.
//! 4. **The file**: the one named on `file`, else the first weight file of the
//!    snapshot. A repo with none says `<repo>: no weight files in this
//!    snapshot.` and emits no path.
//! 5. **Success** is `<n> repos (<source>). Picked <repo> > <file>.`, and the
//!    three outputs.
//!
//! ## What differs from Python
//!
//! Nothing in the port values. `file_info` carries the same seven keys; the
//! `revision` may be `None` for a *loose* folder (weights dropped in a plain
//! directory rather than the hub layout), which Python's scan also allowed but
//! reported as `None` only in the loose case — the same `null` here.
//!
//! The `file` control's `options` in the declaration are the exporter's own
//! cache (one entry, `model.safetensors`), because a declaration is data and a
//! scan is not. A person picks from the catalogue of the *cache* on the canvas;
//! a saved graph carries the name, and a name the cache no longer holds falls
//! through to the first weight file, as Python's did.

use std::path::PathBuf;

use serde_json::{json, Map, Value};
use silk_models::hf::{default_cache_dir, CachedFile, CachedRepo};

use crate::kernel::{ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::file_path;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.hf_cache.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.hf_cache.json");

/// The action control that re-reads the cache dir (Python's `btn_rescan`).
pub const RESCAN: &str = "btn_rescan";

/// `silk.hf_cache`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.hf_cache", declaration: DECLARATION, make: new_kernel };

/// The Model row's stable tokens and the HuggingFace repo IDs they stand for.
///
/// Kept beside the kernel rather than read from the declaration at run time:
/// a missing or renamed option is a compile-visible table edit and a test
/// holds [`MODEL_TOKENS`] to the declaration's options.
pub const MODEL_TOKENS: &[(&str, &str)] = &[
    ("cross_encoder_mmarco_mminilmv2_l12_h384_v1", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"),
    ("cross_encoder_ms_marco_minilm_l_6_v2", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
    ("google_embeddinggemma_2", "google/embeddinggemma-2"),
    ("jinaai_jina_embeddings_v5_omni_nano_retrieval", "jinaai/jina-embeddings-v5-omni-nano-retrieval"),
    ("jinaai_jina_embeddings_v5_omni_small_retrieval", "jinaai/jina-embeddings-v5-omni-small-retrieval"),
    ("jinaai_jina_embeddings_v5_text_nano_retrieval", "jinaai/jina-embeddings-v5-text-nano-retrieval"),
    ("kensho_potatr_v1_1_pub", "kensho/POTATR-v1.1-Pub"),
    ("knowledgator_gliclass_small_v1_0", "knowledgator/gliclass-small-v1.0"),
    ("knowledgator_gliclass_v4_edge", "knowledgator/gliclass-v4-edge"),
    ("oleehyo_texteller", "OleehyO/TexTeller"),
    ("opticswolf_mmarco_mminilmv2_l12_h384_v1_q8_onnx", "opticsWolf/mmarco-mMiniLMv2-L12-H384-v1-q8-onnx"),
    ("opticswolf_ms_marco_minilm_l_6_v2_q8_onnx", "opticsWolf/ms-marco-MiniLM-L-6-v2-q8-onnx"),
    ("opticswolf_potatr_onnx", "opticsWolf/potatr-onnx"),
    ("opticswolf_pp_doclayout_plus_l_onnx", "opticsWolf/pp-doclayout-plus-l-onnx"),
    ("opticswolf_rapidocr_ppocrv5_onnx", "opticsWolf/rapidocr-ppocrv5-onnx"),
    ("opticswolf_slanet_plus_onnx", "opticsWolf/slanet-plus-onnx"),
    ("opticswolf_texteller3_onnx", "opticsWolf/texteller3-onnx"),
    ("paddlepaddle_pp_doclayout_plus_l_onnx", "PaddlePaddle/PP-DocLayout_plus-L_onnx"),
    ("paddlepaddle_pp_doclayoutv2_onnx", "PaddlePaddle/PP-DocLayoutV2_onnx"),
    ("paddlepaddle_pp_ocrv5_mobile_det_onnx", "PaddlePaddle/PP-OCRv5_mobile_det_onnx"),
    ("paddlepaddle_pp_ocrv5_mobile_rec_onnx", "PaddlePaddle/PP-OCRv5_mobile_rec_onnx"),
    ("paddlepaddle_pp_ocrv5_server_det_onnx", "PaddlePaddle/PP-OCRv5_server_det_onnx"),
    ("paddlepaddle_pp_ocrv5_server_rec_onnx", "PaddlePaddle/PP-OCRv5_server_rec_onnx"),
    ("qwen_qwen3_5_2b_base", "Qwen/Qwen3.5-2B-Base"),
    ("shawnw3i_qwen3_reranker_0_6b_seq_cls_onnx", "shawnw3i/Qwen3-Reranker-0.6B-seq-cls-ONNX"),
    ("strandsagents_strands_decider_2b_qwen3_5_v1_2610", "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610"),
    ("twmht_pp_ocrv5_server_rec_onnx", "twmht/PP-OCRv5_server_rec_onnx"),
    ("wybxc_doclayout_yolo_docstructbench_onnx", "wybxc/DocLayout-YOLO-DocStructBench-onnx"),
];

/// The File row's stable tokens and the weight file names they stand for.
pub const FILE_TOKENS: &[(&str, &str)] = &[("model_safetensors", "model.safetensors")];

/// Resolve a File row token to its weight file name; an unknown or hand-typed
/// value passes through unchanged.
pub fn file_name(token: &str) -> String {
    FILE_TOKENS
        .iter()
        .find(|(value, _)| *value == token)
        .map(|(_, label)| (*label).to_string())
        .unwrap_or_else(|| token.to_string())
}

/// Resolve a Model row token to its repo ID; an unknown or hand-typed value
/// passes through unchanged.
pub fn model_repo(token: &str) -> String {
    MODEL_TOKENS
        .iter()
        .find(|(value, _)| *value == token)
        .map(|(_, label)| (*label).to_string())
        .unwrap_or_else(|| token.to_string())
}

/// A new `silk.hf_cache` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(HFCacheKernel)
}

/// The `silk.hf_cache` kernel.
///
/// Stateless: Python refreshed a list of repos on the GUI thread and kept it
/// for the two dropdowns. A kind has no widget to fill, so it scans once per
/// evaluation — the scan is bounded by the cache's own directory listing — and
/// the renderer's list is whatever the last `status` said.
#[derive(Debug, Default)]
pub struct HFCacheKernel;

impl SilkKernel for HFCacheKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let asked = controls::text_trimmed(inputs, "cache_path", "")?;
        let (dir, source) = resolve_cache(&asked);
        let mut info = Map::new();
        info.insert("cache_dir".into(), json!(dir.to_string_lossy()));
        info.insert("source".into(), json!(source));
        info.insert("repos".into(), json!(0));
        for key in ["repo", "revision", "file"] {
            info.insert(key.into(), Value::Null);
        }
        info.insert("size".into(), json!(0));

        if !dir.is_dir() {
            cx.display(
                "status",
                json!(format!("Cache not found: {} ({source}) -- set the path.", dir.display())),
            );
            return Ok(Outputs::new()
                .with("model_path", Value::Null)
                .with("cache_dir", Value::Null)
                .with("file_info", Value::Object(info)));
        }

        let repos = silk_models::hf::scan_cache(&dir);
        info.insert("repos".into(), json!(repos.len()));
        let model_token = controls::text_trimmed(inputs, "model", "")?;
        let wanted_repo = if model_token.is_empty() { String::new() } else { model_repo(&model_token) };
        let Some(repo) = repos.iter().find(|repo| repo.repo_id == wanted_repo) else {
            let note = if wanted_repo.is_empty() {
                "Pick a model.".to_string()
            } else {
                format!("{wanted_repo} is not in the cache.")
            };
            cx.display("status", json!(format!("{} repos ({source}). {note}", repos.len())));
            return Ok(Outputs::new()
                .with("model_path", Value::Null)
                .with("cache_dir", json!(dir.to_string_lossy()))
                .with("file_info", Value::Object(info)));
        };

        let wanted_file = file_name(&controls::text_trimmed(inputs, "file", "")?);
        let picked = pick_file(repo, &wanted_file);
        let Some(picked) = picked else {
            cx.display("status", json!(format!("{}: no weight files in this snapshot.", repo.repo_id)));
            return Ok(Outputs::new()
                .with("model_path", Value::Null)
                .with("cache_dir", json!(dir.to_string_lossy()))
                .with("file_info", Value::Object(info)));
        };

        cx.display(
            "status",
            json!(format!("{} repos ({source}). Picked {} > {}.", repos.len(), repo.repo_id, picked.name)),
        );
        Ok(Outputs::new()
            .with("model_path", json!(picked.path.to_string_lossy()))
            .with("cache_dir", json!(dir.to_string_lossy()))
            .with(
                "file_info",
                json!({
                    "cache_dir": dir.to_string_lossy(),
                    "source": source,
                    "repos": repos.len(),
                    "repo": repo.repo_id,
                    "revision": repo.revision,
                    "file": picked.name,
                    "size": picked.size,
                }),
            ))
    }

    fn on_action(&mut self, action: &str, _cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        // Python's Rescan re-read the cache dir (`refresh_cache`); a kind scans on
        // every evaluation, so the click is one more of them — and new downloads
        // appear without a control to hold them.
        if action == RESCAN {
            return Ok(ActionOutcome::Reevaluate);
        }
        Ok(ActionOutcome::Continue)
    }
}

/// Which directory is the cache, and which of them said so.
///
/// Python's `find_cache_dir`: an explicit path wins and is named as
/// "explicit"; otherwise the Hub's precedence order, whose answer already
/// carries its own source (`~/.cache/huggingface/hub`, `HF_HOME`, …).
///
/// An explicit path is read the way every other path in these kinds is
/// ([`file_path::expand_home`] then [`file_path::absolute`]): a `~` is the
/// user's home, and a relative folder is relative to the process, which is what
/// `Path.resolve()` gave Python.
pub fn resolve_cache(asked: &str) -> (PathBuf, String) {
    let asked = asked.trim();
    if asked.is_empty() {
        return default_cache_dir();
    }
    (file_path::absolute(&file_path::expand_home(asked)), "explicit".to_string())
}

/// The file a saved graph names, else the first weight file
/// (`CachedRepo::weights`, shards last).
///
/// Only a *weight* file can be picked — Python's `repo.files` never held
/// anything else, so a graph naming `config.json` falls through to the weights
/// rather than handing a loader a file it cannot load.
pub fn pick_file<'a>(repo: &'a CachedRepo, wanted: &str) -> Option<&'a CachedFile> {
    if !wanted.is_empty() {
        if let Some(found) = repo.weights().into_iter().find(|file| file.name == wanted) {
            return Some(found);
        }
    }
    repo.weights().first().copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    /// A hub layout the test owns: `models--org--name/snapshots/<rev>/<file>`.
    fn hub(files: &[(&str, &str, usize)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (repo, file, size) in files {
            let folder = format!("models--{}", repo.replace('/', "--"));
            let snapshot = dir.path().join(&folder).join("snapshots").join("0f1e2d3c");
            std::fs::create_dir_all(&snapshot).unwrap();
            std::fs::write(snapshot.join(file), vec![b'x'; *size]).unwrap();
            let refs = dir.path().join(&folder).join("refs");
            std::fs::create_dir_all(&refs).unwrap();
            std::fs::write(refs.join("main"), b"0f1e2d3c").unwrap();
        }
        dir
    }

    fn compute(inputs: PortValues) -> (Value, Value, Value, String) {
        let mut sink = RecordingSink::new();
        let produced = {
            let mut cx = SilkCx::detached("uid-hf-cache", &mut sink);
            HFCacheKernel.compute(&inputs, &mut cx).expect("the three ports are text")
        };
        (
            produced.get("model_path").cloned().unwrap(),
            produced.get("cache_dir").cloned().unwrap(),
            produced.get("file_info").cloned().unwrap(),
            sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string(),
        )
    }

    #[test]
    fn a_cached_repo_emits_the_files_path_and_the_facts_about_it() {
        let cache = hub(&[("org/name", "model.safetensors", 448)]);
        let (path, dir, info, status) = compute(
            PortValues::new()
                .with("cache_path", cache.path().to_string_lossy())
                .with("model", "org/name")
                .with("file", "model.safetensors"),
        );
        assert!(path.as_str().unwrap().ends_with("model.safetensors"), "{path}");
        assert_eq!(dir, json!(cache.path().to_string_lossy()));
        assert_eq!(info["repos"], json!(1));
        assert_eq!(info["repo"], "org/name");
        assert_eq!(info["file"], "model.safetensors");
        assert_eq!(info["size"], json!(448));
        assert_eq!(info["revision"], "0f1e2d3c");
        assert_eq!(status, "1 repos (explicit). Picked org/name > model.safetensors.");
    }

    #[test]
    fn a_cache_that_is_not_there_says_so_and_names_the_source() {
        let (path, dir, info, status) = compute(PortValues::new().with("cache_path", "C:/nowhere/hub"));
        assert!(path.is_null());
        assert!(dir.is_null(), "there is no directory to name");
        assert_eq!(info["repos"], json!(0));
        // The path is the one `file_path::absolute` made, so the sentence names
        // the folder the scan actually looked in.
        let asked = file_path::absolute(&file_path::expand_home("C:/nowhere/hub"));
        assert_eq!(status, format!("Cache not found: {} (explicit) -- set the path.", asked.display()));
    }

    #[test]
    fn an_empty_pick_and_a_missing_repo_are_two_different_sentences() {
        let cache = hub(&[("org/name", "model.safetensors", 8)]);
        let (_path, dir, _info, empty) =
            compute(PortValues::new().with("cache_path", cache.path().to_string_lossy()));
        assert_eq!(dir, json!(cache.path().to_string_lossy()), "the cache was found");
        assert_eq!(empty, "1 repos (explicit). Pick a model.");

        let (_path, _dir, _info, missing) = compute(
            PortValues::new().with("cache_path", cache.path().to_string_lossy()).with("model", "org/other"),
        );
        assert_eq!(missing, "1 repos (explicit). org/other is not in the cache.");
    }

    #[test]
    fn the_model_token_table_matches_the_declaration_options() {
        let declaration = HFCacheKernel::declaration();
        let options = declaration["controls"]
            .as_array()
            .unwrap()
            .iter()
            .find(|control| control["name"] == "model")
            .and_then(|control| control["options"].as_array())
            .expect("the Model row has options");
        let declared: Vec<(&str, &str)> = options
            .iter()
            .map(|option| (option["value"].as_str().unwrap(), option["label"].as_str().unwrap()))
            .collect();
        assert_eq!(MODEL_TOKENS, declared.as_slice());
        assert_eq!(model_repo("unknown/repo"), "unknown/repo");

        let file_options = declaration["controls"]
            .as_array()
            .unwrap()
            .iter()
            .find(|control| control["name"] == "file")
            .and_then(|control| control["options"].as_array())
            .expect("the File row has options");
        let declared_files: Vec<(&str, &str)> = file_options
            .iter()
            .map(|option| (option["value"].as_str().unwrap(), option["label"].as_str().unwrap()))
            .collect();
        assert_eq!(FILE_TOKENS, declared_files.as_slice());
        assert_eq!(file_name("custom.safetensors"), "custom.safetensors");
    }

    #[test]
    fn choice_tokens_resolve_to_the_cache_names_they_stand_for() {
        let cache = hub(&[("google/embeddinggemma-2", "model.safetensors", 448)]);
        let (path, _dir, info, status) = compute(
            PortValues::new()
                .with("cache_path", cache.path().to_string_lossy())
                .with("model", "google_embeddinggemma_2")
                .with("file", "model_safetensors"),
        );
        assert!(path.as_str().unwrap().ends_with("model.safetensors"), "{path}");
        assert_eq!(info["repo"], "google/embeddinggemma-2");
        assert_eq!(info["file"], "model.safetensors");
        assert_eq!(status, "1 repos (explicit). Picked google/embeddinggemma-2 > model.safetensors.");
    }

    #[test]
    fn a_file_the_graph_names_wins_and_an_unknown_one_falls_back_to_the_weights() {
        let cache = hub(&[
            ("org/name", "config.json", 4),
            ("org/name", "model.safetensors", 8),
            ("org/name", "model-00001-of-00002.safetensors", 16),
        ]);
        // A named weight file is the one emitted, even a shard.
        let (named, _dir, _info, _status) = compute(
            PortValues::new()
                .with("cache_path", cache.path().to_string_lossy())
                .with("model", "org/name")
                .with("file", "model-00001-of-00002.safetensors"),
        );
        assert!(named.as_str().unwrap().ends_with("model-00001-of-00002.safetensors"), "{named}");

        // No name, or one the snapshot no longer holds (or one that is not a
        // weight file at all): the first weight file, which is a whole file
        // before it is a shard.
        for asked in ["", "gone.safetensors", "config.json"] {
            let (path, _dir, _info, _status) = compute(
                PortValues::new()
                    .with("cache_path", cache.path().to_string_lossy())
                    .with("model", "org/name")
                    .with("file", asked),
            );
            assert!(path.as_str().unwrap().ends_with("model.safetensors"), "{asked}: {path}");
        }
    }

    #[test]
    fn a_snapshot_with_no_weights_is_named_rather_than_emitted() {
        let cache = hub(&[("org/name", "README.md", 4)]);
        let (path, _dir, info, status) = compute(
            PortValues::new().with("cache_path", cache.path().to_string_lossy()).with("model", "org/name"),
        );
        assert!(path.is_null());
        assert_eq!(info["repo"], Value::Null, "nothing was picked, so nothing is claimed");
        assert_eq!(status, "org/name: no weight files in this snapshot.");
    }

    #[test]
    fn an_explicit_path_is_named_explicit_and_a_blank_one_falls_back_to_the_hub_rule() {
        let asked = file_path::absolute(&file_path::expand_home("C:/mine"));
        assert_eq!(resolve_cache("C:/mine"), (asked, "explicit".to_string()));
        // A relative folder is made absolute and a leading `~` is the user's
        // home: the one path rule these kinds read every folder with.
        assert!(resolve_cache("cache/hf").0.is_absolute());
        assert_eq!(resolve_cache("~/hf").0, file_path::absolute(&file_path::expand_home("~/hf")));
        let (dir, source) = resolve_cache("   ");
        assert!(source != "explicit", "{source}");
        assert!(!dir.as_os_str().is_empty() || source.contains("missing"));
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = HFCacheKernel::declaration();
        assert_eq!(declaration["kind"], "silk.hf_cache");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "SilkHFCacheNode: a v7 declaration aliases no V6 class"
        );
        assert_eq!(declaration["ports"]["outputs"][0]["type"], "filepath");
        assert_eq!(declaration["ports"]["outputs"][1]["type"], "dirpath");
        assert_eq!(declaration["state"]["api"], 3);
    }

    #[test]
    fn the_rescan_button_is_one_more_scan() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-hf-cache", &mut sink);
        assert_eq!(HFCacheKernel.on_action(RESCAN, &mut cx).unwrap(), ActionOutcome::Reevaluate);
        assert_eq!(HFCacheKernel.on_action("nope", &mut cx).unwrap(), ActionOutcome::Continue);
    }
}
