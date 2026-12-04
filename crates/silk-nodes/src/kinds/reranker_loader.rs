// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.reranker_loader` (§15.1 row 26): `RerankerLoaderNode`, form **D**.
//!
//! A `.gguf` cross-encoder for the second retrieval stage. Python served it on
//! its own `POST /v1/rerank` server and handed the Knowledge Graph a handle that
//! okf's external rerank lane reads; this kind hands out the same description,
//! with the pool named by id (§5.1, [`super::gguf_pool`]).
//!
//! The context row is here the *pair* ceiling: a query plus a candidate longer
//! than it are cut, and okf is told the same number (`max_tokens`) so it splits
//! long candidates the way the server will read them.
//!
//! The handle is Python's five keys plus the two a pool needs:
//!
//! | key | what it is |
//! |---|---|
//! | `role` | `rerank` — what the model is for (the reranker port's rule) |
//! | `runtime` | `gguf` — a Silk `llama-server` behind the pool |
//! | `pool` | the pool id, `gguf:<stem>` |
//! | `model_id` | `gguf/<stem>` — what the vectors are filed under |
//! | `family` | okf's family label: the GGUF's own name, made legal |
//! | `max_tokens` | the Context row |
//! | `model_path`, `settings` | the file and the rows a run rebuilds the pool from |

use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use silk_models::gguf::read_embedding_meta;

use crate::kernel::{ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::gguf_pool::{self, Settings};
use super::parse_declaration;
use crate::migrate::reranker_loader as migrate;

/// The kind's declaration (`declarations/silk.reranker_loader.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.reranker_loader.json");

/// The action control that stops this loader's pool (Python's `btn_unload`).
pub const UNLOAD: &str = "btn_unload";

/// `silk.reranker_loader`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.reranker_loader",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["RerankerLoaderNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.reranker_loader` kernel.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(RerankerLoaderKernel::default())
}

/// §18's V6 migration for this kind, in `migrate::reranker_loader`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// The knowledge graph's family label for a reranker file.
///
/// Python's `rerank_family`: the GGUF's own name (`general.basename`, else the
/// file stem), lower-cased, `_` and spaces as `-`, every other character
/// outside `[a-z0-9.-]` one `-`, trimmed of leading/trailing `-`/`.`, at most 64
/// characters — and `gguf-reranker` when nothing is left. A file whose header
/// cannot be read is named by its file name, which is always there.
pub fn family(path: &Path) -> String {
    let name = read_embedding_meta(path).ok().and_then(|meta| meta.name).unwrap_or_default();
    let source = if name.is_empty() { super::file_path::stem(path) } else { name };
    let lowered = source.to_lowercase().replace(['_', ' '], "-");
    let mut out = String::new();
    let mut dash = false;
    for character in lowered.chars() {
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
        "" => "gguf-reranker".to_string(),
        label => label.to_string(),
    }
}

/// The reranker handle for one file.
pub fn handle(path: &Path, settings: Settings, device: &str) -> Value {
    json!({
        "role": "rerank",
        "runtime": "gguf",
        "pool": gguf_pool::pool_id(path),
        "model_id": format!("gguf/{}", super::file_path::stem(path)),
        "family": family(path),
        "max_tokens": settings.n_ctx,
        "model_path": path.display().to_string(),
        "settings": {
            "n_ctx": settings.n_ctx,
            "n_gpu_layers": gguf_pool::gpu_layers(device),
            "n_threads": settings.n_threads,
            "use_mmap": settings.use_mmap,
        },
    })
}

/// The `silk.reranker_loader` kernel.
#[derive(Debug, Default)]
pub struct RerankerLoaderKernel {
    /// The model the last evaluation read, if any: what the Unload button stops.
    last: Option<PathBuf>,
}

impl SilkKernel for RerankerLoaderKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let path: PathBuf = gguf_pool::model_file(inputs)?;
        self.last = Some(path.clone());
        let device = gguf_pool::device(&inputs.text("device")?);
        let settings = Settings::without_batch(inputs);
        cx.display(
            "status",
            json!(gguf_pool::status(&path, device, "loads when the Knowledge Graph uses it.")),
        );
        Ok(Outputs::new().with("reranker", handle(&path, settings, device)))
    }

    fn on_action(&mut self, action: &str, cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        if action != UNLOAD {
            return Ok(ActionOutcome::Continue);
        }
        // Python's `_unload_model` then `set_dirty("unloaded")`: the server stops,
        // the handle stays, and this evaluation hands it out again — whose next
        // use starts a fresh server.
        let Some(path) = self.last.clone() else {
            return Ok(ActionOutcome::Reevaluate);
        };
        if let Some(cut) = gguf_pool::eject(cx, &path)? {
            let mut line = format!(
                "Unloaded {}; starts again when the Knowledge Graph needs it.",
                super::file_path::file_name(&path)
            );
            if !cut.is_empty() {
                line.push_str(&format!(" ({cut})"));
            }
            cx.display("status", json!(line));
        }
        Ok(ActionOutcome::Reevaluate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports;
    use crate::sinks::RecordingSink;
    use silk_models::gguf::{pack_header, pack_kv_str};
    use std::io::Write;

    /// A `.gguf` file with only the header keys the family label reads.
    fn gguf(name: Option<&str>) -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        let mut file = std::fs::File::create(root.path().join("bge-reranker-v2-m3.gguf")).unwrap();
        let mut kvs = vec![pack_kv_str("general.architecture", "bert")];
        if let Some(name) = name {
            kvs.push(pack_kv_str("general.basename", name));
        }
        file.write_all(&pack_header(0, kvs.len() as u64, 3)).unwrap();
        for kv in kvs {
            file.write_all(&kv).unwrap();
        }
        file.flush().unwrap();
        root
    }

    fn compute(inputs: PortValues) -> (Outputs, String) {
        let mut sink = RecordingSink::new();
        let outputs = {
            let mut cx = SilkCx::detached("uid-reranker", &mut sink);
            RerankerLoaderKernel::default().compute(&inputs, &mut cx).expect("an existing model file")
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (outputs, status)
    }

    #[test]
    fn the_handle_is_pythons_five_keys_plus_what_a_pool_needs() {
        let root = gguf(Some("bge-reranker-v2-m3"));
        let path = root.path().join("bge-reranker-v2-m3.gguf");
        let (outputs, status) = compute(PortValues::new().with("model_path", path.display().to_string()));
        let reranker = outputs.get("reranker").expect("reranker");
        assert_eq!(reranker["role"], "rerank");
        assert_eq!(reranker["runtime"], "gguf");
        assert_eq!(reranker["pool"], "gguf:bge-reranker-v2-m3");
        assert_eq!(reranker["model_id"], "gguf/bge-reranker-v2-m3");
        assert_eq!(reranker["family"], "bge-reranker-v2-m3");
        assert_eq!(reranker["max_tokens"], 2048, "the Context row is the pair ceiling");
        ports::validate("reranker_model", reranker).expect("the handle is a reranker_model");
        assert_eq!(status, "bge-reranker-v2-m3.gguf on CPU: loads when the Knowledge Graph uses it.");
    }

    #[test]
    fn the_family_is_the_files_own_name_made_a_legal_label() {
        let root = gguf(Some("BAAI / bge_reranker v2 m3"));
        let path = root.path().join("bge-reranker-v2-m3.gguf");
        assert_eq!(family(&path), "baai---bge-reranker-v2-m3");
        let no_name = gguf(None);
        assert_eq!(family(&no_name.path().join("bge-reranker-v2-m3.gguf")), "bge-reranker-v2-m3");
    }

    #[test]
    fn a_file_that_is_not_a_gguf_still_gets_a_label_and_a_long_one_is_cut() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("Weird Reranker.gguf");
        std::fs::write(&path, b"not a gguf").unwrap();
        assert_eq!(family(&path), "weird-reranker");
        let long = root.path().join(format!("{}.gguf", "a".repeat(80)));
        std::fs::write(&long, b"not a gguf").unwrap();
        assert_eq!(family(&long).len(), 64);
        let dots = root.path().join("...gguf");
        std::fs::write(&dots, b"not a gguf").unwrap();
        assert_eq!(family(&dots), "gguf-reranker", "nothing legal left");
    }

    #[test]
    fn no_model_path_is_the_python_error() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-reranker", &mut sink);
        let error = RerankerLoaderKernel::default().compute(&PortValues::new(), &mut cx).unwrap_err();
        assert_eq!(error.message, "No model path provided.");
    }

    /// Python's Unload: the pool the last evaluation named is stopped, and the
    /// node hands its handle out again.
    #[test]
    fn the_unload_button_stops_the_pool_the_last_evaluation_named() {
        let root = gguf(Some("bge-reranker-v2-m3"));
        let path = root.path().join("bge-reranker-v2-m3.gguf");
        let mut kernel = RerankerLoaderKernel::default();
        let mut sink = RecordingSink::new();
        {
            let mut cx = SilkCx::detached("uid-reranker", &mut sink);
            // Nothing evaluated yet: there is no pool to stop, and the handle is
            // handed out again all the same.
            assert_eq!(kernel.on_action(UNLOAD, &mut cx).unwrap(), ActionOutcome::Reevaluate);
            // The evaluation this kind does, so the button knows the file...
            let inputs = PortValues::new().with("model_path", path.display().to_string());
            kernel.compute(&inputs, &mut cx).expect("an existing model file");
            // ...and without a runtime the button names what needed one rather
            // than claiming a stop it could not make.
            let error = kernel.on_action(UNLOAD, &mut cx).unwrap_err();
            assert!(error.message.starts_with("stopping a llama-server pool"), "{error}");
            assert_eq!(kernel.on_action("nope", &mut cx).unwrap(), ActionOutcome::Continue);
        }
        // With a runtime and no pool running, the press is Python's
        // `if not started: return` plus a re-evaluation, and nothing is said.
        let state = tempfile::tempdir().unwrap();
        let config = silk_runtime::RuntimeConfig::at(state.path().join("silk")).environment_only();
        let runtime = silk_runtime::SilkRuntime::builder().config(config).build().unwrap();
        let before = sink.displays("status").len();
        {
            let mut cx = SilkCx::new(&runtime, "uid-reranker", &mut sink);
            assert_eq!(kernel.on_action(UNLOAD, &mut cx).unwrap(), ActionOutcome::Reevaluate);
        }
        assert_eq!(sink.displays("status").len(), before, "nothing was stopped, so nothing is said");
        let report = runtime.shutdown_blocking();
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = RerankerLoaderKernel::declaration();
        assert_eq!(declaration["kind"], "silk.reranker_loader");
        assert_eq!(declaration["meta"]["supersedes"][0], "RerankerLoaderNode");
        assert_eq!(declaration["state"]["api"], 1);
    }
}
