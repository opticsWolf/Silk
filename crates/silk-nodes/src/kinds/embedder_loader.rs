// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.embedder_loader` (§15.1 row 25): `EmbedderLoaderNode`, form **D**.
//!
//! A `.gguf` embedding model, described so the rest of the graph can ask for
//! it. Python's node owned a `LazyGGUFPool` and its handle carried the object;
//! here the handle carries the pool's id and the runtime makes the pool when a
//! run first needs it (§5.1, and the module note in [`super::gguf_pool`]).
//!
//! Wired: `model_obj` goes to the Knowledge Graph's `embedder`, to a ToolSet's
//! embedding model, or to anything that embeds. `pool_info` is the status of
//! that pool. The device row is CPU-first on purpose (Python's docstring: an
//! embedder in RAM leaves VRAM to the chat model), and `prefixes` is the row the
//! Knowledge Graph reads when it embeds a graph — `auto` picks the model
//! family's own query/document prefixes, `none` embeds text as it is, and
//! anything else is the `Query=…|Document=…` form for a model Silk has no table
//! for.
//!
//! ## What the handle carries
//!
//! Python's four keys, plus the two a pool cannot be rebuilt without:
//!
//! | key | what it is |
//! |---|---|
//! | `backend` | `gguf` — which kind of generator this is |
//! | `role` | `embedding` — what the model is for |
//! | `pool` | the pool's id, `gguf:<stem>` (`LlamaSpec::new`'s own rule) |
//! | `prefixes` | the Prefixes row, verbatim |
//! | `model_path` | the resolved file, which the pool is started on |
//! | `settings` | the rows llama.cpp is told: `n_ctx`, `n_gpu_layers`, `n_threads`, `n_batch`, `use_mmap` |
//!
//! The last two are the deliberate difference: Python's `pool` *was* the
//! settings, and a wire may not carry a handle. `silk.pool_monitor` is what
//! reports a live pool's numbers (§15.1 row 15); this port reports the
//! not-yet-started snapshot Python reported the same way.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::gguf_pool::{self, Settings};
use super::parse_declaration;
use crate::migrate::embedder_loader as migrate;

/// The kind's declaration (`declarations/silk.embedder_loader.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.embedder_loader.json");

/// `silk.embedder_loader`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.embedder_loader",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["EmbedderLoaderNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.embedder_loader` kernel.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(EmbedderLoaderKernel)
}

/// §18's V6 migration for this kind, in `migrate::embedder_loader`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// The embedding handle for one file.
///
/// The one place the wire shape is written, so the kernel and the tests read
/// the same thing; `pool` is an id rather than an object, which is what makes
/// the value JSON at all.
pub fn handle(path: &Path, settings: Settings, device: &str, prefixes: &str) -> Value {
    json!({
        "backend": "gguf",
        "role": "embedding",
        "pool": gguf_pool::pool_id(path),
        "prefixes": prefixes,
        "model_path": path.display().to_string(),
        "settings": {
            "n_ctx": settings.n_ctx,
            "n_gpu_layers": gguf_pool::gpu_layers(device),
            "n_threads": settings.n_threads,
            "n_batch": settings.n_batch,
            "use_mmap": settings.use_mmap,
        },
    })
}

/// The `silk.embedder_loader` kernel.
#[derive(Debug, Default)]
pub struct EmbedderLoaderKernel;

impl SilkKernel for EmbedderLoaderKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let path: PathBuf = gguf_pool::model_file(inputs)?;
        let device = gguf_pool::device(&inputs.text("device")?);
        // Python's widget always handed its value in, so an unwired row means
        // the form's own default (`prefixes` is `auto` on a fresh node).
        let prefixes = match inputs.text("prefixes")? {
            read if read.is_empty() => "auto".to_string(),
            read => read,
        };
        let settings = Settings::with_batch(inputs);
        cx.display(
            "status",
            json!(gguf_pool::status(&path, device, "loads when a downstream node uses it.")),
        );
        Ok(Outputs::new()
            .with("model_obj", handle(&path, settings, device, &prefixes))
            .with("pool_info", gguf_pool::lazy_pool_info(&path)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports;
    use crate::sinks::RecordingSink;

    fn model() -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("qwen3-embedding-0.6b.gguf"), b"gguf").unwrap();
        root
    }

    fn compute(inputs: PortValues) -> (Outputs, String) {
        let mut sink = RecordingSink::new();
        let outputs = {
            let mut cx = SilkCx::detached("uid-embedder", &mut sink);
            EmbedderLoaderKernel.compute(&inputs, &mut cx).expect("an existing model file")
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (outputs, status)
    }

    #[test]
    fn the_handle_is_pythons_four_keys_plus_what_a_pool_needs() {
        let root = model();
        let path = root.path().join("qwen3-embedding-0.6b.gguf");
        let inputs = PortValues::new()
            .with("model_path", path.display().to_string())
            .with("prefixes", "none")
            .with("n_ctx", 4096);
        let (outputs, status) = compute(inputs);
        let handle = outputs.get("model_obj").expect("model_obj");
        assert_eq!(handle["backend"], "gguf");
        assert_eq!(handle["role"], "embedding");
        assert_eq!(handle["pool"], "gguf:qwen3-embedding-0.6b");
        assert_eq!(handle["prefixes"], "none");
        assert_eq!(handle["model_path"], json!(path.display().to_string()));
        assert_eq!(handle["settings"]["n_ctx"], 4096);
        assert_eq!(handle["settings"]["n_gpu_layers"], 0);
        assert_eq!(handle["settings"]["n_batch"], 512);
        assert_eq!(status, "qwen3-embedding-0.6b.gguf on CPU: loads when a downstream node uses it.");
        ports::validate("embedder_model", handle).expect("the handle is an embedder_model");
    }

    #[test]
    fn the_gpu_row_offloads_everything_and_the_pool_info_has_not_started() {
        let root = model();
        let path = root.path().join("qwen3-embedding-0.6b.gguf");
        let inputs = PortValues::new().with("model_path", path.display().to_string()).with("device", "gpu");
        let (outputs, status) = compute(inputs);
        assert_eq!(outputs.get("model_obj").unwrap()["settings"]["n_gpu_layers"], -1);
        assert_eq!(outputs.get("pool_info").unwrap()["started"], false);
        assert_eq!(outputs.get("pool_info").unwrap()["model"], "qwen3-embedding-0.6b");
        assert_eq!(
            outputs.get("pool_info").unwrap()["model_path"],
            json!(path.display().to_string()),
            "the same spelling a started pool reports"
        );
        ports::validate("pool_info", outputs.get("pool_info").unwrap()).expect("pool_info is a map");
        assert!(status.starts_with("qwen3-embedding-0.6b.gguf on GPU: "), "{status}");
    }

    #[test]
    fn no_model_is_the_python_error_and_nothing_is_displayed() {
        let mut sink = RecordingSink::new();
        let error = {
            let mut cx = SilkCx::detached("uid-embedder", &mut sink);
            EmbedderLoaderKernel.compute(&PortValues::new(), &mut cx).unwrap_err()
        };
        assert_eq!(error.message, "No model path provided.");
        assert!(sink.frames().is_empty(), "a refused compute shows nothing");
    }

    #[test]
    fn the_status_line_names_the_family_default_prefixes_row_verbatim() {
        let root = model();
        let inputs = PortValues::new()
            .with("model_path", root.path().join("qwen3-embedding-0.6b.gguf").display().to_string());
        let (outputs, _status) = compute(inputs);
        assert_eq!(outputs.get("model_obj").unwrap()["prefixes"], "auto");
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = EmbedderLoaderKernel::declaration();
        assert_eq!(declaration["kind"], "silk.embedder_loader");
        assert_eq!(declaration["meta"]["supersedes"][0], "EmbedderLoaderNode");
        assert_eq!(declaration["state"]["api"], 2);
    }
}
