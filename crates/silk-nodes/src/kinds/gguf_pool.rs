// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What the three GGUF loader kinds share (§15.1 rows 25, 26, 30).
//!
//! `silk.embedder_loader`, `silk.reranker_loader` and `silk.classifier_loader`
//! are the same node three times: a `.gguf` file, a CPU/GPU row, a context and
//! a thread count, and a handle that says *which* `llama-server` model the rest
//! of the graph should ask. Python built a live `LazyGGUFPool` per node and its
//! handle carried the object; here the handle carries the pool's **id** and the
//! pool is made by the runtime the first time a run needs it (§5.1: a wire is a
//! descriptor, and live resources are looked up by the ids inside it). So this
//! module is that shared description:
//!
//! * [`model_file`] — the path, as Python's `Path.expanduser().resolve()` left it;
//! * [`device`] and [`gpu_layers`] — the Device row, and the `--n-gpu-layers` it means;
//! * [`Settings`] — the numeric rows, read once so all three read them alike;
//! * [`pool_id`] — `gguf:<stem>`, the id `LlamaSpec::new` gives the same file;
//! * [`lazy_pool_info`] — the `pool_info` a pool that has not started reports;
//! * [`status`] — the one status line the three loaders differ only in wording on.
//!
//! ## What is not here, and why
//!
//! Nothing starts a server. `LlamaPoolManager::ensure` is async and belongs to
//! the runtime actor (§4.2); a kernel that spawned `llama-server` itself would
//! be the second copy of a manager that §3.1 exists to prevent. The handle says
//! `"pool": "gguf:<stem>"`, and `silk.gguf_loader`/the run layer is what turns
//! that id into a live pool. `pool_info` is the snapshot a pool reports before
//! its first use — `started: false` — which is exactly what Python reported for
//! a loader nothing downstream had asked yet.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::kernel::{NodeError, PortValues};

use super::file_path;

/// Device row value → llama.cpp's `--n-gpu-layers` (Python's
/// `DEVICE_GPU_LAYERS`: CPU keeps the model in RAM, GPU offloads it all).
pub fn gpu_layers(device: &str) -> i64 {
    if device == "gpu" {
        -1
    } else {
        0
    }
}

/// The Device row as the handle carries it: `cpu` unless it says `gpu`.
///
/// Python's `if device not in DEVICE_GPU_LAYERS: device = "cpu"`, with the one
/// difference that it logged a warning: `"gpu"` and `"cpu"` are the whole
/// vocabulary, and a saved value from a newer form is read as CPU rather than
/// refused.
pub fn device(raw: &str) -> &'static str {
    if raw.trim().eq_ignore_ascii_case("gpu") {
        "gpu"
    } else {
        "cpu"
    }
}

/// A GGUF loader's model file: expanded, absolute, and a file.
///
/// Python's three loaders each did this their own way (`resolve()` then
/// `exists()` for two of them, `expanduser()` then `is_file()` then `resolve()`
/// for the reranker). One rule covers all three, and it is the strictest: a
/// directory is not a model, and a leading `~` is the user's home on all three
/// (the pickers save absolute paths, so nothing that worked stops working). The
/// message names the path as it was given, which is the one the person can see
/// in the widget.
pub fn model_file(inputs: &PortValues) -> Result<PathBuf, NodeError> {
    let raw = inputs.text("model_path")?;
    if raw.is_empty() {
        return Err(NodeError::new("No model path provided."));
    }
    let path = file_path::absolute(&file_path::expand_home(&raw));
    if !path.is_file() {
        return Err(NodeError::new(format!("Invalid path: {raw}")));
    }
    Ok(path)
}

/// The numeric rows the three loaders show, read the same way.
///
/// Python read each with `inputs.get(name, default)`, so a row that is not
/// wired keeps the form's value. A row wired to something that is not a number
/// falls back to the default here instead of raising: the port validators have
/// already refused anything that is not an int on the canvas, and a loader that
/// will not start over a stale wire is worse than one that starts with 2048.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    /// `n_ctx`: the window the server starts with.
    pub n_ctx: i64,
    /// `n_threads`: `None` is llama.cpp's own "Auto" (`-1` on the row).
    pub n_threads: Option<i64>,
    /// `n_batch`, for the loaders that offer it.
    pub n_batch: Option<i64>,
    /// `use_mmap`.
    pub use_mmap: bool,
}

impl Settings {
    /// The embedder's and the classifier's rows: context, threads, batch, mmap.
    pub fn with_batch(inputs: &PortValues) -> Self {
        Self {
            n_ctx: integer(inputs, "n_ctx", 2048),
            n_threads: threads(inputs),
            n_batch: Some(integer(inputs, "n_batch", 512)),
            use_mmap: boolean(inputs, "use_mmap", true),
        }
    }

    /// The reranker's rows: context, threads, mmap (no batch size).
    pub fn without_batch(inputs: &PortValues) -> Self {
        Self { n_batch: None, ..Self::with_batch(inputs) }
    }
}

/// An int row, or *default* when nothing (or nothing numeric) is wired.
fn integer(inputs: &PortValues, port: &str, default: i64) -> i64 {
    match inputs.get(port) {
        Some(Value::Number(number)) => number
            .as_i64()
            .or_else(|| number.as_f64().map(|value| value as i64))
            .unwrap_or(default),
        Some(Value::String(text)) => text.trim().parse().unwrap_or(default),
        _ => default,
    }
}

/// The CPU-threads row: `-1` is Auto, which llama.cpp spells as "no value".
fn threads(inputs: &PortValues) -> Option<i64> {
    match integer(inputs, "n_threads", 8) {
        -1 => None,
        threads => Some(threads),
    }
}

/// A bool row, or *default* when nothing is wired.
fn boolean(inputs: &PortValues, port: &str, default: bool) -> bool {
    match inputs.get(port) {
        Some(Value::Bool(value)) => *value,
        _ => default,
    }
}

/// The pool id the runtime keys *path* by: `gguf:<stem>`.
///
/// This is `silk_models::llama_pool::LlamaSpec::new`'s own rule, spelled here
/// because that function is where the pool is *built* and this is where it is
/// *named*: the two must agree, or a run would build a second pool beside the
/// one this handle means.
pub fn pool_id(path: &Path) -> String {
    format!("gguf:{}", file_path::stem(path))
}

/// The `pool_info` snapshot of a pool nothing has used yet.
///
/// Python's `LazyGGUFPool.snapshot()` before its first start:
/// `{"model_path": <name>, "full_path": <path>, "started": false}`. Everything
/// else a running pool reports (capacity, KV use, prefix reuse, affinity) is
/// live, and live pool status is `silk.pool_monitor`'s job (§15.1 row 15), not
/// a loader's.
pub fn lazy_pool_info(path: &Path) -> Value {
    json!({
        "model_path": file_path::file_name(path),
        "full_path": path.display().to_string(),
        "started": false,
    })
}

/// The status line: `"<file name> on <DEVICE>: <tail>"`.
pub fn status(path: &Path, device: &str, tail: &str) -> String {
    format!("{} on {}: {tail}", file_path::file_name(path), device.to_uppercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_device_row_is_cpu_or_gpu_and_says_its_layers() {
        assert_eq!(device("gpu"), "gpu");
        assert_eq!(device(" GPU "), "gpu");
        assert_eq!(device("cuda"), "cpu", "a newer form's word is read as CPU");
        assert_eq!(device(""), "cpu");
        assert_eq!(gpu_layers("gpu"), -1);
        assert_eq!(gpu_layers("cpu"), 0);
    }

    #[test]
    fn a_missing_or_unreadable_model_path_is_the_python_message() {
        let error = model_file(&PortValues::new()).unwrap_err();
        assert_eq!(error.message, "No model path provided.");
        let error = model_file(&PortValues::new().with("model_path", "/nowhere/x.gguf"))
            .unwrap_err();
        assert_eq!(error.message, "Invalid path: /nowhere/x.gguf");
        let error = model_file(&PortValues::new().with("model_path", 3)).unwrap_err();
        assert_eq!(error.message, "'model_path' needs text, got an integer");
    }

    #[test]
    fn a_directory_is_not_a_model() {
        let root = tempfile::tempdir().unwrap();
        let inputs = PortValues::new().with("model_path", root.path().display().to_string());
        assert!(model_file(&inputs).is_err(), "a folder is not a .gguf");
    }

    #[test]
    fn the_rows_keep_the_forms_defaults_and_auto_is_no_threads() {
        let settings = Settings::with_batch(&PortValues::new());
        assert_eq!(settings, Settings { n_ctx: 2048, n_threads: Some(8), n_batch: Some(512), use_mmap: true });
        let inputs = PortValues::new()
            .with("n_ctx", 4096)
            .with("n_threads", -1)
            .with("use_mmap", false);
        let settings = Settings::with_batch(&inputs);
        assert_eq!(settings.n_ctx, 4096);
        assert_eq!(settings.n_threads, None, "-1 is llama.cpp's Auto");
        assert!(!settings.use_mmap);
        assert_eq!(Settings::without_batch(&inputs).n_batch, None);
    }

    #[test]
    fn a_pool_id_and_a_lazy_snapshot_name_the_same_file() {
        let path = Path::new(r"C:\models\bge-m3.gguf");
        assert_eq!(pool_id(path), "gguf:bge-m3");
        assert_eq!(
            lazy_pool_info(path),
            json!({"model_path": "bge-m3.gguf", "full_path": r"C:\models\bge-m3.gguf", "started": false})
        );
    }
}
