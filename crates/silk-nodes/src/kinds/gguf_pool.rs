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
//! * [`lazy_pool_info`] and [`started_info`] — the one `pool_info` wire, before
//!   a pool starts and after;
//! * [`status`] — the one status line the three loaders differ only in wording on;
//! * [`eject`] — the one way an Unload button stops the pool a handle names.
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
//!
//! **Python's eager/lazy split, kept:** `silk.gguf_loader` loads its pool
//! eagerly (it asks the runtime's manager to start the server and reports what
//! came up), while the embedder, reranker and classifier loaders emit a lazy
//! *descriptor* and start nothing — a run starts their pool when something
//! downstream first needs it (§5: a wire names a resource, it never owns one).

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{json, Map, Value};
use silk_models::llama_pool::PoolStatus;

use crate::kernel::{detached_error, NodeError, PortValues, SilkCx};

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
    let raw = super::controls::text_trimmed(inputs, "model_path", "")?;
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
        Some(Value::Number(number)) => {
            number.as_i64().or_else(|| number.as_f64().map(|value| value as i64)).unwrap_or(default)
        }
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

/// A checkbox row, or *default* when nothing is wired.
///
/// Python's `inputs.get("use_mmap", True)`: an unwired (or null) row keeps the
/// form's value, and a wired one is read with [`crate::ports::truthy`] — the one
/// home of Python truthiness — so a hand-built wire carrying `0` or `""` is
/// false, as it was in Python.
fn boolean(inputs: &PortValues, port: &str, default: bool) -> bool {
    match inputs.get(port) {
        None | Some(Value::Null) => default,
        Some(value) => crate::ports::truthy(value),
    }
}

/// The pool id the runtime keys *path* by: `gguf:<stem>`.
///
/// The id is `silk_models::llama_pool::LlamaSpec::new`'s own rule — that
/// function names the pool it *builds*, and this one names the pool a
/// descriptor *means* — so the two must agree or a run would build a second
/// pool beside the one the handle points at. `silk-models` names the stem, not
/// the id, so the spelling lives here once and a test holds it to
/// `LlamaSpec::new(path).id` over both separators and a path with no extension.
pub fn pool_id(path: &Path) -> String {
    format!("gguf:{}", file_path::stem(path))
}

/// The `pool_info` wire of a pool nothing has used yet.
///
/// One shape for both states: [`started_info`] is this map with the live facts
/// filled in, and this is the same keys with `started: false` and `null` for
/// everything only a running server knows. The two the file settles are here
/// (the id the runtime will create and the model it will serve), so a
/// downstream reader never has to spell `gguf:<stem>` itself.
///
/// Python's `LazyGGUFPool.snapshot()` reported `{model_path: <name>,
/// full_path, started: false}`; `model_path` is the path here, as it is on a
/// started pool, and there is no second spelling of it.
pub fn lazy_pool_info(path: &Path) -> Value {
    json!({
        "id": pool_id(path),
        "model": file_path::stem(path),
        "model_path": path.display().to_string(),
        "url": Value::Null,
        "state": Value::Null,
        "slots": Value::Null,
        "in_flight": Value::Null,
        "restarts": Value::Null,
        "backend": Value::Null,
        "build": Value::Null,
        "started": false,
        "session_affinity": Value::Null,
        "error": Value::Null,
        "log_tail": Value::Null,
    })
}

/// The `pool_info` wire of a pool that is running: [`lazy_pool_info`]'s keys,
/// with what the manager reports.
///
/// `PoolStatus` is not `Serialize` on purpose (`silk-models` keeps the shape
/// private to itself), so the map is spelled here — the one place both pool
/// kinds come for their `pool_info` (`silk.pool_monitor` for the live row,
/// `silk.gguf_loader` for the pool it just started). Every field a person can
/// act on is present, and no field is a live handle (§5).
pub fn started_info(status: &PoolStatus) -> Value {
    let mut map = Map::new();
    map.insert("id".into(), json!(status.id));
    map.insert("model".into(), json!(status.model));
    map.insert("model_path".into(), json!(status.model_path.to_string_lossy()));
    map.insert("url".into(), json!(status.url));
    map.insert("state".into(), json!(status.state.as_str()));
    map.insert("slots".into(), json!(status.slots));
    map.insert("in_flight".into(), json!(status.in_flight));
    map.insert("restarts".into(), json!(status.restarts));
    map.insert("backend".into(), json!(status.backend));
    map.insert("build".into(), json!(status.build));
    map.insert("started".into(), json!(true));
    map.insert(
        "session_affinity".into(),
        json!({
            "slots": status.affinity.slots,
            "bound": status.affinity.bound,
            "grouped": status.affinity.grouped,
            "expired": status.affinity.expired,
        }),
    );
    map.insert("error".into(), json!(status.error));
    // A pool that has not failed has no tail: the key is there for the shape's
    // sake, and null is "nothing to report", never "an empty log".
    map.insert(
        "log_tail".into(),
        if status.log_tail.is_empty() { Value::Null } else { json!(status.log_tail) },
    );
    Value::Object(map)
}

/// The status line: `"<file name> on <DEVICE>: <tail>"`.
pub fn status(path: &Path, device: &str, tail: &str) -> String {
    format!("{} on {}: {tail}", file_path::file_name(path), device.to_uppercase())
}

/// How long an unload waits for the pool manager to answer.
///
/// The manager answers from memory for a pool that is not running; stopping one
/// that is waits for its in-flight streams to finish (G16) and is `async`. So the
/// bound is the pool monitor's ask with room for a server that is mid-answer.
pub const EJECT_TIMEOUT: Duration = Duration::from_secs(30);

/// What an unload names in either of [`SilkCx::wait`]'s errors.
pub const EJECT_WHAT: &str = "stopping a llama-server pool";

/// Stop the pool *path*'s handle names, if one is running — Python's
/// `_unload_model`.
///
/// The pool is the runtime's, not the node's: a downstream question is what
/// started it (§5.1). So a loader's Unload button stops the pool its own handle
/// names, and the next question starts a fresh server — which is exactly what
/// Python's `if not started: return` then `cleanup()` did in one process.
///
/// `Ok(None)` is that `not started`: nothing was there, which is the ordinary
/// case for a loader nobody has asked anything of, not an error. `Ok(Some(note))`
/// says a pool was stopped, and *note* is what the stop had to cut (empty when
/// nothing was mid-stream). `Err` is only a manager that could not answer.
pub fn eject(cx: &SilkCx<'_>, path: &Path) -> Result<Option<String>, NodeError> {
    let Some(runtime) = cx.runtime() else {
        return Err(detached_error(EJECT_WHAT));
    };
    let Some(manager) = runtime.models.pools().cloned() else {
        return Err(NodeError::new(format!(
            "this Silk runtime has no llama-server pools, so there is none to stop for {}",
            file_path::file_name(path)
        )));
    };
    let id = pool_id(path);
    match cx.wait(EJECT_WHAT, EJECT_TIMEOUT, async move { manager.eject(&id).await }) {
        Ok(Ok(note)) => Ok(Some(note)),
        // `eject` answers `no pool '<id>'` for one that is not there (or is
        // already stopping): Python's `not started`, which is not an error.
        Ok(Err(error)) if error.starts_with("no pool") => Ok(None),
        Ok(Err(error)) => {
            let file = file_path::file_name(path);
            Err(NodeError::new(format!("{file}: the pool would not stop ({error})")))
        }
        Err(error) => Err(error),
    }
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
        let error = model_file(&PortValues::new().with("model_path", "/nowhere/x.gguf")).unwrap_err();
        assert_eq!(error.message, "Invalid path: /nowhere/x.gguf");
        let error = model_file(&PortValues::new().with("model_path", 3)).unwrap_err();
        assert_eq!(error.message, "'model_path' needs text, got an integer");
    }

    #[test]
    fn a_path_is_trimmed_before_it_is_checked() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let path = file.path().display().to_string();
        let inputs = PortValues::new().with("model_path", format!("  {path}  "));
        assert_eq!(model_file(&inputs).unwrap(), file_path::absolute(file.path()));
        // The message names the path as it was given, so a person sees what
        // they typed rather than a resolved path they did not.
        let error = model_file(&PortValues::new().with("model_path", " ~/no-such-model.gguf ")).unwrap_err();
        assert_eq!(error.message, "Invalid path: ~/no-such-model.gguf");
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
        assert_eq!(
            settings,
            Settings { n_ctx: 2048, n_threads: Some(8), n_batch: Some(512), use_mmap: true }
        );
        let inputs = PortValues::new().with("n_ctx", 4096).with("n_threads", -1).with("use_mmap", false);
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
        let info = lazy_pool_info(path);
        assert_eq!(info["id"], "gguf:bge-m3");
        assert_eq!(info["model"], "bge-m3");
        assert_eq!(info["model_path"], r"C:\models\bge-m3.gguf");
        assert_eq!(info["started"], false);
        assert!(info["url"].is_null(), "a pool that has not started has no address");
        assert!(info["slots"].is_null(), "and no measured capacity");
    }

    /// The one id: what a descriptor names is what `LlamaSpec::new` builds, on
    /// both separators, with a dotted name and with no extension at all.
    #[test]
    fn the_pool_id_is_the_one_llamaspec_gives_the_same_file() {
        for path in [
            "/models/qwen3-8b.gguf",
            r"C:\models\qwen3-8b.gguf",
            "/models/nomic-embed-text-v1.5.gguf",
            "/models/README",
            ".hidden",
            "/",
        ] {
            assert_eq!(pool_id(Path::new(path)), silk_models::llama_pool::LlamaSpec::new(path).id, "{path}");
        }
    }

    /// §5.1 gives `pool_info` one type, so both spellings of it must pass that
    /// type's validator: the loader that describes a pool and the monitor that
    /// reads one publish the same keys.
    #[test]
    fn both_pool_info_shapes_are_the_port_type() {
        let lazy = lazy_pool_info(Path::new("/models/x.gguf"));
        crate::ports::validate("pool_info", &lazy).expect("the not-started shape");
        let live = started_info(&status());
        crate::ports::validate("pool_info", &live).expect("the live shape");
        let keys = |value: &Value| {
            let mut names: Vec<String> = value.as_object().unwrap().keys().cloned().collect();
            names.sort();
            names
        };
        assert_eq!(keys(&lazy), keys(&live), "one key set, two states");
    }

    /// A pool status with no live server behind it, which is what a pool row is.
    fn status() -> PoolStatus {
        PoolStatus {
            id: "gguf:qwen3-8b".into(),
            model: "qwen3-8b".into(),
            model_path: PathBuf::from(r"C:\models\qwen3-8b.gguf"),
            url: "http://127.0.0.1:8080/v1".into(),
            state: silk_models::llama_pool::PoolState::Ready,
            slots: 2,
            restarts: 1,
            backend: "CUDA".into(),
            build: Some(4692),
            affinity: silk_models::affinity::AffinityReport { slots: 2, ..Default::default() },
            in_flight: 1,
            log_tail: String::new(),
            error: None,
        }
    }

    #[test]
    fn a_started_snapshot_is_the_lazy_one_with_the_live_facts() {
        let value = started_info(&status());
        assert_eq!(value["started"], true);
        assert_eq!(value["state"], "ready");
        assert_eq!(value["slots"], json!(2));
        assert!(value["log_tail"].is_null(), "an empty tail is not a fact");
        let failed = started_info(&PoolStatus {
            log_tail: "port 8080 busy".into(),
            error: Some("the server exited".into()),
            ..status()
        });
        assert_eq!(failed["log_tail"], "port 8080 busy");
        assert_eq!(failed["error"], "the server exited");
    }

    /// Python's `if not started: return`: a pool nothing started is not a
    /// failure to stop, and the answer comes back through the one bridge.
    #[test]
    fn a_pool_nothing_started_is_not_a_failure_to_stop() {
        let state = tempfile::tempdir().unwrap();
        let config = silk_runtime::RuntimeConfig::at(state.path().join("silk")).environment_only();
        let runtime = silk_runtime::SilkRuntime::builder().config(config).build().unwrap();
        let mut sink = crate::sinks::RecordingSink::new();
        let path = Path::new("/models/laya-3b.gguf");
        {
            let cx = SilkCx::new(&runtime, "uid-pool", &mut sink);
            assert_eq!(eject(&cx, path).unwrap(), None, "nothing ran, so nothing was stopped");
        }
        // And a context without a runtime names what needed one.
        {
            let cx = SilkCx::detached("uid-pool", &mut sink);
            let error = eject(&cx, path).unwrap_err();
            assert_eq!(
                error.message,
                "stopping a llama-server pool needs Silk's runtime and this node was computed \
                 without one"
            );
        }
        let report = runtime.shutdown_blocking();
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }
}
