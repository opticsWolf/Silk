// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The one kernel the three GGUF loaders share (§15.1 rows 25, 26, 30; P2-9).
//!
//! `silk.classifier_loader`, `silk.embedder_loader` and `silk.reranker_loader`
//! are the same node three times: a `.gguf` file, a CPU/GPU row, a context and a
//! thread count, a status line, and a handle that says which `llama-server`
//! model the rest of the graph should ask. This module is that node:
//! [`LoaderKernel<M>`] is the evaluation and the Unload button, and a
//! [`LoaderModel`] is the four constants and three rules the three differ in.
//!
//! What stays in each kind's own module is exactly what makes it that kind: its
//! declaration, the rows it offers, the line it shows and the handle it hands
//! out. What leaves it is the twenty-two lines of `on_action` each had written
//! out identically — the pool the last evaluation named, stopped by
//! [`gguf_pool::eject`](super::gguf_pool::eject), and the re-evaluation that
//! hands the handle out again.
//!
//! [`gguf_pool`](super::gguf_pool) stays what it was: the description the three
//! share (the path, the device, the settings, the pool id, the status line's
//! shape). This is the kernel they share.

use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use serde_json::{json, Map as JsonMap, Value};

use crate::kernel::{ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};

use super::file_path;
use super::gguf_pool::{self, Settings};
use super::parse_declaration;

/// The `model_obj` both GGUF loaders hand out: the pool's id, the file it was
/// resolved from, and the rows llama.cpp is told.
///
/// `backend` and `role` say which generator this is, and `extra` carries the
/// keys only one kind puts on the wire (the embedder's `prefixes`), each in the
/// place the ports read it from — so the classifier and the embedder cannot
/// drift apart on the rest of the map.
pub fn model_obj(
    path: &Path,
    backend: &str,
    role: &str,
    extra: &[(&str, Value)],
    settings: Settings,
    device: &str,
) -> Value {
    let mut handle = JsonMap::new();
    handle.insert("backend".to_string(), json!(backend));
    handle.insert("role".to_string(), json!(role));
    handle.insert("pool".to_string(), json!(gguf_pool::pool_id(path)));
    for (key, value) in extra {
        handle.insert((*key).to_string(), value.clone());
    }
    handle.insert("model_path".to_string(), json!(path.display().to_string()));
    handle.insert(
        "settings".to_string(),
        json!({
            "n_ctx": settings.n_ctx,
            "n_gpu_layers": gguf_pool::gpu_layers(device),
            "n_threads": settings.n_threads,
            "n_batch": settings.n_batch,
            "use_mmap": settings.use_mmap,
        }),
    );
    Value::Object(handle)
}

/// Every row one evaluation of a loader reads, taken once, before anything is
/// shown.
///
/// A row that will not read is refused without a status line, which is why this
/// is read before the display and not inside it: a loader that says "loads when
/// something asks it" and then fails has told a person the opposite of what
/// happened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoaderRows {
    /// `n_ctx`, `n_threads`, `n_batch`, `use_mmap`.
    pub settings: Settings,
    /// The embedder's `prefixes` row, verbatim; empty on the two kinds that
    /// have no such row.
    pub prefixes: String,
}

impl LoaderRows {
    /// The rows of a loader whose ports are only the numeric ones.
    pub fn of(settings: Settings) -> Self {
        Self { settings, prefixes: String::new() }
    }
}

/// What makes one GGUF loader that loader.
///
/// A kind's own module still publishes `DECLARATION`, `ENTRY`, `new_kernel`, its
/// handle builder and the kernel type its tests name; this trait is what
/// [`LoaderKernel`] asks of the marker type behind that name.
pub trait LoaderModel: Send + 'static {
    /// The kind's declaration (`declarations/silk.<kind>.json`), `include_str!`ed.
    const DECLARATION: &'static str;
    /// The action control that stops this loader's pool (Python's `btn_load` on
    /// two of the three, `btn_unload` on the reranker).
    const UNLOAD: &'static str;
    /// The tail of the status line, after `<file> on <DEVICE>: `.
    const LOADS_WHEN: &'static str;
    /// The tail of the line the Unload button shows, after `Unloaded <file>; `.
    const UNLOADED_WHEN: &'static str;

    /// Every row this kind reads, once, before anything is displayed.
    fn read(inputs: &PortValues) -> Result<LoaderRows, NodeError>;

    /// The status line to show for *path* on *device*.
    ///
    /// The default is the one line [`gguf_pool::status`] writes; the classifier
    /// overrides it to open with the family it recognised, which is the only
    /// wording the three do not share.
    fn status(_rows: &LoaderRows, path: &Path, device: &str) -> String {
        gguf_pool::status(path, device, Self::LOADS_WHEN)
    }

    /// The outputs one evaluation hands out.
    fn outputs(rows: LoaderRows, path: &Path, device: &str) -> Outputs;
}

/// One GGUF loader's kernel: the file, the rows, the status line and the Unload
/// button, with *M* naming what this particular one reads and hands out.
#[derive(Debug)]
pub struct LoaderKernel<M: LoaderModel> {
    /// The model the last evaluation read, if any: what the Unload button stops.
    last: Option<PathBuf>,
    model: PhantomData<M>,
}

impl<M: LoaderModel> Default for LoaderKernel<M> {
    fn default() -> Self {
        Self { last: None, model: PhantomData }
    }
}

impl<M: LoaderModel> SilkKernel for LoaderKernel<M> {
    fn declaration() -> Value {
        parse_declaration(M::DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let path: PathBuf = gguf_pool::model_file(inputs)?;
        self.last = Some(path.clone());
        let device = gguf_pool::device(&inputs.text("device")?);
        let rows = M::read(inputs)?;
        cx.display("status", json!(M::status(&rows, &path, device)));
        Ok(M::outputs(rows, &path, device))
    }

    fn on_action(&mut self, action: &str, cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        if action != M::UNLOAD {
            return Ok(ActionOutcome::Continue);
        }
        // Python's `_unload_model` then `set_dirty("unloaded")`: the server stops,
        // the handle stays, and this evaluation hands it out again — whose next
        // use starts a fresh server.
        let Some(path) = self.last.clone() else {
            return Ok(ActionOutcome::Reevaluate);
        };
        if let Some(cut) = gguf_pool::eject(cx, &path)? {
            let mut line = format!("Unloaded {}; {}", file_path::file_name(&path), M::UNLOADED_WHEN);
            if !cut.is_empty() {
                line.push_str(&format!(" ({cut})"));
            }
            cx.display("status", json!(line));
        }
        Ok(ActionOutcome::Reevaluate)
    }
}
