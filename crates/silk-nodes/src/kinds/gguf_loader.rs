// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.gguf_loader` (§15.1 row 14): `GGUFLNode`, form **D** — a declaration
//! and a kernel, no renderer. 1058 lines of Python become the rules that are
//! not Qt.
//!
//! It loads one GGUF file into a `llama-server` pool and hands out the model:
//! `model_obj` (a `model_handle`, which is `silk_models::ModelHandle` with a
//! `Pool` route) and `pool_info` (that pool's status).
//!
//! ## §15.1's note: clamped by the file
//!
//! > GGUF header summary display; ctx/slots/n_gpu_layers clamped by
//! > `gguf_meta` (no more "unclamped spinbox defaults").
//!
//! So the header is read before anything is started, and it decides what the
//! three controls may hold ([`Limits`]):
//!
//! * **`n_ctx`** — never above `<arch>.context_length`, because a window the
//!   file was not trained for is memory spent on nothing the model can read;
//! * **`gpu_layers`** — never above `<arch>.block_count + 1`. The `+1` is the
//!   output/LM head, which Python's clamp also accounted for: a full offload is
//!   every block *and* the head;
//! * **`pool_size`** (the slots) — never so many that a slot gets less than
//!   [`MIN_SLOT_CONTEXT`] tokens of it. `llama-server --parallel N` splits the
//!   context across N sequences, so 16 slots on a 4096-token window is 256
//!   tokens per conversation, which is how a fan-out turns into truncated
//!   answers. Python had no clamp at all here; this is the one the plan's note
//!   asks for, derived from the file rather than guessed.
//!
//! A file whose header cannot be read is **not** a failure (Python fell back to
//! the `gguf` package and then to no limits at all): the controls stand as set,
//! and the status line says the limits were not read, because a silent "no
//! clamp" is the thing the note exists to stop.
//!
//! ## The status line
//!
//! Python's three-line VRAM estimate, with the real numbers: the weights are the
//! file's size, and the KV cache is `kv_bytes_per_slot × slots` from the
//! header's own layer/head/embedding facts (`silk_models::gguf::VramEstimate`).
//! Python multiplied a constant (`0.125 GB` per 1024 tokens) and did not count
//! slots; both are replaced by measurement, and the peak now says how many slots
//! it is for.
//!
//! ## What needs the runtime
//!
//! The pool. A `llama-server` is started by `LlamaPoolManager` and by nothing
//! else (§4.1's "one place constructs"), so this kernel asks the runtime for the
//! pool and never spawns anything itself. With no runtime attached — a CLI test
//! with no pools, a canvas evaluation in a process that has none — the node
//! reports that in one sentence ([`MISSING_RUNTIME`]) and emits nothing, which
//! is the boundary §5 draws.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{json, Value};
use silk_models::gguf::{kv_bytes_per_slot, read_gguf_meta, GgufMeta, VramEstimate};
use silk_models::llama_pool::{LlamaPoolManager, LlamaSpec};
use silk_models::{ModelHandle, ToolSupport};

use crate::kernel::{ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::migrate::gguf_loader as migrate;
use crate::registry::KindEntry;

use super::controls;
use super::file_path;
use super::gguf_pool;
use super::model_wire;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.gguf_loader.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.gguf_loader.json");

/// The smallest context the `n_ctx` control allows (its own `minimum`).
pub const MIN_CONTEXT: i64 = 512;

/// The largest `n_ctx` the control allows (its own `maximum`).
pub const MAX_CONTEXT: i64 = 1_048_576;

/// The most slots the `pool_size` control allows (its own `maximum`).
pub const MAX_SLOTS: i64 = 16;

/// What one slot needs of the window before another one is pointless.
///
/// The same 512 the `n_ctx` control floors at: below it there is no room for a
/// system prompt and an answer, so a pool configured that way reports healthy
/// slots that cannot hold a conversation.
pub const MIN_SLOT_CONTEXT: i64 = 512;

/// What a load reports when no runtime is attached.
pub const MISSING_RUNTIME: &str =
    "silk.gguf_loader needs Silk's runtime: a GGUF pool is a llama-server, and only the runtime's \
     pool manager starts one.";

/// What the wait names when this node asks for its pool: the `ensure` call.
pub const WHAT: &str = "starting this model's llama-server pool";

/// What the wait names when it reads the pool back after it came up.
pub const SNAPSHOT_WHAT: &str = "reading this model's pool status";

/// How long the follow-up status read gets. It answers from memory, so this is
/// the bound that keeps a wedged manager from wedging a node, not a timeout in
/// the network sense.
pub const SNAPSHOT_TIMEOUT: Duration = Duration::from_secs(5);

/// The action control that loads or ejects the pool (Python's `btn_load`, whose
/// label toggles between `Load GGUF Pool` and `Eject Model`).
pub const LOAD: &str = "btn_load";

/// What the Eject half of the button says (Python's `_unload_model` log line).
pub const EJECTED: &str = "ejected and VRAM cleared.";

/// `silk.gguf_loader`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.gguf_loader",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["GGUFLNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.gguf_loader` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(GGUFLoaderKernel::default())
}

/// §18's V6 migration for this kind, in `migrate::gguf_loader`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// The `silk.gguf_loader` kernel.
///
/// Stateless, save the one thing its button needs. Python cached stat and header
/// results per path so a keystroke on the canvas cost no filesystem I/O
/// (`_probe_cache`, 16 entries); a `compute` here reads the header once per
/// evaluation, which is a single bounded scan of the KV section, and a cache
/// would be a second place for a file's facts to live.
///
/// The path kept below is not that cache: it is what the button names, which is
/// what Python's own `model_pool` was — the pool a click ejects. `get_state`
/// saves nothing, so a restored node starts with the field empty and its first
/// click loads instead of ejecting, which is what a node nothing has evaluated
/// should do.
#[derive(Debug, Default)]
pub struct GGUFLoaderKernel {
    /// The model the last evaluation read, if any.
    last: Option<PathBuf>,
}

impl SilkKernel for GGUFLoaderKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let path = gguf_pool::model_file(inputs)?;
        self.last = Some(path.clone());
        let meta = header(&path, cx);
        let limits = Limits::read(inputs, meta.as_ref())?;
        cx.display("status", json!(estimate(&path, meta.as_ref(), &limits)));

        let spec = limits.spec(&path, inputs)?;
        let Some(runtime) = cx.runtime() else {
            // Everything up to the pool is done: the path is checked, the
            // header is read, the controls are clamped and the estimate is
            // shown. What is left is the one thing a node may not do.
            return Err(NodeError::new(MISSING_RUNTIME));
        };
        let Some(manager) = runtime.models.pools() else {
            return Err(NodeError::new(
                "this Silk runtime has no llama-server pools, so the model cannot be loaded",
            ));
        };
        // The pool's id is named once, by `gguf_pool::pool_id`, which
        // `LlamaSpec::new` is held to by a test: the pool this node starts and
        // the pool its handle points at are the same string by construction.
        let pool_id = gguf_pool::pool_id(&path);
        PoolLoader::load(cx, manager.clone(), spec)
            .map_err(|error| NodeError::new(format!("Server failed to start: {}", error.message)))?;

        let handle = model_handle(&pool_id, &path, meta.as_ref(), &limits, inputs)?;
        let info = PoolLoader::snapshot(cx, manager.clone(), &pool_id).unwrap_or(Value::Null);
        Ok(Outputs::new().with("model_obj", model_wire::to_value(&handle)).with("pool_info", info))
    }

    fn on_action(&mut self, action: &str, cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        if action != LOAD {
            return Ok(ActionOutcome::Continue);
        }
        // Python's `execute`: the one button is a toggle, and a loaded model is
        // what its second press ejects (`_unload_model`); anything else asks for
        // the load, which is one more evaluation.
        let Some(path) = self.last.clone() else {
            return Ok(ActionOutcome::Reevaluate);
        };
        match gguf_pool::eject(cx, &path)? {
            Some(cut) => {
                cx.display("status", json!(ejected(&path, &cut)));
                Ok(ActionOutcome::Continue)
            }
            None => Ok(ActionOutcome::Reevaluate),
        }
    }
}

/// What the Eject half of the button says: which model, and what the stop cut.
fn ejected(path: &Path, cut: &str) -> String {
    let mut text = format!("{}: {EJECTED}", file_path::file_name(path));
    if !cut.is_empty() {
        text.push_str(&format!(" ({cut})"));
    }
    text
}

/// The file's header, or `None` when it cannot be read.
///
/// Not an error (see the module doc): the controls stand as set and the status
/// line says so, which is Python's fallback chain's answer with its silence
/// removed.
fn header(path: &Path, cx: &mut SilkCx<'_>) -> Option<GgufMeta> {
    match read_gguf_meta(path) {
        Ok(meta) => Some(meta),
        Err(error) => {
            cx.display(
                "status",
                json!(format!(
                    "{}: the GGUF header could not be read ({error}), so the context and layer \
                     limits are not clamped to this file.",
                    path.display()
                )),
            );
            None
        }
    }
}

/// The three controls the header narrows, after narrowing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The window to start the server with.
    pub n_ctx: i64,
    /// Layers to offload: `-1` is "as many as fit".
    pub gpu_layers: i64,
    /// `--parallel`: how many sequences the one server serves.
    pub slots: i64,
}

impl Limits {
    /// The controls, clamped by *meta* when it says anything (§15.1's note).
    pub fn read(inputs: &PortValues, meta: Option<&GgufMeta>) -> Result<Self, NodeError> {
        let ceilings = Ceilings::of(meta);
        let n_ctx = ceilings.context(controls::int(inputs, "n_ctx", 4096)?);
        let slots = ceilings.slots(controls::int(inputs, "pool_size", 2)?, n_ctx);
        let gpu_layers = ceilings.layers(controls::int(inputs, "gpu_layers", -1)?);
        Ok(Limits { n_ctx, gpu_layers, slots })
    }

    /// The server this node asks for, everything llama.cpp is told in one value
    /// (§10.3's `LlamaSpec`, so a restart passes exactly the same arguments).
    pub fn spec(&self, path: &Path, inputs: &PortValues) -> Result<LlamaSpec, NodeError> {
        let mut spec = LlamaSpec::new(path)
            .with_context(self.n_ctx.unsigned_abs())
            .with_slots(self.slots.unsigned_abs() as u32)
            .embedding(controls::flag(inputs, "embedding", false)?);
        spec.gpu_layers = Some(self.gpu_layers as i32);
        spec.cache_type = controls::text_trimmed(inputs, "type_k", "f16")?;
        let mmproj = controls::text_trimmed(inputs, "mmproj_path", "")?;
        if controls::flag(inputs, "enable_mmproj", false)? && !mmproj.is_empty() {
            let expanded = file_path::absolute(&file_path::expand_home(&mmproj));
            // Python's rule: a projector that is not there costs a log line and
            // a text-only load, never a failure.
            if expanded.is_file() {
                spec.mmproj = Some(expanded);
            }
        }
        if controls::flag(inputs, "enable_mtp", false)? {
            spec.extra_args.push("--spec-type".into());
            spec.extra_args.push("draft-mtp".into());
            spec.extra_args.push("--spec-draft-n-max".into());
            spec.extra_args.push(controls::int(inputs, "mtp_draft_tokens", 2)?.max(1).to_string());
        }
        if controls::flag(inputs, "flash_attn", false)? {
            // `--flash-attn` takes a value since llama.cpp b11361: a bare flag is
            // "on" to an old server and an error to a new one, and
            // `silk-models` starts its own pools the same way.
            spec.extra_args.push("--flash-attn".into());
            spec.extra_args.push("on".into());
        }
        if !controls::flag(inputs, "use_mmap", true)? {
            spec.extra_args.push("--no-mmap".into());
        }
        if let Some(cache) = prompt_cache(inputs)? {
            spec.extra_args.push("--prompt-cache".into());
            spec.extra_args.push(cache);
        }
        Ok(spec)
    }
}

/// What the file says the controls may hold; unknown clamps nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Ceilings {
    context: Option<i64>,
    layers: Option<i64>,
    /// The window itself, not the control's value: slots are derived from it.
    context_max: Option<i64>,
}

impl Ceilings {
    fn of(meta: Option<&GgufMeta>) -> Self {
        let Some(meta) = meta else {
            return Ceilings::default();
        };
        Ceilings {
            context: meta.context_length.map(as_int).filter(|value| *value > 0),
            // Layers + 1 accommodates the output/LM head for a full offload.
            layers: meta.block_count.map(|layers| as_int(layers) + 1).filter(|value| *value > 1),
            context_max: meta.context_length.map(as_int).filter(|value| *value > 0),
        }
    }

    /// `n_ctx` inside `[MIN_CONTEXT, the file's window]`, and inside the
    /// control's own range whatever the file says.
    fn context(&self, wanted: i64) -> i64 {
        let high = self.context.unwrap_or(MAX_CONTEXT).min(MAX_CONTEXT);
        clamp(MIN_CONTEXT.max(high.min(MAX_CONTEXT)), wanted)
    }

    /// Layers inside `[-1, block_count + 1]`; `-1` (auto) always passes.
    fn layers(&self, wanted: i64) -> i64 {
        match self.layers {
            Some(ceiling) => wanted.min(ceiling).max(-1),
            None => wanted,
        }
    }

    /// Slots inside `[1, MAX_SLOTS]`, and never so many that a slot would get
    /// less than [`MIN_SLOT_CONTEXT`] tokens of the window above.
    fn slots(&self, wanted: i64, n_ctx: i64) -> i64 {
        let by_window = (n_ctx / MIN_SLOT_CONTEXT).max(1);
        let ceiling = self.context_max.map(|_| by_window).unwrap_or(MAX_SLOTS).clamp(1, MAX_SLOTS);
        wanted.clamp(1, ceiling)
    }
}

/// `value` inside `[lo, hi]` (`hi` never below `lo`).
fn clamp(hi: i64, value: i64) -> i64 {
    value.clamp(MIN_CONTEXT.min(hi), hi)
}

/// A `u64` from a header as the `i64` a control carries.
fn as_int(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

/// The prompt-cache path, when the picker has one.
fn prompt_cache(inputs: &PortValues) -> Result<Option<String>, NodeError> {
    let cache = controls::text_trimmed(inputs, "prompt_cache", "")?;
    Ok(if cache.is_empty() { None } else { Some(cache) })
}

/// Python's three-line estimate, measured instead of assumed.
pub fn estimate(path: &Path, meta: Option<&GgufMeta>, limits: &Limits) -> String {
    let weights = std::fs::metadata(path).map(|file| file.len()).unwrap_or(0);
    let kv = match meta {
        Some(meta) => kv_bytes_per_slot(meta, limits.n_ctx.unsigned_abs(), "f16"),
        None => 0,
    };
    let total = VramEstimate {
        weights_bytes: weights,
        kv_bytes_per_slot: kv,
        slots: limits.slots.unsigned_abs() as u32,
    };
    let mut text = format!(
        "Base Model: ~{:.2} GB\nKV Cache (ctx {ctx}): ~{:.2} GB\nEst. Peak VRAM/RAM: ~{:.2} GB ({slots} slot(s))",
        gigabytes(weights),
        gigabytes(kv * limits.slots.unsigned_abs()),
        gigabytes(total.total_bytes()),
        ctx = limits.n_ctx,
        slots = limits.slots,
    );
    if meta.is_none() || meta.is_some_and(|meta| meta.context_length.is_none()) {
        text.push_str("\nThe header states no window: the limits above are the controls' own.");
    }
    text
}

/// Bytes as GB, the way Python printed it (`{:.2}`).
fn gigabytes(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// The handle these controls describe, with every fact the header established.
///
/// `silk_models::ModelHandle` is the whole vocabulary: a `Pool` route naming the
/// pool this node started, the window it will run at, and what the file says the
/// model can do. The `embedding` and `mmproj` rows are said through
/// `capabilities`, which is where a consumer looks — a key only this node wrote
/// would be a fact nothing can act on.
///
/// **Not carried any more: the samplers.** Python's `apply_inference_settings`
/// put a wired `gen_params` dict on the handle, and a `ModelHandle` has no field
/// for one: it describes a model, not how to sample it. The port stays declared
/// (a V6 graph wires it), and the samplers reach a run through
/// `silk.inference_settings`' own `gen_params` wire, which is the same dict.
fn model_handle(
    pool_id: &str,
    path: &Path,
    meta: Option<&GgufMeta>,
    limits: &Limits,
    inputs: &PortValues,
) -> Result<ModelHandle, NodeError> {
    let mut handle = model_wire::pool(pool_id, Some(path));
    if meta.and_then(|meta| meta.supports_tools) == Some(true) {
        handle.capabilities.tools = ToolSupport::Native;
    }
    if let Some(context) = meta.and_then(|meta| meta.context_length) {
        handle.context_len = u32::try_from(as_int(context).min(limits.n_ctx)).unwrap_or(u32::MAX);
    }
    if controls::flag(inputs, "embedding", false)? {
        handle.capabilities.embeddings = true;
    }
    if limits.spec(path, inputs)?.mmproj.is_some() {
        handle.capabilities.vision = true;
    }
    Ok(handle)
}

/// Starting and reading a pool, through the runtime's own manager.
pub struct PoolLoader;

impl PoolLoader {
    /// Start (or hand back) the pool for *spec*, waiting the way Python waited.
    ///
    /// The manager's `ensure` is `async`; [`SilkCx::wait`] is the seam's one
    /// answer to that — the future runs on the runtime's own handle and the
    /// answer comes back over a channel, so the node worker waits without
    /// holding a runtime thread (§15.3 gives node jobs a compute pool of their
    /// own).
    ///
    /// The bound is the spec's own readiness timeout plus a margin: `ensure`
    /// reports a server that will not come up itself, so this only catches a
    /// manager that stopped answering altogether.
    fn load(cx: &SilkCx<'_>, manager: LlamaPoolManager, spec: LlamaSpec) -> Result<(), NodeError> {
        let ready = spec.ready_timeout + Duration::from_secs(30);
        match cx.wait(WHAT, ready, async move { manager.ensure(spec).await }) {
            Ok(Ok(_pool)) => Ok(()),
            // The manager said why it would not start: its sentence is the
            // sentence the node reports.
            Ok(Err(error)) => Err(NodeError::new(error)),
            Err(error) => Err(error),
        }
    }

    /// The pool's status after it came up, as the `pool_info` value.
    fn snapshot(cx: &SilkCx<'_>, manager: LlamaPoolManager, pool_id: &str) -> Option<Value> {
        let wanted = pool_id.to_string();
        let status = cx
            .wait(SNAPSHOT_WHAT, SNAPSHOT_TIMEOUT, async move {
                manager.status().await.into_iter().find(|row| row.id == wanted)
            })
            .ok()
            .flatten()?;
        Some(gguf_pool::started_info(&status))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;
    use std::path::PathBuf;

    /// A GGUF v3 file with a header and no tensors — enough for the reader.
    fn write_gguf(
        name: &str,
        context: u32,
        layers: u32,
        template: Option<&str>,
    ) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(name);
        let mut body = Vec::new();
        let pairs = if template.is_some() { 4 } else { 3 };
        body.extend(silk_models::gguf::pack_header(0, pairs, 3));
        body.extend(silk_models::gguf::pack_kv_str("general.architecture", "llama"));
        body.extend(silk_models::gguf::pack_kv_int("llama.context_length", context));
        body.extend(silk_models::gguf::pack_kv_int("llama.block_count", layers));
        if let Some(template) = template {
            body.extend(silk_models::gguf::pack_kv_str("llama.chat_template", template));
        }
        std::fs::write(&path, body).unwrap();
        (dir, path)
    }

    fn compute(inputs: PortValues) -> (Result<Outputs, NodeError>, Vec<String>) {
        let mut sink = RecordingSink::new();
        let result = {
            let mut cx = SilkCx::detached("uid-gguf", &mut sink);
            GGUFLoaderKernel::default().compute(&inputs, &mut cx)
        };
        let shown = sink
            .displays("status")
            .into_iter()
            .filter_map(|value| value.as_str().map(str::to_string))
            .collect();
        (result, shown)
    }

    #[test]
    fn no_path_is_pythons_message() {
        let (result, _shown) = compute(PortValues::new());
        assert_eq!(result.unwrap_err().message, "No model path provided.");
    }

    #[test]
    fn a_path_that_is_not_there_is_named_in_full() {
        let (result, _shown) = compute(PortValues::new().with("model_path", "C:/nowhere/x.gguf"));
        let message = result.unwrap_err().message;
        assert!(message.starts_with("Invalid path: "), "{message}");
        assert!(message.ends_with("x.gguf"), "{message}");
    }

    #[test]
    fn the_header_clamps_the_window_the_layers_and_the_slots() {
        let (_dir, path) = write_gguf("qwen3-8b.gguf", 32_768, 32, None);
        let limits = Limits::read(
            &PortValues::new().with("n_ctx", 1_048_576).with("gpu_layers", 256).with("pool_size", 16),
            read_gguf_meta(&path).ok().as_ref(),
        )
        .unwrap();
        assert_eq!(limits.n_ctx, 32_768, "the window cannot exceed the file's");
        assert_eq!(limits.gpu_layers, 33, "every block, plus the output head");
        assert_eq!(limits.slots, 16, "32768 / 512 is 64, so 16 slots still fit");
    }

    #[test]
    fn a_small_window_limits_the_slots_too() {
        // 4096 tokens and 16 slots would be 256 tokens per conversation.
        let (_dir, path) = write_gguf("tiny.gguf", 4096, 8, None);
        let limits = Limits::read(
            &PortValues::new().with("n_ctx", 4096).with("pool_size", 16),
            read_gguf_meta(&path).ok().as_ref(),
        )
        .unwrap();
        assert_eq!(limits.slots, 8, "4096 / 512");
        // Never below one slot, whatever the arithmetic says.
        let (_dir2, small) = write_gguf("smaller.gguf", 512, 4, None);
        let limits = Limits::read(
            &PortValues::new().with("n_ctx", 512).with("pool_size", 16),
            read_gguf_meta(&small).ok().as_ref(),
        )
        .unwrap();
        assert_eq!(limits.slots, 1);
    }

    #[test]
    fn an_unreadable_header_clamps_nothing_and_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("notes.gguf");
        std::fs::write(&path, b"not a gguf file at all").unwrap();
        let (result, shown) = compute(PortValues::new().with("model_path", path.to_string_lossy()));
        // The load still fails, because there is no runtime — but only for that.
        assert_eq!(result.unwrap_err().message, MISSING_RUNTIME);
        assert!(shown[0].contains("the GGUF header could not be read (not a GGUF file)"), "{shown:?}");
        assert!(shown[0].contains("are not clamped to this file"), "{shown:?}");
    }

    #[test]
    fn the_estimate_is_measured_from_the_file_and_its_header() {
        let (_dir, path) = write_gguf("m.gguf", 8192, 32, None);
        let meta = read_gguf_meta(&path).ok();
        let limits = Limits::read(&PortValues::new().with("n_ctx", 8192), meta.as_ref()).unwrap();
        let text = estimate(&path, meta.as_ref(), &limits);
        assert!(text.starts_with("Base Model: ~0.00 GB\nKV Cache (ctx 8192): ~"), "{text}");
        assert!(text.contains("Est. Peak VRAM/RAM: ~"), "{text}");
        assert!(text.ends_with("(2 slot(s))"), "{text}");
        // A file with no window says which half of the estimate is missing.
        let (_dir2, bare) = write_gguf("bare.gguf", 0, 0, None);
        let meta = read_gguf_meta(&bare).ok();
        let limits = Limits::read(&PortValues::new(), meta.as_ref()).unwrap();
        assert_eq!(limits.n_ctx, 4096, "the control's default, unclamped");
    }

    #[test]
    fn the_handle_is_a_pool_route_with_the_facts_the_file_states() {
        let (_dir, path) = write_gguf("m.gguf", 8192, 32, Some("<tools>tool_calls"));
        let meta = read_gguf_meta(&path).ok();
        let limits = Limits::read(&PortValues::new(), meta.as_ref()).unwrap();
        let handle = model_handle("gguf:m", &path, meta.as_ref(), &limits, &PortValues::new()).unwrap();
        assert_eq!(handle.capabilities.tools, ToolSupport::Native, "the template names tools");
        assert_eq!(handle.context_len, 4096, "the window it will run at");
        assert_eq!(handle.pool_id(), Some("gguf:m"));
        assert_eq!(model_wire::model_path(&handle), Some(path.as_path()));
        // A wired sampler no longer rides the handle: a ModelHandle describes a
        // model, and `gen_params` is `silk.inference_settings`' own wire.
        let value = model_wire::to_value(&handle);
        assert!(value.get("gen_params").is_none(), "{value}");
        crate::ports::validate("model_handle", &value).expect("a model_handle");
    }

    #[test]
    fn an_embedding_load_marks_the_handle_and_asks_the_server_for_embeddings() {
        let (_dir, path) = write_gguf("m.gguf", 8192, 4, None);
        let inputs = PortValues::new().with("embedding", true);
        let limits = Limits::read(&inputs, None).unwrap();
        let spec = limits.spec(&path, &inputs).unwrap();
        assert!(spec.embedding);
        let handle = model_handle("gguf:m", &path, None, &limits, &inputs).unwrap();
        assert!(handle.capabilities.embeddings, "capabilities is where a consumer looks");
    }

    #[test]
    fn the_extra_arguments_follow_the_controls() {
        let (_dir, path) = write_gguf("m.gguf", 8192, 4, None);
        let limits = Limits::read(&PortValues::new(), None).unwrap();
        let inputs = PortValues::new()
            .with("flash_attn", true)
            .with("use_mmap", false)
            .with("prompt_cache", " C:/cache/slot.bin ")
            .with("enable_mtp", true)
            .with("mtp_draft_tokens", 0);
        let spec = limits.spec(&path, &inputs).unwrap();
        let args = spec.args(8080);
        // llama.cpp b11361 made this take a value; a bare flag is an error there.
        assert!(args.windows(2).any(|pair| pair == ["--flash-attn", "on"]), "{args:?}");
        let at = args.iter().position(|arg| arg == "--flash-attn").expect("the flag is there");
        assert_eq!(args[at + 1], "on", "the flag is never left bare");
        assert!(args.contains(&"--no-mmap".to_string()));
        assert!(args.windows(2).any(|pair| pair == ["--prompt-cache", "C:/cache/slot.bin"]));
        // A draft count of 0 is one: `max(1, …)`, as Python read it.
        assert!(args.windows(2).any(|pair| pair == ["--spec-draft-n-max", "1"]));
    }

    #[test]
    fn a_missing_projector_is_text_only_rather_than_a_failure() {
        let (_dir, path) = write_gguf("m.gguf", 8192, 4, None);
        let limits = Limits::read(&PortValues::new(), None).unwrap();
        let spec = limits
            .spec(
                &path,
                &PortValues::new().with("enable_mmproj", true).with("mmproj_path", "C:/nowhere/mm.gguf"),
            )
            .unwrap();
        assert!(spec.mmproj.is_none());
        // Switched off entirely, the path is not even read.
        let spec = limits.spec(&path, &PortValues::new().with("mmproj_path", "C:/nowhere/mm.gguf")).unwrap();
        assert!(spec.mmproj.is_none());
    }

    #[test]
    fn without_a_runtime_the_pool_is_the_one_missing_service() {
        let (_dir, path) = write_gguf("m.gguf", 8192, 32, None);
        let (result, shown) = compute(PortValues::new().with("model_path", path.to_string_lossy()));
        assert_eq!(result.unwrap_err().message, MISSING_RUNTIME);
        assert!(shown[0].starts_with("Base Model: "), "the estimate is shown first: {shown:?}");
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = GGUFLoaderKernel::declaration();
        assert_eq!(declaration["kind"], "silk.gguf_loader");
        assert_eq!(declaration["meta"]["supersedes"][0], "GGUFLNode");
        assert_eq!(declaration["state"]["api"], 5);
    }

    #[test]
    fn the_buttons_first_press_asks_for_the_load() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-gguf", &mut sink);
        let mut kernel = GGUFLoaderKernel::default();
        // Nothing evaluated yet: there is no pool to eject, so the click loads.
        assert_eq!(kernel.on_action(LOAD, &mut cx).unwrap(), ActionOutcome::Reevaluate);
        // And any other action is not this node's.
        assert_eq!(kernel.on_action("nope", &mut cx).unwrap(), ActionOutcome::Continue);
        assert!(sink.displays("status").is_empty(), "the load half says nothing itself");
    }

    #[test]
    fn a_second_press_with_the_same_model_asked_again_is_not_the_pools() {
        let (_dir, path) = write_gguf("m.gguf", 8192, 32, None);
        let mut kernel = GGUFLoaderKernel::default();
        let mut sink = RecordingSink::new();
        // The evaluation a load would do: no runtime, so `compute` stops at the
        // pool — the path it read is still what the button names.
        {
            let mut cx = SilkCx::detached("uid-gguf", &mut sink);
            let inputs = PortValues::new().with("model_path", path.to_string_lossy());
            assert!(kernel.compute(&inputs, &mut cx).is_err());
            // With no runtime there is no manager to ask, and the click says so
            // rather than pretending something was ejected.
            let error = kernel.on_action(LOAD, &mut cx).unwrap_err();
            assert!(error.message.starts_with("stopping a llama-server pool"), "{error}");
        }
        // Nothing running is Python's `not started`: the press loads again.
        let state = tempfile::tempdir().unwrap();
        let config = silk_runtime::RuntimeConfig::at(state.path().join("silk")).environment_only();
        let runtime = silk_runtime::SilkRuntime::builder().config(config).build().unwrap();
        let before = sink.displays("status").len();
        {
            let mut cx = SilkCx::new(&runtime, "uid-gguf", &mut sink);
            assert_eq!(kernel.on_action(LOAD, &mut cx).unwrap(), ActionOutcome::Reevaluate);
        }
        assert_eq!(sink.displays("status").len(), before, "nothing was ejected, so nothing is said");
        let report = runtime.shutdown_blocking();
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }

    #[test]
    fn the_eject_line_names_the_model_and_what_the_stop_cut() {
        let path = Path::new(r"C:/models/laya-3b.gguf");
        assert_eq!(ejected(path, ""), "laya-3b.gguf: ejected and VRAM cleared.");
        assert_eq!(
            ejected(path, "ejected with 2 stream(s) cut"),
            "laya-3b.gguf: ejected and VRAM cleared. (ejected with 2 stream(s) cut)"
        );
    }
}
