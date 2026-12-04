// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.classifier_loader` (§15.1 row 30): `ClassifierLoaderNode`, form **D**.
//!
//! A Laya-style decision `.gguf` that answers typed questions
//! (`choice`/`score`/`noul`) on `/v1/systemone`, for a Classifier or an Ensemble
//! node. Python's node owned a `LazyGGUFPool` whose server it smoke-tested with
//! one real decision before handing it out; here the handle names the pool by id
//! and the runtime starts it when a question first needs it (§5.1,
//! [`super::gguf_pool`]).
//!
//! The handle is Python's three keys plus what a pool needs:
//!
//! | key | what it is |
//! |---|---|
//! | `backend` | `systemone` — the decision endpoint it speaks |
//! | `role` | `decision` — it answers questions, it never chats |
//! | `pool` | the pool id, `gguf:<stem>` |
//! | `model_path`, `settings` | the file and the rows a run rebuilds the pool from |
//!
//! `pool_info` is the same not-yet-started snapshot the other two loaders
//! report. The smoke decision Python asked (`"Is any text present?"`) belongs to
//! whoever starts the server: there is no server here to ask, and asking one
//! would start it (§5.1's rule that a wiring which would be refused must never
//! launch a model server).

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::kernel::{ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::gguf_pool::{self, Settings};
use super::parse_declaration;
use crate::migrate::classifier_loader as migrate;

/// The kind's declaration (`declarations/silk.classifier_loader.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.classifier_loader.json");

/// The action control that stops this loader's pool (Python's `btn_load`).
pub const UNLOAD: &str = "btn_load";

/// The families worth naming on the status line (Python's `KNOWN_FAMILIES`).
///
/// A hint, not a constraint: any file loads the same way, and this only decides
/// whether the status line mentions a family it recognises.
pub const KNOWN_FAMILIES: &[&str] =
    &["laya", "julia", "kev", "lev", "openjev", "nimble", "clef", "pplx-decider", "tev"];

/// `silk.classifier_loader`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.classifier_loader",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["ClassifierLoaderNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.classifier_loader` kernel.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(ClassifierLoaderKernel::default())
}

/// §18's V6 migration for this kind, in `migrate::classifier_loader`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// The decision-model handle for one file.
pub fn handle(path: &Path, settings: Settings, device: &str) -> Value {
    json!({
        "backend": "systemone",
        "role": "decision",
        "pool": gguf_pool::pool_id(path),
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

/// The family a decision model's file name mentions, or `""` (Python's
/// `_guess_family`: a hint for the status line, never a check).
pub fn guess_family(file_name: &str) -> &'static str {
    let lowered = file_name.to_lowercase();
    KNOWN_FAMILIES.iter().copied().find(|family| lowered.contains(family)).unwrap_or("")
}

/// The `silk.classifier_loader` kernel.
#[derive(Debug, Default)]
pub struct ClassifierLoaderKernel {
    /// The model the last evaluation read, if any: what the Unload button stops.
    last: Option<PathBuf>,
}

impl SilkKernel for ClassifierLoaderKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let path: PathBuf = gguf_pool::model_file(inputs)?;
        self.last = Some(path.clone());
        let device = gguf_pool::device(&inputs.text("device")?);
        let settings = Settings::with_batch(inputs);
        let family = guess_family(&super::file_path::file_name(&path));
        let mut status =
            gguf_pool::status(&path, device, "loads when a Classifier or Ensemble first asks it.");
        if !family.is_empty() {
            // Python's estimating line opened with the family it recognised.
            status = format!("Family: {family} · {status}");
        }
        cx.display("status", json!(status));
        Ok(Outputs::new()
            .with("model_obj", handle(&path, settings, device))
            .with("pool_info", gguf_pool::lazy_pool_info(&path)))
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
                "Unloaded {}; it starts again when a Classifier or Ensemble asks it.",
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

    fn model(name: &str) -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join(name), b"gguf").unwrap();
        root
    }

    fn compute(inputs: PortValues) -> (Outputs, String) {
        let mut sink = RecordingSink::new();
        let outputs = {
            let mut cx = SilkCx::detached("uid-classifier", &mut sink);
            ClassifierLoaderKernel::default().compute(&inputs, &mut cx).expect("an existing model file")
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (outputs, status)
    }

    #[test]
    fn the_handle_says_what_it_answers_and_which_pool() {
        let root = model("laya-3b.gguf");
        let path = root.path().join("laya-3b.gguf");
        let (outputs, status) = compute(PortValues::new().with("model_path", path.display().to_string()));
        let handle = outputs.get("model_obj").expect("model_obj");
        assert_eq!(handle["backend"], "systemone");
        assert_eq!(handle["role"], "decision");
        assert_eq!(handle["pool"], "gguf:laya-3b");
        assert_eq!(handle["settings"]["n_batch"], 512);
        ports::validate("classifier_model", handle).expect("the handle is a classifier_model");
        assert_eq!(
            status,
            "Family: laya · laya-3b.gguf on CPU: loads when a Classifier or Ensemble first asks it."
        );
    }

    #[test]
    fn a_file_belonging_to_no_known_family_says_nothing_about_one() {
        let root = model("some-decision-model.gguf");
        let path = root.path().join("some-decision-model.gguf");
        let (_outputs, status) = compute(PortValues::new().with("model_path", path.display().to_string()));
        assert_eq!(
            status,
            "some-decision-model.gguf on CPU: loads when a Classifier or Ensemble first asks it."
        );
        assert_eq!(guess_family("GLiClass-V4-edge.gguf"), "", "case-insensitive, and unknown");
        assert_eq!(guess_family("NIMBLE-decider.gguf"), "nimble");
    }

    #[test]
    fn the_pool_info_is_the_not_started_snapshot() {
        let root = model("laya-3b.gguf");
        let path = root.path().join("laya-3b.gguf");
        let (outputs, _status) = compute(PortValues::new().with("model_path", path.display().to_string()));
        assert_eq!(outputs.get("pool_info").unwrap()["started"], false);
        ports::validate("pool_info", outputs.get("pool_info").unwrap()).expect("pool_info is a map");
    }

    #[test]
    fn no_model_path_is_the_python_error() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-classifier", &mut sink);
        let error = ClassifierLoaderKernel::default().compute(&PortValues::new(), &mut cx).unwrap_err();
        assert_eq!(error.message, "No model path provided.");
    }

    /// Python's Unload: the pool the last evaluation named is stopped, and the
    /// node hands its handle out again.
    #[test]
    fn the_unload_button_stops_the_pool_the_last_evaluation_named() {
        let root = model("laya-3b.gguf");
        let path = root.path().join("laya-3b.gguf");
        let mut kernel = ClassifierLoaderKernel::default();
        let mut sink = RecordingSink::new();
        {
            let mut cx = SilkCx::detached("uid-classifier", &mut sink);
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
            let mut cx = SilkCx::new(&runtime, "uid-classifier", &mut sink);
            assert_eq!(kernel.on_action(UNLOAD, &mut cx).unwrap(), ActionOutcome::Reevaluate);
        }
        assert_eq!(sink.displays("status").len(), before, "nothing was stopped, so nothing is said");
        let report = runtime.shutdown_blocking();
        assert!(report.unfinished().is_empty(), "{}", report.describe());
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = ClassifierLoaderKernel::declaration();
        assert_eq!(declaration["kind"], "silk.classifier_loader");
        assert_eq!(declaration["meta"]["supersedes"][0], "ClassifierLoaderNode");
        assert_eq!(declaration["state"]["api"], 3);
    }
}
