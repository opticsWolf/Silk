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

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::gguf_pool::{self, Settings};
use super::parse_declaration;
use crate::migrate::classifier_loader as migrate;

/// The kind's declaration (`declarations/silk.classifier_loader.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.classifier_loader.json");

/// The status a loader shows when nothing is chosen (Python's label default).
pub const IDLE_STATUS: &str = "Select a decision model.";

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
    Box::new(ClassifierLoaderKernel)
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
pub struct ClassifierLoaderKernel;

impl SilkKernel for ClassifierLoaderKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let path: PathBuf = gguf_pool::model_file(inputs)?;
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
            ClassifierLoaderKernel.compute(&inputs, &mut cx).expect("an existing model file")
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
        let error = ClassifierLoaderKernel.compute(&PortValues::new(), &mut cx).unwrap_err();
        assert_eq!(error.message, "No model path provided.");
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = ClassifierLoaderKernel::declaration();
        assert_eq!(declaration["kind"], "silk.classifier_loader");
        assert_eq!(declaration["meta"]["supersedes"][0], "ClassifierLoaderNode");
        assert_eq!(declaration["state"]["api"], 3);
    }
}
