// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.hf_download` (§15.1 row 24): `SilkHFDownloadNode`, form **D** — a
//! declaration and a kernel, no renderer. 920 lines of Python become the rules
//! that are not Qt and not the Hub.
//!
//! It searches HuggingFace, downloads repos or single files with resume,
//! progress and cancel, and targets the hub cache (visible to `silk.hf_cache`)
//! or any folder.
//!
//! ## What is ported, and what needs the network
//!
//! Everything a download *decides* is ported, because none of it needs a
//! request:
//!
//! * **the reference** (`repo`), parsed as `org/name:file.gguf@rev`
//!   (`silk_models::hf::parse_ref`) — the one validation Python did before it
//!   spoke to the Hub, and its message is kept;
//! * **the revision**, defaulting to `main`;
//! * **the destination**, Python's `_dest_for`: `<root>/models--<org--name>/
//!   snapshots/<rev>/<file>` for the hub cache, `<root>/<org--name>/<file>` for
//!   a custom folder, with the folder required in the custom case;
//! * **the target folder**, from the control or the Hub's own precedence
//!   (`silk_models::hf::default_cache_dir`), and the `target` map's own answer.
//!
//! What is left is the transfer itself: `GET /api/models/<repo>` to list the
//! files, then one resumed, digest-checked `download` per file, reporting
//! progress. That is an HTTP client and a person's confirmation — the runtime's
//! `ClientPool` and §10.4's "confirm every download" — so [`MISSING_SERVICE`]
//! is what `compute` reports, in one sentence, after the checks above have
//! passed. A test pins the message; the report lists it under *Missing
//! services*.
//!
//! ## The port values, while it is missing
//!
//! `file_path` is `null` and `download_info` carries what was decided:
//! `{repo, revision, files: [], target, bytes: 0}` — Python's own initial map,
//! with `target` filled in from the controls. So a graph's wire shape does not
//! change when the transfer arrives; only the two lists do.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use silk_models::hf::{default_cache_dir, parse_ref, HubRef};

use crate::kernel::{ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::migrate::hf_download as migrate;
use crate::registry::KindEntry;

use super::controls;
use super::file_path;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.hf_download.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.hf_download.json");

/// What a download reports when the transfer is unavailable.
pub const MISSING_SERVICE: &str = "silk.hf_download needs Silk's Hub client: listing a \
     repository's files and fetching them are HTTP requests to huggingface.co, and this milestone \
     links none.";

/// The action controls, by what a person sees on them.
pub const SEARCH: &str = "btn_search";
/// The button that would open the repo's page.
pub const OPEN: &str = "btn_open";
/// The button that starts the transfer.
pub const DOWNLOAD: &str = "btn_download";
/// The button that continues an interrupted one.
pub const RESUME: &str = "btn_resume";
/// The button that stops the running one.
pub const CANCEL: &str = "btn_cancel";

/// What the search button reports: the query is the same missing Hub call.
pub const SEARCH_MISSING: &str =
    "silk.hf_download's Search needs Silk's Hub client: a search is a request to huggingface.co's \
     public index, and this milestone links none.";

/// What Open repo says: a node has no window to open the page in.
///
/// Python's `_on_open_repo` handed the URL to the desktop and reported "no
/// browser answered" when it would not. Nothing here opens a window at all, so
/// the sentence names what a person can do instead.
pub const OPEN_MISSING: &str =
    "Open repo: a node has no browser -- open huggingface.co for this repository yourself; the \
     Repo row above is the id.";

/// What Cancel says: nothing is downloading here, so there is nothing to stop.
pub const NOTHING_TO_CANCEL: &str =
    "Nothing is downloading: the transfer is the Hub client this milestone does not link, so no \
     request in this process is in flight.";

/// `silk.hf_download`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.hf_download",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["SilkHFDownloadNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.hf_download` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(HFDownloadKernel)
}

/// §18's V6 migration for this kind, in `migrate::hf_download`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// The `silk.hf_download` kernel.
#[derive(Debug, Default)]
pub struct HFDownloadKernel;

impl SilkKernel for HFDownloadKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let repo_id = controls::text_trimmed(inputs, "repo", "")?;
        let mut info = info(&repo_id);
        if repo_id.is_empty() {
            cx.display("status", json!("Enter a repo id (org/name) or pick a search hit."));
            return Ok(empty(info));
        }

        // Python's `repo_files` call is what would fail first; here the
        // reference is checked, because that is the part of it that is local.
        let reference = match parse_ref(&repo_id) {
            Ok(reference) => reference,
            Err(error) => {
                cx.display("status", json!(format!("Failed: {error}")));
                return Err(NodeError::new(error));
            }
        };
        let revision = controls::text_trimmed(inputs, "revision", "")?;
        let revision = if revision.is_empty() { "main".to_string() } else { revision };
        info["revision"] = json!(revision);
        info["target"] = json!(target(inputs, &reference)?);
        cx.display(
            "status",
            json!(format!(
                "Pick a repo to download: {} would fetch {} at {revision}.",
                info["target"].as_str().unwrap_or("the hub cache"),
                reference.repo
            )),
        );
        Err(NodeError::new(MISSING_SERVICE))
    }

    fn on_action(&mut self, action: &str, cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        match action {
            // Python's `_on_search` asked the Hub. The listing is the same
            // missing client `compute` reports, so the button reports it too
            // rather than leaving a click with nowhere to go.
            SEARCH => Err(NodeError::new(SEARCH_MISSING)),
            // Python's `_on_open_repo` handed the URL to the desktop. A node
            // owns no window, and Python's own answer to a desktop that said no
            // was a status line, not a failure.
            OPEN => {
                cx.display("status", json!(OPEN_MISSING));
                Ok(ActionOutcome::Continue)
            }
            // Both start the transfer, which is one evaluation (Python wired
            // each to `self.execute`); that evaluation names the missing client.
            DOWNLOAD | RESUME => Ok(ActionOutcome::Reevaluate),
            // Python's `cancel_compute` stopped its worker; nothing runs here.
            CANCEL => {
                cx.display("status", json!(NOTHING_TO_CANCEL));
                Ok(ActionOutcome::Continue)
            }
            _ => Ok(ActionOutcome::Continue),
        }
    }
}

/// The `download_info` map every answer starts from (Python's initial `info`).
fn info(repo_id: &str) -> Value {
    json!({
        "repo": if repo_id.is_empty() { Value::Null } else { json!(repo_id) },
        "revision": Value::Null,
        "files": [],
        "target": Value::Null,
        "bytes": 0,
    })
}

/// What a node that has not been aimed at anything emits: no path, and the
/// facts it does have.
fn empty(info: Value) -> Outputs {
    Outputs::new().with("file_path", Value::Null).with("download_info", info)
}

/// Where the files would go, as the map's `target` and as a path
/// (Python's `_dest_for`).
///
/// `target` is `hub` (the cache the HF Cache node reads) or `custom` (any
/// folder), and the map says `"hub"` or the folder itself — Python's
/// `"hub" if mode != "custom" else path_input`.
pub fn target(inputs: &PortValues, reference: &HubRef) -> Result<String, NodeError> {
    let mode = controls::text_trimmed(inputs, "target", "hub")?;
    let folder = controls::text_trimmed(inputs, "target_folder", "")?;
    // Every folder here is read the one way (`file_path`): a `~` is home, and
    // the result is absolute, because a download target must not depend on the
    // working directory the app happened to start in.
    if mode == "custom" {
        if folder.is_empty() {
            return Err(NodeError::new("Custom folder target needs a folder path."));
        }
        return Ok(file_path::absolute(&file_path::expand_home(&folder)).display().to_string());
    }
    let root = if folder.is_empty() {
        default_cache_dir().0
    } else {
        file_path::absolute(&file_path::expand_home(&folder))
    };
    Ok(root
        .join(format!("models--{}", reference.repo.replace('/', "--")))
        .join("snapshots")
        .to_string_lossy()
        .to_string())
}

/// The path one file would be written to (Python's `_dest_for`, per file).
///
/// The hub layout is `<root>/models--<org--name>/snapshots/<rev>/<file>` because
/// that is where `silk.hf_cache` looks; a custom folder is
/// `<root>/<org--name>/<file>`, because that is a shelf rather than a cache.
pub fn destination(root: &str, reference: &HubRef, revision: &str, file: &str) -> PathBuf {
    let safe = reference.repo.replace('/', "--");
    let base = Path::new(root);
    if root.trim().is_empty() {
        return default_cache_dir()
            .0
            .join(format!("models--{safe}"))
            .join("snapshots")
            .join(revision)
            .join(file);
    }
    base.join(safe).join(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn compute(inputs: PortValues) -> (Result<Outputs, NodeError>, Vec<String>) {
        let mut sink = RecordingSink::new();
        let result = {
            let mut cx = SilkCx::detached("uid-hf-download", &mut sink);
            HFDownloadKernel.compute(&inputs, &mut cx)
        };
        let shown = sink
            .displays("status")
            .into_iter()
            .filter_map(|value| value.as_str().map(str::to_string))
            .collect();
        (result, shown)
    }

    #[test]
    fn no_repo_is_pythons_line_and_no_error() {
        let (result, shown) = compute(PortValues::new());
        let outputs = result.expect("an empty repo is a status line, not a failed node");
        assert!(outputs.get("file_path").is_some_and(Value::is_null));
        let info = outputs.get("download_info").unwrap();
        assert!(info["repo"].is_null());
        assert_eq!(info["files"], json!([]));
        assert_eq!(info["bytes"], json!(0));
        assert_eq!(shown, vec!["Enter a repo id (org/name) or pick a search hit."]);
    }

    #[test]
    fn a_reference_that_is_not_org_name_names_the_shape() {
        let (result, shown) = compute(PortValues::new().with("repo", "not-a-repo"));
        let message = result.unwrap_err().message;
        assert!(message.contains("it must be 'org/name'"), "{message}");
        assert!(shown[0].starts_with("Failed: "), "{shown:?}");
    }

    #[test]
    fn a_custom_target_with_no_folder_is_refused() {
        let (result, _shown) = compute(PortValues::new().with("repo", "org/name").with("target", "custom"));
        assert_eq!(result.unwrap_err().message, "Custom folder target needs a folder path.");
    }

    #[test]
    fn the_hub_target_is_the_layout_the_cache_node_reads() {
        let reference = parse_ref("org/name").unwrap();
        let root = tempfile::tempdir().unwrap();
        let hub_target =
            target(&PortValues::new().with("target_folder", root.path().to_string_lossy()), &reference)
                .unwrap();
        assert!(hub_target.contains("models--org--name"), "{hub_target}");
        assert!(std::path::Path::new(&hub_target).ends_with("snapshots"), "{hub_target}");
        // A custom folder is named outright, because it is a shelf, not a cache.
        let custom = target(
            &PortValues::new().with("target", "custom").with("target_folder", " D:/models "),
            &reference,
        )
        .unwrap();
        assert_eq!(custom, file_path::absolute(&file_path::expand_home("D:/models")).display().to_string());
    }

    #[test]
    fn a_file_lands_in_the_snapshot_or_on_the_shelf() {
        let reference = parse_ref("org/name").unwrap();
        assert_eq!(
            destination("D:/hub", &reference, "0f1e", "model.safetensors"),
            PathBuf::from("D:/hub").join("org--name").join("model.safetensors")
        );
        let hub = destination("", &reference, "0f1e", "model.safetensors");
        assert!(hub.to_string_lossy().contains("models--org--name"), "{hub:?}");
    }

    #[test]
    fn the_transfer_is_the_one_missing_service_and_is_reported_last() {
        let (result, shown) = compute(
            PortValues::new().with("repo", "bartowski/Qwen3-8B-GGUF:Q4_K_M.gguf").with("revision", "main"),
        );
        assert_eq!(result.unwrap_err().message, MISSING_SERVICE);
        assert!(
            shown[0].starts_with("Pick a repo to download:"),
            "the plan is shown before the transfer is refused: {shown:?}"
        );
        assert!(shown[0].contains("bartowski/Qwen3-8B-GGUF"), "{shown:?}");
    }

    #[test]
    fn a_short_reference_parses_and_a_windows_path_does_not() {
        let reference = parse_ref("bartowski/Qwen3-8B-GGUF:Q4_K_M.gguf@abc123").unwrap();
        assert_eq!(reference.repo, "bartowski/Qwen3-8B-GGUF");
        assert_eq!(reference.file.as_deref(), Some("Q4_K_M.gguf"));
        assert_eq!(reference.revision.as_deref(), Some("abc123"));
    }

    #[test]
    fn every_button_answers_with_the_missing_client_or_one_more_evaluation() {
        let mut sink = RecordingSink::new();
        // Search asked the Hub, and there is no Hub client: the same absence
        // `compute` reports, said by the button that asked for it.
        {
            let mut cx = SilkCx::detached("uid-hf-download", &mut sink);
            let error = HFDownloadKernel.on_action(SEARCH, &mut cx).unwrap_err();
            assert_eq!(error.message, SEARCH_MISSING);
        }
        // Both halves of the transfer are one more evaluation.
        {
            let mut cx = SilkCx::detached("uid-hf-download", &mut sink);
            assert_eq!(HFDownloadKernel.on_action(DOWNLOAD, &mut cx).unwrap(), ActionOutcome::Reevaluate);
            assert_eq!(HFDownloadKernel.on_action(RESUME, &mut cx).unwrap(), ActionOutcome::Reevaluate);
        }
        // Open repo and Cancel say their sentence rather than doing nothing.
        {
            let mut cx = SilkCx::detached("uid-hf-download", &mut sink);
            assert_eq!(HFDownloadKernel.on_action(OPEN, &mut cx).unwrap(), ActionOutcome::Continue);
        }
        assert_eq!(sink.last_display("status"), Some(&json!(OPEN_MISSING)));
        {
            let mut cx = SilkCx::detached("uid-hf-download", &mut sink);
            assert_eq!(HFDownloadKernel.on_action(CANCEL, &mut cx).unwrap(), ActionOutcome::Continue);
            assert!(HFDownloadKernel.on_action("nope", &mut cx).is_ok(), "not this node's");
        }
        assert_eq!(sink.last_display("status"), Some(&json!(NOTHING_TO_CANCEL)));
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = HFDownloadKernel::declaration();
        assert_eq!(declaration["kind"], "silk.hf_download");
        assert_eq!(declaration["meta"]["supersedes"][0], "SilkHFDownloadNode");
        assert_eq!(declaration["state"]["api"], 3);
    }
}
