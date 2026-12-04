// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The declaration contract (SILK_RUST_PLAN R3): the schema copy is the bytes a
//! digest names, and every kind's declaration keeps it.

use std::path::PathBuf;

use serde_json::Value;
use sha2::{Digest, Sha256};
use silk_nodes::contract::{violations, DECLARATION_SCHEMA_PATH, DECLARATION_SCHEMA_SHA256};
use silk_nodes::{catalog, declaration};

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn repo_dir() -> PathBuf {
    crate_dir().join("../..")
}

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// The 40 declarations `export_v6.py` wrote, by class name.
fn references() -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let dir = crate_dir().join("reference/v6/declarations");
    for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "json") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        let declaration: Value =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: not JSON: {e}", path.display()));
        out.push((path.file_stem().unwrap().to_string_lossy().into_owned(), declaration));
    }
    out.sort_by(|left, right| left.0.cmp(&right.0));
    out
}

#[test]
fn the_schema_copy_is_the_bytes_the_digest_names() {
    let path = crate_dir().join(DECLARATION_SCHEMA_PATH);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(!bytes.contains(&b'\r'), "{}: CRLF line ends; check .gitattributes", path.display());
    assert_eq!(
        hex(&bytes),
        DECLARATION_SCHEMA_SHA256,
        "{} changed: re-copy it from Weave's weave-contracts and update the digest",
        path.display()
    );
    // The same file `silk-wire` vendors, so a Weave revision bumps both.
    assert_eq!(DECLARATION_SCHEMA_SHA256, silk_wire::contracts::WEAVE_DECLARATION_1_0.sha256);
    let vendored = repo_dir().join("contracts").join(silk_wire::contracts::WEAVE_DECLARATION_1_0.path);
    let theirs = std::fs::read(&vendored).unwrap_or_else(|e| panic!("{}: {e}", vendored.display()));
    assert_eq!(bytes, theirs, "the two copies of the declaration schema disagree");
}

#[test]
fn every_registered_kinds_declaration_keeps_the_contract() {
    let kinds = catalog();
    assert!(!kinds.is_empty(), "no kind is registered");
    for entry in kinds {
        let problems = violations(&entry.declaration());
        assert!(problems.is_empty(), "{}: {problems:#?}", entry.id);
    }
}

#[test]
fn every_registered_kind_declares_itself_against_the_file_it_ships() {
    for entry in catalog() {
        let path = crate_dir().join("declarations").join(format!("{}.json", entry.id));
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(text, entry.declaration, "{}: the embedded text is not {}", entry.id, path.display());
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(declaration::kind(&parsed), Some(entry.id));
        assert_eq!(parsed["format"], "weave-declaration-1");
        assert_eq!(parsed["native_kernel"], entry.id);
        assert_eq!(parsed["language"], "rust");
        assert_eq!(parsed["provider"], "native");
        assert_eq!(parsed["source"], "native");
    }
}

#[test]
fn every_written_kind_has_one_v6_reference_and_they_all_parse() {
    let references = references();
    assert_eq!(references.len(), 40, "Appendix B has 40 classes");
    for (class, declaration) in &references {
        assert_eq!(declaration["kind"], *class, "{} is another class", class);
        assert_eq!(declaration["format"], "weave-declaration-1");
    }
    for entry in catalog() {
        for class in entry.supersedes {
            assert!(
                references.iter().any(|(name, _)| name == class),
                "{}: no V6 reference for {class} (run crates/silk-nodes/export_v6.py)",
                entry.id
            );
        }
    }
}

/// V6's own export writes `"label": null`, which the schema's `label: string`
/// refuses. Reported, not asserted away: this test's job is to make the count
/// visible if Python's exporter ever changes.
#[test]
fn the_v6_references_are_shown_against_the_contract_as_they_are() {
    let mut breaking: Vec<(String, usize)> = Vec::new();
    for (class, declaration) in references() {
        let problems = violations(&declaration);
        if !problems.is_empty() {
            for problem in &problems {
                assert!(
                    problem.contains("label: null") || problem.contains("role: \"INPUT\""),
                    "{class}: a V6 reference breaks the contract in a way this test does not \
                     expect: {problem}"
                );
            }
            breaking.push((class, problems.len()));
        }
    }
    println!(
        "V6 references: {}/40 break the schema (label:null or role:INPUT), as Python's exporter \
         writes them: {breaking:?}",
        breaking.len()
    );
    assert!(!breaking.is_empty(), "if V6 stopped breaking the contract, update this test");
}

/// A deliberate difference between a kind and its V6 class, with the reason.
///
/// `(kind id, what, why)`. `what` is the check that is waived for that kind:
/// `"inputs"`, `"outputs"`, `"controls"`, `"control:<name>"` (one control's
/// fields), or `"meta.<key>"`. Every row must still be needed: a row whose check
/// would pass fails the test, so the table cannot rot.
const PARITY_EXCEPTIONS: &[(&str, &str, &str)] = &[
    (
        "silk.onnx_loader",
        "control:model_id",
        "Python repopulated the Model row from the chosen role (`_on_role_changed`); one declaration has one list, so it carries every role's models and compute still uses the role's own",
    ),
    (
        "silk.onnx_loader",
        "control:precision",
        "Python repopulated the Precision row per role (an embedder offers int8, a reranker q8); the one row lists the union and `shipped()` still refuses what a role does not have",
    ),
    (
        "silk.onnx_loader",
        "control:dim",
        "Python rebuilt the Width row from the chosen model's Matryoshka ladder (`_sync_choices`); the one row lists every ladder's steps and `opened_width()` still opens a model at a width it has",
    ),
    (
        "silk.chat_display",
        "controls",
        "V6 built the Clear button as a raw QPushButton and never registered it, so its probe could \
         not record a control; the declaration carries it as an `action`, which is what a Lace form \
         (form D, §16) can render",
    ),
    (
        "silk.hook_monitor",
        "control:btn_clear",
        "V6 registered its Clear button as a `widget` whose value was the `SyncButton`'s label \
         (`widget_data: {btn_clear: \"Clear\"}`); a form-D kind's button is an `action`, and the text \
         belongs to the declaration",
    ),
    (
        "silk.plan_viewer",
        "control:btn_refresh",
        "V6 registered its Refresh button as a `widget` (a `SyncButton`); a form-D kind's button is \
         an `action`",
    ),
    (
        "silk.task_hub",
        "control:btn_rescan",
        "V6 registered its Rescan button as a `widget` (a `SyncButton`); a form-D kind's button is \
         an `action`",
    ),
    (
        "silk.classifier_loader",
        "control:model_path",
        "V6 registered the decision model as a `widget` (a `PathPickerWidget`); the schema's own \
         `path` control is what a form-D kind renders, with the file mode and the GGUF filters the \
         picker was built with",
    ),
    (
        "silk.classifier_loader",
        "control:btn_load",
        "V6 registered its Unload button as a `widget` (a `SyncButton`); a form-D kind's button is \
         an `action`, whose text the declaration owns and whose click `on_action` answers",
    ),
    (
        "silk.converter_settings",
        "control:cache_dir",
        "V6 registered bobine's cache folder as a `widget` (a `PathHistoryPicker`); the schema's \
         own `path` control is what a form-D kind renders, with the folder mode and the \
         recent-path list the picker kept",
    ),
    (
        "silk.converter_settings",
        "control:btn_check",
        "V6 registered its Check models button as a `widget` (a `SyncButton`); a form-D kind's \
         button is an `action`, whose text the declaration owns and whose click `on_action` answers",
    ),
    (
        "silk.document_converter",
        "control:source",
        "V6 registered the document as a `widget` (a `PathHistoryPicker`); the schema's own `path` \
         control is what a form-D kind renders, with the file mode and the document filters the \
         picker was built with",
    ),
    (
        "silk.document_converter",
        "control:folder",
        "V6 registered the source folder as a `widget` (a `PathHistoryPicker`); the schema's own \
         `path` control is what a form-D kind renders, with the folder mode and the recent-path \
         list the picker kept",
    ),
    (
        "silk.document_converter",
        "control:out_dir",
        "V6 registered the output folder as a `widget` (a `PathHistoryPicker`); the schema's own \
         `path` control is what a form-D kind renders, with the folder mode and the recent-path \
         list the picker kept",
    ),
    (
        "silk.document_converter",
        "control:btn_run",
        "V6 registered its Convert button as a `widget` (a `SyncButton`); a form-D kind's button \
         is an `action`, whose text the declaration owns and whose click `on_action` answers",
    ),
    (
        "silk.document_converter",
        "control:btn_cancel",
        "V6 registered its Cancel button as a `widget` (a `SyncButton`); a form-D kind's button is \
         an `action`, whose text the declaration owns and whose click `on_action` answers",
    ),
    (
        "silk.embedder_loader",
        "control:model_path",
        "V6 registered the embedding model as a `widget` (a `PathPickerWidget`); the schema's own \
         `path` control is what a form-D kind renders, with the file mode and the GGUF filters the \
         picker was built with",
    ),
    (
        "silk.embedder_loader",
        "control:btn_load",
        "V6 registered its Unload button as a `widget` (a `SyncButton`); a form-D kind's button is \
         an `action`, whose text the declaration owns and whose click `on_action` answers",
    ),
    (
        "silk.excel_converter",
        "control:source",
        "V6 registered the workbook as a `widget` (a `PathHistoryPicker`); the schema's own `path` \
         control is what a form-D kind renders, with the file mode and the workbook filters the \
         picker was built with",
    ),
    (
        "silk.gguf_loader",
        "control:model_path",
        "V6 registered the model file as a `widget` (a `PathPickerWidget`); the schema's own \
         `path` control is what a form-D kind renders, with the file mode and the GGUF filters the \
         picker was built with",
    ),
    (
        "silk.gguf_loader",
        "control:gpu_layers_slider",
        "V6 registered the offload slider as a `widget` (a `QSlider` kept in step with the \
         `gpu_layers` spin box beside it); the schema's own `int` control is what a form-D kind \
         renders, with the slider's own 0..256 range",
    ),
    (
        "silk.gguf_loader",
        "control:n_ctx_slider",
        "V6 registered the context slider as a `widget` (a `QSlider` kept in step with the `n_ctx` \
         spin box beside it); the schema's own `int` control is what a form-D kind renders, with \
         the slider's own 512..1048576 range",
    ),
    (
        "silk.gguf_loader",
        "control:n_threads_slider",
        "V6 registered the thread slider as a `widget` (a `QSlider` whose top was this machine's \
         CPU count, kept in step with the `n_threads` spin box); the schema's own `int` control is \
         what a form-D kind renders, and it states the 1..128 range a declaration can name",
    ),
    (
        "silk.gguf_loader",
        "control:mmproj_path",
        "V6 registered the vision projector as a `widget` (a `PathPickerWidget`); the schema's own \
         `path` control is what a form-D kind renders, with the file mode and the projector \
         filters the picker was built with",
    ),
    (
        "silk.gguf_loader",
        "control:prompt_cache",
        "V6 registered the prompt cache file as a `widget` (a `PathPickerWidget` in `save_file` \
         mode); the schema's own `path` control is what a form-D kind renders, with that mode and \
         the cache-file filters",
    ),
    (
        "silk.gguf_loader",
        "control:btn_load",
        "V6 registered its Load/Eject button as a `widget` (a `SyncButton`); a form-D kind's \
         button is an `action`, whose text the declaration owns and whose click `on_action` answers",
    ),
    (
        "silk.hf_cache",
        "control:cache_path",
        "V6 registered the hub cache folder as a `widget` (a `PathHistoryPicker`); the schema's \
         own `path` control is what a form-D kind renders, with the folder mode and the \
         recent-path list the picker kept",
    ),
    (
        "silk.hf_cache",
        "control:btn_rescan",
        "V6 registered its Rescan button as a `widget` (a `SyncButton`); a form-D kind's button is \
         an `action`, whose text the declaration owns and whose click `on_action` answers",
    ),
    (
        "silk.hf_download",
        "control:results",
        "V6 registered the search hits as a `widget` (a `_SharedCombo`); the schema's own `choice` \
         control is what a form-D kind renders, and its list is the one a search returns, not one \
         a declaration can name",
    ),
    (
        "silk.hf_download",
        "control:target_folder",
        "V6 registered the download folder as a `widget` (a `PathHistoryPicker`); the schema's own \
         `path` control is what a form-D kind renders, with the folder mode and the recent-root \
         list the picker kept",
    ),
    (
        "silk.hf_download",
        "control:btn_search",
        "V6 registered its Search button as a `widget` (a `SyncButton`); a form-D kind's button is \
         an `action`, whose text the declaration owns and whose click `on_action` answers",
    ),
    (
        "silk.hf_download",
        "control:btn_open",
        "V6 registered its Open repo button as a `widget` (a `SyncButton`); a form-D kind's button \
         is an `action`, whose text the declaration owns and whose click `on_action` answers",
    ),
    (
        "silk.hf_download",
        "control:btn_download",
        "V6 registered its Download button as a `widget` (a `SyncButton`); a form-D kind's button \
         is an `action`, whose text the declaration owns and whose click `on_action` answers",
    ),
    (
        "silk.hf_download",
        "control:btn_resume",
        "V6 registered its Resume button as a `widget` (a `SyncButton`); a form-D kind's button is \
         an `action`, whose text the declaration owns and whose click `on_action` answers",
    ),
    (
        "silk.hf_download",
        "control:btn_cancel",
        "V6 registered its Cancel button as a `widget` (a `SyncButton`); a form-D kind's button is \
         an `action`, whose text the declaration owns and whose click `on_action` answers",
    ),
    (
        "silk.jats_converter",
        "control:source",
        "V6 registered the article as a `widget` (a `PathHistoryPicker`); the schema's own `path` \
         control is what a form-D kind renders, with the file mode and the JATS filters the picker \
         was built with",
    ),
    (
        "silk.jats_converter",
        "control:out_dir",
        "V6 registered the output folder as a `widget` (a `PathHistoryPicker`); the schema's own \
         `path` control is what a form-D kind renders, with the folder mode and the recent-path \
         list the picker kept",
    ),
    (
        "silk.knowledge_graph",
        "control:db_path",
        "V6 registered the graph's database as a `widget` (a `PathHistoryPicker` in `save_file` \
         mode); the schema's own `path` control is what a form-D kind renders, with that mode and \
         the knowledge-db filters",
    ),
    (
        "silk.knowledge_graph",
        "control:bundle_root",
        "V6 registered the bundle root as a `widget` (a `PathHistoryPicker`); the schema's own \
         `path` control is what a form-D kind renders, with the folder mode and the recent-path \
         list the picker kept",
    ),
    (
        "silk.model_endpoint",
        "control:context_length",
        "V6 registered the context slider as a `widget` (a `QSlider` whose top was the widest \
         window the catalogue knew); the schema's own `int` control is what a form-D kind renders, \
         with the 0..262144 range and the 1024 step it was built with",
    ),
    (
        "silk.onnx_loader",
        "control:cache_dir",
        "V6 registered embroider's cache folder as a `widget` (a `PathHistoryPicker`); the \
         schema's own `path` control is what a form-D kind renders, with the folder mode and the \
         recent-path list the picker kept",
    ),
    (
        "silk.onnx_loader",
        "control:btn_unload",
        "V6 registered its Unload button as a `widget` (a `SyncButton`); a form-D kind's button is \
         an `action`, whose text the declaration owns and whose click `on_action` answers",
    ),
    (
        "silk.opencode_go",
        "control:context_length",
        "V6 registered the context slider as a `widget` (a `QSlider` whose top was the widest \
         window the catalogue knew); the schema's own `int` control is what a form-D kind renders, \
         with the 0..262144 range and the 1024 step it was built with",
    ),
    (
        "silk.opencode_zen",
        "control:context_length",
        "V6 registered the context slider as a `widget` (a `QSlider` whose top was the widest \
         window the catalogue knew); the schema's own `int` control is what a form-D kind renders, \
         with the 0..262144 range and the 1024 step it was built with",
    ),
    (
        "silk.pool_monitor",
        "control:btn_refresh",
        "V6 registered its Refresh button as a `widget` (a `SyncButton`); a form-D kind's button \
         is an `action`, whose text the declaration owns and whose click `on_action` answers",
    ),
    (
        "silk.reranker_loader",
        "control:model_path",
        "V6 registered the reranker file as a `widget` (a `PathPickerWidget`); the schema's own \
         `path` control is what a form-D kind renders, with the file mode and the GGUF filters the \
         picker was built with",
    ),
    (
        "silk.reranker_loader",
        "control:btn_unload",
        "V6 registered its Unload button as a `widget` (a `SyncButton`); a form-D kind's button is \
         an `action`, whose text the declaration owns and whose click `on_action` answers",
    ),
    (
        "silk.worker",
        "control:description",
        "V6 registered the speciality as a `widget` (a MarkdownWidget in editor mode); the schema's \
         own `markdown` control is what a form-D kind renders",
    ),
    // M-S9a.1's wire split: a v7 port type that says more about the same value
    // than V6's `dict` / `model_handle` did. The V6 fixtures keep describing
    // what Python carried until M-S9b rewrites them, and
    // `declaration::port_violations` allows exactly these two narrowings.
    (
        "silk.chat_display",
        "inputs",
        "v7 types the event inlet `events` where V6 typed it `dict`; the value is the same run \
         event, named so a wire cannot put anything else there",
    ),
    (
        "silk.hook_monitor",
        "inputs",
        "v7 types the event inlet `events` where V6 typed it `dict`; the same run event, now a \
         type of its own",
    ),
    (
        "silk.plan_viewer",
        "inputs",
        "v7 types the event inlet `events` where V6 typed it `dict`; the node's `plan` inlet stays \
         `dict`, because a plan is data and an event is not",
    ),
    (
        "silk.task_hub",
        "inputs",
        "v7 types the event inlet `events` where V6 typed it `dict`; the same run event, now a \
         type of its own",
    ),
    (
        "silk.knowledge_graph",
        "inputs",
        "v7 splits the embedder inlet out as `embedder_model` where V6 typed it `model_handle`; a \
         chat handle on that port is what the split now refuses at the wire instead of at compute",
    ),
    (
        "silk.onnx_loader",
        "outputs",
        "the Embedding role's `model_obj` is `embedder_model` in v7, not the `model_handle` V6 \
         wrote: the other three roles keep their own types, and this one is an embedder",
    ),
    (
        "silk.embedder_loader",
        "outputs",
        "`model_obj` is `embedder_model` in v7 where V6 typed it `model_handle`; a GGUF embedding \
         model is not a chat model, and the port now says so",
    ),
    // M-S9b's form C kinds. V6 built these controls out of Weave widget classes;
    // a `weave-declaration-1` control is one of the schema's own kinds or an
    // `x-silk.<name>` extension the renderer knows, so each row here names the
    // control that replaced the widget — never a change in what the value is.
    (
        "silk.toolbox",
        "control:placeable_nodes",
        "V6's `NodeWhitelistWidget` was a checkable tree of the node classes graph authoring may \
         place; the schema's own `tree` control is that shape, and a form C kind renders it",
    ),
    (
        "silk.toolbox",
        "control:node_dev_promote_root",
        "V6's `PathHistoryPicker` is the schema's `path` control in `folder` mode, with the \
         picker's ten-entry history — the same conversion every other path picker here has",
    ),
    (
        "silk.toolbox",
        "control:hooks_config",
        "V6's `HookSelectWidget` is M-S9b's `x-silk.hooks`: the hook popover a form C kind renders, \
         over the `{names, configs}` value the widget always carried",
    ),
    (
        "silk.toolbox",
        "control:enabled_tools",
        "V6's checkable `ToolTreeWidget` is M-S9b's `x-silk.tool_tree`: the tool tree a form C kind \
         renders, over the list of ticked tool names the widget always carried",
    ),
    (
        "silk.toolbox",
        "control:tool_detail",
        "V6's `ToolDetailWidget` was a DISPLAY-role preview of the focused row; the schema's own \
         `display` control is that shape",
    ),
    (
        "silk.toolset",
        "control:preset",
        "V6's `PresetBarWidget` is M-S9b's `x-silk.preset`: the named-preset bar a form C kind \
         renders, over the preset name the value always was",
    ),
    (
        "silk.toolset",
        "control:checked_tools",
        "V6's checkable `ToolTreeWidget` is M-S9b's `x-silk.tool_tree`: the tool tree a form C kind \
         renders, over the list of ticked tool names the widget always carried",
    ),
    (
        "silk.toolset",
        "control:tool_detail",
        "V6's `ToolDetailWidget` was a DISPLAY-role preview of the focused row; the schema's own \
         `display` control is that shape",
    ),
    (
        "silk.role",
        "control:preset",
        "V6's `PresetBarWidget` is M-S9b's `x-silk.preset`: the named-preset bar a form C kind \
         renders, over the preset name the value always was",
    ),
    (
        "silk.role",
        "control:instructions",
        "V6's `MarkdownWidget` is the schema's own `markdown` control: the editor a form C kind \
         renders for the persona text, which is also this node's `instructions` inlet",
    ),
    (
        "silk.role",
        "control:hooks_config",
        "V6's `HookSelectWidget` is M-S9b's `x-silk.hooks`: the hook popover a form C kind renders, \
         over the `{names, configs}` value the widget always carried",
    ),
    (
        "silk.role",
        "control:checked_tools",
        "V6's checkable `ToolTreeWidget` is M-S9b's `x-silk.tool_tree`: the tool tree a form C kind \
         renders, over the list of ticked tool names the widget always carried",
    ),
    (
        "silk.toolchain",
        "control:executable",
        "V6's `PathHistoryPicker` is the schema's `path` control in `file` mode, with the picker's \
         ten-entry history — the same conversion every other path picker here has",
    ),
    (
        "silk.toolchain",
        "control:toolchain_entries",
        "V6's `ToolchainListWidget` is M-S9b's `x-silk.toolchains`: the checkable list of configured \
         executables a form C kind renders, over the `[{kind, executable, enabled}]` rows the widget \
         always carried",
    ),
    (
        "silk.model",
        "control:model",
        "V6's model dropdown (and the window slider beside it) is M-S9b's `x-silk.model_picker`: the \
         picker a form C kind renders against the wired endpoint's own listing",
    ),
    (
        "silk.model",
        "control:context_length",
        "V6's `QSlider` over the picked model's window is the schema's own `int` with the slider's \
         0..262144 range and 1024 step; compute still reduces the value to `context_max`",
    ),
    (
        "silk.classifier",
        "control:preset",
        "V6's `PresetBarWidget` is M-S9b's `x-silk.preset`: the named-preset bar a form C kind \
         renders, over the preset name the value always was",
    ),
    (
        "silk.classifier",
        "control:bands",
        "V6's `BandsTableWidget` is M-S9b's `x-silk.bands`: the per-model calibration table a form C \
         kind renders, over the `{model id: thresholds}` map the widget always carried",
    ),
    (
        "silk.mcp_aggregator",
        "control:checked_tools",
        "V6's checkable `ToolTreeWidget` is M-S9b's `x-silk.tool_tree`: a server is a category row \
         and a tool a leaf, over the list of ticked names the widget always carried",
    ),
    (
        "silk.mcp_aggregator",
        "control:tool_detail",
        "V6's `ToolDetailWidget` was a DISPLAY-role preview of the focused row; the schema's own \
         `display` control is that shape",
    ),
    (
        "silk.ensemble",
        "control:preset",
        "V6's `PresetBarWidget` is M-S9b's `x-silk.preset`: the last three `widget_class` controls \
         in this crate, rendered as the preset bar they always were",
    ),
    (
        "silk.ensemble",
        "control:bands",
        "V6's `BandsTableWidget` is M-S9b's `x-silk.bands`: the per-model calibration table, over \
         the `{model id: thresholds}` map the widget always carried",
    ),
    (
        "silk.inference_settings",
        "control:preset",
        "V6's `PresetBarWidget` is M-S9b's `x-silk.preset`: the named-preset bar a form C kind \
         renders, over the preset name the value always was",
    ),
    // M-S9b Wave 2's form R kinds: the three §15.1 rows (1, 2, 4) whose V6 class
    // was a renderer, a control, or both. Each row names one deliberate v7
    // difference and nothing else: the same values arrive on the same ports.
    (
        "silk.agent",
        "outputs",
        "v7 types the run's event outlet `events` where V6 typed it `dict`; the same run events, \
named so a wire cannot put anything else there (the four event sinks were narrowed the same way in \
M-S9a.1)",
    ),
    (
        "silk.agent",
        "control:btn_run",
        "V6's `SyncToolButton` was a widget whose value was its own label (`widget_data: {btn_run: \
\"Start\"}`); a form R kind's button is an `action` control, whose text the declaration owns and whose \
click `on_action` answers",
    ),
    (
        "silk.agent",
        "control:btn_clear",
        "V6's `SyncToolButton` was a widget whose value was its label (`{btn_clear: \"Clear\"}`); a form \
R kind's button is an `action` control with the text in the declaration",
    ),
    (
        "silk.agent",
        "control:decision",
        "V6 registered the decision strip as a bare `QWidget` with no persisted value at all; the \
schema's own `display` control is what a renderer draws, and the run writes it",
    ),
    (
        "silk.orchestrator",
        "outputs",
        "the same v7 `events` outlet `silk.agent` has, for the same reason: an orchestrator *is* an \
agent, and this V6 class inherited the `dict` its parent declared",
    ),
    (
        "silk.orchestrator",
        "control:btn_run",
        "V6's `SyncToolButton`, inherited from `SilkAgentNode`; a form R kind's button is an `action` \
control, whose click `on_action` answers",
    ),
    (
        "silk.orchestrator",
        "control:btn_clear",
        "the same inherited `SyncToolButton`: an `action` control here, with its text in the \
declaration",
    ),
    (
        "silk.orchestrator",
        "control:decision",
        "the same inherited `QWidget` decision strip: the schema's `display` control, written by the run",
    ),
    (
        "silk.prompt",
        "control:btn_send",
        "V6's `SyncToolButton` was a widget whose value was its label (`{btn_send: \"Send\"}`); a form R \
kind's button is an `action` control, and the three of them are the chat box's row",
    ),
    (
        "silk.prompt",
        "control:btn_stop",
        "V6's `SyncToolButton` (`{btn_stop: \"Stop\"}`) is an `action` control here: the press-twice \
escalation is the kernel's, so the button carries no state of its own",
    ),
    (
        "silk.prompt",
        "control:btn_new",
        "V6's `SyncToolButton` (`{btn_new: \"New\"}`) is an `action` control here",
    ),

];

fn waived(kind: &str, what: &str) -> bool {
    PARITY_EXCEPTIONS.iter().any(|(k, w, _)| *k == kind && *w == what)
}

fn ports(declaration: &Value, key: &str) -> Vec<(String, String)> {
    declaration[key]
        .as_array()
        .map(|ports| {
            ports
                .iter()
                .map(|port| {
                    (
                        port["name"].as_str().unwrap_or_default().to_string(),
                        port["datatype"].as_str().unwrap_or_default().to_string(),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Each problem `(what, message)` a kind has against its V6 class.
fn parity_problems(ours: &Value, v6: &Value, class: &str) -> Vec<(String, String)> {
    let mut problems = Vec::new();

    // Ports, both directions, and their types.
    for key in ["inputs", "outputs"] {
        let (mine, theirs) = (ports(ours, key), ports(v6, key));
        if mine != theirs {
            problems.push((key.to_string(), format!("{key}: {mine:?} vs {class}'s {theirs:?}")));
        }
    }

    // Controls: kind, name, datatype, persistence, default, placeholder and
    // options, in form order.
    let empty = Vec::new();
    let theirs = v6["controls"].as_array().unwrap_or(&empty);
    let mine = ours["controls"].as_array().unwrap_or(&empty);
    let names =
        |controls: &Vec<Value>| -> Vec<Value> { controls.iter().map(|c| c["name"].clone()).collect() };
    if names(mine) != names(theirs) {
        problems.push((
            "controls".to_string(),
            format!("control names {:?} vs {class}'s {:?}", names(mine), names(theirs)),
        ));
    } else {
        for (ours, v6) in mine.iter().zip(theirs) {
            let name = ours["name"].as_str().unwrap_or("<unnamed>");
            let mut fields = Vec::new();
            for key in ["kind", "datatype", "persisted", "default", "placeholder"] {
                if ours.get(key) != v6.get(key) {
                    fields.push(key);
                }
            }
            if v6.get("options").is_some() && ours.get("options") != v6.get("options") {
                fields.push("options");
            }
            if !fields.is_empty() {
                problems.push((format!("control:{name}"), format!("control {name}: {fields:?} differ")));
            }
        }
    }

    // Identity: V6's words, except the kind id and what replaced it.
    for key in ["name", "class", "subclass", "description", "icon", "title", "version", "tags"] {
        if ours["meta"][key] != v6["meta"][key] {
            problems.push((format!("meta.{key}"), format!("meta.{key} drifted from {class}")));
        }
    }
    problems
}

/// Every written kind, held to the V6 class it replaces the way `weave-stdlib`
/// holds a native node to its Python definition: same ports, same controls,
/// same defaults, same identity, except where [`PARITY_EXCEPTIONS`] says why.
#[test]
fn every_kind_mirrors_its_v6_class() {
    let references = references();
    let mut failures = Vec::new();
    let mut used = Vec::new();
    for entry in catalog() {
        let ours = entry.declaration();
        // The kind's own class is the first it supersedes; the ONNX aliases are
        // roles of `silk.onnx_loader`, not classes it mirrors.
        let class = entry.supersedes.first().unwrap_or_else(|| panic!("{}: supersedes nothing", entry.id));
        let (_, v6) = references
            .iter()
            .find(|(name, _)| name == class)
            .unwrap_or_else(|| panic!("no V6 reference for {class}"));
        for (what, message) in parity_problems(&ours, v6, class) {
            if waived(entry.id, &what) {
                used.push((entry.id, what));
            } else {
                failures.push(format!("{}: {message}", entry.id));
            }
        }
        assert_eq!(ours["meta"]["supersedes"], serde_json::json!(entry.supersedes));
        // The state version, but not V6's `signature`: that is the hash of
        // Weave's own canonical state shape (`Declaration::signature()`, checked
        // by weave-lint's WL170), and re-implementing the hash here would drift
        // from it silently. Weave records it with `update_state_manifest`.
        assert_eq!(ours["state"]["api"], v6["state"]["api"], "{}: state.api", entry.id);
        assert!(ours["state"].get("signature").is_none(), "{}: a signature must come from Weave", entry.id);
    }
    assert!(failures.is_empty(), "kinds drifted from their V6 class:\n{}", failures.join("\n"));
    for (kind, what, why) in PARITY_EXCEPTIONS {
        assert!(
            used.iter().any(|(k, w)| k == kind && w == what),
            "PARITY_EXCEPTIONS row ({kind}, {what}) is no longer needed ({why}); remove it"
        );
    }
}
