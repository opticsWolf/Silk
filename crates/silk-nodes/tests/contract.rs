// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The declaration contract (SILK_RUST_PLAN R3): the schema copy is the bytes a
//! digest names, every kind's declaration keeps it, and no declaration carries
//! the two fields a v6 graph used to be aliased through.

use std::collections::BTreeSet;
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

fn declarations_dir() -> PathBuf {
    crate_dir().join("declarations")
}

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// Every `.json` in `declarations/`, by kind id (the file stem).
fn declaration_files() -> Vec<(String, String)> {
    let mut out = Vec::new();
    let dir = declarations_dir();
    for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "json") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        out.push((path.file_stem().unwrap().to_string_lossy().into_owned(), text));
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
    assert_eq!(kinds.len(), 44, "§15.1's 38 kinds and §20's six: silk.vram_manager and M-S10's five");
    for entry in kinds {
        let problems = violations(&entry.declaration());
        assert!(problems.is_empty(), "{}: {problems:#?}", entry.id);
    }
}

#[test]
fn every_registered_kind_declares_itself_against_the_file_it_ships() {
    for entry in catalog() {
        let path = declarations_dir().join(format!("{}.json", entry.id));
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
fn the_declarations_directory_is_exactly_the_registry() {
    let registered: BTreeSet<&str> = catalog().iter().map(|entry| entry.id).collect();
    let shipping: BTreeSet<String> = declaration_files().into_iter().map(|(stem, _)| stem).collect();
    let stray: Vec<&String> = shipping.iter().filter(|stem| !registered.contains(stem.as_str())).collect();
    assert!(stray.is_empty(), "declarations/ ships files no kind registers: {stray:?}");
    let missing: Vec<&&str> = registered.iter().filter(|id| !shipping.contains(**id)).collect();
    assert!(missing.is_empty(), "declarations/ is missing a registered kind: {missing:?}");
}

/// The one widget-layer field a `weave-declaration-1` control must not name any
/// more: a v7 control is one of the schema's kinds or an `x-silk.<name>`
/// extension the renderer knows, so a V6 Qt class has no home in a declaration.
#[test]
fn no_declaration_names_a_v6_widget_class() {
    let mut naming = Vec::new();
    for (stem, text) in declaration_files() {
        for (index, line) in text.lines().enumerate() {
            if line.contains("\"widget_class\"") {
                naming.push(format!("{stem}:{}", index + 1));
            }
        }
    }
    assert!(naming.is_empty(), "a declaration names a V6 widget class: {naming:?}");
}

/// `meta.supersedes` is what Weave's `Catalog::add` aliases a legacy class onto,
/// so a v7 declaration must not carry one: a V6 class is refused by name instead
/// (`silk_nodes::is_legacy_v6_class`), never half-loaded.
#[test]
fn no_declaration_supersedes_a_v6_class() {
    let mut aliasing = Vec::new();
    for entry in catalog() {
        let parsed = entry.declaration();
        let classes = declaration::supersedes(&parsed);
        if !classes.is_empty() {
            aliasing.push(format!("{}: {classes:?}", entry.id));
        }
    }
    for (stem, text) in declaration_files() {
        let parsed: Value = serde_json::from_str(&text).unwrap();
        if parsed["meta"].get("supersedes").is_some() {
            aliasing.push(format!("{stem}: meta.supersedes"));
        }
    }
    assert!(aliasing.is_empty(), "a declaration still supersedes a V6 class: {aliasing:?}");
}

/// The names a declaration may use for a port, beyond `silk-wire`'s 23: Weave's
/// own built-in types, as `TypeRegistry::builtin` registers them plus the three
/// names a native declaration writes (`any` for `Generic`, `path` for the picker
/// controls, `table` for a rendered table).
const BUILTIN_DATATYPES: &[&str] = &[
    "any",
    "bool",
    "bytes",
    "collection",
    "color",
    "dataframe",
    "datetime",
    "dict",
    "dirpath",
    "dummy",
    "enum",
    "error",
    "exec",
    "filepath",
    "float",
    "generic",
    "image",
    "int",
    "json",
    "list",
    "map",
    "ndarray",
    "number",
    "path",
    "pilimage",
    "qimage",
    "qpixmap",
    "regex",
    "set",
    "string",
    "str",
    "table",
    "tuple",
];

/// Every control of *kind*, across all 39 declarations, as `(kind id, the
/// control)`.
fn controls_of_kind(kind: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    for (stem, text) in declaration_files() {
        let parsed: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{stem}: not JSON: {e}"));
        for control in parsed["controls"].as_array().into_iter().flatten() {
            if control["kind"].as_str() == Some(kind) {
                out.push((stem.clone(), control.clone()));
            }
        }
    }
    out
}

/// Every action button says what it does.
///
/// A Weave control draws an action's `label`, and falls back to its `name` --
/// an internal `btn_run` -- when there is none. Every `"kind": "action"`
/// control in every declaration therefore carries a human-readable label, and
/// no declaration can regress into showing `btn_rescan` to a person.
#[test]
fn every_action_control_has_a_human_readable_label() {
    let actions = controls_of_kind("action");
    assert_eq!(actions.len(), 28, "the 20 kinds with actions declare 28 of them");
    let mut unlabelled = Vec::new();
    for (kind, control) in &actions {
        let name = control["name"].as_str().unwrap_or_default();
        match control["label"].as_str() {
            None | Some("") => unlabelled.push(format!("{kind}: {name} has no label")),
            Some(label) => {
                assert_eq!(label.trim(), label, "{kind}: {name}'s label is padded: {label:?}");
                assert!(
                    !label.contains("btn_"),
                    "{kind}: {name}'s label is {label:?}: a button draws raw names, not labels"
                );
            }
        }
    }
    assert!(unlabelled.is_empty(), "an action button would draw its own name:\n{}", unlabelled.join("\n"));
}

/// Every Markdown box says what belongs in it.
///
/// A `"kind": "markdown"` control is a textbox a person types prose into; with
/// no placeholder the field falls back to a generic one and the node does not
/// say what it wants (`this worker's speciality`, `the role's instructions`).
#[test]
fn every_markdown_control_has_a_placeholder() {
    let markdown = controls_of_kind("markdown");
    assert_eq!(markdown.len(), 2, "`silk.worker.description` and `silk.role.instructions`");
    for (kind, control) in &markdown {
        let name = control["name"].as_str().unwrap_or_default();
        let placeholder = control["placeholder"].as_str().unwrap_or_default();
        assert!(!placeholder.trim().is_empty(), "{kind}: {name} has no placeholder");
    }
}

/// Every port type is a name Weave can resolve: one of its own built-ins, or one
/// of the 23 `silk-wire` registers. A typo here would be a wire nobody can make.
#[test]
fn every_port_datatype_is_a_type_weave_knows() {
    let mut unknown: Vec<String> = Vec::new();
    for entry in catalog() {
        let parsed = entry.declaration();
        for (direction, ports) in
            [("inputs", declaration::inputs(&parsed)), ("outputs", declaration::outputs(&parsed))]
        {
            for port in ports {
                let datatype = port.datatype.to_ascii_lowercase();
                let known = BUILTIN_DATATYPES.contains(&datatype.as_str())
                    || silk_wire::PORT_TYPES.iter().any(|known| known.name == port.datatype);
                if !known {
                    unknown.push(format!("{}: {direction}.{} is {}", entry.id, port.name, port.datatype));
                }
            }
        }
    }
    assert!(unknown.is_empty(), "a port names a type nothing registers:\n{}", unknown.join("\n"));
}
