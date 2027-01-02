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
    assert_eq!(DECLARATION_SCHEMA_SHA256, silk_wire::contracts::WEAVE_DECLARATION_2_0.sha256);
    let vendored = repo_dir().join("contracts").join(silk_wire::contracts::WEAVE_DECLARATION_2_0.path);
    let theirs = std::fs::read(&vendored).unwrap_or_else(|e| panic!("{}: {e}", vendored.display()));
    assert_eq!(bytes, theirs, "the two copies of the declaration schema disagree");
}

#[test]
fn every_registered_kinds_declaration_keeps_the_contract() {
    let kinds = catalog();
    assert_eq!(
        kinds.len(),
        52,
        "§15.1's 37 kinds + M8 vram_manager + 12 M-S10 kinds + acp_worker + workspace"
    );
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
        assert_eq!(parsed["format"], "weave-declaration-2");
        assert!(parsed.get("native_kernel").is_none(), "{}: Silk runs in its own process", entry.id);
        assert_eq!(parsed["language"], "rust");
        assert_eq!(parsed["provider"], "process");
        assert_eq!(parsed["module"], "silk");
    }
}

/// What Weave refuses a plugin set over, for every kind (weave-lint's WL111,
/// WL122, WL124, WL125, WL140 and WL181). One finding refuses the whole set, so
/// this is what keeps Silk loadable; CI also runs weave-lint itself over the
/// declarations the plugin serves.
#[test]
fn weave_accepts_every_declaration_from_a_plugin_process() {
    let names = |rows: &Value| -> BTreeSet<String> {
        rows.as_array().into_iter().flatten().filter_map(|r| r["name"].as_str()).map(str::to_string).collect()
    };
    let mut problems = Vec::new();
    for entry in catalog() {
        let d = entry.declaration();
        let id = entry.id;
        let (inputs, outputs) = (names(&d["ports"]["inputs"]), names(&d["ports"]["outputs"]));
        let controls = names(&d["controls"]);
        for control in d["controls"].as_array().into_iter().flatten() {
            let Some(name) = control["name"].as_str() else { continue };
            let kind = control["kind"].as_str().unwrap_or_default();
            if outputs.contains(name) {
                problems.push(format!("{id}.{name}: a control named like an output"));
            }
            if kind == "choice" && control["options"].as_array().is_none_or(Vec::is_empty) {
                problems.push(format!("{id}.{name}: a choice with no options"));
            }
            if kind == "action" && control["on_click"].as_str().unwrap_or_default().is_empty() {
                problems.push(format!("{id}.{name}: an action with no on_click"));
            }
            let role = match kind {
                "action" => "ACTION",
                "display" | "progress" => "DISPLAY",
                _ if kind.starts_with("x-") => continue,
                _ if inputs.contains(name) => "BIDIRECTIONAL",
                _ => "INTERNAL",
            };
            if control["role"] != role {
                problems.push(format!("{id}.{name}: {} should be {role}", control["role"]));
            }
        }
        let keys = d["structure"]["keys"].as_array().cloned().unwrap_or_default();
        if (d["structure"]["dynamic"] == true) == keys.is_empty() {
            problems.push(format!("{id}: structure.dynamic and structure.keys go together"));
        }
        for key in keys.iter().filter_map(Value::as_str) {
            if !inputs.contains(key) && !controls.contains(key) {
                problems.push(format!("{id}: structure key {key} is no input or control"));
            }
        }
        let asked: BTreeSet<&str> =
            d["capabilities"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        let effects = &d["effects"];
        let touched = ["reads", "writes"]
            .into_iter()
            .flat_map(|key| effects[key].as_array().into_iter().flatten().filter_map(Value::as_str))
            .chain(["net", "gpu"].into_iter().filter(|flag| effects[*flag] == true));
        for effect in touched {
            if !asked.contains(effect) {
                problems.push(format!("{id}: effect {effect} is not in capabilities"));
            }
        }
    }
    assert!(problems.is_empty(), "Weave would refuse Silk: {problems:#?}");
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

/// The one widget-layer field a `weave-declaration-2` control must not name any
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
/// so a v7 declaration must not carry one: a V6 class name fails as an unknown
/// kind instead, never half-loaded.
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

/// The names a declaration may use for a port, beyond `silk-wire`'s 24: Weave's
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

/// Every control of *kind*, across all 47 declarations, as `(kind id, the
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

/// Weave draws its own kinds; an `x-silk.*` one would show as a grey box with
/// the kind's name in it, because nothing draws those.
#[test]
fn every_control_is_one_weave_draws() {
    let mut unknown = Vec::new();
    for (stem, text) in declaration_files() {
        let parsed: Value = serde_json::from_str(&text).unwrap();
        for control in parsed["controls"].as_array().into_iter().flatten() {
            let kind = control["kind"].as_str().unwrap_or_default();
            // Weave draws a control of any vendor from its own view, and edits
            // `x-weave.settings` in the dialog of the list that names it.
            if kind.starts_with("x-") && kind != "x-weave.settings" && !control["view"].is_object() {
                unknown.push(format!("{stem}: {} is {kind}", control["name"]));
            }
        }
    }
    assert!(unknown.is_empty(), "{unknown:#?}");
}

/// The tools to tick are exactly the ones an agent can be given: the runtime's
/// own and Craie's. A new tool belongs in the lists, a removed one does not.
/// The ToolSet and the Role list the toolchains' tools too; the ToolBox does
/// not, because there the wire is the choice.
#[test]
fn the_tool_lists_offer_what_an_agent_can_have() {
    let root = tempfile::tempdir().unwrap();
    let sandbox = std::sync::Arc::new(silk_sandbox::Sandbox::open(root.path()).unwrap());
    let native = silk_runtime::default_native()(sandbox);
    let mut can_have: BTreeSet<String> = native.iter().map(|tool| tool.name().to_string()).collect();
    can_have.extend(silk_tools::code::tool_names().into_iter().map(str::to_string));
    let mut with_toolchains = can_have.clone();
    for id in silk_tools::toolchain::PACKS {
        with_toolchains
            .extend(silk_tools::toolchain::spec_pack(id).iter().map(|spec| spec.tool_name.to_string()));
    }

    let trees: Vec<(String, Value)> = controls_of_kind("tree")
        .into_iter()
        .filter(|(_, c)| matches!(c["name"].as_str(), Some("enabled_tools" | "checked_tools")))
        .collect();
    assert_eq!(trees.len(), 3, "the ToolBox, the ToolSet and the Role");
    for (kind, control) in &trees {
        let mut offered = BTreeSet::new();
        let mut mcp_row = false;
        for group in control["options"].as_array().unwrap() {
            let value = group["value"].as_str().unwrap();
            if value == "mcp:*" {
                assert_eq!(group["label"], "MCP tools", "{kind}");
                assert!(group.get("children").is_none(), "{kind}: the MCP row is a leaf");
                mcp_row = true;
                continue;
            }
            assert!(value.starts_with("group:"), "{kind}: {value}");
            for tool in group["children"].as_array().unwrap() {
                assert!(offered.insert(tool["value"].as_str().unwrap().to_string()), "{kind}: {tool} twice");
            }
        }
        assert!(mcp_row, "{kind}: the MCP tools row is missing");
        let expected = if kind == "silk.toolbox" { &can_have } else { &with_toolchains };
        assert_eq!(&offered, expected, "{kind}");
        for ticked in control["default"].as_array().unwrap() {
            let ticked = ticked.as_str().unwrap();
            assert!(offered.contains(ticked), "{kind}: {ticked} is ticked, not offered");
            assert_ne!(ticked, "mcp:*", "{kind}: new nodes do not tick the MCP row by default");
        }
    }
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
    assert_eq!(actions.len(), 34, "every action control of every declaration");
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
    assert_eq!(
        markdown.len(),
        3,
        "`silk.worker.description`, `silk.role.instructions` and `silk.acp_worker.description`"
    );
    for (kind, control) in &markdown {
        let name = control["name"].as_str().unwrap_or_default();
        let placeholder = control["placeholder"].as_str().unwrap_or_default();
        assert!(!placeholder.trim().is_empty(), "{kind}: {name} has no placeholder");
    }
}

/// Every port type is a name Weave can resolve: one of its own built-ins, or one
/// of the 24 `silk-wire` registers. A typo here would be a wire nobody can make.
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
