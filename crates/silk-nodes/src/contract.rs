// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `weave-declaration-1`, kept as bytes and checked (SILK_RUST_PLAN R3).
//!
//! Silk must not depend on Weave, but a Silk kind has to publish a declaration
//! Weave can read. The contract is therefore a **byte copy** of Weave's schema,
//! `contracts/weave-declaration-1.schema.json`, held to the SHA-256 below by a
//! test — the same scheme `silk-wire::contracts` uses for the two files it
//! vendors, and the same source file: `silk-wire`'s digest names this revision,
//! and a test here holds the two copies to each other. A changed schema in
//! Weave is a new revision there, and a new copy plus a new digest here.
//!
//! ## Why [`violations`] is hand-written
//!
//! A JSON Schema validator is not in this workspace's lock file, and adding one
//! would add a dependency to every crate that links these declarations. So the
//! rules this contract states are restated below — `additionalProperties:
//! false` for every object, the enums, the types, the one pattern — and a test
//! holds every registered kind to them. The rest of R3's assurance is Weave's
//! side of it: `weave-silk` parses each declaration with Weave's own
//! `Declaration` type, so a drift breaks CI in both repositories.
//!
//! It is *stricter* than the schema in one place, deliberately: `kind` must be
//! non-empty (`minLength: 1`), and a control's `kind` must be one of the
//! nineteen or match the `x-<vendor>.<kind>` extension pattern.

use std::sync::OnceLock;

use serde_json::{Map, Value};

/// The schema, byte for byte.
pub const DECLARATION_SCHEMA: &str = include_str!("../contracts/weave-declaration-1.schema.json");

/// SHA-256 of the file above; the same digest as
/// `silk_wire::contracts::WEAVE_DECLARATION_1_0::sha256`.
pub const DECLARATION_SCHEMA_SHA256: &str =
    "29f8152d10637399b8a0224a77e884e9b4a942cdf0dd603e15da1529ad669e18";

/// Where the copy lives, relative to this crate's manifest.
pub const DECLARATION_SCHEMA_PATH: &str = "contracts/weave-declaration-1.schema.json";

/// The format string every declaration carries.
pub const FORMAT: &str = "weave-declaration-1";

const DECLARATION_KEYS: &[&str] = &[
    "capabilities",
    "controls",
    "examples",
    "execution",
    "format",
    "inputs",
    "kind",
    "language",
    "meta",
    "module",
    "native_kernel",
    "outputs",
    "provider",
    "resident",
    "source",
    "state",
    "structure",
];

const META_KEYS: &[&str] =
    &["class", "description", "icon", "name", "subclass", "supersedes", "tags", "title", "version"];

const PORT_KEYS: &[&str] = &["datatype", "description", "name"];

const CONTROL_KEYS: &[&str] = &[
    "checkable",
    "columns",
    "datatype",
    "debounce_ms",
    "decimals",
    "default",
    "description",
    "editable",
    "enabled",
    "filters",
    "format",
    "history",
    "kind",
    "label",
    "language",
    "maximum",
    "minimum",
    "mode",
    "multiline",
    "muted",
    "name",
    "on_click",
    "option_pairs",
    "options",
    "persisted",
    "placeholder",
    "role",
    "show_when",
    "step",
    "suffix",
    "text",
    "widget_class",
];

const CONTROL_KINDS: &[&str] = &[
    "action",
    "bool",
    "choice",
    "code",
    "display",
    "dynamic",
    "float",
    "heading",
    "int",
    "list",
    "markdown",
    "path",
    "permission_tree",
    "progress",
    "separator",
    "table",
    "text",
    "tree",
    "widget",
];

const OPTION_KEYS: &[&str] = &["children", "label", "value"];

const STRUCTURE_KEYS: &[&str] = &["dynamic", "keys"];

const STATE_KEYS: &[&str] = &["api", "signature"];

const EXECUTIONS: &[&str] =
    &["", "active", "manual", "native", "process", "process_manual", "threaded", "threaded_manual"];

const SOURCES: &[&str] = &["", "definition", "native", "probe"];

const ROLES: &[&str] = &["ACTION", "BIDIRECTIONAL", "DISPLAY", "INTERNAL"];

const FORMATS: &[&str] = &["plain", "markdown", "code", "diff", "table", "plot"];

const MODES: &[&str] = &["file", "folder", "save_file"];

/// The schema as a value, parsed once.
pub fn schema() -> &'static Value {
    static SCHEMA: OnceLock<Value> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        serde_json::from_str(DECLARATION_SCHEMA).expect("the vendored declaration schema is JSON")
    })
}

/// Every way *declaration* breaks the schema: empty when it conforms.
///
/// The paths in the messages are the schema's own (`controls[2].kind`), so a
/// failure names the field to fix.
pub fn violations(declaration: &Value) -> Vec<String> {
    let mut problems = Vec::new();
    let Some(object) = declaration.as_object() else {
        return vec!["declaration: not a JSON object".into()];
    };
    unknown_keys(object, DECLARATION_KEYS, "", &mut problems);

    match object.get("format") {
        Some(Value::String(format)) if format == FORMAT => {}
        Some(other) => problems.push(format!("format: {other}, not \"{FORMAT}\"")),
        None => problems.push("format: missing (required)".into()),
    }
    match object.get("kind") {
        Some(Value::String(kind)) if !kind.is_empty() => {}
        Some(Value::String(_)) => problems.push("kind: empty (minLength 1)".into()),
        Some(other) => problems.push(format!("kind: {other}, not a string")),
        None => problems.push("kind: missing (required)".into()),
    }
    for key in ["module", "language", "provider"] {
        string_or_absent(object, key, "", &mut problems);
    }
    enum_or_absent(object, "source", SOURCES, "", &mut problems);
    enum_or_absent(object, "execution", EXECUTIONS, "", &mut problems);
    boolean_or_absent(object, "resident", "", &mut problems);
    match object.get("native_kernel") {
        None | Some(Value::Null) | Some(Value::String(_)) => {}
        Some(other) => problems.push(format!("native_kernel: {other}, not a string or null")),
    }

    if let Some(meta) = object.get("meta") {
        match meta.as_object() {
            Some(meta) => {
                unknown_keys(meta, META_KEYS, "meta", &mut problems);
                for key in ["name", "class", "subclass", "description", "icon", "title"] {
                    nullable_string(meta, key, "meta", &mut problems);
                }
                strings(meta, "tags", "meta", &mut problems);
                strings(meta, "supersedes", "meta", &mut problems);
            }
            None => problems.push("meta: not an object".into()),
        }
    }

    for key in ["inputs", "outputs"] {
        let Some(ports) = object.get(key) else { continue };
        let Some(ports) = ports.as_array() else {
            problems.push(format!("{key}: not an array"));
            continue;
        };
        for (index, port) in ports.iter().enumerate() {
            let at = format!("{key}[{index}]");
            let Some(port) = port.as_object() else {
                problems.push(format!("{at}: not an object"));
                continue;
            };
            unknown_keys(port, PORT_KEYS, &at, &mut problems);
            for field in ["name", "datatype", "description"] {
                string_or_absent(port, field, &at, &mut problems);
            }
        }
    }

    if let Some(controls) = object.get("controls") {
        match controls.as_array() {
            Some(controls) => {
                for (index, control) in controls.iter().enumerate() {
                    control_violations(control, index, &mut problems);
                }
            }
            None => problems.push("controls: not an array".into()),
        }
    }

    if let Some(structure) = object.get("structure") {
        match structure.as_object() {
            Some(structure) => {
                unknown_keys(structure, STRUCTURE_KEYS, "structure", &mut problems);
                strings(structure, "keys", "structure", &mut problems);
                boolean_or_absent(structure, "dynamic", "structure", &mut problems);
            }
            None => problems.push("structure: not an object".into()),
        }
    }
    if let Some(state) = object.get("state") {
        match state.as_object() {
            Some(state) => {
                unknown_keys(state, STATE_KEYS, "state", &mut problems);
                match state.get("api") {
                    None | Some(Value::Number(_)) => {}
                    Some(other) => problems.push(format!("state.api: {other}, not an integer")),
                }
                string_or_absent(state, "signature", "state", &mut problems);
            }
            None => problems.push("state: not an object".into()),
        }
    }
    if let Some(capabilities) = object.get("capabilities") {
        strings_of(capabilities, "capabilities", &mut problems);
    }
    if let Some(examples) = object.get("examples") {
        match examples.as_array() {
            Some(items) if items.iter().all(Value::is_object) => {}
            _ => problems.push("examples: not an array of objects".into()),
        }
    }
    problems
}

/// One control row.
fn control_violations(control: &Value, index: usize, problems: &mut Vec<String>) {
    let at = format!("controls[{index}]");
    let Some(control) = control.as_object() else {
        problems.push(format!("{at}: not an object"));
        return;
    };
    unknown_keys(control, CONTROL_KEYS, &at, problems);
    match control.get("kind") {
        Some(Value::String(kind)) if is_control_kind(kind) => {}
        Some(Value::String(kind)) => {
            problems.push(format!("{at}.kind: {kind:?} is no control kind and no x-vendor one"));
        }
        Some(other) => problems.push(format!("{at}.kind: {other}, not a string")),
        None => problems.push(format!("{at}.kind: missing (required)")),
    }
    for key in [
        "name",
        "label",
        "description",
        "datatype",
        "suffix",
        "text",
        "placeholder",
        "language",
        "widget_class",
        "on_click",
    ] {
        string_or_absent(control, key, &at, problems);
    }
    for key in ["persisted", "multiline", "muted", "editable", "checkable", "enabled"] {
        boolean_or_absent(control, key, &at, problems);
    }
    for key in ["minimum", "maximum", "step", "decimals", "history", "debounce_ms"] {
        match control.get(key) {
            None | Some(Value::Number(_)) => {}
            Some(other) => problems.push(format!("{at}.{key}: {other}, not a number")),
        }
    }
    enum_or_absent(control, "role", ROLES, &at, problems);
    enum_or_absent(control, "format", FORMATS, &at, problems);
    enum_or_absent(control, "mode", MODES, &at, problems);
    if let Some(show_when) = control.get("show_when") {
        let path = format!("{at}.show_when");
        match show_when.as_object() {
            Some(show_when) => {
                unknown_keys(show_when, &["control", "values"], &path, problems);
                string_or_absent(show_when, "control", &path, problems);
                if let Some(values) = show_when.get("values") {
                    if !values.is_array() {
                        problems.push(format!("{path}.values: not an array"));
                    }
                }
            }
            None => problems.push(format!("{path}: not an object")),
        }
    }
    if let Some(options) = control.get("options") {
        let Some(options) = options.as_array() else {
            problems.push(format!("{at}.options: not an array"));
            return;
        };
        for (choice, option) in options.iter().enumerate() {
            let path = format!("{at}.options[{choice}]");
            match option.as_object() {
                Some(option) => {
                    unknown_keys(option, OPTION_KEYS, &path, problems);
                    string_or_absent(option, "label", &path, problems);
                    if let Some(children) = option.get("children") {
                        if !children.is_array() {
                            problems.push(format!("{path}.children: not an array"));
                        }
                    }
                }
                None => problems.push(format!("{path}: not an object")),
            }
        }
    }
    if let Some(pairs) = control.get("option_pairs") {
        match pairs.as_array() {
            Some(items) if items.iter().all(Value::is_boolean) => {}
            _ => problems.push(format!("{at}.option_pairs: not an array of booleans")),
        }
    }
    if let Some(filters) = control.get("filters") {
        strings_of(filters, &format!("{at}.filters"), problems);
    }
    if let Some(columns) = control.get("columns") {
        strings_of(columns, &format!("{at}.columns"), problems);
    }
}

/// Whether *kind* is one of the nineteen, or a `x-<vendor>.<kind>` extension.
fn is_control_kind(kind: &str) -> bool {
    CONTROL_KINDS.contains(&kind) || is_vendor_kind(kind)
}

/// `^x-[a-z][a-z0-9_-]*\.[a-z][a-z0-9_-]*$`, the schema's one pattern.
fn is_vendor_kind(kind: &str) -> bool {
    let Some(rest) = kind.strip_prefix("x-") else {
        return false;
    };
    let mut parts = rest.split('.');
    let (Some(vendor), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    let word = |text: &str| {
        let mut chars = text.chars();
        matches!(chars.next(), Some(first) if first.is_ascii_lowercase())
            && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
    };
    word(vendor) && word(name)
}

/// `object.key`, or `key` at the top level.
fn field(at: &str, key: &str) -> String {
    if at.is_empty() {
        key.to_string()
    } else {
        format!("{at}.{key}")
    }
}

/// Keys of *object* that the schema does not allow (`additionalProperties: false`).
fn unknown_keys(object: &Map<String, Value>, allowed: &[&str], at: &str, problems: &mut Vec<String>) {
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            problems.push(format!("{}: not a field of this contract", field(at, key)));
        }
    }
}

/// *key* is a string when present.
fn string_or_absent(object: &Map<String, Value>, key: &str, at: &str, problems: &mut Vec<String>) {
    match object.get(key) {
        None | Some(Value::String(_)) => {}
        Some(other) => problems.push(format!("{}: {other}, not a string", field(at, key))),
    }
}

/// *key* is a string or null when present.
fn nullable_string(object: &Map<String, Value>, key: &str, at: &str, problems: &mut Vec<String>) {
    match object.get(key) {
        None | Some(Value::Null) | Some(Value::String(_)) => {}
        Some(other) => problems.push(format!("{}: {other}, not a string or null", field(at, key))),
    }
}

/// *key* is a boolean when present.
fn boolean_or_absent(object: &Map<String, Value>, key: &str, at: &str, problems: &mut Vec<String>) {
    match object.get(key) {
        None | Some(Value::Bool(_)) => {}
        Some(other) => problems.push(format!("{}: {other}, not a boolean", field(at, key))),
    }
}

/// *key* is one of *allowed* when present.
fn enum_or_absent(
    object: &Map<String, Value>,
    key: &str,
    allowed: &[&str],
    at: &str,
    problems: &mut Vec<String>,
) {
    match object.get(key) {
        None => {}
        Some(Value::String(text)) if allowed.contains(&text.as_str()) => {}
        Some(other) => problems.push(format!(
            "{}: {other}, not one of {}",
            field(at, key),
            allowed.iter().map(|a| format!("{a:?}")).collect::<Vec<_>>().join(", ")
        )),
    }
}

/// *key* is a list of strings when present.
fn strings(object: &Map<String, Value>, key: &str, at: &str, problems: &mut Vec<String>) {
    if let Some(value) = object.get(key) {
        strings_of(value, &field(at, key), problems);
    }
}

/// *value* is a list of strings.
fn strings_of(value: &Value, at: &str, problems: &mut Vec<String>) {
    match value.as_array() {
        Some(items) if items.iter().all(Value::is_string) => {}
        _ => problems.push(format!("{at}: not a list of strings")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_schema_copy_is_the_declaration_contract() {
        let schema = schema();
        assert_eq!(schema["$id"], "weave-declaration 1.0-draft");
        assert_eq!(schema["properties"]["format"]["const"], FORMAT);
    }

    #[test]
    fn the_vendor_extension_pattern_is_the_schemas() {
        assert!(is_vendor_kind("x-silk.tool_tree"));
        assert!(is_vendor_kind("x-a.b"));
        assert!(!is_vendor_kind("x-Silk.tree"));
        assert!(!is_vendor_kind("x-silk"));
        assert!(!is_vendor_kind("silk.tree"));
        assert!(!is_vendor_kind("x-silk.tree.extra"));
        assert!(!is_vendor_kind("x-.tree"));
    }

    #[test]
    fn an_unknown_field_and_an_empty_kind_are_both_reported() {
        let problems = violations(&json!({"format": FORMAT, "kind": "", "extra": 1}));
        assert!(problems.iter().any(|p| p.contains("kind: empty")), "{problems:?}");
        assert!(problems.iter().any(|p| p.contains("extra: not a field")), "{problems:?}");
        assert_eq!(
            violations(&json!({})),
            vec!["format: missing (required)".to_string(), "kind: missing (required)".to_string()]
        );
    }

    #[test]
    fn a_null_label_is_not_a_string() {
        // V6's own export writes `"label": null`; the schema says `string`.
        let problems = violations(&json!({
            "format": FORMAT,
            "kind": "k",
            "controls": [{"kind": "text", "name": "a", "label": null}],
        }));
        assert_eq!(problems, vec!["controls[0].label: null, not a string".to_string()]);
    }

    #[test]
    fn nested_paths_are_named() {
        let problems = violations(&json!({
            "format": FORMAT,
            "kind": "k",
            "meta": {"tags": "silk"},
            "state": {"api": "one"},
            "outputs": [{"name": "plan", "datatype": "silk_plan"}],
        }));
        assert_eq!(
            problems,
            vec![
                "meta.tags: not a list of strings".to_string(),
                "state.api: \"one\", not an integer".to_string()
            ]
        );
    }
}
