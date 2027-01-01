// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `weave-declaration-2`, kept as bytes and checked (SILK_RUST_PLAN R3).
//!
//! Silk must not depend on Weave, but a Silk kind has to publish a declaration
//! Weave can read. The contract is therefore a **byte copy** of Weave's schema,
//! `contracts/weave-declaration-2.schema.json`, held to the SHA-256 below by a
//! test — the same scheme `silk-wire::contracts` uses for the two files it
//! vendors, and the same source file: `silk-wire`'s digest names this revision,
//! and a test here holds the two copies to each other. A changed schema in
//! Weave is a new revision there, and a new copy plus a new digest here.
//!
//! ## Why [`violations`] is a rules table
//!
//! A JSON Schema validator is not in this workspace's lock file, and adding one
//! would add a dependency to every crate that links these declarations. So the
//! rules this contract states are restated below — `additionalProperties:
//! false` for every object, the enums, the types, the one pattern — as a
//! [`Rule`] table, one entry per rule in the schema's own order, and a test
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
pub const DECLARATION_SCHEMA: &str = include_str!("../contracts/weave-declaration-2.schema.json");

/// SHA-256 of the file above; the same digest as
/// `silk_wire::contracts::WEAVE_DECLARATION_2_0::sha256`.
pub const DECLARATION_SCHEMA_SHA256: &str =
    "18ed47f9e9d434fdbbf5f1786caadab97649e3580caadac70ed3a183b2b17a32";

/// Where the copy lives, relative to this crate's manifest.
pub const DECLARATION_SCHEMA_PATH: &str = "contracts/weave-declaration-2.schema.json";

/// The format string every declaration carries.
pub const FORMAT: &str = "weave-declaration-2";

const DECLARATION_KEYS: &[&str] = &[
    "capabilities",
    "controls",
    "effects",
    "examples",
    "execution",
    "format",
    "kind",
    "language",
    "meta",
    "module",
    "native_kernel",
    "ports",
    "provider",
    "resident",
    "state",
    "structure",
];

const META_KEYS: &[&str] = &[
    "aliases",
    "class",
    "description",
    "icon",
    "name",
    "subclass",
    "summary",
    "supersedes",
    "tags",
    "title",
    "version",
];

const EFFECTS_KEYS: &[&str] = &["cost", "destructive", "deterministic", "gpu", "net", "reads", "writes"];

const PORTS_KEYS: &[&str] = &["inputs", "outputs"];

const PORT_KEYS: &[&str] = &["description", "fallback", "name", "required", "shape_hint", "streams", "type"];

const CONTROL_KEYS: &[&str] = &[
    "checkable",
    "columns",
    "datatype",
    "debounce_ms",
    "decimals",
    "default",
    "description",
    "editable",
    "effect",
    "enabled",
    "filters",
    "format",
    "history",
    "kind",
    "label",
    "label_above",
    "language",
    "lines",
    "maximum",
    "minimum",
    "mode",
    "multiline",
    "muted",
    "name",
    "on_click",
    "options",
    "owns",
    "persisted",
    "placeholder",
    "role",
    "settings_in",
    "show_when",
    "step",
    "suffix",
    "text",
    "view",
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

const OPTION_KEYS: &[&str] = &["children", "doc", "label", "settings", "value"];

const STRUCTURE_KEYS: &[&str] = &["dynamic", "facts", "keys", "shape_doc"];

const FACT_KEYS: &[&str] = &["default", "doc", "from", "maximum", "minimum", "name", "options", "type"];

const STATE_KEYS: &[&str] = &["api", "signature"];

const EXECUTIONS: &[&str] =
    &["", "active", "manual", "native", "process", "process_manual", "threaded", "threaded_manual"];

const COSTS: &[&str] = &["cheap", "moderate", "expensive"];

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
    apply(DECLARATION_RULES, object, "", &mut problems);
    problems
}

/// One rule of the contract, applied to one object.
///
/// The schema states most of its rules as a shape, so most of them are data
/// here: the keys an object may carry, the type each of its fields has, the
/// choices an enum allows, the nested object whose own table follows. The few
/// that are not a walk over keys — a required constant, a non-empty string, a
/// number, an array of objects — are [`Rule::Check`] functions. One entry per
/// rule, in the schema's own order, so a rule that changes is one line of a
/// table rather than another branch inside [`violations`].
enum Rule {
    /// `additionalProperties: false`: every field of the object is one of these.
    Keys(&'static [&'static str]),
    /// These fields are strings when present.
    Strings(&'static [&'static str]),
    /// These fields are strings or null when present.
    NullableStrings(&'static [&'static str]),
    /// These fields are booleans when present.
    Bools(&'static [&'static str]),
    /// These fields are numbers when present.
    Numbers(&'static [&'static str]),
    /// These fields are lists of strings when present.
    StringLists(&'static [&'static str]),
    /// *key* is one of *allowed* when present.
    OneOf { key: &'static str, allowed: &'static [&'static str] },
    /// *key* is an object when present, and *rules* hold inside it.
    Object { key: &'static str, rules: &'static [Rule] },
    /// A rule the schema states as a shape rather than a walk over keys.
    ///
    /// `false` ends the table, which is what a value that is not an object at
    /// all needs: its own rows below would be checked against nothing.
    Check(fn(&Map<String, Value>, &str, &mut Vec<String>) -> bool),
}

/// Apply *rules*, in order, to *object*, whose path in the schema is *at*.
fn apply(rules: &[Rule], object: &Map<String, Value>, at: &str, problems: &mut Vec<String>) {
    for rule in rules {
        let more = match rule {
            Rule::Keys(allowed) => {
                unknown_keys(object, allowed, at, problems);
                true
            }
            Rule::Strings(keys) => {
                for key in keys.iter() {
                    string_or_absent(object, key, at, problems);
                }
                true
            }
            Rule::NullableStrings(keys) => {
                for key in keys.iter() {
                    nullable_string(object, key, at, problems);
                }
                true
            }
            Rule::Bools(keys) => {
                for key in keys.iter() {
                    boolean_or_absent(object, key, at, problems);
                }
                true
            }
            Rule::Numbers(keys) => {
                numbers(object, keys, at, problems);
                true
            }
            Rule::StringLists(keys) => {
                for key in keys.iter() {
                    strings(object, key, at, problems);
                }
                true
            }
            Rule::OneOf { key, allowed } => {
                enum_or_absent(object, key, allowed, at, problems);
                true
            }
            Rule::Object { key, rules } => {
                nested(object, key, rules, at, problems);
                true
            }
            Rule::Check(check) => check(object, at, problems),
        };
        if !more {
            break;
        }
    }
}

/// *key* is an object when present, and its own rules hold inside it.
fn nested(object: &Map<String, Value>, key: &str, rules: &[Rule], at: &str, problems: &mut Vec<String>) {
    let Some(value) = object.get(key) else { return };
    match value.as_object() {
        Some(inner) => apply(rules, inner, &field(at, key), problems),
        None => problems.push(format!("{}: not an object", field(at, key))),
    }
}

/// The declaration's own rules, in the schema's order.
const DECLARATION_RULES: &[Rule] = &[
    Rule::Keys(DECLARATION_KEYS),
    Rule::Check(format_is_the_contract),
    Rule::Check(kind_is_a_non_empty_string),
    Rule::Strings(&["module", "language", "provider"]),
    Rule::OneOf { key: "execution", allowed: EXECUTIONS },
    Rule::Bools(&["resident"]),
    Rule::Object { key: "effects", rules: EFFECTS_RULES },
    Rule::NullableStrings(&["native_kernel"]),
    Rule::Object { key: "meta", rules: META_RULES },
    Rule::Object { key: "ports", rules: PORTS_RULES },
    Rule::Check(controls_are_arrays_of_controls),
    Rule::Object { key: "structure", rules: STRUCTURE_RULES },
    Rule::Object { key: "state", rules: STATE_RULES },
    Rule::Check(capabilities_is_a_string_list),
    Rule::Check(examples_is_an_array_of_objects),
];

/// `meta`'s rules.
const META_RULES: &[Rule] = &[
    Rule::Keys(META_KEYS),
    Rule::NullableStrings(&["name", "class", "subclass", "summary", "description", "icon", "title"]),
    Rule::StringLists(&["tags", "aliases", "supersedes"]),
];

/// `effects`'s rules.
const EFFECTS_RULES: &[Rule] = &[
    Rule::Keys(EFFECTS_KEYS),
    Rule::StringLists(&["reads", "writes"]),
    Rule::Bools(&["destructive", "net", "gpu", "deterministic"]),
    Rule::OneOf { key: "cost", allowed: COSTS },
];

/// `ports`'s rules.
const PORTS_RULES: &[Rule] = &[Rule::Keys(PORTS_KEYS), Rule::Check(ports_are_arrays_of_ports)];

/// One port's rules.
const PORT_RULES: &[Rule] = &[
    Rule::Keys(PORT_KEYS),
    Rule::Strings(&["name", "type", "description"]),
    Rule::NullableStrings(&["fallback", "shape_hint"]),
    Rule::Bools(&["required", "streams"]),
];

/// `structure`'s rules.
const STRUCTURE_RULES: &[Rule] = &[
    Rule::Keys(STRUCTURE_KEYS),
    Rule::StringLists(&["keys"]),
    Rule::Bools(&["dynamic"]),
    Rule::NullableStrings(&["shape_doc"]),
    Rule::Check(facts_are_arrays_of_facts),
];

/// One structure fact's rules.
const FACT_RULES: &[Rule] = &[
    Rule::Keys(FACT_KEYS),
    Rule::Strings(&["name", "type", "from", "doc"]),
    Rule::Numbers(&["minimum", "maximum"]),
    Rule::Check(fact_options_is_an_array),
];

/// `state`'s rules.
const STATE_RULES: &[Rule] =
    &[Rule::Keys(STATE_KEYS), Rule::Check(api_is_an_integer), Rule::Strings(&["signature"])];

/// One control row's rules, in the schema's order.
const CONTROL_RULES: &[Rule] = &[
    Rule::Keys(CONTROL_KEYS),
    Rule::Check(control_kind_is_a_kind),
    Rule::Strings(&[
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
        "effect",
        "settings_in",
    ]),
    Rule::Bools(&["persisted", "multiline", "muted", "editable", "checkable", "enabled"]),
    Rule::Numbers(&["minimum", "maximum", "step", "decimals", "history", "debounce_ms", "lines"]),
    Rule::OneOf { key: "role", allowed: ROLES },
    Rule::OneOf { key: "format", allowed: FORMATS },
    Rule::OneOf { key: "mode", allowed: MODES },
    Rule::Object { key: "show_when", rules: SHOW_WHEN_RULES },
    Rule::Check(options_are_arrays_of_choices),
    Rule::StringLists(&["filters", "columns"]),
];

/// A control's `show_when` rules: which row it watches, and the values that
/// show this one.
const SHOW_WHEN_RULES: &[Rule] =
    &[Rule::Keys(&["control", "values"]), Rule::Strings(&["control"]), Rule::Check(values_is_an_array)];

/// One choice's rules.
const OPTION_RULES: &[Rule] = &[
    Rule::Keys(OPTION_KEYS),
    Rule::Strings(&["label", "doc"]),
    Rule::Check(children_is_an_array),
    Rule::Check(settings_are_controls),
];

/// `format` is present and is [`FORMAT`].
fn format_is_the_contract(object: &Map<String, Value>, _at: &str, problems: &mut Vec<String>) -> bool {
    match object.get("format") {
        Some(Value::String(format)) if format == FORMAT => {}
        Some(other) => problems.push(format!("format: {other}, not \"{FORMAT}\"")),
        None => problems.push("format: missing (required)".into()),
    }
    true
}

/// `kind` is present and is a non-empty string: the one place this contract is
/// stricter than the schema's `minLength: 1` already is.
fn kind_is_a_non_empty_string(object: &Map<String, Value>, _at: &str, problems: &mut Vec<String>) -> bool {
    match object.get("kind") {
        Some(Value::String(kind)) if !kind.is_empty() => {}
        Some(Value::String(_)) => problems.push("kind: empty (minLength 1)".into()),
        Some(other) => problems.push(format!("kind: {other}, not a string")),
        None => problems.push("kind: missing (required)".into()),
    }
    true
}

/// `inputs` and `outputs` inside `ports` are arrays of ports.
fn ports_are_arrays_of_ports(object: &Map<String, Value>, _at: &str, problems: &mut Vec<String>) -> bool {
    for key in ["inputs", "outputs"] {
        let Some(ports) = object.get(key) else { continue };
        let Some(ports) = ports.as_array() else {
            problems.push(format!("ports.{key}: not an array"));
            continue;
        };
        for (index, port) in ports.iter().enumerate() {
            let at = format!("ports.{key}[{index}]");
            let Some(port) = port.as_object() else {
                problems.push(format!("{at}: not an object"));
                continue;
            };
            apply(PORT_RULES, port, &at, problems);
        }
    }
    true
}

/// `structure.facts` is an array of facts.
fn facts_are_arrays_of_facts(object: &Map<String, Value>, _at: &str, problems: &mut Vec<String>) -> bool {
    let Some(facts) = object.get("facts") else { return true };
    let Some(facts) = facts.as_array() else {
        problems.push("structure.facts: not an array".into());
        return true;
    };
    for (index, fact) in facts.iter().enumerate() {
        let at = format!("structure.facts[{index}]");
        match fact.as_object() {
            Some(fact) => apply(FACT_RULES, fact, &at, problems),
            None => problems.push(format!("{at}: not an object")),
        }
    }
    true
}

/// A structure fact's `options` is an array when present.
fn fact_options_is_an_array(object: &Map<String, Value>, at: &str, problems: &mut Vec<String>) -> bool {
    array_or_absent(object, "options", at, problems);
    true
}

/// `controls` is an array of control rows.
fn controls_are_arrays_of_controls(
    object: &Map<String, Value>,
    _at: &str,
    problems: &mut Vec<String>,
) -> bool {
    let Some(controls) = object.get("controls") else { return true };
    let Some(controls) = controls.as_array() else {
        problems.push("controls: not an array".into());
        return true;
    };
    for (index, control) in controls.iter().enumerate() {
        let at = format!("controls[{index}]");
        match control.as_object() {
            Some(control) => apply(CONTROL_RULES, control, &at, problems),
            None => problems.push(format!("{at}: not an object")),
        }
    }
    true
}

/// A control's `kind` is one of the nineteen, or an `x-<vendor>.<kind>`.
fn control_kind_is_a_kind(object: &Map<String, Value>, at: &str, problems: &mut Vec<String>) -> bool {
    match object.get("kind") {
        Some(Value::String(kind)) if is_control_kind(kind) => {}
        Some(Value::String(kind)) => {
            problems.push(format!("{at}.kind: {kind:?} is no control kind and no x-vendor one"));
        }
        Some(other) => problems.push(format!("{at}.kind: {other}, not a string")),
        None => problems.push(format!("{at}.kind: missing (required)")),
    }
    true
}

/// `state.api` is an integer when present.
fn api_is_an_integer(object: &Map<String, Value>, at: &str, problems: &mut Vec<String>) -> bool {
    match object.get("api") {
        None => {}
        Some(Value::Number(number)) if number.is_i64() || number.is_u64() => {}
        Some(other) => problems.push(format!("{}: {other}, not an integer", field(at, "api"))),
    }
    true
}

/// `capabilities` is a list of strings when present.
fn capabilities_is_a_string_list(object: &Map<String, Value>, _at: &str, problems: &mut Vec<String>) -> bool {
    if let Some(capabilities) = object.get("capabilities") {
        strings_of(capabilities, "capabilities", problems);
    }
    true
}

/// `examples` is an array of objects when present.
fn examples_is_an_array_of_objects(
    object: &Map<String, Value>,
    _at: &str,
    problems: &mut Vec<String>,
) -> bool {
    if let Some(examples) = object.get("examples") {
        match examples.as_array() {
            Some(items) if items.iter().all(Value::is_object) => {}
            _ => problems.push("examples: not an array of objects".into()),
        }
    }
    true
}

/// `options` is an array of choices.
///
/// The table's one stopper: a control whose `options` is not an array has no
/// option rows to check, and the schema's own order stops there.
fn options_are_arrays_of_choices(object: &Map<String, Value>, at: &str, problems: &mut Vec<String>) -> bool {
    let Some(options) = object.get("options") else { return true };
    let Some(options) = options.as_array() else {
        problems.push(format!("{at}.options: not an array"));
        return false;
    };
    for (choice, option) in options.iter().enumerate() {
        let path = format!("{at}.options[{choice}]");
        match option.as_object() {
            Some(option) => apply(OPTION_RULES, option, &path, problems),
            None => problems.push(format!("{path}: not an object")),
        }
    }
    true
}

/// A `show_when`'s `values` is an array when present.
fn values_is_an_array(object: &Map<String, Value>, at: &str, problems: &mut Vec<String>) -> bool {
    array_or_absent(object, "values", at, problems);
    true
}

/// An option's `children` is an array when present.
fn children_is_an_array(object: &Map<String, Value>, at: &str, problems: &mut Vec<String>) -> bool {
    array_or_absent(object, "children", at, problems);
    true
}

/// An option's `settings` are control rows.
fn settings_are_controls(object: &Map<String, Value>, at: &str, problems: &mut Vec<String>) -> bool {
    array_or_absent(object, "settings", at, problems);
    for (i, row) in object.get("settings").and_then(Value::as_array).into_iter().flatten().enumerate() {
        let path = format!("{at}.settings[{i}]");
        match row.as_object() {
            Some(row) => apply(CONTROL_RULES, row, &path, problems),
            None => problems.push(format!("{path}: not an object")),
        }
    }
    true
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

/// Each of *keys* is a number when present.
fn numbers(object: &Map<String, Value>, keys: &[&str], at: &str, problems: &mut Vec<String>) {
    for &key in keys {
        match object.get(key) {
            None | Some(Value::Number(_)) => {}
            Some(other) => problems.push(format!("{}: {other}, not a number", field(at, key))),
        }
    }
}

/// *key* is an array when present.
fn array_or_absent(object: &Map<String, Value>, key: &str, at: &str, problems: &mut Vec<String>) {
    if let Some(value) = object.get(key) {
        if !value.is_array() {
            problems.push(format!("{}: not an array", field(at, key)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_schema_copy_is_the_declaration_contract() {
        let schema = schema();
        assert_eq!(schema["$id"], "weave-declaration 2.0");
        assert_eq!(schema["properties"]["format"]["const"], FORMAT);
    }

    #[test]
    fn a_controls_effect_is_a_string_and_a_state_api_is_an_integer() {
        let problems = violations(&json!({
            "format": FORMAT,
            "kind": "k",
            "controls": [{"kind": "text", "name": "a", "effect": 1}],
            "state": {"api": 1.5},
        }));
        assert_eq!(
            problems,
            vec![
                "controls[0].effect: 1, not a string".to_string(),
                "state.api: 1.5, not an integer".to_string(),
            ]
        );
        let ok = violations(&json!({
            "format": FORMAT,
            "kind": "k",
            "controls": [{"kind": "text", "name": "a", "effect": "write"}],
            "state": {"api": 2},
        }));
        assert!(ok.is_empty(), "{ok:?}");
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
            "ports": {"outputs": [{"name": "plan", "type": "silk_plan"}]},
        }));
        assert_eq!(
            problems,
            vec![
                "meta.tags: not a list of strings".to_string(),
                "state.api: \"one\", not an integer".to_string()
            ]
        );
        let problems = violations(&json!({
            "format": FORMAT,
            "kind": "k",
            "ports": {"inputs": [{"name": "x", "datatype": "string"}]},
        }));
        assert_eq!(problems, vec!["ports.inputs[0].datatype: not a field of this contract".to_string()]);
    }
}
