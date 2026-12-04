// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Reading a declaration, and holding a migrated state to it (§18, §19.1).
//!
//! A declaration is data (R3), so this module is a set of readers rather than a
//! type: `kind`, `supersedes`, the ports, the controls. On top of them sit the
//! two checks the fixture harness makes, in the library rather than in the test
//! so a later kind's worker can call them too:
//!
//! * [`migrated_violations`] — every name a migration produced is a control of
//!   the kind, and every value is what that control (or its port type) carries;
//! * [`port_violations`] — a V6 document's `[name, type]` ports agree with the
//!   declaration's, allowing for the ports a migration drops or renames
//!   (Python's `migrate_state` popping `inference_settings`, `stop`/`clear`
//!   becoming `run`).

use serde_json::Value;

use crate::ports;

/// One port of a declaration.
#[derive(Clone, Debug, PartialEq)]
pub struct Port<'a> {
    /// The port's name.
    pub name: &'a str,
    /// Its datatype, as declared.
    pub datatype: &'a str,
}

/// One control of a declaration.
#[derive(Clone, Debug, PartialEq)]
pub struct Control<'a> {
    /// The control's name; `None` for a layout row.
    pub name: Option<&'a str>,
    /// Its kind (`text`, `choice`, `action`, …).
    pub kind: &'a str,
    /// The datatype it carries, when it declares one.
    pub datatype: Option<&'a str>,
    /// Whether the node saves it.
    pub persisted: bool,
    /// A choice's option values, in form order.
    pub options: Vec<&'a Value>,
}

/// The declaration's `kind`.
pub fn kind(declaration: &Value) -> Option<&str> {
    declaration.get("kind").and_then(Value::as_str)
}

/// The class names this kind replaces (§15.1's `supersedes`).
pub fn supersedes(declaration: &Value) -> Vec<&str> {
    declaration
        .get("meta")
        .and_then(|meta| meta.get("supersedes"))
        .and_then(Value::as_array)
        .map(|names| names.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

/// The declaration's inputs, in form order.
pub fn inputs(declaration: &Value) -> Vec<Port<'_>> {
    ports_of(declaration, "inputs")
}

/// The declaration's outputs, in form order.
pub fn outputs(declaration: &Value) -> Vec<Port<'_>> {
    ports_of(declaration, "outputs")
}

fn ports_of<'a>(declaration: &'a Value, key: &str) -> Vec<Port<'a>> {
    declaration
        .get(key)
        .and_then(Value::as_array)
        .map(|ports| {
            ports
                .iter()
                .filter_map(|port| {
                    Some(Port {
                        name: port.get("name")?.as_str()?,
                        datatype: port.get("datatype")?.as_str()?,
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The declaration's control rows, layout rows included.
pub fn controls(declaration: &Value) -> Vec<Control<'_>> {
    declaration
        .get("controls")
        .and_then(Value::as_array)
        .map(|controls| {
            controls
                .iter()
                .filter_map(|control| {
                    Some(Control {
                        name: control.get("name").and_then(Value::as_str),
                        kind: control.get("kind")?.as_str()?,
                        datatype: control.get("datatype").and_then(Value::as_str),
                        persisted: control.get("persisted").and_then(Value::as_bool).unwrap_or(false),
                        options: control
                            .get("options")
                            .and_then(Value::as_array)
                            .map(|options| options.iter().filter_map(|option| option.get("value")).collect())
                            .unwrap_or_default(),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The control called *name*, if the declaration has one.
pub fn control<'a>(declaration: &'a Value, name: &str) -> Option<Control<'a>> {
    controls(declaration).into_iter().find(|control| control.name == Some(name))
}

/// Every way a migrated state disagrees with its kind's declaration.
///
/// *state* is what a `migrate_state` produced: an object of control name to
/// value. A name the declaration has no control for is a problem — the point of
/// the table is that a V6 name becomes a control name, never nothing. A value
/// is checked against the control's port type when it declares one (`silk_plan`,
/// `dirpath_list`, …), else against its control kind (`int` is an integer,
/// `choice` is one of its options, …). `null` always passes: it is "not set".
pub fn migrated_violations(declaration: &Value, state: &Value) -> Vec<String> {
    let Some(state) = state.as_object() else {
        return vec![format!("state: not an object ({state})")];
    };
    let controls = controls(declaration);
    let mut problems = Vec::new();
    for (name, value) in state {
        let Some(control) = controls.iter().find(|control| control.name == Some(name.as_str())) else {
            problems.push(format!("{name}: not a control of this kind"));
            continue;
        };
        if let Err(message) = check_value(control, value) {
            problems.push(format!("{name}: {message}"));
        }
    }
    problems
}

/// Whether *value* is what *control* carries.
fn check_value(control: &Control<'_>, value: &Value) -> Result<(), String> {
    if value.is_null() {
        return Ok(());
    }
    if let Some(datatype) = control.datatype {
        if ports::is_silk_port_type(datatype) {
            return ports::validate(datatype, value).map_err(|error| error.message);
        }
        if let Some(problem) = check_builtin(datatype, value) {
            return Err(problem);
        }
    }
    match control.kind {
        "int" => expect(value, "an integer", Value::is_i64),
        "float" => expect(value, "a number", Value::is_number),
        "bool" => expect(value, "a boolean", Value::is_boolean),
        "text" | "path" | "markdown" | "code" => expect(value, "text", Value::is_string),
        "list" => expect(value, "a list", Value::is_array),
        "choice" => {
            if control.options.is_empty() {
                return expect(value, "text", Value::is_string);
            }
            if control.options.contains(&value) {
                Ok(())
            } else {
                Err(format!(
                    "is {value}, which is not one of its options ({})",
                    control.options.iter().map(|option| option.to_string()).collect::<Vec<_>>().join(", ")
                ))
            }
        }
        _ => Ok(()),
    }
}

/// The Weave type names a control may declare (`string`, `int`, `any`, …).
fn check_builtin(datatype: &str, value: &Value) -> Option<String> {
    match datatype.to_ascii_lowercase().as_str() {
        "string" | "str" => (!value.is_string()).then(|| format!("is {value}, not text")),
        "int" | "integer" => (!value.is_i64()).then(|| format!("is {value}, not an integer")),
        "float" | "number" => (!value.is_number()).then(|| format!("is {value}, not a number")),
        "bool" | "boolean" => (!value.is_boolean()).then(|| format!("is {value}, not a boolean")),
        "dict" | "map" => (!value.is_object()).then(|| format!("is {value}, not a map")),
        _ => None,
    }
}

fn expect(value: &Value, what: &str, test: fn(&Value) -> bool) -> Result<(), String> {
    if test(value) {
        Ok(())
    } else {
        Err(format!("is {value}, not {what}"))
    }
}

/// Every way a V6 document's recorded ports disagree with the declaration.
///
/// `document` is a V6 node document (`{"inputs": [[name, type], …], "outputs":
/// …}`). *dropped* and *renamed* are the migration's port tables, from the
/// kind's registry entry: Python's `migrate_state` drops a port a wire should no
/// longer reach (the Agent's `inference_settings`) and renames one whose value
/// moved (`stop`/`clear` → `run`).
///
/// A V6 type is compared case-insensitively and through two aliases the same
/// repository writes both ways: `Generic` is `any`, and `gguf_model` is
/// `model_handle` (§18: renamed 2026-09-18, accepted as an alias).
pub fn port_violations(
    declaration: &Value,
    document: &Value,
    dropped: &[&str],
    renamed: &[(&str, &str)],
) -> Vec<String> {
    let mut problems = Vec::new();
    for (key, declared, output) in
        [("inputs", inputs(declaration), false), ("outputs", outputs(declaration), true)]
    {
        let Some(recorded) = document.get(key).and_then(Value::as_array) else {
            continue;
        };
        for (index, pair) in recorded.iter().enumerate() {
            let (Some(name), Some(datatype)) =
                (pair.get(0).and_then(Value::as_str), pair.get(1).and_then(Value::as_str))
            else {
                problems.push(format!("{key}[{index}]: not a [name, type] pair ({pair})"));
                continue;
            };
            if dropped.contains(&name) {
                continue;
            }
            let name = renamed.iter().find(|(from, _)| *from == name).map(|(_, to)| *to).unwrap_or(name);
            let found = declared.iter().find(|port| port.name == name);
            let Some(found) = found else {
                problems.push(format!(
                    "{key}[{index}]: '{name}' is no {} of this kind",
                    if output { "output" } else { "input" }
                ));
                continue;
            };
            if normalise(datatype) != normalise(found.datatype) {
                problems.push(format!(
                    "{key}[{index}]: '{name}' is {datatype} in V6 and {} here",
                    found.datatype
                ));
            }
        }
    }
    problems
}

/// A type name as both repositories may spell it, and as a v7 declaration may
/// narrow it.
///
/// Three rules, all of them "the same wire":
///
/// * `Generic` is `any`, the name the same repository writes both ways;
/// * `gguf_model` is the old name of `model_handle` (§18: renamed 2026-09-18,
///   accepted as an alias);
/// * a **v7 port type that narrows a V6 one** still speaks the wire V6 recorded:
///   `events` for a `dict` (the four event sinks' `event` port) and
///   `embedder_model` for a `model_handle` (the two loaders' `model_obj`, and
///   the Knowledge Graph's `embedder`). A V6 fixture describes what Python
///   carried — one `dict`, one chat handle — and a declared type that says more
///   about the same value is an upgrade, not a drift. It is written here, once,
///   so the allowance is visible instead of being nine unexplained waivers.
fn normalise(name: &str) -> String {
    match name.to_ascii_lowercase().as_str() {
        "generic" => "any".to_string(),
        "gguf_model" | "embedder_model" => "model_handle".to_string(),
        "events" => "dict".to_string(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn declaration() -> Value {
        json!({
            "format": "weave-declaration-1",
            "kind": "silk.example",
            "meta": {"supersedes": ["SilkExampleNode"]},
            "inputs": [{"name": "root", "datatype": "string"}],
            "outputs": [{"name": "plan", "datatype": "silk_plan"}],
            "controls": [
                {"kind": "choice", "name": "mode", "persisted": true, "datatype": "string",
                 "options": [{"label": "a", "value": "a"}, {"label": "b", "value": "b"}]},
                {"kind": "int", "name": "n", "persisted": true},
                {"kind": "text", "name": "name", "persisted": true},
            ],
        })
    }

    #[test]
    fn the_readers_read() {
        let declaration = declaration();
        assert_eq!(kind(&declaration), Some("silk.example"));
        assert_eq!(supersedes(&declaration), vec!["SilkExampleNode"]);
        assert_eq!(outputs(&declaration)[0].datatype, "silk_plan");
        assert_eq!(controls(&declaration).len(), 3);
        assert_eq!(control(&declaration, "mode").unwrap().options.len(), 2);
        assert!(control(&declaration, "absent").is_none());
    }

    #[test]
    fn a_migrated_state_must_land_on_controls_and_their_types() {
        let declaration = declaration();
        assert!(migrated_violations(&declaration, &json!({"mode": "a", "n": 1, "name": "x"})).is_empty());
        assert!(migrated_violations(&declaration, &json!({"mode": null})).is_empty());

        let problems = migrated_violations(&declaration, &json!({"mode": "c", "n": "1", "gone": 1}));
        assert_eq!(problems.len(), 3, "{problems:?}");
        assert!(problems[0].contains("is no"), "{problems:?}");
        assert!(problems.iter().any(|p| p.starts_with("gone: not a control")), "{problems:?}");
    }

    #[test]
    fn a_silk_port_type_wins_over_the_control_kind() {
        let declaration = json!({
            "format": "weave-declaration-1",
            "kind": "k",
            "controls": [{"kind": "text", "name": "roots", "datatype": "dirpath_list"}],
        });
        assert!(migrated_violations(&declaration, &json!({"roots": ["a"]})).is_empty());
        let problems = migrated_violations(&declaration, &json!({"roots": "a"}));
        assert_eq!(problems.len(), 1);
        assert!(problems[0].contains("folder paths"), "{problems:?}");
    }

    #[test]
    fn v6_ports_agree_through_case_aliases_and_the_migration_tables() {
        let declaration = declaration();
        let document = json!({
            "inputs": [["root", "String"], ["inference_settings", "Dict"], ["stopp", "String"], ["gone", "Dict"]],
            "outputs": [["plan", "silk_plan"]],
        });
        let problems =
            port_violations(&declaration, &document, &["inference_settings"], &[("stopp", "root")]);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("'gone' is no input of this kind"), "{problems:?}");
    }

    #[test]
    fn a_v6_type_that_disagrees_is_named() {
        let declaration = declaration();
        let document = json!({"inputs": [["root", "Dict"]], "outputs": [["plan", "Generic"]]});
        let problems = port_violations(&declaration, &document, &[], &[]);
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert!(problems[0].contains("is Dict in V6 and string here"), "{problems:?}");
        assert!(problems[1].contains("is Generic in V6 and silk_plan here"), "{problems:?}");
    }

    #[test]
    fn gguf_model_is_the_old_name_of_model_handle() {
        assert_eq!(normalise("gguf_model"), normalise("model_handle"));
        assert_eq!(normalise("Generic"), normalise("any"));
        assert_eq!(normalise("String"), normalise("string"));
    }

    #[test]
    fn a_v7_port_type_that_narrows_a_v6_one_still_agrees_with_it() {
        // The four event sinks: `dict` in V6, `events` here.
        assert_eq!(normalise("events"), normalise("dict"));
        // The two loaders' `model_obj` and the Knowledge Graph's `embedder`.
        assert_eq!(normalise("embedder_model"), normalise("model_handle"));
        // The narrowing is one way: a declared `dict` under a V6 `events` is
        // impossible, but a declared `model_handle` under a V6 `embedder_model`
        // would be a widened, different wire, so the pair is not swapped.
        assert_ne!(normalise("embedder_model"), normalise("events"), "two narrowings, two wires");
        let declaration = json!({
            "format": "weave-declaration-1",
            "kind": "k",
            "inputs": [{"name": "event", "datatype": "events"},
                       {"name": "embedder", "datatype": "embedder_model"}],
        });
        let document = json!({"inputs": [["event", "Dict"], ["embedder", "model_handle"]]});
        assert!(port_violations(&declaration, &document, &[], &[]).is_empty());
        // A different wire is still named.
        let document = json!({"inputs": [["event", "model_handle"]]});
        let problems = port_violations(&declaration, &document, &[], &[]);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("is model_handle in V6 and events here"), "{problems:?}");
    }
}
