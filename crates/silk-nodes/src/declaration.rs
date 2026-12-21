// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Reading a declaration, and holding a saved control map to it (§19.1).
//!
//! A declaration is data (R3), so this module is a set of readers rather than a
//! type: `kind`, `supersedes`, the ports, the controls. On top of them sits
//! [`control_violations`], the check a `.weave` fixture makes — in the library
//! rather than in the test, so Weave's own validators can call it too: every name
//! a saved node's `params` carries is a control of the kind, and every value is
//! what that control (or its port type) carries.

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
///
/// A v7 declaration carries none — a V6 class is refused by name through
/// [`crate::registry::is_legacy_v6_class`] rather than aliased onto a kind — so
/// this reader exists for the check that says so.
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
        .get("ports")
        .and_then(|ports| ports.get(key))
        .and_then(Value::as_array)
        .map(|ports| {
            ports
                .iter()
                .filter_map(|port| {
                    Some(Port { name: port.get("name")?.as_str()?, datatype: port.get("type")?.as_str()? })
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

/// Every way a saved control map disagrees with its kind's declaration.
///
/// *values* is what a node saves in `params`: an object of control name to
/// value. A name the declaration has no control for is a problem — a saved graph
/// may only carry controls the kind still has, or the value goes nowhere. A value
/// is checked against the control's port type when it declares one (`silk_plan`,
/// `dirpath_list`, …), else against its control kind (`int` is an integer,
/// `choice` is one of its options, …). `null` always passes: it is "not set".
pub fn control_violations(declaration: &Value, values: &Value) -> Vec<String> {
    let Some(values) = values.as_object() else {
        return vec![format!("params: not an object ({values})")];
    };
    let controls = controls(declaration);
    let mut problems = Vec::new();
    for (name, value) in values {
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn declaration() -> Value {
        json!({
            "format": "weave-declaration-2",
            "kind": "silk.example",
            "meta": {"name": "Example"},
            "ports": {
                "inputs": [{"name": "root", "type": "string"}],
                "outputs": [{"name": "plan", "type": "silk_plan"}],
            },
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
        assert_eq!(supersedes(&declaration), Vec::<&str>::new());
        assert_eq!(inputs(&declaration)[0].datatype, "string");
        assert_eq!(outputs(&declaration)[0].datatype, "silk_plan");
        assert_eq!(controls(&declaration).len(), 3);
        assert_eq!(control(&declaration, "mode").unwrap().options.len(), 2);
        assert!(control(&declaration, "absent").is_none());
    }

    #[test]
    fn a_saved_map_must_land_on_controls_and_their_types() {
        let declaration = declaration();
        assert!(control_violations(&declaration, &json!({"mode": "a", "n": 1, "name": "x"})).is_empty());
        assert!(control_violations(&declaration, &json!({"mode": null})).is_empty());
        assert!(control_violations(&declaration, &json!({})).is_empty());

        let problems = control_violations(&declaration, &json!({"mode": "c", "n": "1", "gone": 1}));
        assert_eq!(problems.len(), 3, "{problems:?}");
        assert!(problems.iter().any(|p| p.starts_with("gone: not a control")), "{problems:?}");
        assert!(problems.iter().any(|p| p.contains("not one of its options")), "{problems:?}");
        assert!(problems.iter().any(|p| p.contains("not an integer")), "{problems:?}");
    }

    #[test]
    fn a_silk_port_type_wins_over_the_control_kind() {
        let declaration = json!({
            "format": "weave-declaration-2",
            "kind": "k",
            "controls": [{"kind": "text", "name": "roots", "datatype": "dirpath_list"}],
        });
        assert!(control_violations(&declaration, &json!({"roots": ["a"]})).is_empty());
        let problems = control_violations(&declaration, &json!({"roots": "a"}));
        assert_eq!(problems.len(), 1);
        assert!(problems[0].contains("folder paths"), "{problems:?}");
    }

    #[test]
    fn a_map_that_is_not_an_object_is_named() {
        let problems = control_violations(&declaration(), &json!([1, 2]));
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("not an object"), "{problems:?}");
    }
}
