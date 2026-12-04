// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Silk's native v7 fixtures: every `.weave` graph in `fixtures/v7/`.
//!
//! A fixture is a `weave-document-1` file as Weave writes one — `format`, the
//! nodes with their document part (ports, layout and saved `params`), the
//! `connections`, and `groups` — so it is the file a person would open, not a
//! dialect of it. Four checks hold each of them to the crate:
//!
//! 1. it is a session file, with nodes and wires in it;
//! 2. every node names a **v7** kind — a `silk.*` id `kind()` resolves, and not
//!    one of the 40 V6 classes [`LEGACY_V6_CLASSES`] refuses;
//! 3. every saved control is one the kind declares, carrying what that control
//!    carries (`declaration::control_violations`);
//! 4. every wire joins a declared output to a declared input of the same
//!    datatype — an exact match, `any`, or one of `silk.model_fallback`'s grown
//!    `model_N` members — so a graph that passes here loads in Weave with no
//!    dropped wire.
//!
//! One more check builds each kind's kernel and round-trips its state, so a
//! fixture never names a kind whose constructor or state handling is broken.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde_json::Value;
use silk_nodes::kinds::model_fallback::{GROWTH_PREFIX, MEMBER_TYPE};
use silk_nodes::{control_violations, declaration, is_legacy_v6_class, kind, KindEntry, LEGACY_V6_CLASSES};

/// The fixtures this suite knows about.
///
/// Named rather than discovered, so deleting one is a failure and not a smaller
/// suite: the four are the four graphs the plan's §18 pass ships.
const FIXTURES: &[&str] = &[
    "classifier_kg_pipeline.weave",
    "orchestrator_workers.weave",
    "prompt_agent_chat.weave",
    "toolbox_role_agent.weave",
];

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/v7")
}

/// Every fixture, parsed, by file name.
fn fixtures() -> Vec<(String, Value)> {
    let dir = fixtures_dir();
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "weave") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let document: Value =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: not JSON: {e}", path.display()));
        out.push((path.file_name().unwrap().to_string_lossy().into_owned(), document));
    }
    out.sort_by(|left, right| left.0.cmp(&right.0));
    out
}

/// One node entry, read as a session file writes it.
struct Node<'a> {
    uid: &'a str,
    class: &'a str,
    document: &'a Value,
}

fn nodes<'a>(document: &'a Value) -> Vec<Node<'a>> {
    document["nodes"]
        .as_array()
        .unwrap_or_else(|| panic!("no \"nodes\" list"))
        .iter()
        .map(|entry| {
            let doc = &entry["document"];
            Node {
                uid: doc["uid"].as_str().or_else(|| entry["id"].as_str()).unwrap_or_default(),
                class: doc["class"].as_str().or_else(|| entry["class"].as_str()).unwrap_or_default(),
                document: doc,
            }
        })
        .collect()
}

/// The kind a node names, resolved — the panic naming the fixture and the node.
fn entry_of(fixture: &str, uid: &str, class: &str) -> &'static KindEntry {
    kind(class)
        .unwrap_or_else(|| panic!("{fixture}: node {uid} names {class:?}, which is not a registered v7 kind"))
}

/// The datatype a kind declares for *port*, or the grown slot's type.
///
/// `silk.model_fallback` grows `model_1`, `model_2`, … past its declaration's two
/// members (§15.1 row 22), and every grown slot carries a `model_handle`.
fn input_type(entry: &KindEntry, port: &str) -> Option<String> {
    let declaration = entry.declaration();
    if let Some(found) = declaration::inputs(&declaration).into_iter().find(|found| found.name == port) {
        return Some(found.datatype.to_string());
    }
    let dynamic = declaration["structure"]["dynamic"].as_bool().unwrap_or(false);
    let grown = port
        .strip_prefix(GROWTH_PREFIX)
        .and_then(|rest| rest.strip_prefix('_'))
        .filter(|digits| !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()));
    (entry.id == "silk.model_fallback" && dynamic && grown.is_some()).then(|| MEMBER_TYPE.to_string())
}

/// The datatype a kind declares for the output *port*.
fn output_type(entry: &KindEntry, port: &str) -> Option<String> {
    declaration::outputs(&entry.declaration())
        .into_iter()
        .find(|found| found.name == port)
        .map(|found| found.datatype.to_string())
}

/// Whether a wire of *source* may feed *target*: the same datatype, or either
/// side `any` (what a `Generic` port accepts).
fn compatible(source: &str, target: &str) -> bool {
    source == target || source == "any" || target == "any"
}

#[test]
fn every_fixture_is_a_session_file() {
    let found: BTreeSet<String> = fixtures().into_iter().map(|(name, _)| name).collect();
    let expected: BTreeSet<String> = FIXTURES.iter().map(|name| name.to_string()).collect();
    assert_eq!(found, expected, "{}: the fixture set", fixtures_dir().display());

    for (name, document) in fixtures() {
        assert_eq!(document["format"], "weave-document-1", "{name}: not a session file");
        let entries = document["nodes"].as_array().unwrap_or_else(|| panic!("{name}: no nodes"));
        assert!(!entries.is_empty(), "{name}: no nodes");
        let wires = document["connections"].as_array().unwrap_or_else(|| panic!("{name}: no wires"));
        assert!(!wires.is_empty(), "{name}: no wires");
        assert_eq!(document["groups"], serde_json::json!([]), "{name}: groups is a list");
        let mut uids = BTreeSet::new();
        for entry in entries {
            let uid = entry["document"]["uid"].as_str().unwrap_or_default();
            assert!(!uid.is_empty(), "{name}: a node without a uid");
            assert!(uids.insert(uid), "{name}: uid {uid} appears twice");
        }
    }
}

#[test]
fn every_node_names_a_v7_silk_kind() {
    let legacy: BTreeSet<&str> = LEGACY_V6_CLASSES.iter().map(|class| class.class).collect();
    for (name, document) in fixtures() {
        for node in nodes(&document) {
            assert_eq!(
                node.class,
                node.document["class"].as_str().unwrap_or_default(),
                "{name}: {}",
                node.uid
            );
            assert!(node.class.starts_with("silk."), "{name}: {} is not a v7 Silk class", node.class);
            assert!(!legacy.contains(node.class), "{name}: {} is a V6 class", node.class);
            let entry = entry_of(&name, node.uid, node.class);
            assert_eq!(entry.id, node.class);
            assert!(!is_legacy_v6_class(node.class), "{name}: {} must be refused as a V6 class", node.class);
        }
    }
}

#[test]
fn every_saved_control_is_one_the_kind_declares() {
    for (name, document) in fixtures() {
        for node in nodes(&document) {
            let entry = entry_of(&name, node.uid, node.class);
            let declaration = entry.declaration();
            let params = node.document.get("params").cloned().unwrap_or_else(|| serde_json::json!({}));
            let problems = control_violations(&declaration, &params);
            assert!(problems.is_empty(), "{name}: {}: {problems:#?}", node.class);
            // A node saves what it persists: a display or an action control is
            // drawn from the declaration and has nothing to restore.
            for saved in params.as_object().into_iter().flatten().map(|(key, _)| key) {
                let control = declaration::control(&declaration, saved)
                    .unwrap_or_else(|| panic!("{name}: {}: {saved} is not a control", node.class));
                assert!(control.persisted, "{name}: {}: {saved} is not a persisted control", node.class);
            }
        }
    }
}

#[test]
fn every_wire_joins_declared_ports_of_compatible_type() {
    for (name, document) in fixtures() {
        let nodes: BTreeMap<String, Node<'_>> =
            nodes(&document).into_iter().map(|node| (node.uid.to_string(), node)).collect();
        for wire in document["connections"].as_array().into_iter().flatten() {
            let field = |key: &str| wire[key].as_str().unwrap_or("").to_string();
            assert_eq!(field("type"), "NodeTrace", "{name}: a wire that is not a node trace");
            let (source, target) = (field("source_node_id"), field("target_node_id"));
            let from = nodes.get(&source).unwrap_or_else(|| panic!("{name}: no node {source}"));
            let to = nodes.get(&target).unwrap_or_else(|| panic!("{name}: no node {target}"));
            let (from_entry, to_entry) =
                (entry_of(&name, from.uid, from.class), entry_of(&name, to.uid, to.class));
            let (output, input) = (field("source_port_name"), field("target_port_name"));
            let source_type = output_type(from_entry, &output)
                .unwrap_or_else(|| panic!("{name}: {} has no declared output {output:?}", from.class));
            let target_type = input_type(to_entry, &input)
                .unwrap_or_else(|| panic!("{name}: {} has no declared input {input:?}", to.class));
            assert!(
                compatible(&source_type, &target_type),
                "{name}: {} .{output} ({source_type}) cannot feed {} .{input} ({target_type})",
                from.class,
                to.class
            );
        }
    }
}

#[test]
fn every_kind_in_a_fixture_builds_and_round_trips_its_state() {
    for (name, document) in fixtures() {
        for node in nodes(&document) {
            let entry = entry_of(&name, node.uid, node.class);
            let mut kernel = (entry.make)();
            assert_eq!(
                declaration::kind(&entry.declaration()),
                Some(entry.id),
                "{name}: {}: the kernel is registered under another kind",
                node.class
            );
            let saved = kernel.get_state();
            kernel.set_state(&saved);
            assert_eq!(
                kernel.get_state(),
                saved,
                "{name}: {}: set_state(get_state()) is not the state it saved",
                node.class
            );
            // A node that was never recorded restores from nothing, and must not
            // read as a panicking or half-built node.
            kernel.set_state(&Value::Null);
        }
    }
}
