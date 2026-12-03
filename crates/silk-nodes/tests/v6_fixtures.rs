// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The V6 fixture harness (SILK_RUST_PLAN §18, §19.1; M-S9a's gate).
//!
//! Three sources of V6 nodes:
//!
//! * `fixtures/v6/silk_test_v01.json` and `silk_test_v02.json` — two real V6
//!   `.weave` documents saved by Python Silk, scrubbed and committed (§18);
//! * `fixtures/v6/kinds/*.json` — one fixture per kind, a fresh instance with its
//!   default state, written by `crates/silk-nodes/export_v6.py`.
//!
//! For every Silk node in them (the `weave.library` nodes are Weave's, not
//! Silk's, and are skipped):
//!
//! 1. find the kind by `supersedes` (or by an alias, with its role);
//! 2. run the kind's `migrate_state`;
//! 3. check that every name the migration produced is a control of the kind and
//!    every value is what that control or its port type carries;
//! 4. check the V6 document's `[name, type]` ports against the declaration's,
//!    allowing for the ports a migration drops or renames.
//!
//! A class whose kind is not written yet is **pending**, not failing: it joins
//! [`PENDING`], and that constant must equal the set the fixtures produce — so
//! writing a kind makes this test fail until the class is taken off the list,
//! and a fixture that stops being pending cannot be forgotten either.

use std::collections::BTreeSet;
use std::path::PathBuf;

use serde_json::Value;
use silk_nodes::{declaration, kind, kind_for_class, migrated_violations, port_violations};

/// The 39 V6 classes no kind replaces yet, in class-name order.
///
/// M-S9a writes one kind (`silk.task`) as the worked example; the rest are this
/// list, and every one of them is a row of §15.1. A kind whose class is missing
/// from here fails the harness, and this list must shrink as they are written:
/// the next worker takes its class off it.
const PENDING: &[&str] = &[
    "AgentInferenceSettingsNode",
    "ChatDisplayNode",
    "ClassifierLoaderNode",
    "EmbedderLoaderNode",
    "GGUFLNode",
    "JevLoaderNode",
    "OnnxLoaderNode",
    "PoolMonitorNode",
    "RerankerLoaderNode",
    "SilkAgentNode",
    "SilkClassifierNode",
    "SilkConverterSettingsNode",
    "SilkDocumentConverterNode",
    "SilkEndpointNode",
    "SilkEnsembleNode",
    "SilkExcelConverterNode",
    "SilkHFCacheNode",
    "SilkHFDownloadNode",
    "SilkHookMonitorNode",
    "SilkJatsConverterNode",
    "SilkKnowledgeGraphNode",
    "SilkMCPAggregatorNode",
    "SilkMCPServerNode",
    "SilkModelEndpointNode",
    "SilkModelFallbackNode",
    "SilkModelNode",
    "SilkOnnxEmbedderNode",
    "SilkOnnxRerankerNode",
    "SilkOpenCodeGoNode",
    "SilkOpenCodeZenNode",
    "SilkOrchestratorNode",
    "SilkPlanViewerNode",
    "SilkPromptNode",
    "SilkRoleNode",
    "SilkTaskHubNode",
    "SilkToolBoxNode",
    "SilkToolSetNode",
    "SilkWorkerNode",
    "ToolchainNode",
];

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/v6")
}

/// Every node of every fixture, with the file it came from.
fn nodes() -> Vec<(PathBuf, Value)> {
    let root = fixtures();
    let mut out = Vec::new();
    let mut paths = vec![root.join("silk_test_v01.json"), root.join("silk_test_v02.json")];
    let kinds = root.join("kinds");
    let mut extra: Vec<PathBuf> = std::fs::read_dir(&kinds)
        .unwrap_or_else(|e| panic!("{}: {e}", kinds.display()))
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .collect();
    extra.sort();
    paths.extend(extra);
    for path in paths {
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let document: Value =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: not JSON: {e}", path.display()));
        match (&path, &document) {
            // A whole session: its nodes are under "nodes".
            (path, Value::Object(object)) if object.contains_key("nodes") => {
                for node in document["nodes"].as_array().expect("nodes is an array") {
                    out.push((path.clone(), node.clone()));
                }
            }
            // A per-kind fixture: one node.
            (path, Value::Object(object)) if object.contains_key("document") => {
                out.push((path.clone(), document));
            }
            (path, _) => panic!("{}: neither a session nor a node document", path.display()),
        }
    }
    out
}

/// Whether *suite* is one of Silk's (a `weave.library` node is not).
fn is_silk(suite: &str) -> bool {
    suite.starts_with("weave.plugins.silk.")
}

#[test]
fn every_fixture_node_migrates_or_is_pending() {
    let mut pending: BTreeSet<String> = BTreeSet::new();
    let mut checked: Vec<String> = Vec::new();
    let mut skipped: BTreeSet<String> = BTreeSet::new();
    for (path, node) in nodes() {
        let Some(class) = node["class"].as_str() else {
            panic!("{}: a node with no class: {node}", path.display());
        };
        // §15.1's inventory decides, not the `suite` field: one node in
        // `silk_test_v01.json` carries no suite at all (it was never recorded),
        // and a `weave.library` class is one the inventory does not list.
        let Some(found) = kind_for_class(class) else {
            assert!(
                !is_silk(node["suite"].as_str().unwrap_or_default()),
                "{}: '{class}' is one of Silk's own and no row of §15.1 claims it",
                path.display()
            );
            skipped.insert(class.to_string());
            continue;
        };
        let Some(entry) = kind(found.kind) else {
            pending.insert(class.to_string());
            continue;
        };

        // 1. the migration, from the version the file saved.
        let from = u32::try_from(node["version"].as_u64().unwrap_or(1)).unwrap_or(u32::MAX);
        let state = node.get("state").cloned().unwrap_or(Value::Null);
        let migrated = (entry.migrate)(from, state);
        if let Some(role) = found.role {
            // An alias pins its role, as the registry's own path does.
            let (_, aliased) =
                silk_nodes::migrate_for_class(class, from, node.get("state").cloned().unwrap_or(Value::Null))
                    .expect("the class resolved a moment ago");
            assert_eq!(aliased.get("role"), Some(&Value::String(role.to_string())));
        }

        let declaration = entry.declaration();
        // 2. and 3. the controls it produced, and their values.
        let controls = migrated_violations(&declaration, &migrated);
        assert!(
            controls.is_empty(),
            "{}: {class} ({}) migrated to controls the declaration does not carry: {controls:#?}",
            path.display(),
            entry.id
        );
        // 4. the ports V6 recorded, against the declaration's.
        let ports =
            port_violations(&declaration, &node["document"], entry.dropped_ports, entry.renamed_ports);
        assert!(
            ports.is_empty(),
            "{}: {class} ({}) disagrees with its V6 document's ports: {ports:#?}",
            path.display(),
            entry.id
        );
        checked.push(class.to_string());
    }

    let produced: Vec<&str> = pending.iter().map(String::as_str).collect();
    println!("v6 fixtures: {checked:?} passed, {produced:?} pending, {skipped:?} are Weave library nodes");
    assert_eq!(
        produced, PENDING,
        "the pending list moved: the fixtures now produce {produced:#?}; set PENDING to exactly that"
    );
    assert!(!checked.is_empty(), "no Silk fixture passed: nothing was actually checked");
}

/// Every kind's own fixture is checked, so a new kind cannot land without one.
#[test]
fn every_written_kind_has_a_fixture() {
    let root = fixtures().join("kinds");
    for entry in silk_nodes::catalog() {
        let class = entry
            .supersedes
            .first()
            .unwrap_or_else(|| panic!("{}: a kind with no supersedes has no V6 fixture", entry.id));
        let path = root.join(format!("{class}.json"));
        assert!(
            path.is_file(),
            "{}: no fixture at {} (run crates/silk-nodes/export_v6.py)",
            entry.id,
            path.display()
        );
        let text = std::fs::read_to_string(&path).unwrap();
        let node: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(node["class"], *class, "{}: the fixture is another class", path.display());
        assert_eq!(
            node["suite"].as_str().map(is_silk),
            Some(true),
            "{}: the fixture is not a Silk node",
            path.display()
        );
    }
}

/// The two hand-copied sessions are part of the harness: losing one would
/// quietly shrink what "every fixture" means.
#[test]
fn both_hand_copied_sessions_are_there() {
    for name in ["silk_test_v01.json", "silk_test_v02.json"] {
        let path = fixtures().join(name);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let document: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(document["format"], "weave-document-1");
        assert!(
            document["nodes"].as_array().is_some_and(|nodes| !nodes.is_empty()),
            "{}: no nodes",
            path.display()
        );
    }
}

/// The declaration a fixture's kind publishes is the one it is checked against.
#[test]
fn a_fixtures_kind_declaration_names_its_class() {
    for (path, node) in nodes() {
        let Some(class) = node["class"].as_str() else { continue };
        let Some(found) = kind_for_class(class) else { continue };
        let Some(entry) = kind(found.kind) else { continue };
        let published = entry.declaration();
        let declares = declaration::supersedes(&published);
        assert!(
            declares.contains(&class) || found.role.is_some(),
            "{}: {class} loads as {} but its declaration supersedes {declares:?}",
            path.display(),
            entry.id
        );
    }
}
