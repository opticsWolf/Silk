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

/// The worked kind, held to its V6 class the way `weave-stdlib` holds a native
/// node to its Python definition: same ports, same controls, same defaults.
#[test]
fn silk_task_mirrors_its_v6_class() {
    let (_, v6) = references()
        .into_iter()
        .find(|(class, _)| class == "SilkTaskNode")
        .expect("the V6 reference for SilkTaskNode");
    let ours = silk_nodes::kind("silk.task").unwrap().declaration();

    // Ports, both directions, and their types.
    for key in ["inputs", "outputs"] {
        let theirs: Vec<(&str, &str)> = v6[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|port| (port["name"].as_str().unwrap(), port["datatype"].as_str().unwrap()))
            .collect();
        let mine: Vec<(&str, &str)> = ours[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|port| (port["name"].as_str().unwrap(), port["datatype"].as_str().unwrap()))
            .collect();
        assert_eq!(mine, theirs, "{key} no longer match SilkTaskNode");
    }

    // Controls: kind, name and default, in form order.
    let theirs = v6["controls"].as_array().unwrap();
    let mine = ours["controls"].as_array().unwrap();
    assert_eq!(mine.len(), theirs.len(), "{mine:#?} vs {theirs:#?}");
    for (ours, v6) in mine.iter().zip(theirs) {
        assert_eq!(ours["kind"], v6["kind"]);
        assert_eq!(ours["name"], v6["name"]);
        assert_eq!(ours["datatype"], v6["datatype"]);
        assert_eq!(ours["persisted"], v6["persisted"]);
        assert_eq!(ours["default"], v6["default"]);
        assert_eq!(ours.get("placeholder"), v6.get("placeholder"));
        if let Some(options) = v6.get("options") {
            assert_eq!(ours["options"], *options, "a choice's options are V6's");
        }
    }

    // Identity: V6's words, except the kind id and what replaced it.
    for key in ["name", "class", "subclass", "description", "icon", "title", "version", "tags"] {
        assert_eq!(ours["meta"][key], v6["meta"][key], "meta.{key} drifted from SilkTaskNode");
    }
    assert_eq!(ours["meta"]["supersedes"], serde_json::json!(["SilkTaskNode"]));
    // The state version, but not V6's `signature`: that is the hash of Weave's
    // own canonical state shape (`Declaration::signature()`, checked by
    // weave-lint's WL170), and re-implementing the hash here would drift from
    // it silently. The field is optional; Weave records it with
    // `update_state_manifest` when it registers the kind.
    assert_eq!(ours["state"]["api"], v6["state"]["api"]);
    assert!(ours["state"].get("signature").is_none(), "a signature must come from Weave");
}
