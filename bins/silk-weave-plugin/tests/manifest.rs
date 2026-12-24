// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `plugin/weave-plugin.toml` against what the binary serves (OKFGRAPH plan
//! §7.5, §7.6, §8.1): every kind, every Silk port type that is not Weave's
//! or another set's, and the service component's keys.

use std::collections::BTreeSet;
use std::path::PathBuf;

use toml::Value;

/// Port types Silk uses but does not declare: `dirpath_list` is built into
/// Weave core (D14), and `okf_graph` is Brocart's, which Silk requires; two
/// sets declaring one name is a load error.
const NOT_DECLARED: &[&str] = &["dirpath_list", "okf_graph"];

fn manifest() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../plugin/weave-plugin.toml");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    toml::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn strings(value: &Value) -> Vec<&str> {
    value.as_array().expect("an array").iter().map(|v| v.as_str().expect("a string")).collect()
}

#[test]
fn the_plugin_table_names_silk_its_namespace_and_what_it_needs() {
    let manifest = manifest();
    assert_eq!(manifest["format"].as_str(), Some("weave-plugin 1.3"));
    let plugin = &manifest["plugin"];
    assert_eq!(plugin["publisher"].as_str(), Some("opticswolf"));
    assert_eq!(plugin["id"].as_str(), Some("silk"));
    assert_eq!(plugin["rpc"].as_str(), Some("silk"));
    assert_eq!(strings(&plugin["calls"]), ["craie", "brocart"]);
    let requires = strings(&plugin["requires"]);
    for set in [
        "opticswolf/craie >=0.1",
        "opticswolf/embroider >=0.2",
        "opticswolf/bobine >=0.2",
        "opticswolf/brocart >=0.1",
    ] {
        assert!(requires.iter().any(|r| r.starts_with(set)), "requires {set}: {requires:?}");
    }
    let capabilities = &manifest["capabilities"];
    assert_eq!(strings(&capabilities["control"]), ["read", "edit", "node_dev"]);
    assert!(capabilities["subprocess"].as_bool().unwrap());
    assert!(!strings(&capabilities["fs"]).is_empty());
    assert!(!strings(&capabilities["net"]).is_empty());
    // Weave refuses a set whose kinds ask for more than the set does (WL319).
    for declaration in silk_weave::kinds::declarations() {
        for name in declaration["capabilities"].as_array().into_iter().flatten().filter_map(|c| c.as_str()) {
            assert!(capabilities.get(name).is_some(), "{} asks for {name}", declaration["kind"]);
        }
    }
}

#[test]
fn the_ui_table_binds_the_agent_surfaces() {
    let manifest = manifest();
    let ui = &manifest["ui"];
    // The manifest key is the contract's major, which the host checks
    // (`weave_contracts::agent_ui::known_contract`); `hello.contracts` names
    // the revision, `1.0-draft`.
    assert_eq!(ui["contract"].as_str(), Some(weave_contracts::agent_ui::CONTRACT));
    assert_eq!(
        strings(&ui["surfaces"]),
        ["transcript", "composer", "decisions", "run_queue", "agent_body", "controls"]
    );
    assert_eq!(strings(&ui["controls"]), ["model_picker", "tool_grants"]);
    let hello = silk_weave::Service::hello();
    assert_eq!(hello["contracts"]["weave-agent-ui"], "1.0-draft");
}

#[test]
fn every_silk_port_type_is_declared_once_and_none_collides() {
    let manifest = manifest();
    let declared: Vec<&str> = manifest["port_type"]
        .as_array()
        .expect("[[port_type]]")
        .iter()
        .map(|row| row["name"].as_str().expect("a name"))
        .collect();
    let unique: BTreeSet<&str> = declared.iter().copied().collect();
    assert_eq!(unique.len(), declared.len(), "a repeated port type: {declared:?}");
    let expected: BTreeSet<&str> =
        silk_wire::PORT_TYPES.iter().map(|p| p.name).filter(|name| !NOT_DECLARED.contains(name)).collect();
    assert_eq!(unique, expected);
    for row in manifest["port_type"].as_array().unwrap() {
        let summary = silk_wire::ports::port_type(row["name"].as_str().unwrap()).unwrap().summary;
        assert_eq!(row["description"].as_str(), Some(summary), "{row:?}");
    }
}

#[test]
fn the_service_component_lists_every_kind() {
    let manifest = manifest();
    let components = manifest["component"].as_array().expect("[[component]]");
    assert_eq!(components.len(), 1);
    let service = &components[0];
    assert_eq!(service["id"].as_str(), Some("silk.service"));
    assert_eq!(service["provider"].as_str(), Some("process"));
    assert_eq!(service["path"].as_str(), Some("bin/silk-weave-plugin"));
    assert_eq!(service["contract"].as_str(), Some("weave-node 2.0"));
    assert_eq!(service["mode"].as_str(), Some("service"));
    let listed = strings(&service["nodes"]);
    let served: Vec<&str> = silk_weave::kinds::entries().iter().map(|entry| entry.id).collect();
    assert_eq!(
        listed,
        served,
        "nodes = [\n{}\n]",
        served.iter().map(|id| format!("  \"{id}\",")).collect::<Vec<_>>().join("\n")
    );
}
