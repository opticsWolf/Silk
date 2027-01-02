// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Risk levels on Silk's own tools.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::json;
use silk_core::{Floor, Risk, Tool};
use silk_sandbox::Sandbox;
use silk_tools::{
    code, file_tools, ripgrep_search, risk_of, toolchain, toolchain_tools, web_tools, ToolchainEnv,
};

fn risk_of_tool(tool: &Arc<dyn Tool>) -> Risk {
    tool.risk()
}

#[test]
fn the_risk_lookup_matches_the_tool_definitions() {
    let own = [
        ("code_commit", Risk::Low),
        ("code_branch_create", Risk::Low),
        ("cargo_check", Risk::Medium),
        ("cargo_build", Risk::Medium),
        ("cargo_test", Risk::Medium),
        ("cargo_clippy", Risk::Medium),
        ("cargo_fmt", Risk::Low),
        ("git_fetch", Risk::Medium),
        ("git_push", Risk::High),
        ("run_python", Risk::High),
        ("mypy_check", Risk::Low),
        ("ruff_check", Risk::Low),
        ("ruff_format", Risk::Low),
        ("radon_cc", Risk::Low),
        ("radon_mi", Risk::Low),
        ("weave_lint_check", Risk::Low),
        ("maturin_develop", Risk::High),
        ("maturin_build", Risk::High),
    ];
    for (name, risk) in own {
        assert_eq!(risk_of(name), Some(risk), "{name}");
    }
    assert_eq!(risk_of("cargo_test_2"), Some(Risk::Medium), "a duplicate toolchain's suffix");
    assert_eq!(risk_of("git_push_2"), Some(Risk::High));
    assert_eq!(risk_of("read_file"), Some(Risk::Low));
    assert_eq!(risk_of("write_file"), Some(Risk::Medium));
    assert_eq!(risk_of("web_search"), Some(Risk::Medium));
    assert_eq!(risk_of("ask_user"), Some(Risk::Low));
    assert_eq!(risk_of("not_a_tool"), None);
}

#[test]
fn code_tools_carry_their_own_levels() {
    let expected = [
        ("code_commit", Risk::Low, Floor::Mutating),
        ("code_branch_create", Risk::Low, Floor::Mutating),
        ("code_plan_commit", Risk::Low, Floor::ReadOnly),
        ("code_plan_branch_create", Risk::Low, Floor::ReadOnly),
        ("code_rename", Risk::Medium, Floor::Mutating),
        ("code_update_file", Risk::Medium, Floor::Mutating),
        ("code_search", Risk::Low, Floor::ReadOnly),
    ];
    let mut ops: BTreeMap<&str, &code::CodeOp> = BTreeMap::new();
    for op in code::OPS {
        ops.insert(op.tool, op);
        assert_eq!(risk_of(op.tool), Some(op.risk()), "{}", op.tool);
    }
    for (name, risk, floor) in expected {
        let op = ops.get(name).unwrap_or_else(|| panic!("no code op {name}"));
        assert_eq!(op.risk(), risk, "{name}");
        assert_eq!(op.kind.floor(), floor, "{name} floor stays unchanged");
    }
}

#[test]
fn every_toolchain_command_carries_its_level_without_changing_floor() {
    let tmp = tempfile::tempdir().unwrap();
    let sandbox = Arc::new(Sandbox::open(tmp.path()).unwrap());
    let envs: Vec<ToolchainEnv> = toolchain::PACKS
        .iter()
        .map(|id| {
            ToolchainEnv::from_value(&json!({"id": id, "executable": "prog"}))
                .unwrap_or_else(|| panic!("{id} has an executable"))
        })
        .collect();
    let tools = toolchain_tools(sandbox, &envs, &[]);
    let expected = [
        ("run_python", Floor::Process, Risk::High),
        ("git_fetch", Floor::External, Risk::Medium),
        ("git_push", Floor::External, Risk::High),
        ("cargo_check", Floor::Process, Risk::Medium),
        ("cargo_build", Floor::Process, Risk::Medium),
        ("cargo_test", Floor::Process, Risk::Medium),
        ("cargo_clippy", Floor::Process, Risk::Medium),
        ("cargo_fmt", Floor::Process, Risk::Low),
        ("mypy_check", Floor::Process, Risk::Low),
        ("ruff_check", Floor::Process, Risk::Low),
        ("ruff_format", Floor::Process, Risk::Low),
        ("radon_cc", Floor::Process, Risk::Low),
        ("radon_mi", Floor::Process, Risk::Low),
        ("weave_lint_check", Floor::Process, Risk::Low),
        ("maturin_develop", Floor::Process, Risk::High),
        ("maturin_build", Floor::Process, Risk::High),
    ];
    assert_eq!(tools.len(), 16, "{:?}", tools.iter().map(|t| t.name()).collect::<Vec<_>>());
    for (name, floor, risk) in expected {
        let tool = tools.iter().find(|t| t.name() == name).unwrap_or_else(|| panic!("no tool {name}"));
        assert_eq!(tool.floor(), floor, "{name} floor");
        assert_eq!(risk_of_tool(tool), risk, "{name} risk");
    }
    assert_eq!(toolchain::risk_of("run_python_2"), Some(Risk::High));
}

#[test]
fn native_file_search_and_web_tools_keep_their_floor_defaults() {
    let tmp = tempfile::tempdir().unwrap();
    let sandbox = Arc::new(Sandbox::open(tmp.path()).unwrap());
    let mut tools = file_tools(sandbox.clone());
    tools.push(ripgrep_search(sandbox.clone()));
    tools.extend(web_tools(sandbox));
    for name in [
        "read_file",
        "view_file",
        "list_directory",
        "directory_tree",
        "find_files",
        "search_files",
        "file_info",
        "diff_files",
        "ripgrep_search",
    ] {
        let tool = tools.iter().find(|t| t.name() == name).unwrap_or_else(|| panic!("no {name}"));
        assert_eq!(tool.floor(), Floor::ReadOnly, "{name}");
        assert_eq!(tool.risk(), Risk::Low, "{name}");
    }
    for name in [
        "write_file",
        "append_file",
        "create_directory",
        "edit_file",
        "insert_text",
        "copy_file",
        "move_file",
        "delete_file",
    ] {
        let tool = tools.iter().find(|t| t.name() == name).unwrap_or_else(|| panic!("no {name}"));
        assert_eq!(tool.floor(), Floor::Mutating, "{name}");
        assert_eq!(tool.risk(), Risk::Medium, "{name}");
    }
    for name in [
        "web_search",
        "research_by_category",
        "check_sources",
        "inspect_html_page",
        "extract_document",
        "web_download",
    ] {
        let tool = tools.iter().find(|t| t.name() == name).unwrap_or_else(|| panic!("no {name}"));
        assert_eq!(tool.floor(), Floor::External, "{name}");
        assert_eq!(tool.risk(), Risk::Medium, "{name}");
    }
}
