// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The cargo toolchain tools' optional parameters: exact argument lines,
//! refusals for unsafe names and shared build folders, and one real build.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde_json::{json, Map, Value as J};
use silk_core::{RunControl, ToolCtx};
use silk_sandbox::{FileGrant, FileGrants, Mode, Sandbox};
use silk_tools::toolchain::{build_argv, spec_pack, CommandSpec};
use silk_tools::{toolchain_tools, ToolchainEnv};

fn spec(name: &str) -> CommandSpec {
    spec_pack("cargo")
        .into_iter()
        .find(|s| s.tool_name == name)
        .unwrap_or_else(|| panic!("no cargo spec {name}"))
}

fn map(v: J) -> Map<String, J> {
    v.as_object().cloned().unwrap()
}

fn argv(spec: &CommandSpec, args: J, sb: &Sandbox) -> Result<Vec<String>, String> {
    build_argv(spec, &map(args), sb)
}

fn plain(spec: &CommandSpec, args: J, sb: &Sandbox) -> Vec<String> {
    argv(spec, args, sb).unwrap_or_else(|e| panic!("{}: {e}", spec.tool_name))
}

fn ctx() -> ToolCtx {
    ToolCtx {
        call_id: "c1".into(),
        run_id: "r1".into(),
        control: RunControl::new("test"),
        signals: Default::default(),
        decisions: Default::default(),
    }
}

fn base(spec: &CommandSpec) -> Vec<String> {
    spec.base_args.iter().map(|s| s.to_string()).collect()
}

#[test]
fn cargo_commands_without_options_are_unchanged() {
    let tmp = tempfile::tempdir().unwrap();
    let sb = Sandbox::open(tmp.path()).unwrap();
    for (name, expected) in [
        ("cargo_check", vec!["check", "--message-format=short"]),
        ("cargo_build", vec!["build", "--message-format=short"]),
        ("cargo_test", vec!["test"]),
        ("cargo_clippy", vec!["clippy", "--message-format=short"]),
        ("cargo_fmt", vec!["fmt"]),
    ] {
        let s = spec(name);
        assert_eq!(plain(&s, json!({}), &sb), expected, "{name}");
        assert_eq!(expected, base(&s), "{name} skeleton");
    }
    assert!(!tmp.path().join("target").exists(), "no options touch no build folder");
}

#[test]
fn each_cargo_option_builds_its_arguments() {
    let tmp = tempfile::tempdir().unwrap();
    let sb = Sandbox::open(tmp.path()).unwrap();
    let root = sb.root().to_path_buf();

    for name in ["cargo_check", "cargo_build", "cargo_test", "cargo_clippy"] {
        let s = spec(name);
        let mut want = base(&s);

        let mut args = want.clone();
        args.extend(["--package=alpha".into(), "--package=beta".into()]);
        assert_eq!(plain(&s, json!({"package": ["alpha", "beta"]}), &sb), args, "{name} package");

        let mut args = want.clone();
        args.push("--workspace".into());
        assert_eq!(plain(&s, json!({"workspace": true}), &sb), args, "{name} workspace");

        let mut args = want.clone();
        args.extend(["--features=feat-a".into(), "--features=dep/feat-b".into()]);
        assert_eq!(plain(&s, json!({"features": ["feat-a", "dep/feat-b"]}), &sb), args, "{name} features");

        let mut args = want.clone();
        args.push("--all-features".into());
        assert_eq!(plain(&s, json!({"all_features": true}), &sb), args, "{name} all_features");

        let mut args = want.clone();
        args.push("--no-default-features".into());
        assert_eq!(plain(&s, json!({"no_default_features": true}), &sb), args, "{name} no_default_features");

        let mut args = want.clone();
        args.push("--locked".into());
        assert_eq!(plain(&s, json!({"locked": true}), &sb), args, "{name} locked");

        let folder = root.join(format!("out-{name}"));
        want.push(format!("--target-dir={}", folder.display()));
        assert_eq!(
            plain(&s, json!({"target_dir": folder.to_string_lossy()}), &sb),
            want,
            "{name} target_dir"
        );
        let marker = fs::read_to_string(folder.join(".silk-cargo-target")).unwrap();
        assert_eq!(marker.trim(), root.to_string_lossy(), "{name} marker");
    }

    let build = spec("cargo_build");
    let mut args = base(&build);
    args.push("--release".into());
    assert_eq!(plain(&build, json!({"release": true}), &sb), args, "release unchanged");

    let fmt = spec("cargo_fmt");
    let mut args = base(&fmt);
    args.extend(["--package=alpha".into(), "--package=beta".into()]);
    assert_eq!(plain(&fmt, json!({"package": ["alpha", "beta"]}), &sb), args, "fmt package");
    let mut args = base(&fmt);
    args.push("--all".into());
    assert_eq!(plain(&fmt, json!({"workspace": true}), &sb), args, "fmt workspace");
    let mut args = base(&fmt);
    args.push("--check".into());
    assert_eq!(plain(&fmt, json!({"check": true}), &sb), args, "fmt check");
    let names: Vec<&str> = fmt.params.iter().map(|p| p.name).collect();
    assert_eq!(names, ["package", "workspace", "check"], "fmt takes no build-only options");
}

#[test]
fn package_together_with_a_test_filter_works() {
    let tmp = tempfile::tempdir().unwrap();
    let sb = Sandbox::open(tmp.path()).unwrap();
    let test = spec("cargo_test");
    let got = plain(&test, json!({"package": ["silk-tools"], "test_filter": "a_test_name"}), &sb);
    assert_eq!(got, ["test", "--package=silk-tools", "a_test_name"]);
}

#[test]
fn workspace_and_package_together_are_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let sb = Sandbox::open(tmp.path()).unwrap();
    for name in ["cargo_check", "cargo_build", "cargo_test", "cargo_clippy", "cargo_fmt"] {
        let err = argv(&spec(name), json!({"package": ["alpha"], "workspace": true}), &sb)
            .expect_err("both selectors");
        assert!(err.contains("cannot be used together"), "{name}: {err}");
    }
}

#[test]
fn values_that_look_like_options_are_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let sb = Sandbox::open(tmp.path()).unwrap();
    for name in ["cargo_check", "cargo_build", "cargo_test", "cargo_clippy", "cargo_fmt"] {
        let err = argv(&spec(name), json!({"package": ["--config=net.offline=true"]}), &sb)
            .expect_err("option-looking package");
        assert!(err.contains("invalid package"), "{name}: {err}");
        assert!(argv(&spec(name), json!({"package": ["a=b"]}), &sb).is_err(), "{name}: equals in name");
    }
    for name in ["cargo_check", "cargo_build", "cargo_test", "cargo_clippy"] {
        let err = argv(&spec(name), json!({"features": ["--all-features"]}), &sb)
            .expect_err("option-looking feature");
        assert!(err.contains("invalid features"), "{name}: {err}");
        assert!(argv(&spec(name), json!({"features": ["two words"]}), &sb).is_err(), "{name}: space");
    }
    let err = argv(&spec("cargo_test"), json!({"test_filter": "--manifest-path=x"}), &sb)
        .expect_err("option-looking filter");
    assert!(err.contains("invalid test_filter"), "{err}");
    assert!(argv(&spec("cargo_test"), json!({"test_filter": "-q"}), &sb).is_err());
}

#[test]
fn a_build_folder_outside_the_allowed_folders_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("project");
    let outside = tmp.path().join("outside");
    fs::create_dir_all(&root).unwrap();
    fs::create_dir_all(&outside).unwrap();
    let sb = Sandbox::open(&root).unwrap();
    let s = spec("cargo_check");
    let err =
        argv(&s, json!({"target_dir": outside.to_string_lossy()}), &sb).expect_err("outside the sandbox");
    assert!(err.contains("not covered"), "{err}");
    assert!(!outside.join(".silk-cargo-target").exists());

    let ro = root.join("read-only");
    fs::create_dir_all(&ro).unwrap();
    let grants = FileGrants {
        root: String::new(),
        roots: vec![],
        entries: vec![
            FileGrant::new(root.to_string_lossy(), Mode::ReadWrite),
            FileGrant::new(ro.to_string_lossy(), Mode::Read),
        ],
    };
    let sb = Sandbox::with_grants(&root, &grants).unwrap();
    let err = argv(&s, json!({"target_dir": "read-only/target"}), &sb).expect_err("read-only folder");
    assert!(err.contains("read-only"), "{err}");
}

#[test]
fn a_build_folder_of_another_project_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let a = tmp.path().join("a");
    let b = tmp.path().join("b");
    let shared = tmp.path().join("shared");
    for dir in [&a, &b, &shared] {
        fs::create_dir_all(dir).unwrap();
    }
    let grants = |root: &Path| FileGrants {
        root: String::new(),
        roots: vec![],
        entries: vec![
            FileGrant::new(root.to_string_lossy(), Mode::ReadWrite),
            FileGrant::new(shared.to_string_lossy(), Mode::ReadWrite),
        ],
    };
    let sb_a = Sandbox::with_grants(&a, &grants(&a)).unwrap();
    let s = spec("cargo_check");
    plain(&s, json!({"target_dir": shared.to_string_lossy()}), &sb_a);

    let sb_b = Sandbox::with_grants(&b, &grants(&b)).unwrap();
    let err = argv(&s, json!({"target_dir": shared.to_string_lossy()}), &sb_b)
        .expect_err("another project's folder");
    assert!(err.contains("belongs to another project"), "{err}");
    let a_canonical = silk_sandbox::path::canonical(&a).unwrap();
    assert!(err.contains(&*a_canonical.to_string_lossy()), "{err}");

    // Same project again is fine.
    plain(&s, json!({"target_dir": shared.to_string_lossy()}), &sb_a);
}

#[test]
fn unmarked_cargo_output_is_refused_except_the_default_target() {
    let tmp = tempfile::tempdir().unwrap();
    let sb = Sandbox::open(tmp.path()).unwrap();
    let s = spec("cargo_check");

    let other = tmp.path().join("other-target");
    fs::create_dir_all(other.join("debug")).unwrap();
    let err =
        argv(&s, json!({"target_dir": other.to_string_lossy()}), &sb).expect_err("unmarked cargo output");
    assert!(err.contains("without Silk's marker"), "{err}");

    let default = tmp.path().join("target");
    fs::create_dir_all(default.join("debug")).unwrap();
    let got = plain(&s, json!({"target_dir": "target"}), &sb);
    assert_eq!(got.last().unwrap(), &format!("--target-dir={}", sb.root().join("target").display()));
    assert!(default.join(".silk-cargo-target").is_file(), "the default target is marked once accepted");
}

#[tokio::test]
async fn a_real_build_builds_only_the_chosen_package() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::write(root.join("Cargo.toml"), "[workspace]\nresolver = \"2\"\nmembers = [\"alpha\", \"beta\"]\n")
        .unwrap();
    for name in ["alpha", "beta"] {
        let pkg = root.join(name);
        fs::create_dir_all(pkg.join("src")).unwrap();
        fs::write(
            pkg.join("Cargo.toml"),
            format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        )
        .unwrap();
        fs::write(pkg.join("src/main.rs"), "fn main() {}\n").unwrap();
    }
    let sb = Arc::new(Sandbox::open(root).unwrap());
    let env = ToolchainEnv {
        id: "cargo".into(),
        executable: Path::new(env!("CARGO")).to_path_buf(),
        version: "test".into(),
        ..Default::default()
    };
    let tools = toolchain_tools(sb, &[env], &[]);
    let build = tools.iter().find(|t| t.name() == "cargo_build").expect("cargo_build");
    let out = build.call(map(json!({"package": ["alpha"]})), &ctx()).await.unwrap();
    assert!(out.contains("exit code: 0"), "{out}");
    let exe = if cfg!(windows) { "alpha.exe" } else { "alpha" };
    let other = if cfg!(windows) { "beta.exe" } else { "beta" };
    assert!(root.join("target/debug").join(exe).is_file(), "alpha was built: {out}");
    assert!(!root.join("target/debug").join(other).exists(), "beta was not built: {out}");
}

/// The pencil's time limit reaches the tools that compile and test, and only
/// those.
#[test]
fn the_time_limit_setting_reaches_the_long_commands() {
    let tmp = tempfile::tempdir().unwrap();
    let limits = |settings: J| {
        let env = ToolchainEnv {
            id: "cargo".into(),
            rules: silk_tools::ToolchainRules::from_settings(&settings),
            ..Default::default()
        };
        let tools = toolchain_tools(Arc::new(Sandbox::open(tmp.path()).unwrap()), &[env], &[]);
        let of = |name: &str| {
            tools.iter().find(|tool| tool.name() == name).and_then(|tool| tool.timeout()).unwrap().as_secs()
        };
        (of("cargo_check"), of("cargo_build"), of("cargo_test"), of("cargo_clippy"), of("cargo_fmt"))
    };
    // Ten seconds more than the program itself gets.
    assert_eq!(limits(J::Null), (3610, 3610, 3610, 3610, 130));
    assert_eq!(limits(json!({"time_limit_min": 120})), (7210, 7210, 7210, 7210, 130));
}
