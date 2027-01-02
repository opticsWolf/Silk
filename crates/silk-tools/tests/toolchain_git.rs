// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The git toolchain pack: fetch and push argument building, refusals, local
//! bare-repository commands, and the always-ask approval rule for push.

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use serde_json::{json, Map, Value as J};
use silk_core::{
    Answerer, ApprovalPolicy, BatchCtx, Decision, DecisionRequest, DecisionScope, Floor, GrantStore,
    RunControl, Tool, ToolBox, ToolCtx, ToolRegistry,
};
use silk_sandbox::Sandbox;
use silk_tools::toolchain::{build_argv, spec_pack, CommandSpec};
use silk_tools::{toolchain_tool_names, toolchain_tools, ToolchainEnv, ToolchainRules};
use silk_wire::ToolCall;

fn map(v: J) -> Map<String, J> {
    v.as_object().cloned().unwrap()
}

fn spec(name: &str) -> CommandSpec {
    spec_pack("git").into_iter().find(|s| s.tool_name == name).unwrap_or_else(|| panic!("no git spec {name}"))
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

fn git_available() -> bool {
    silk_tools::toolchain::which("git").is_some()
}

fn git_env() -> Option<ToolchainEnv> {
    let executable = silk_tools::toolchain::which("git")?;
    Some(ToolchainEnv {
        id: "git".into(),
        executable,
        version: "test".into(),
        label: "git".into(),
        // These tests push `main`, which the defaults protect.
        rules: ToolchainRules::from_settings(&json!({"protected_branches": []})),
        ..Default::default()
    })
}

fn git_in(dir: &Path, args: &[&str]) -> std::process::Output {
    Command::new("git")
        .args(args)
        .current_dir(dir)
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_AUTHOR_NAME", "Silk Test")
        .env("GIT_AUTHOR_EMAIL", "silk@example.invalid")
        .env("GIT_COMMITTER_NAME", "Silk Test")
        .env("GIT_COMMITTER_EMAIL", "silk@example.invalid")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("git runs")
}

fn git_ok(dir: &Path, args: &[&str]) -> String {
    let output = git_in(dir, args);
    assert!(output.status.success(), "git {args:?} failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

/// A tiny git repository on branch `main` with one commit, a local bare
/// origin remote, and nothing outside the temporary directory.
struct Rig {
    dir: tempfile::TempDir,
    project: std::path::PathBuf,
    remote: std::path::PathBuf,
}

impl Rig {
    fn new() -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join("project");
        let remote = dir.path().join("remote.git");
        fs::create_dir_all(&project).unwrap();
        git_ok(&project, &["init"]);
        git_ok(&project, &["symbolic-ref", "HEAD", "refs/heads/main"]);
        git_ok(&project, &["config", "user.name", "Silk Test"]);
        git_ok(&project, &["config", "user.email", "silk@example.invalid"]);
        fs::write(project.join("a.txt"), "base\n").unwrap();
        git_ok(&project, &["add", "-A"]);
        git_ok(&project, &["commit", "-m", "initial"]);
        fs::create_dir_all(&remote).unwrap();
        git_ok(&remote, &["init", "--bare"]);
        git_ok(&remote, &["symbolic-ref", "HEAD", "refs/heads/main"]);
        git_ok(&project, &["remote", "add", "origin", &remote.to_string_lossy()]);
        Rig { dir, project, remote }
    }

    fn head(&self) -> String {
        git_ok(&self.project, &["rev-parse", "HEAD"])
    }

    fn root(&self) -> std::path::PathBuf {
        self.dir.path().to_path_buf()
    }
}

fn tools_for(root: &Path) -> Vec<Arc<dyn Tool>> {
    let sb = Arc::new(Sandbox::open(root).unwrap());
    let env = git_env().expect("git on PATH");
    toolchain_tools(sb, &[env], &[])
}

fn call(tool: &str, args: J) -> ToolCall {
    ToolCall {
        call_id: format!("c-{tool}"),
        tool_name: tool.into(),
        tool_args: args.as_object().cloned().unwrap(),
    }
}

fn box_for(root: &Path, answer: DecisionScope, store: Arc<GrantStore>) -> (ToolBox, BatchCtx) {
    let mut tools = ToolBox::new().with_project(root.to_string_lossy());
    for tool in tools_for(root) {
        tools.add(tool);
    }
    tools.approval = ApprovalPolicy::standard();
    tools.grants = store;
    let (mut ctx, rx) = BatchCtx::detached();
    ctx.run_id = "run-git".into();
    ctx.decisions = answer;
    drop(rx);
    (tools, ctx)
}

#[test]
fn git_commands_are_built_safely_and_push_always_asks() {
    let tmp = tempfile::tempdir().unwrap();
    let sb = Sandbox::open(tmp.path()).unwrap();
    let specs = spec_pack("git");
    let names: Vec<&str> = specs.iter().map(|s| s.tool_name).collect();
    assert_eq!(names, ["git_fetch", "git_push"]);
    let fetch = spec("git_fetch");
    let push = spec("git_push");
    for s in [&fetch, &push] {
        assert_eq!(s.floor, Floor::External, "{} reaches the network", s.tool_name);
        assert!(
            s.env.iter().any(|(name, value)| *name == "GIT_TERMINAL_PROMPT" && *value == "0"),
            "{} turns terminal prompts off",
            s.tool_name
        );
        assert!(s.writes_files);
    }
    assert!(!fetch.always_ask);
    assert!(push.always_ask, "push always asks");

    assert_eq!(plain(&fetch, json!({}), &sb), ["fetch", "origin"]);
    assert_eq!(plain(&fetch, json!({"prune": true}), &sb), ["fetch", "--prune", "origin"]);
    assert_eq!(plain(&fetch, json!({"remote": "upstream"}), &sb), ["fetch", "upstream"]);
    assert_eq!(plain(&fetch, json!({"remote": ""}), &sb), ["fetch", "origin"], "blank remote is default");

    assert_eq!(
        plain(&push, json!({"branch": "main"}), &sb),
        ["push", "--no-follow-tags", "--recurse-submodules=no", "origin", "refs/heads/main:refs/heads/main"]
    );
    assert_eq!(
        plain(&push, json!({"branch": "feature/x", "set_upstream": true}), &sb),
        [
            "push",
            "--no-follow-tags",
            "--recurse-submodules=no",
            "--set-upstream",
            "origin",
            "refs/heads/feature/x:refs/heads/feature/x"
        ]
    );

    let sb = Arc::new(Sandbox::open(tmp.path()).unwrap());
    let env = git_env().expect("git on PATH");
    let tools = toolchain_tools(sb, &[env], &[]);
    let floor = |name: &str| {
        let tool = tools.iter().find(|t| t.name() == name).unwrap_or_else(|| panic!("no {name}"));
        (tool.floor(), tool.always_ask())
    };
    assert_eq!(floor("git_fetch"), (Floor::External, false));
    assert_eq!(floor("git_push"), (Floor::External, true));
}

#[test]
fn refused_push_names_and_option_like_remotes_never_reach_git() {
    let tmp = tempfile::tempdir().unwrap();
    let sb = Sandbox::open(tmp.path()).unwrap();
    let push = spec("git_push");
    let fetch = spec("git_fetch");
    for bad in ["a:b", ":b", "+main", "-main", "has space", "a..b", "x~1", "x^2", "x?y", "x*y", "x[y", "x\\y"]
    {
        let err = argv(&push, json!({"branch": bad}), &sb).expect_err("bad branch");
        assert!(err.contains("invalid branch name"), "{bad}: {err}");
        assert!(err.contains(bad), "the refusal names the branch: {err}");
    }
    for bad in ["--force", "--delete", "--tags", "--mirror", "-u", "has space"] {
        let err = argv(&push, json!({"branch": "main", "remote": bad}), &sb).expect_err("bad remote");
        assert!(err.contains("invalid remote value"), "{bad}: {err}");
        assert!(err.contains(bad), "the refusal names the remote: {err}");
        let err = argv(&fetch, json!({"remote": bad}), &sb).expect_err("bad fetch remote");
        assert!(err.contains("invalid remote value"), "{bad}: {err}");
    }
    // Even a branch named like a git option is refused before any refspec is built.
    for bad in ["--mirror", "-f", "+refs/heads/main:refs/heads/main", "main:other"] {
        assert!(argv(&push, json!({"branch": bad}), &sb).is_err(), "{bad}");
    }
}

#[tokio::test]
async fn push_and_fetch_work_against_a_local_bare_repository() {
    if !git_available() {
        eprintln!("skipped: no git on PATH");
        return;
    }
    let rig = Rig::new();
    let tools = tools_for(&rig.project);
    let push = tools.iter().find(|t| t.name() == "git_push").unwrap();
    let fetch = tools.iter().find(|t| t.name() == "git_fetch").unwrap();

    // The person's own git config asks for tags to go along; they stay here.
    git_ok(&rig.project, &["config", "push.followTags", "true"]);
    git_ok(&rig.project, &["tag", "-a", "v1", "-m", "one"]);
    let out = push.call(map(json!({"branch": "main", "set_upstream": true})), &ctx()).await.unwrap();
    assert!(out.contains("exit code: 0"), "{out}");
    let head = rig.head();
    assert_eq!(git_ok(&rig.remote, &["rev-parse", "refs/heads/main"]), head);
    assert_eq!(git_ok(&rig.remote, &["tag", "--list"]), "", "no tag was pushed");
    assert_eq!(git_ok(&rig.project, &["config", "branch.main.remote"]), "origin");
    assert_eq!(git_ok(&rig.project, &["config", "branch.main.merge"]), "refs/heads/main");

    // A second clone adds a commit to the bare remote, which fetch brings in.
    let other = rig.root().join("other");
    git_ok(&rig.root(), &["clone", &rig.remote.to_string_lossy(), &other.to_string_lossy()]);
    git_ok(&other, &["config", "user.name", "Silk Test"]);
    git_ok(&other, &["config", "user.email", "silk@example.invalid"]);
    fs::write(other.join("b.txt"), "from the other clone\n").unwrap();
    git_ok(&other, &["add", "-A"]);
    git_ok(&other, &["commit", "-m", "remote change"]);
    git_ok(&other, &["push", "origin", "main"]);
    let remote_head = git_ok(&other, &["rev-parse", "HEAD"]);

    let out = fetch.call(map(json!({})), &ctx()).await.unwrap();
    assert!(out.contains("exit code: 0"), "{out}");
    assert_eq!(git_ok(&rig.project, &["rev-parse", "refs/remotes/origin/main"]), remote_head);

    // Prune removes a stale remote-tracking branch.
    git_ok(&other, &["branch", "gone"]);
    git_ok(&other, &["push", "origin", "gone"]);
    let out = fetch.call(map(json!({})), &ctx()).await.unwrap();
    assert!(out.contains("exit code: 0"), "{out}");
    assert!(git_in(&rig.project, &["show-ref", "--verify", "--quiet", "refs/remotes/origin/gone"])
        .status
        .success());
    git_ok(&rig.remote, &["update-ref", "-d", "refs/heads/gone"]);
    let out = fetch.call(map(json!({"prune": true})), &ctx()).await.unwrap();
    assert!(out.contains("exit code: 0"), "{out}");
    assert!(
        !git_in(&rig.project, &["show-ref", "--verify", "--quiet", "refs/remotes/origin/gone"])
            .status
            .success(),
        "prune dropped the stale remote-tracking branch"
    );
}

struct Asked(Arc<AtomicUsize>);

#[async_trait::async_trait]
impl Answerer for Asked {
    async fn answer(&self, _r: &DecisionRequest) -> Decision {
        self.0.fetch_add(1, Ordering::SeqCst);
        Decision::AllowOnce
    }
}

struct Answer(Decision);

#[async_trait::async_trait]
impl Answerer for Answer {
    async fn answer(&self, _r: &DecisionRequest) -> Decision {
        self.0.clone()
    }
}

#[tokio::test]
async fn a_saved_grant_does_not_cover_git_push_and_it_still_asks() {
    if !git_available() {
        eprintln!("skipped: no git on PATH");
        return;
    }
    let rig = Rig::new();
    let store = Arc::new(GrantStore::default());
    store
        .grant_scoped(
            &rig.project.to_string_lossy(),
            "old-run",
            "git_push",
            Floor::External,
            &Decision::AllowAlways,
            "tester",
            "saved",
        )
        .unwrap();
    assert_eq!(store.all_grants().len(), 1, "the saved grant exists before the call");
    let asked = Arc::new(AtomicUsize::new(0));
    let (tools, ctx) =
        box_for(&rig.project, DecisionScope::new(Arc::new(Asked(asked.clone()))), Arc::clone(&store));
    let results = tools
        .execute_batch(vec![call("git_push", json!({"remote": "origin", "branch": "main"}))], &ctx)
        .await;
    assert!(!results[0].error, "{:?}", results[0]);
    assert_eq!(asked.load(Ordering::SeqCst), 1, "the saved grant did not skip the ask");
    assert_eq!(git_ok(&rig.remote, &["rev-parse", "refs/heads/main"]), rig.head());
    assert_eq!(store.all_grants().len(), 1, "only the pre-existing record is there");
}

#[tokio::test]
async fn answering_always_allow_for_git_push_stores_nothing() {
    if !git_available() {
        eprintln!("skipped: no git on PATH");
        return;
    }
    let rig = Rig::new();
    let store = Arc::new(GrantStore::default());
    let (tools, ctx) = box_for(
        &rig.project,
        DecisionScope::new(Arc::new(Answer(Decision::AllowAlways))),
        Arc::clone(&store),
    );
    let results = tools
        .execute_batch(vec![call("git_push", json!({"remote": "origin", "branch": "main"}))], &ctx)
        .await;
    assert!(!results[0].error, "the approved call still goes through: {:?}", results[0]);
    assert_eq!(git_ok(&rig.remote, &["rev-parse", "refs/heads/main"]), rig.head());
    assert!(store.all_grants().is_empty(), "AllowAlways stored no standing grant");
    assert_eq!(store.active_run_count(), 0, "and no run grant");
    assert!(!store.covers_scoped(&rig.project.to_string_lossy(), "run-git", "git_push", Floor::External));
}

/// A limit holds before anybody is asked, and the agent reads which one it was.
#[tokio::test]
async fn a_push_past_the_rules_is_refused_without_a_question() {
    if !git_available() {
        eprintln!("skipped: no git on PATH");
        return;
    }
    let rig = Rig::new();
    let mut env = git_env().unwrap();
    env.rules = ToolchainRules::from_settings(&json!({"push_branches": ["agent/*"]}));
    let sb = Arc::new(Sandbox::open(&rig.project).unwrap());
    let tools = toolchain_tools(sb, &[env], &[]);
    let push = tools.iter().find(|tool| tool.name() == "git_push").unwrap().clone();
    for says in ["Allowed remotes: origin", "may push: agent/*", "Never pushed: main, master"] {
        assert!(push.description().contains(says), "{}", push.description());
    }
    let asked = Arc::new(AtomicUsize::new(0));
    let (_, ctx) = box_for(
        &rig.project,
        DecisionScope::new(Arc::new(Asked(asked.clone()))),
        Arc::new(GrantStore::default()),
    );
    let tools = ToolBox::new().with(push.clone());
    let refused = [
        (json!({"branch": "main"}), "protected"),
        (json!({"branch": "feature"}), "agent/*"),
        (json!({"branch": "agent/x", "remote": "elsewhere"}), "origin"),
    ];
    for (args, rule) in refused {
        let results = tools.execute_batch(vec![call("git_push", args.clone())], &ctx).await;
        let message = results[0].error_message.clone().unwrap_or_default();
        assert!(results[0].error && message.contains(rule), "{args}: {message}");
        assert!(push.call(map(args), &self::ctx()).await.is_err(), "the tool itself refuses it too");
    }
    assert_eq!(asked.load(Ordering::SeqCst), 0, "nobody was asked");

    git_ok(&rig.project, &["branch", "agent/x"]);
    let results = tools.execute_batch(vec![call("git_push", json!({"branch": "agent/x"}))], &ctx).await;
    assert!(!results[0].error, "{:?}", results[0]);
    assert_eq!(asked.load(Ordering::SeqCst), 1);
    assert_eq!(git_ok(&rig.remote, &["rev-parse", "refs/heads/agent/x"]), rig.head());
}

#[test]
fn a_command_that_is_off_is_not_offered() {
    let env = |rules| ToolchainEnv {
        id: "git".into(),
        executable: "git".into(),
        rules: ToolchainRules::from_settings(&rules),
        ..Default::default()
    };
    let envs = [env(json!({"git_push": false})), env(json!({}))];
    assert_eq!(toolchain_tool_names(&envs), ["git_fetch", "git_fetch_2", "git_push_2"]);
}

#[tokio::test]
async fn git_push_without_an_answerer_is_refused_and_tags_nothing() {
    if !git_available() {
        eprintln!("skipped: no git on PATH");
        return;
    }
    let rig = Rig::new();
    let store = Arc::new(GrantStore::default());
    let (tools, ctx) = box_for(&rig.project, DecisionScope::none(), Arc::clone(&store));
    let results = tools
        .execute_batch(vec![call("git_push", json!({"remote": "origin", "branch": "main"}))], &ctx)
        .await;
    assert!(results[0].error);
    assert!(
        results[0].error_message.as_deref().is_some_and(|m| m.contains("not approved")),
        "{:?}",
        results[0]
    );
    assert!(
        !git_in(&rig.remote, &["show-ref", "--verify", "--quiet", "refs/heads/main"]).status.success(),
        "nothing was pushed"
    );
    assert!(store.all_grants().is_empty());
}

#[tokio::test]
async fn git_fetch_is_external_and_needs_approval_too() {
    if !git_available() {
        eprintln!("skipped: no git on PATH");
        return;
    }
    let rig = Rig::new();
    let store = Arc::new(GrantStore::default());
    let (tools, ctx) = box_for(&rig.project, DecisionScope::none(), store);
    let results = tools.execute_batch(vec![call("git_fetch", json!({"remote": "origin"}))], &ctx).await;
    assert!(results[0].error);
    assert!(
        results[0].error_message.as_deref().is_some_and(|m| m.contains("not approved")),
        "{:?}",
        results[0]
    );
}

/// The question a person answers has to say which branch goes out.
#[tokio::test]
async fn a_push_that_names_no_branch_is_refused_before_anybody_is_asked() {
    if !git_available() {
        eprintln!("skipped: no git on PATH");
        return;
    }
    let rig = Rig::new();
    let asked = Arc::new(AtomicUsize::new(0));
    let (tools, ctx) = box_for(
        &rig.project,
        DecisionScope::new(Arc::new(Asked(asked.clone()))),
        Arc::new(GrantStore::default()),
    );
    let results = tools.execute_batch(vec![call("git_push", json!({"remote": "origin"}))], &ctx).await;
    assert!(results[0].error, "{:?}", results[0]);
    assert_eq!(asked.load(Ordering::SeqCst), 0, "nobody was asked");
    // An empty name must not fall back to git's own idea of what to push.
    let results = tools.execute_batch(vec![call("git_push", json!({"branch": ""}))], &ctx).await;
    assert!(results[0].error, "{:?}", results[0]);
    assert!(
        !git_in(&rig.remote, &["show-ref", "--verify", "--quiet", "refs/heads/main"]).status.success(),
        "nothing was pushed"
    );
}

#[test]
fn the_git_tool_environment_keeps_profile_folders_and_credential_helpers_work() {
    if !git_available() {
        eprintln!("skipped: no git on PATH");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let profile = tmp.path().join("profile");
    fs::create_dir_all(&profile).unwrap();
    fs::write(profile.join(".gitconfig"), "[credential]\n\thelper = store\n").unwrap();
    fs::write(profile.join(".git-credentials"), "http://user:secret@example.com\n").unwrap();

    // The same ambient variables a Windows or Unix desktop has, with the
    // profile pointed into the temporary directory.
    let mut ambient: Vec<(String, String)> = std::env::vars().collect();
    ambient.retain(|(name, _)| {
        matches!(
            name.to_ascii_uppercase().as_str(),
            "PATH" | "PATHEXT" | "SYSTEMROOT" | "SYSTEMDRIVE" | "WINDIR" | "COMSPEC"
        )
    });
    for name in ["HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "HOMEDRIVE", "HOMEPATH"] {
        ambient.retain(|(key, _)| !key.eq_ignore_ascii_case(name));
        ambient.push((name.to_string(), profile.to_string_lossy().into_owned()));
    }
    let fetch_env = spec("git_fetch").env;
    let git_env: Vec<(String, String)> =
        fetch_env.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    let env = silk_sandbox::process::scrubbed_env_from(ambient, &git_env);
    let names: Vec<String> = env.iter().map(|(name, _)| name.to_ascii_uppercase()).collect();
    for required in ["HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA"] {
        assert!(names.iter().any(|name| name == required), "the scrubbed env keeps {required}: {names:?}");
    }
    assert!(names.iter().any(|name| name == "GIT_TERMINAL_PROMPT"));
    assert_eq!(
        env.iter().find(|(name, _)| name == "GIT_TERMINAL_PROMPT").map(|(_, value)| value.as_str()),
        Some("0"),
        "terminal prompts are off"
    );

    let git = silk_tools::toolchain::which("git").unwrap();
    let helper = Command::new(&git)
        .args(["config", "--global", "--get", "credential.helper"])
        .current_dir(&profile)
        .env_clear()
        .envs(env.clone())
        .stdin(Stdio::null())
        .output()
        .expect("git runs with the scrubbed env");
    assert!(
        helper.status.success(),
        "git reads the profile's config: {}",
        String::from_utf8_lossy(&helper.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&helper.stdout).trim(), "store");

    // `credential fill` must answer from the stored credentials without a
    // prompt. If the helper did not work, terminal prompts off makes it fail
    // rather than hang.
    let mut child = Command::new(&git)
        .args(["credential", "fill"])
        .current_dir(&profile)
        .env_clear()
        .envs(env)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("git credential fill starts");
    {
        use std::io::Write;
        child.stdin.take().unwrap().write_all(b"protocol=http\nhost=example.com\n\n").unwrap();
    }
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "credential fill failed: {}", String::from_utf8_lossy(&output.stderr));
    assert!(stdout.contains("username=user"), "{stdout}");
    assert!(stdout.contains("password=secret"), "{stdout}");
}
