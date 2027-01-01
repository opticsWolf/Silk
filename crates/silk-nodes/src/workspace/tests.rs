// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Tests for the worktree model and the `silk.workspace` node, on small
//! temporary git repositories.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use silk_core::Decision;
use silk_runtime::{DecisionRegistry, SilkRuntime};

use super::{cargo, git, meta, take_turn, LeaseUser, TurnError, Workspace};
use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::kinds::workspace::{self as node, WorkspaceKernel};
use crate::sinks::RecordingSink;

struct Fixture {
    _tmp: tempfile::TempDir,
    project: PathBuf,
    container: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let tmp = tempfile::tempdir().expect("a temp folder");
        let project = tmp.path().join("project");
        std::fs::create_dir_all(&project).expect("the project folder");
        git::git_ok(&project, &["init", "-q"]).expect("git init");
        git::git_ok(&project, &["config", "user.name", "Silk Test"]).expect("user name");
        git::git_ok(&project, &["config", "user.email", "silk@example.invalid"]).expect("user email");
        std::fs::write(project.join("README.md"), "hello\n").expect("README");
        git::git_ok(&project, &["add", "README.md"]).expect("git add");
        git::git_ok(&project, &["commit", "-q", "-m", "initial"]).expect("initial commit");
        git::git_ok(&project, &["branch", "-M", "main"]).expect("main branch");
        let container = tmp.path().join("project-worktrees");
        Fixture { _tmp: tmp, project, container }
    }

    fn inputs(&self, branch: &str) -> PortValues {
        PortValues::new()
            .with(node::PROJECT_PORT, self.project.display().to_string())
            .with(node::BRANCH_PORT, branch)
    }
}

struct Ran {
    result: Result<Outputs, NodeError>,
    sink: RecordingSink,
}

impl Ran {
    fn outputs(&self) -> &Outputs {
        self.result.as_ref().expect("the node answered")
    }

    fn status(&self) -> String {
        self.sink.last_display("status").and_then(Value::as_str).unwrap_or_default().to_string()
    }
}

fn run(kernel: &mut WorkspaceKernel, inputs: &PortValues) -> Ran {
    let mut sink = RecordingSink::new();
    let result = {
        let mut cx = SilkCx::detached("uid-workspace", &mut sink);
        kernel.compute(inputs, &mut cx)
    };
    Ran { result, sink }
}

fn press(kernel: &mut WorkspaceKernel, runtime: Option<&Arc<SilkRuntime>>, action: &str) -> RecordingSink {
    let mut sink = RecordingSink::new();
    {
        let mut cx = match runtime {
            Some(runtime) => SilkCx::new(runtime, "uid-workspace", &mut sink),
            None => SilkCx::detached("uid-workspace", &mut sink),
        };
        kernel.on_action(action, &mut cx).expect("the action runs");
    }
    sink
}

fn shown(sink: &RecordingSink, name: &str) -> String {
    sink.last_display(name).and_then(Value::as_str).unwrap_or_default().to_string()
}

fn workspace_of(outputs: &Outputs) -> Workspace {
    Workspace::from_value(outputs.get(node::WORKSPACE_PORT).expect("a workspace output"))
        .expect("a valid workspace")
        .expect("a workspace")
}

fn ready(kernel: &mut WorkspaceKernel, inputs: &PortValues) -> Workspace {
    let ran = run(kernel, inputs);
    assert_eq!(ran.result.as_ref().ok().map(Outputs::is_empty), Some(false), "{}", ran.status());
    workspace_of(ran.outputs())
}

fn runtime() -> (tempfile::TempDir, Arc<SilkRuntime>) {
    let state = tempfile::tempdir().expect("a temp state folder");
    let config = silk_runtime::RuntimeConfig::at(state.path().join("silk")).environment_only();
    let runtime = SilkRuntime::builder().config(config).build().expect("a runtime");
    (state, runtime)
}

/// Answer the next decision the inbox lists, from another thread.
fn answer_next(
    decisions: &DecisionRegistry,
    decision: Decision,
) -> std::thread::JoinHandle<silk_core::DecisionRequest> {
    answer_next_after(decisions, decision, |_| {})
}

fn answer_next_after(
    decisions: &DecisionRegistry,
    decision: Decision,
    before: impl FnOnce(&silk_core::DecisionRequest) + Send + 'static,
) -> std::thread::JoinHandle<silk_core::DecisionRequest> {
    let decisions = decisions.clone();
    std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut before = Some(before);
        loop {
            if let Some(request) = decisions.list().first().cloned() {
                if let Some(before) = before.take() {
                    before(&request);
                }
                if decisions.answer(&request.id, decision.clone()) {
                    return request;
                }
            }
            if Instant::now() >= deadline {
                panic!("no decision was asked");
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    })
}

#[test]
fn default_location_creates_the_shared_worktree_and_outputs_it() {
    let fixture = Fixture::new();
    let mut kernel = WorkspaceKernel::default();
    let ran = run(&mut kernel, &fixture.inputs("feature/one"));
    assert!(ran.result.is_ok(), "{}", ran.status());
    let outputs = ran.outputs();
    let folder = fixture.container.join(git::SHARED_FOLDER);
    let shown_folder = outputs.get(node::FOLDER_PORT).and_then(Value::as_str).unwrap();
    assert_eq!(super::path_key(Path::new(shown_folder)), super::path_key(&folder));
    let workspace = workspace_of(outputs);
    assert_eq!(super::path_key(Path::new(&workspace.project)), super::path_key(&fixture.project));
    assert_eq!(super::path_key(Path::new(&workspace.folder)), super::path_key(&folder));
    assert_eq!(workspace.branch, "feature/one");
    assert!(workspace.shared);
    assert!(folder.is_dir(), "the worktree folder was made");
    assert!(git::is_worktree_of(&fixture.project, &folder).unwrap());
    assert_eq!(git::worktree_branch(&folder).unwrap(), None, "the shared worktree starts detached");
    assert!(git::branch_exists(&fixture.project, "feature/one").unwrap());
    let record = meta::record(&fixture.container, &folder).unwrap().expect("a record");
    assert_eq!(record.base, "main");
    assert!(record.shared);
    let shown_location = ran.sink.last_display("shown_location").and_then(Value::as_str).unwrap();
    assert_eq!(super::path_key(Path::new(shown_location)), super::path_key(&fixture.container));
}

#[test]
fn a_location_inside_or_around_the_project_is_refused() {
    let fixture = Fixture::new();
    for location in [
        fixture.project.clone(),
        fixture.project.join("worktrees"),
        fixture.project.parent().unwrap().to_path_buf(),
    ] {
        let inputs = fixture.inputs("feature/one").with(node::LOCATION_PORT, location.display().to_string());
        let mut kernel = WorkspaceKernel::default();
        let ran = run(&mut kernel, &inputs);
        let outputs = ran.result.as_ref().expect("the node answers");
        assert_eq!(outputs.get(node::WORKSPACE_PORT), Some(&Value::Null));
        assert_eq!(outputs.get(node::FOLDER_PORT), Some(&Value::Null));
        assert!(ran.status().contains("Choose a Location outside"), "{}", ran.status());
    }
    let plain = fixture._tmp.path().join("not-a-repo");
    std::fs::create_dir_all(&plain).unwrap();
    let inputs = PortValues::new()
        .with(node::PROJECT_PORT, plain.display().to_string())
        .with(node::BRANCH_PORT, "feature/one");
    let mut kernel = WorkspaceKernel::default();
    let ran = run(&mut kernel, &inputs);
    assert!(ran.status().contains("not a git checkout"), "{}", ran.status());
}

#[test]
fn a_folder_silk_did_not_make_is_left_alone() {
    let fixture = Fixture::new();
    std::fs::create_dir_all(fixture.container.join(git::SHARED_FOLDER)).unwrap();
    let inputs =
        fixture.inputs("feature/one").with(node::LOCATION_PORT, fixture.container.display().to_string());
    let mut kernel = WorkspaceKernel::default();
    let ran = run(&mut kernel, &inputs);
    assert!(ran.result.is_ok());
    assert!(ran.status().contains("already exists and Silk did not make it"), "{}", ran.status());
}

#[test]
fn bad_branch_names_are_refused() {
    let fixture = Fixture::new();
    for branch in ["-bad", "a..b", "bad name", "a~b", "x.lock"] {
        let mut kernel = WorkspaceKernel::default();
        let ran = run(&mut kernel, &fixture.inputs(branch));
        assert!(ran.result.is_ok());
        assert!(ran.status().contains("not a valid branch name"), "{branch}: {}", ran.status());
    }
    let mut kernel = WorkspaceKernel::default();
    let ran = run(&mut kernel, &fixture.inputs(""));
    assert!(ran.status().contains("Type a branch name"), "{}", ran.status());
}

#[test]
fn a_worktree_is_reused_and_parallel_folders_are_separate() {
    let fixture = Fixture::new();
    let mut first = WorkspaceKernel::default();
    let shared = ready(&mut first, &fixture.inputs("feature/shared"));
    std::fs::write(Path::new(&shared.folder).join("loose.txt"), "left over").unwrap();
    let mut second = WorkspaceKernel::default();
    let ran = run(&mut second, &fixture.inputs("feature/shared"));
    let again = workspace_of(ran.outputs());
    assert_eq!(super::path_key(Path::new(&again.folder)), super::path_key(Path::new(&shared.folder)));
    assert_eq!(shown(&ran.sink, "shown_changes"), "1");
    assert!(ran.status().starts_with("Ready. One shared worktree"));

    let mut one = WorkspaceKernel::default();
    let first_branch = PortValues::new()
        .with(node::PROJECT_PORT, fixture.project.display().to_string())
        .with(node::BRANCH_PORT, "one")
        .with("parallel", json!(true));
    let ws_one = ready(&mut one, &first_branch);
    let folder_one = PathBuf::from(&ws_one.folder);
    assert_eq!(git::worktree_branch(&folder_one).unwrap().as_deref(), Some("one"));

    let mut two = WorkspaceKernel::default();
    let second_branch = PortValues::new()
        .with(node::PROJECT_PORT, fixture.project.display().to_string())
        .with(node::BRANCH_PORT, "two")
        .with("parallel", json!(true));
    let ws_two = ready(&mut two, &second_branch);
    let folder_two = PathBuf::from(&ws_two.folder);
    assert_eq!(git::worktree_branch(&folder_two).unwrap().as_deref(), Some("two"));
    assert_ne!(super::path_key(&folder_one), super::path_key(&folder_two));
    assert!(git::is_worktree_of(&fixture.project, &folder_one).unwrap());
    assert!(git::is_worktree_of(&fixture.project, &folder_two).unwrap());
    assert!(!ws_one.shared && !ws_two.shared);
    assert_eq!(folder_one.file_name().and_then(|n| n.to_str()), Some("one"));
    assert_eq!(folder_two.file_name().and_then(|n| n.to_str()), Some("two"));

    // A branch called `shared` in parallel mode does not take the shared
    // worktree's folder.
    let mut named_shared = WorkspaceKernel::default();
    let shared_name = PortValues::new()
        .with(node::PROJECT_PORT, fixture.project.display().to_string())
        .with(node::BRANCH_PORT, "shared")
        .with("parallel", json!(true));
    let ws_shared_name = ready(&mut named_shared, &shared_name);
    assert_eq!(
        PathBuf::from(&ws_shared_name.folder).file_name().and_then(|n| n.to_str()),
        Some("shared-branch")
    );
    assert_eq!(git::worktree_branch(Path::new(&ws_shared_name.folder)).unwrap().as_deref(), Some("shared"));
}

#[tokio::test]
async fn shared_turns_commit_leftovers_to_the_old_branch_and_switch() {
    let fixture = Fixture::new();
    let mut kernel = WorkspaceKernel::default();
    let workspace = ready(&mut kernel, &fixture.inputs("feat-a"));
    let folder = PathBuf::from(&workspace.folder);
    let workspace_b = Workspace { branch: "feat-b".to_string(), ..workspace.clone() };
    let turn_a = take_turn(&workspace, "agent-a", None, None, |_| {}, std::future::pending())
        .await
        .expect("agent-a takes the turn");
    assert_eq!(git::worktree_branch(&folder).unwrap().as_deref(), Some("feat-a"));
    std::fs::write(folder.join("wip.txt"), "left over by agent-a\n").unwrap();
    drop(turn_a);
    let turn_b = take_turn(&workspace_b, "agent-b", None, None, |_| {}, std::future::pending())
        .await
        .expect("agent-b takes the next turn");
    assert_eq!(git::worktree_branch(&folder).unwrap().as_deref(), Some("feat-b"));
    let subject = git::git_ok(&fixture.project, &["log", "-1", "--format=%s", "feat-a"]).unwrap();
    assert_eq!(subject, "Work in progress (agent-a)");
    let committed = git::git_ok(&fixture.project, &["show", "feat-a:wip.txt"]).unwrap();
    assert_eq!(committed, "left over by agent-a");
    assert!(!folder.join("wip.txt").exists(), "feat-b does not see feat-a's committed work");
    let on_b = git::run_git(&fixture.project, &["cat-file", "-e", "feat-b:wip.txt"]).unwrap();
    assert!(!on_b.ok(), "the commit is on feat-a, not feat-b");
    drop(turn_b);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_waiting_run_can_stop_without_taking_the_turn() {
    let fixture = Fixture::new();
    let mut kernel = WorkspaceKernel::default();
    let workspace = ready(&mut kernel, &fixture.inputs("shared-branch"));
    let first = take_turn(&workspace, "agent-a", None, None, |_| {}, std::future::pending())
        .await
        .expect("agent-a holds the turn");
    let key = super::path_key(Path::new(&workspace.folder));
    assert_eq!(super::lease_user(&key), Some(LeaseUser::Working("agent-a".to_string())));

    let waiting_workspace = workspace.clone();
    let seen = Arc::new(Mutex::new(String::new()));
    let seen_in = Arc::clone(&seen);
    let waiting = tokio::spawn(async move {
        take_turn(
            &waiting_workspace,
            "agent-b",
            None,
            None,
            move |line| seen_in.lock().unwrap_or_else(|error| error.into_inner()).push_str(line),
            async { tokio::time::sleep(Duration::from_millis(80)).await },
        )
        .await
    });
    let result = waiting.await.expect("the task did not panic");
    assert!(matches!(result, Err(TurnError::Stopped)), "{result:?}");
    let seen = seen.lock().unwrap_or_else(|error| error.into_inner()).clone();
    assert!(seen.contains("agent-a"), "the waiter was told who holds the turn: {seen}");
    assert_eq!(super::lease_user(&key), Some(LeaseUser::Working("agent-a".to_string())));
    drop(first);
    assert_eq!(super::lease_user(&key), None, "the turn is free after its holder drops");
    let third = take_turn(&workspace, "agent-c", None, None, |_| {}, std::future::pending())
        .await
        .expect("the next run takes the freed turn");
    drop(third);
}

#[tokio::test]
async fn a_turn_is_freed_after_a_failed_take() {
    let fixture = Fixture::new();
    let mut kernel = WorkspaceKernel::default();
    let workspace = ready(&mut kernel, &fixture.inputs("shared-branch"));
    let folder = PathBuf::from(&workspace.folder);
    let container = folder.parent().unwrap().to_path_buf();
    let record = meta::record(&container, &folder).unwrap().expect("recorded");
    meta::remove(&container, &folder).unwrap();
    let key = super::path_key(&folder);
    let error = take_turn(&workspace, "agent-a", None, None, |_| {}, std::future::pending())
        .await
        .expect_err("without a record the shared worktree cannot switch");
    assert!(matches!(error, TurnError::Failed(_)));
    assert!(error.to_string().contains("not a worktree Silk made"), "{error}");
    assert_eq!(super::lease_user(&key), None, "the failed run did not keep the turn");
    meta::put(&container, &folder, record).unwrap();
    let turn = take_turn(&workspace, "agent-b", None, None, |_| {}, std::future::pending())
        .await
        .expect("the turn is free");
    drop(turn);
}

#[test]
fn remove_refuses_changed_untracked_and_unmerged_work() {
    let fixture = Fixture::new();
    let parallel = |branch: &str| {
        PortValues::new()
            .with(node::PROJECT_PORT, fixture.project.display().to_string())
            .with(node::BRANCH_PORT, branch)
            .with("parallel", json!(true))
    };
    let mut kernel = WorkspaceKernel::default();
    let workspace = ready(&mut kernel, &parallel("feature/x"));
    let folder = PathBuf::from(&workspace.folder);

    std::fs::write(folder.join("README.md"), "changed\n").unwrap();
    let sink = press(&mut kernel, None, node::REMOVE);
    let status = shown(&sink, "status");
    assert!(status.contains("Nothing was removed") && status.contains("1 changed file"), "{status}");
    assert!(folder.is_dir());

    git::git_ok(&folder, &["checkout", "--", "README.md"]).unwrap();
    std::fs::write(folder.join("untracked.txt"), "new\n").unwrap();
    let sink = press(&mut kernel, None, node::REMOVE);
    let status = shown(&sink, "status");
    assert!(status.contains("Nothing was removed") && status.contains("1 changed file"), "{status}");
    assert!(folder.is_dir());

    std::fs::write(folder.join("feature.txt"), "feature\n").unwrap();
    git::git_ok(&folder, &["add", "untracked.txt", "feature.txt"]).unwrap();
    git::git_ok(&folder, &["commit", "-q", "-m", "feature work"]).unwrap();
    let sink = press(&mut kernel, None, node::REMOVE);
    let status = shown(&sink, "status");
    assert!(status.contains("Nothing was removed") && status.contains("1 unmerged commit"), "{status}");
    assert!(folder.is_dir());
    assert!(git::branch_exists(&fixture.project, "feature/x").unwrap());

    let mut clean_kernel = WorkspaceKernel::default();
    let clean = ready(&mut clean_kernel, &parallel("clean-one"));
    let clean_folder = PathBuf::from(&clean.folder);
    let sink = press(&mut clean_kernel, None, node::REMOVE);
    let status = shown(&sink, "status");
    assert!(
        status.contains("Removed the worktree") && status.contains("Kept branch 'clean-one'"),
        "{status}"
    );
    assert!(!clean_folder.exists());
    assert!(git::branch_exists(&fixture.project, "clean-one").unwrap());

    let mut delete_kernel = WorkspaceKernel::default();
    let delete_inputs = parallel("clean-two").with("also_delete_branch", json!(true));
    let delete_ws = ready(&mut delete_kernel, &delete_inputs);
    let delete_folder = PathBuf::from(&delete_ws.folder);
    let sink = press(&mut delete_kernel, None, node::REMOVE);
    let status = shown(&sink, "status");
    assert!(
        status.contains("Removed the worktree") && status.contains("Deleted branch 'clean-two'"),
        "{status}"
    );
    assert!(!delete_folder.exists());
    assert!(!git::branch_exists(&fixture.project, "clean-two").unwrap());
}

#[test]
fn force_remove_asks_a_person_and_rechecks_what_is_lost() {
    let (state, runtime) = runtime();
    let fixture = Fixture::new();
    let parallel = |branch: &str| {
        PortValues::new()
            .with(node::PROJECT_PORT, fixture.project.display().to_string())
            .with(node::BRANCH_PORT, branch)
            .with("parallel", json!(true))
    };
    let mut kernel = WorkspaceKernel::default();
    let workspace = ready(&mut kernel, &parallel("dirty"));
    let folder = PathBuf::from(&workspace.folder);
    std::fs::write(folder.join("README.md"), "changed\n").unwrap();
    std::fs::write(folder.join("feature.txt"), "feature\n").unwrap();
    git::git_ok(&folder, &["add", "README.md", "feature.txt"]).unwrap();
    git::git_ok(&folder, &["commit", "-q", "-m", "feature work"]).unwrap();
    std::fs::write(folder.join("loose.txt"), "loose\n").unwrap();

    let denied = answer_next(&runtime.decisions, Decision::deny("keep it"));
    let sink = press(&mut kernel, Some(&runtime), node::FORCE_REMOVE);
    let request = denied.join().expect("the answer thread finished");
    let status = shown(&sink, "status");
    assert!(status.contains("Nothing was removed: keep it"), "{status}");
    assert!(folder.is_dir());
    assert!(git::branch_exists(&fixture.project, "dirty").unwrap());
    assert!(request.args_preview.contains("1 changed file, 1 unmerged commit"), "{}", request.args_preview);
    assert!(request.args_preview.contains("Also delete the branch: no"), "{}", request.args_preview);
    assert!(request.reason.contains("lose 1 changed file, 1 unmerged commit"), "{}", request.reason);
    assert!(runtime.decisions.is_empty());

    let grant = answer_next(&runtime.decisions, Decision::AllowRun);
    let sink = press(&mut kernel, Some(&runtime), node::FORCE_REMOVE);
    grant.join().expect("the answer thread finished");
    let status = shown(&sink, "status");
    assert!(status.contains("needs Allow once"), "{status}");
    assert!(folder.is_dir());
    assert!(git::branch_exists(&fixture.project, "dirty").unwrap());

    let changed_folder = folder.clone();
    let changed = answer_next_after(&runtime.decisions, Decision::AllowOnce, move |_| {
        std::fs::write(changed_folder.join("during.txt"), "arrived while waiting\n").unwrap();
    });
    let sink = press(&mut kernel, Some(&runtime), node::FORCE_REMOVE);
    changed.join().expect("the answer thread finished");
    let status = shown(&sink, "status");
    assert!(status.contains("changed while waiting"), "{status}");
    assert!(folder.is_dir());
    assert!(git::branch_exists(&fixture.project, "dirty").unwrap());

    let approved = answer_next(&runtime.decisions, Decision::AllowOnce);
    let sink = press(&mut kernel, Some(&runtime), node::FORCE_REMOVE);
    let request = approved.join().expect("the answer thread finished");
    let status = shown(&sink, "status");
    assert!(request.args_preview.contains("2 changed files"), "{}", request.args_preview);
    assert!(status.contains("Removed the worktree") && status.contains("Kept branch 'dirty'"), "{status}");
    assert!(!folder.exists());
    assert!(git::branch_exists(&fixture.project, "dirty").unwrap());
    drop(state);
}

#[test]
fn force_remove_also_deletes_the_branch_when_ticked() {
    let (state, runtime) = runtime();
    let fixture = Fixture::new();
    let inputs = PortValues::new()
        .with(node::PROJECT_PORT, fixture.project.display().to_string())
        .with(node::BRANCH_PORT, "gone")
        .with("parallel", json!(true))
        .with("also_delete_branch", json!(true));
    let mut kernel = WorkspaceKernel::default();
    let workspace = ready(&mut kernel, &inputs);
    let folder = PathBuf::from(&workspace.folder);
    std::fs::write(folder.join("left.txt"), "left\n").unwrap();
    let approved = answer_next(&runtime.decisions, Decision::AllowOnce);
    let sink = press(&mut kernel, Some(&runtime), node::FORCE_REMOVE);
    let request = approved.join().expect("the answer thread finished");
    let status = shown(&sink, "status");
    assert!(request.args_preview.contains("Also delete the branch: yes"), "{}", request.args_preview);
    assert!(status.contains("Removed the worktree") && status.contains("Deleted branch 'gone'"), "{status}");
    assert!(!folder.exists());
    assert!(!git::branch_exists(&fixture.project, "gone").unwrap());
    drop(state);
}

#[test]
fn remove_and_force_remove_refuse_while_an_agent_holds_the_turn() {
    let fixture = Fixture::new();
    let mut kernel = WorkspaceKernel::default();
    let workspace = ready(&mut kernel, &fixture.inputs("shared-branch"));
    let folder = PathBuf::from(&workspace.folder);
    let turn_runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let turn = turn_runtime
        .block_on(take_turn(&workspace, "agent-x", None, None, |_| {}, std::future::pending()))
        .expect("agent-x holds the turn");
    assert_eq!(super::lease_user(&super::path_key(&folder)), Some(LeaseUser::Working("agent-x".to_string())));
    for action in [node::REMOVE, node::FORCE_REMOVE] {
        let sink = press(&mut kernel, None, action);
        let status = shown(&sink, "status");
        assert!(
            status.contains("Nothing was removed")
                && status.contains("agent-x")
                && status.contains("working"),
            "{action}: {status}"
        );
        assert!(folder.is_dir());
    }
    drop(turn);
    let sink = press(&mut kernel, None, node::REMOVE);
    let status = shown(&sink, "status");
    assert!(status.contains("Removed the worktree"), "{status}");
    assert!(!folder.exists());
}

#[test]
fn cargo_settings_are_only_touched_when_silk_marked_them() {
    let tmp = tempfile::tempdir().unwrap();
    let container = tmp.path();
    let path = container.join(".cargo").join("config.toml");
    assert_eq!(cargo::apply(container, true).unwrap(), None);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains(cargo::MARKER));
    assert!(text.contains("[profile.dev]"));
    assert!(text.contains("debug = \"line-tables-only\""));
    assert_eq!(cargo::apply(container, false).unwrap(), None);
    assert!(!path.exists());
    assert_eq!(cargo::apply(container, false).unwrap(), None);

    let mine = "# my own settings\n[profile.dev]\ndebug = true\n";
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, mine).unwrap();
    let note = cargo::apply(container, true).unwrap().expect("a note about leaving it alone");
    assert!(note.contains("Left") && note.contains("did not write"), "{note}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), mine);
    let note = cargo::apply(container, false).unwrap().expect("a note about leaving it in place");
    assert!(note.contains("Left") && note.contains("in place"), "{note}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), mine);

    // The node says so on its status line and leaves the file as it was.
    let fixture = Fixture::new();
    let unmarked_container = fixture._tmp.path().join("marked-worktrees");
    let cargo_path = unmarked_container.join(".cargo").join("config.toml");
    std::fs::create_dir_all(cargo_path.parent().unwrap()).unwrap();
    std::fs::write(&cargo_path, mine).unwrap();
    let inputs = fixture
        .inputs("feature/one")
        .with(node::LOCATION_PORT, unmarked_container.display().to_string())
        .with("smaller_builds", json!(true));
    let mut kernel = WorkspaceKernel::default();
    let ran = run(&mut kernel, &inputs);
    assert!(ran.result.is_ok(), "{}", ran.status());
    assert!(ran.status().contains("Left") && ran.status().contains("alone"), "{}", ran.status());
    assert_eq!(std::fs::read_to_string(&cargo_path).unwrap(), mine);
}

#[test]
fn workspace_port_reads_and_rejects_bad_values() {
    let value = json!({
        "project": "/tmp/p",
        "folder": "/tmp/p-worktrees/shared",
        "branch": "feature/one",
        "shared": true
    });
    let workspace = Workspace::from_value(&value).unwrap().unwrap();
    assert_eq!(workspace.branch, "feature/one");
    assert_eq!(Workspace::from_value(&Value::Null).unwrap(), None);
    assert_eq!(Workspace::from_value(&json!({})).unwrap(), None);
    assert!(Workspace::from_value(&json!({"project": "/p", "folder": "/f", "branch": "b"}))
        .unwrap_err()
        .contains("shared"));
    assert!(Workspace::from_value(&json!({"project": "/p", "folder": "/f", "branch": "", "shared": true}))
        .unwrap_err()
        .contains("branch"));
}
