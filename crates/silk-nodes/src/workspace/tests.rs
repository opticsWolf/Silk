// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Tests for the worktree model and the `silk.workspace` node, on small
//! temporary git repositories.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use silk_core::fake::{FakeEngine, Reply};
use silk_core::Decision;
use silk_runtime::{DecisionRegistry, SilkRuntime};

use super::{cargo, git, lease, meta, take_turn, LeaseUser, TurnError, Workspace};
use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::kinds::agent::{AgentKernel, TRANSCRIPT_LEDGER_CONTROL};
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

fn block_on<F: std::future::Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a test runtime")
        .block_on(future)
}

fn wait_for(mut condition: impl FnMut() -> bool, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !condition() {
        if Instant::now() >= deadline {
            panic!("timed out waiting for {what}");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn wait_force_done(kernel: &WorkspaceKernel) {
    wait_for(|| !kernel.force_running_for_test(), "Force remove background task");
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
    assert!(shown(&sink, "status").contains("Waiting for an answer"), "{}", shown(&sink, "status"));
    let request = denied.join().expect("the answer thread finished");
    wait_force_done(&kernel);
    let ran = run(&mut kernel, &parallel("dirty"));
    let status = ran.status();
    assert!(status.contains("Nothing was removed: keep it"), "{status}");
    assert!(folder.is_dir());
    assert!(git::branch_exists(&fixture.project, "dirty").unwrap());
    assert!(request.args_preview.contains("1 changed file, 1 unmerged commit"), "{}", request.args_preview);
    assert!(request.args_preview.contains("Also delete the branch: no"), "{}", request.args_preview);
    assert!(request.reason.contains("lose 1 changed file, 1 unmerged commit"), "{}", request.reason);
    assert!(runtime.decisions.is_empty());

    let grant = answer_next(&runtime.decisions, Decision::AllowRun);
    let sink = press(&mut kernel, Some(&runtime), node::FORCE_REMOVE);
    assert!(shown(&sink, "status").contains("Waiting for an answer"), "{}", shown(&sink, "status"));
    grant.join().expect("the answer thread finished");
    wait_force_done(&kernel);
    let ran = run(&mut kernel, &parallel("dirty"));
    let status = ran.status();
    assert!(status.contains("needs Allow once"), "{status}");
    assert!(folder.is_dir());
    assert!(git::branch_exists(&fixture.project, "dirty").unwrap());

    let changed_folder = folder.clone();
    let changed = answer_next_after(&runtime.decisions, Decision::AllowOnce, move |_| {
        std::fs::write(changed_folder.join("during.txt"), "arrived while waiting\n").unwrap();
    });
    let sink = press(&mut kernel, Some(&runtime), node::FORCE_REMOVE);
    assert!(shown(&sink, "status").contains("Waiting for an answer"), "{}", shown(&sink, "status"));
    changed.join().expect("the answer thread finished");
    wait_force_done(&kernel);
    let ran = run(&mut kernel, &parallel("dirty"));
    let status = ran.status();
    assert!(status.contains("changed while waiting"), "{status}");
    assert!(folder.is_dir());
    assert!(git::branch_exists(&fixture.project, "dirty").unwrap());

    let approved = answer_next(&runtime.decisions, Decision::AllowOnce);
    let sink = press(&mut kernel, Some(&runtime), node::FORCE_REMOVE);
    assert!(shown(&sink, "status").contains("Waiting for an answer"), "{}", shown(&sink, "status"));
    let request = approved.join().expect("the answer thread finished");
    wait_force_done(&kernel);
    let ran = run(&mut kernel, &parallel("dirty"));
    let status = ran.status();
    assert!(request.args_preview.contains("2 changed files"), "{}", request.args_preview);
    assert!(status.contains("Removed the worktree") && status.contains("Kept branch 'dirty'"), "{status}");
    assert!(status.contains("Press Refresh"), "{status}");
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
    assert!(shown(&sink, "status").contains("Waiting for an answer"), "{}", shown(&sink, "status"));
    let request = approved.join().expect("the answer thread finished");
    wait_force_done(&kernel);
    let ran = run(&mut kernel, &inputs);
    let status = ran.status();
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

fn blocking_agent_inputs(workspace: &Workspace) -> PortValues {
    let model = crate::kinds::model_wire::to_value(&crate::kinds::model_wire::pool("gguf:test", None));
    PortValues::new()
        .with("model_obj", model)
        .with("user_prompt", "work")
        .with("workspace", workspace.to_value())
        .with(TRANSCRIPT_LEDGER_CONTROL, json!(false))
}

fn hanging_factory() -> crate::kinds::agent::EngineFactory {
    Arc::new(|_, _, _| Ok(FakeEngine::new([Reply::Hang("working".into())]).boxed()))
}

#[test]
fn unmerged_branch_commits_block_remove_and_survive_while_head_is_another_branch() {
    let fixture = Fixture::new();
    git::git_ok(&fixture.project, &["branch", "other", "main"]).unwrap();
    let inputs = fixture.inputs("ours").with("also_delete_branch", json!(true));
    let mut kernel = WorkspaceKernel::default();
    let workspace = ready(&mut kernel, &inputs);
    let folder = PathBuf::from(&workspace.folder);

    git::git_ok(&folder, &["switch", "ours"]).unwrap();
    std::fs::write(folder.join("ours.txt"), "ours\n").unwrap();
    git::git_ok(&folder, &["add", "ours.txt"]).unwrap();
    git::git_ok(&folder, &["commit", "-q", "-m", "ours work"]).unwrap();
    git::git_ok(&folder, &["switch", "other"]).unwrap();

    std::fs::write(folder.join("loose.txt"), "loose\n").unwrap();
    let sink = press(&mut kernel, None, node::REMOVE);
    let status = shown(&sink, "status");
    assert!(status.contains("Nothing was removed"), "{status}");
    assert!(status.contains("on branch 'other'"), "{status}");
    assert!(status.contains("1 unmerged commit"), "{status}");
    assert!(folder.is_dir());
    assert!(git::branch_exists(&fixture.project, "ours").unwrap());

    std::fs::remove_file(folder.join("loose.txt")).unwrap();
    let sink = press(&mut kernel, None, node::REMOVE);
    let status = shown(&sink, "status");
    assert!(status.contains("Nothing was removed") && status.contains("1 unmerged commit"), "{status}");
    assert!(folder.is_dir());
    assert!(git::branch_exists(&fixture.project, "ours").unwrap());

    let ran = run(&mut kernel, &inputs);
    assert_eq!(shown(&ran.sink, "shown_unmerged"), "1", "the node counts its own branch");

    let (state, runtime) = runtime();
    let folder_wait = folder.clone();
    let changed = answer_next_after(&runtime.decisions, Decision::AllowOnce, move |_| {
        git::git_ok(&folder_wait, &["switch", "ours"]).unwrap();
        std::fs::write(folder_wait.join("more.txt"), "more\n").unwrap();
        git::git_ok(&folder_wait, &["add", "more.txt"]).unwrap();
        git::git_ok(&folder_wait, &["commit", "-q", "-m", "more work"]).unwrap();
        git::git_ok(&folder_wait, &["switch", "other"]).unwrap();
    });
    let sink = press(&mut kernel, Some(&runtime), node::FORCE_REMOVE);
    assert!(shown(&sink, "status").contains("Waiting for an answer"), "{}", shown(&sink, "status"));
    let request = changed.join().expect("the answer thread finished");
    wait_force_done(&kernel);
    let ran = run(&mut kernel, &inputs);
    let status = ran.status();
    assert!(request.args_preview.contains("1 unmerged commit"), "{}", request.args_preview);
    assert!(request.args_preview.contains("Branch: ours"), "{}", request.args_preview);
    assert!(status.contains("changed while waiting"), "{status}");
    assert!(folder.is_dir());
    assert!(git::branch_exists(&fixture.project, "ours").unwrap());
    drop(state);
}

#[test]
fn detached_head_commits_no_branch_has_count_and_block_remove() {
    let fixture = Fixture::new();
    let inputs = fixture.inputs("detached-work");
    let mut kernel = WorkspaceKernel::default();
    let workspace = ready(&mut kernel, &inputs);
    let folder = PathBuf::from(&workspace.folder);
    std::fs::write(folder.join("detached.txt"), "detached\n").unwrap();
    git::git_ok(&folder, &["add", "detached.txt"]).unwrap();
    git::git_ok(&folder, &["commit", "-q", "-m", "detached work"]).unwrap();
    assert_eq!(git::worktree_branch(&folder).unwrap(), None);

    let ran = run(&mut kernel, &inputs);
    assert_eq!(shown(&ran.sink, "shown_unmerged"), "1");
    let sink = press(&mut kernel, None, node::REMOVE);
    let status = shown(&sink, "status");
    assert!(status.contains("Nothing was removed"), "{status}");
    assert!(status.contains("1 unmerged commit"), "{status}");
    assert!(folder.is_dir());
}

#[test]
fn blocking_agent_run_registers_first_and_nests_a_worker_in_the_shared_turn() {
    let fixture = Fixture::new();
    let mut node = WorkspaceKernel::default();
    let workspace = ready(&mut node, &fixture.inputs("blocking-nest"));
    let key = super::path_key(Path::new(&workspace.folder));
    let (state, runtime) = runtime();
    let mut agent = AgentKernel::new().with_engine_factory(hanging_factory());
    let inputs = blocking_agent_inputs(&workspace);
    let (tx, rx) = std::sync::mpsc::channel();
    let runner_runtime = Arc::clone(&runtime);
    let thread = std::thread::spawn(move || {
        let mut sink = RecordingSink::new();
        let result = {
            let mut cx = SilkCx::new(&runner_runtime, "uid-agent", &mut sink);
            agent.compute(&inputs, &mut cx)
        };
        let _ = tx.send(result);
    });
    wait_for(
        || {
            !runtime.runs.is_empty()
                && super::lease_user(&key) == Some(LeaseUser::Working("agent".to_string()))
        },
        "the blocking run to hold the shared worktree",
    );
    let run = runtime.runs.list().into_iter().next().expect("a registered run");
    let control = run.control().clone();
    let nested = block_on(async {
        tokio::time::timeout(
            Duration::from_secs(5),
            take_turn(&workspace, "worker", None, Some(&control), |_| {}, std::future::pending()),
        )
        .await
    })
    .expect("a worker nested into its parent's turn does not wait");
    assert!(nested.is_ok(), "nested worker: {nested:?}");
    drop(nested);

    run.request_stop(true);
    let _ = rx.recv_timeout(Duration::from_secs(10)).expect("a stop ends the blocking run");
    thread.join().expect("the blocking thread finished");
    wait_for(|| super::lease_user(&key).is_none(), "the shared turn to be released");
    drop(state);
}

#[test]
fn stop_ends_a_blocking_run_waiting_for_the_shared_turn() {
    let fixture = Fixture::new();
    let mut node = WorkspaceKernel::default();
    let workspace = ready(&mut node, &fixture.inputs("blocking-wait"));
    let key = super::path_key(Path::new(&workspace.folder));
    let holder = block_on(take_turn(&workspace, "holder", None, None, |_| {}, std::future::pending()))
        .expect("holder takes the turn");
    let (state, runtime) = runtime();
    let mut agent = AgentKernel::new().with_engine_factory(hanging_factory());
    let inputs = blocking_agent_inputs(&workspace);
    let (tx, rx) = std::sync::mpsc::channel();
    let runner_runtime = Arc::clone(&runtime);
    let thread = std::thread::spawn(move || {
        let mut sink = RecordingSink::new();
        let result = {
            let mut cx = SilkCx::new(&runner_runtime, "uid-agent", &mut sink);
            agent.compute(&inputs, &mut cx)
        };
        let _ = tx.send(result);
    });
    wait_for(|| !runtime.runs.is_empty(), "the blocking run to register");
    let run = runtime.runs.list().into_iter().next().expect("a registered run");
    run.request_stop(true);
    let result = rx.recv_timeout(Duration::from_secs(10)).expect("a stop ends the waiting turn");
    assert!(result.is_err(), "a stopped waiting run reports it: {result:?}");
    thread.join().expect("the blocking thread finished");
    assert_eq!(super::lease_user(&key), Some(LeaseUser::Working("holder".to_string())));
    drop(holder);
    wait_for(|| super::lease_user(&key).is_none(), "the holder's turn to be released");
    drop(state);
}

#[test]
fn parallel_runs_register_occupancy_without_waiting_for_each_other() {
    let fixture = Fixture::new();
    let inputs = fixture.inputs("feature/p1").with("parallel", json!(true));
    let mut kernel = WorkspaceKernel::default();
    let workspace = ready(&mut kernel, &inputs);
    let folder = PathBuf::from(&workspace.folder);
    let key = super::path_key(&folder);
    let first = block_on(take_turn(&workspace, "agent-p", None, None, |_| {}, std::future::pending()))
        .expect("first parallel run");
    assert_eq!(super::lease_user(&key), Some(LeaseUser::Working("agent-p".to_string())));
    let second = block_on(async {
        tokio::time::timeout(
            Duration::from_secs(2),
            take_turn(&workspace, "agent-q", None, None, |_| {}, std::future::pending()),
        )
        .await
    })
    .expect("a second parallel run does not wait")
    .expect("the second parallel run enters");
    for action in [node::REMOVE, node::FORCE_REMOVE] {
        let sink = press(&mut kernel, None, action);
        let status = shown(&sink, "status");
        assert!(
            status.contains("Nothing was removed")
                && status.contains("agent-p")
                && status.contains("working"),
            "{action}: {status}"
        );
        assert!(folder.is_dir());
    }
    drop(second);
    drop(first);
    assert_eq!(super::lease_user(&key), None);
    let sink = press(&mut kernel, None, node::REMOVE);
    assert!(shown(&sink, "status").contains("Removed the worktree"), "{}", shown(&sink, "status"));
    assert!(!folder.exists());
}

#[test]
fn remove_holds_the_folder_exclusively_and_releases_it_on_every_path() {
    let fixture = Fixture::new();
    let inputs = fixture.inputs("exclusive").with("parallel", json!(true));
    let mut kernel = WorkspaceKernel::default();
    let workspace = ready(&mut kernel, &inputs);
    let folder = PathBuf::from(&workspace.folder);
    let key = super::path_key(&folder);

    std::fs::write(folder.join("README.md"), "changed\n").unwrap();
    let sink = press(&mut kernel, None, node::REMOVE);
    assert!(shown(&sink, "status").contains("Nothing was removed"), "{}", shown(&sink, "status"));
    let probe = lease::registry()
        .lock_exclusive(&key, "test")
        .expect("a refused Remove released its exclusive guard");
    drop(probe);
    git::git_ok(&folder, &["checkout", "--", "README.md"]).unwrap();

    let guard = lease::registry().lock_exclusive(&key, "test").expect("a test guard");
    let sink = press(&mut kernel, None, node::REMOVE);
    let status = shown(&sink, "status");
    assert!(status.contains("Nothing was removed") && status.contains("being removed"), "{status}");
    let blocked = block_on(take_turn(&workspace, "agent-x", None, None, |_| {}, std::future::pending()));
    let blocked = blocked.expect_err("a run cannot enter a folder being removed");
    assert!(blocked.to_string().contains("being removed"), "{blocked}");
    drop(guard);

    let sink = press(&mut kernel, None, node::REMOVE);
    assert!(shown(&sink, "status").contains("Removed the worktree"), "{}", shown(&sink, "status"));
    assert!(!folder.exists());
}

#[test]
fn force_remove_final_check_refuses_a_run_that_started_between_and_releases_its_guard() {
    let (state, runtime) = runtime();
    let fixture = Fixture::new();
    let inputs = fixture.inputs("force-race").with("parallel", json!(true));
    let mut kernel = WorkspaceKernel::default();
    let workspace = ready(&mut kernel, &inputs);
    let folder = PathBuf::from(&workspace.folder);
    let key = super::path_key(&folder);
    let held: Arc<Mutex<Option<lease::ParallelGuard>>> = Arc::new(Mutex::new(None));
    let held_in = Arc::clone(&held);
    let key_in = key.clone();
    let raced = answer_next_after(&runtime.decisions, Decision::AllowOnce, move |_| {
        let guard = lease::registry()
            .enter_parallel(&key_in, "agent-raced")
            .expect("a run enters before the decision is answered");
        *held_in.lock().unwrap_or_else(|error| error.into_inner()) = Some(guard);
    });
    let sink = press(&mut kernel, Some(&runtime), node::FORCE_REMOVE);
    assert!(shown(&sink, "status").contains("Waiting for an answer"), "{}", shown(&sink, "status"));
    raced.join().expect("the answer thread finished");
    wait_force_done(&kernel);
    let ran = run(&mut kernel, &inputs);
    let status = ran.status();
    assert!(
        status.contains("Nothing was removed")
            && status.contains("agent-raced")
            && status.contains("working"),
        "{status}"
    );
    assert!(folder.is_dir());
    *held.lock().unwrap_or_else(|error| error.into_inner()) = None;

    let sink = press(&mut kernel, None, node::REMOVE);
    assert!(shown(&sink, "status").contains("Removed the worktree"), "{}", shown(&sink, "status"));
    assert!(!folder.exists());
    drop(state);
}

#[test]
fn force_remove_action_returns_before_the_person_answers() {
    let (state, runtime) = runtime();
    let fixture = Fixture::new();
    let inputs = fixture.inputs("force-background").with("parallel", json!(true));
    let mut kernel = WorkspaceKernel::default();
    let workspace = ready(&mut kernel, &inputs);
    let folder = PathBuf::from(&workspace.folder);
    let started = Instant::now();
    let sink = press(&mut kernel, Some(&runtime), node::FORCE_REMOVE);
    // Nobody has answered yet; a call that waited would take all of it. The rest
    // is slack for a busy machine, where a dozen git calls take their time.
    assert!(started.elapsed() < node::FORCE_REMOVE_WAIT / 2, "the action call did not wait for the person");
    let status = shown(&sink, "status");
    assert!(status.contains("Waiting for an answer") && status.contains("background"), "{status}");
    assert!(folder.is_dir(), "nothing is removed before the answer");
    let open = runtime.decisions.list();
    assert_eq!(open.len(), 1);
    assert!(runtime.decisions.answer(&open[0].id, Decision::deny("not now")));
    wait_force_done(&kernel);
    let ran = run(&mut kernel, &inputs);
    assert!(ran.status().contains("Nothing was removed: not now"), "{}", ran.status());
    assert!(folder.is_dir());
    drop(state);
}

#[test]
fn parallel_branch_folder_collisions_refuse_instead_of_switching() {
    let fixture = Fixture::new();
    let one_inputs = fixture.inputs("feature/a").with("parallel", json!(true));
    let mut one = WorkspaceKernel::default();
    let workspace = ready(&mut one, &one_inputs);
    let folder = PathBuf::from(&workspace.folder);
    assert_eq!(folder.file_name().and_then(|name| name.to_str()), Some("feature-a"));
    assert_eq!(git::worktree_branch(&folder).unwrap().as_deref(), Some("feature/a"));

    let two_inputs = fixture.inputs("feature-a").with("parallel", json!(true));
    let mut two = WorkspaceKernel::default();
    let ran = run(&mut two, &two_inputs);
    let status = ran.status();
    assert_eq!(ran.outputs().get(node::WORKSPACE_PORT), Some(&Value::Null));
    assert!(
        status.contains("worktree for branch 'feature/a'") && status.contains("not 'feature-a'"),
        "{status}"
    );
    assert_eq!(git::worktree_branch(&folder).unwrap().as_deref(), Some("feature/a"));

    let base = git::git_ok(&fixture.project, &["rev-parse", "HEAD"]).unwrap();
    git::ensure_branch(&fixture.project, "other", &base).unwrap();
    git::switch_branch(&folder, "other").unwrap();
    let error = block_on(take_turn(&workspace, "agent", None, None, |_| {}, std::future::pending()))
        .expect_err("take_turn never switches a parallel worktree");
    assert!(error.to_string().contains("will not switch"), "{error}");
    assert_eq!(git::worktree_branch(&folder).unwrap().as_deref(), Some("other"));

    let fix_inputs = fixture.inputs("Fix").with("parallel", json!(true));
    let mut fix = WorkspaceKernel::default();
    let ws_fix = ready(&mut fix, &fix_inputs);
    let folder_fix = PathBuf::from(&ws_fix.folder);
    let lower = fixture.container.join(git::safe_folder_name("fix"));
    if super::path_key(&folder_fix) == super::path_key(&lower) {
        let lower_inputs = fixture.inputs("fix").with("parallel", json!(true));
        let mut lower_kernel = WorkspaceKernel::default();
        let ran = run(&mut lower_kernel, &lower_inputs);
        let status = ran.status();
        assert_eq!(ran.outputs().get(node::WORKSPACE_PORT), Some(&Value::Null));
        assert!(status.contains("Fix") && status.contains("fix"), "{status}");
        assert_eq!(git::worktree_branch(&folder_fix).unwrap().as_deref(), Some("Fix"));
    }
}

#[test]
fn smaller_builds_is_deleted_only_by_the_node_that_ticked_it() {
    let fixture = Fixture::new();
    let location = fixture._tmp.path().join("smaller-worktrees");
    let inputs = |branch: &str, smaller: bool| {
        fixture
            .inputs(branch)
            .with(node::LOCATION_PORT, location.display().to_string())
            .with("parallel", json!(true))
            .with("smaller_builds", json!(smaller))
    };
    let cargo_path = location.join(".cargo").join("config.toml");
    let mut a = WorkspaceKernel::default();
    let _ = ready(&mut a, &inputs("small-a", true));
    assert!(cargo_path.exists());
    let mut b = WorkspaceKernel::default();
    let _ = ready(&mut b, &inputs("small-b", false));
    assert!(cargo_path.exists(), "a node with the box off left another node's file alone");
    let mut c = WorkspaceKernel::default();
    let _ = ready(&mut c, &inputs("small-c", false));
    assert!(cargo_path.exists());

    let ran = run(&mut a, &inputs("small-a", false));
    assert!(ran.result.is_ok(), "{}", ran.status());
    assert!(!cargo_path.exists(), "the node that ticked the box removed it when unticked");
    let ran = run(&mut b, &inputs("small-b", false));
    assert!(ran.result.is_ok(), "{}", ran.status());
    assert!(!cargo_path.exists());
}

#[test]
fn a_removed_worktree_is_not_recreated_until_refresh_or_a_trigger_changes() {
    let fixture = Fixture::new();
    let inputs = fixture.inputs("remember").with("parallel", json!(true));
    let mut kernel = WorkspaceKernel::default();
    let workspace = ready(&mut kernel, &inputs);
    let folder = PathBuf::from(&workspace.folder);
    let sink = press(&mut kernel, None, node::REMOVE);
    assert!(shown(&sink, "status").contains("Removed the worktree"), "{}", shown(&sink, "status"));
    assert!(!folder.exists());
    let saved = kernel.get_state();
    assert_eq!(saved.get("removed").and_then(Value::as_bool), Some(true));

    let mut reopened = WorkspaceKernel::default();
    reopened.set_state(&saved);
    let ran = run(&mut reopened, &inputs);
    let status = ran.status();
    assert!(status.contains("was removed") && status.contains("Press Refresh"), "{status}");
    assert_eq!(ran.outputs().get(node::WORKSPACE_PORT), Some(&Value::Null));
    assert!(!folder.exists(), "reopening the graph recreated the removed worktree");
    assert!(!git::is_worktree_of(&fixture.project, &folder).unwrap());

    let mut changed = WorkspaceKernel::default();
    changed.set_state(&saved);
    let other_inputs = fixture.inputs("remember-other").with("parallel", json!(true));
    let other = ready(&mut changed, &other_inputs);
    assert_ne!(super::path_key(Path::new(&other.folder)), super::path_key(&folder));
    assert!(!folder.exists());
    assert!(Path::new(&other.folder).is_dir());

    press(&mut reopened, None, node::REFRESH);
    let again = ready(&mut reopened, &inputs);
    assert_eq!(super::path_key(Path::new(&again.folder)), super::path_key(&folder));
    assert!(folder.exists());

    let sink = press(&mut reopened, None, node::REMOVE);
    assert!(shown(&sink, "status").contains("Removed the worktree"), "{}", shown(&sink, "status"));
    assert!(!folder.exists());
    let shared_inputs = fixture.inputs("remember").with("parallel", json!(false));
    let shared = ready(&mut reopened, &shared_inputs);
    assert!(shared.shared);
    assert!(Path::new(&shared.folder).is_dir());
    assert!(!folder.exists(), "changing Work in parallel made the shared worktree, not the removed one");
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

/// Git unregisters a worktree before it notices that a file in it cannot be
/// deleted. An open file has to stop Remove before that.
#[cfg(windows)]
#[test]
fn remove_leaves_a_worktree_whole_while_a_program_has_a_file_open_in_it() {
    let fixture = Fixture::new();
    let mut kernel = WorkspaceKernel::default();
    let ran = run(&mut kernel, &fixture.inputs("agent/open-file"));
    let folder = PathBuf::from(workspace_of(ran.outputs()).folder);
    let open = std::fs::File::open(folder.join("README.md")).expect("the open file");
    let status = shown(&press(&mut kernel, None, node::REMOVE), "status");
    assert!(status.contains("Nothing was removed: another program"), "{status}");
    assert!(folder.join("README.md").is_file(), "the folder is back under its name");
    assert!(git::is_linked_worktree(&folder), "git still knows the worktree");
    drop(open);
    let status = shown(&press(&mut kernel, None, node::REMOVE), "status");
    assert!(status.contains("Removed the worktree"), "{status}");
    assert!(!folder.exists());
}
