// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.workspace`: one git worktree for an agent, or one shared worktree
//! whose runs take turns.
//!
//! The node makes the worktree, shows its branch, changes, unmerged commits and
//! size, and hands the folder and the [`Workspace`] value on. The git rules live
//! in [`crate::workspace`]; this module is the node around them: its settings,
//! its status lines, and its buttons.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use silk_core::toolbox::{Floor, Risk};
use silk_core::{Decision, DecisionRequest, DecisionScope};
use silk_sandbox::process::{self, SpawnPolicy};

use crate::kernel::{ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;
use crate::workspace::size::{self, Shown, SizeMeter};
use crate::workspace::{self, git, meta, LeaseUser, Workspace};

use super::file_path;
use super::{controls, parse_declaration};

/// The kind's declaration.
pub const DECLARATION: &str = include_str!("../../declarations/silk.workspace.json");

/// The buttons.
pub const REFRESH: &str = "btn_refresh";
pub const OPEN_FOLDER: &str = "btn_open";
pub const REMOVE: &str = "btn_remove";
pub const FORCE_REMOVE: &str = "btn_force_remove";

/// The ports.
pub const PROJECT_PORT: &str = "project";
pub const BRANCH_PORT: &str = "branch";
pub const LOCATION_PORT: &str = "location";
pub const FOLDER_PORT: &str = "folder";
pub const WORKSPACE_PORT: &str = "workspace";

/// How long a background Force remove waits for the decision to be answered.
pub const FORCE_REMOVE_WAIT: Duration = Duration::from_secs(300);

/// `silk.workspace`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.workspace", declaration: DECLARATION, make: new_kernel };

/// A new `silk.workspace` kernel.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(WorkspaceKernel::default())
}

/// The node's settings as the last evaluation read them.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Settings {
    #[serde(default)]
    project: String,
    #[serde(default)]
    branch: String,
    #[serde(default)]
    location: String,
    #[serde(default)]
    parallel: bool,
    #[serde(default)]
    smaller_builds: bool,
    #[serde(default)]
    also_delete_branch: bool,
}

/// What a background Force remove has done or is doing, shared with the
/// kernel so `get_state` and the next evaluation see it.
#[derive(Default)]
struct BackgroundState {
    force_running: bool,
    removed: Option<String>,
    outcome: Option<String>,
}

fn background_lock(background: &Arc<Mutex<BackgroundState>>) -> std::sync::MutexGuard<'_, BackgroundState> {
    background.lock().unwrap_or_else(|error| error.into_inner())
}

/// The `silk.workspace` kernel.
#[derive(Default)]
pub struct WorkspaceKernel {
    settings: Settings,
    workspace: Option<Workspace>,
    container: Option<String>,
    sizes: SizeMeter,
    refresh_size: bool,
    background: Arc<Mutex<BackgroundState>>,
}

impl std::fmt::Debug for WorkspaceKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkspaceKernel")
            .field("workspace", &self.workspace)
            .field("container", &self.container)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Debug, Default)]
struct Report {
    location: String,
    branch: String,
    changes: String,
    unmerged: String,
    size: String,
    status: String,
}

impl Report {
    fn show(&self, cx: &mut SilkCx<'_>) {
        cx.display("shown_location", json!(self.location));
        cx.display("shown_branch", json!(self.branch));
        cx.display("shown_changes", json!(self.changes));
        cx.display("shown_unmerged", json!(self.unmerged));
        cx.display("shown_size", json!(self.size));
        cx.display("status", json!(self.status));
    }

    fn fresh() -> Self {
        Report {
            location: "—".to_string(),
            branch: "—".to_string(),
            changes: "0".to_string(),
            unmerged: "0".to_string(),
            size: "—".to_string(),
            status: String::new(),
        }
    }
}

fn nothing() -> Outputs {
    Outputs::new().with(FOLDER_PORT, Value::Null).with(WORKSPACE_PORT, Value::Null)
}

fn blocked_text(folder: &Path, user: LeaseUser) -> String {
    match user {
        LeaseUser::Working(agent) => {
            format!("an agent ({agent}) is working in {}; stop it first.", folder.display())
        }
        LeaseUser::Waiting(agent) => {
            format!("an agent ({agent}) is waiting to work in {}; stop it first.", folder.display())
        }
        LeaseUser::Removing => {
            format!("{} is being removed; try again after the removal.", folder.display())
        }
    }
}

impl WorkspaceKernel {
    fn report(&mut self, settings: &Settings) -> Report {
        Report { branch: settings.branch.clone(), ..Report::fresh() }
    }

    fn fail(report: &mut Report, cx: &mut SilkCx<'_>, message: impl Into<String>) -> Outputs {
        report.status = message.into();
        report.show(cx);
        nothing()
    }

    fn removed_folder(&self) -> Option<String> {
        background_lock(&self.background).removed.clone()
    }

    fn take_outcome(&self) -> Option<String> {
        background_lock(&self.background).outcome.take()
    }

    fn mark_removed(&self, folder: &Path) {
        background_lock(&self.background).removed = Some(folder.display().to_string());
    }

    fn clear_removed(&self) {
        let mut background = background_lock(&self.background);
        background.removed = None;
        background.outcome = None;
    }

    #[cfg(test)]
    pub(crate) fn force_running_for_test(&self) -> bool {
        background_lock(&self.background).force_running
    }

    fn workspace(&self) -> Result<(&Workspace, PathBuf, PathBuf), String> {
        let current = self
            .workspace
            .as_ref()
            .ok_or("There is no worktree yet. Press Refresh or check the Project and Branch.")?;
        let folder = PathBuf::from(&current.folder);
        let project = PathBuf::from(&current.project);
        if !folder.is_dir() {
            return Err(format!("{} is not there any more.", folder.display()));
        }
        if !git::is_worktree_of(&project, &folder)? {
            return Err(format!("{} is not a worktree of {}.", folder.display(), project.display()));
        }
        Ok((current, project, folder))
    }

    fn blocked_by_user(folder: &Path) -> Option<String> {
        workspace::lease_user(&workspace::path_key(folder)).map(|user| blocked_text(folder, user))
    }

    fn open_folder(&mut self, cx: &mut SilkCx<'_>) {
        let Some(folder) = self.workspace.as_ref().map(|ws| PathBuf::from(&ws.folder)) else {
            cx.display("status", json!("Nothing to open yet: make a worktree first."));
            return;
        };
        if !folder.is_dir() {
            cx.display("status", json!(format!("{} is not there any more.", folder.display())));
            return;
        }
        if cx.runtime_arc().is_none() {
            cx.display("status", json!("Open folder needs Silk's runtime to start the file manager."));
            return;
        }
        let (program, args) = if cfg!(windows) {
            ("explorer", vec![folder.to_string_lossy().into_owned()])
        } else if cfg!(target_os = "macos") {
            ("open", vec![folder.to_string_lossy().into_owned()])
        } else {
            ("xdg-open", vec![folder.to_string_lossy().into_owned()])
        };
        let mut spec = process::ChildSpec::new(program, args, folder.clone());
        spec.timeout = Duration::from_secs(10);
        spec.policy = SpawnPolicy::LogAndContinue;
        let asked = folder.display().to_string();
        let waited = cx.wait("opening the folder", Duration::from_secs(20), async move {
            process::run(&spec, std::future::pending::<()>()).await
        });
        let line = match waited {
            Ok(Ok(output)) if output.timed_out => format!("The file manager did not finish opening {asked}."),
            Ok(Ok(_)) => format!("Opened {asked}."),
            Ok(Err(error)) => format!("Could not open {asked}: {error}"),
            Err(error) => format!("Could not open {asked}: {error}"),
        };
        cx.display("status", json!(line));
    }

    fn show_removed(&mut self, cx: &mut SilkCx<'_>, text: &str) {
        let location = self.container.clone().unwrap_or_else(|| "—".to_string());
        let report = Report {
            location,
            branch: "—".to_string(),
            changes: "0".to_string(),
            unmerged: "0".to_string(),
            size: "—".to_string(),
            status: text.to_string(),
        };
        self.workspace = None;
        report.show(cx);
    }

    fn remove(&mut self, cx: &mut SilkCx<'_>) {
        if background_lock(&self.background).force_running {
            cx.display(
                "status",
                json!("Nothing was removed: a Force remove is already waiting for an answer in the inbox."),
            );
            return;
        }
        let _ = self.take_outcome();
        let (workspace, project, folder) = match self.workspace() {
            Ok(found) => (found.0.clone(), found.1, found.2),
            Err(message) => {
                cx.display("status", json!(format!("Nothing was removed: {message}")));
                return;
            }
        };
        let _guard = match workspace::lease::registry()
            .lock_exclusive(&workspace::path_key(&folder), "Remove")
        {
            Ok(guard) => guard,
            Err(user) => {
                cx.display("status", json!(format!("Nothing was removed: {}", blocked_text(&folder, user))));
                return;
            }
        };
        let state = match removal_state_of(&workspace, &project, &folder) {
            Ok(state) => state,
            Err(message) => {
                cx.display("status", json!(format!("Nothing was removed: {message}")));
                return;
            }
        };
        if !state.changed.is_empty() || state.unmerged() > 0 {
            let line = format!(
                "Nothing was removed, because this would be lost: {}. Commit and merge it, or use Force remove.",
                state.loss()
            );
            cx.display("status", json!(line));
            return;
        }
        if let Err(error) = git::remove_worktree(&project, &folder, false) {
            cx.display("status", json!(error));
            return;
        }
        let _ = meta::remove(&state.container, &folder);
        let mut line = format!("Removed the worktree at {}.", folder.display());
        if self.settings.also_delete_branch {
            line.push_str(&delete_after_remove(&project, &state));
        } else {
            line.push_str(&format!(" Kept branch '{}'.", state.branch));
        }
        self.mark_removed(&folder);
        background_lock(&self.background).outcome = Some(line.clone());
        self.show_removed(cx, &line);
    }

    fn force_remove(&mut self, cx: &mut SilkCx<'_>) {
        if background_lock(&self.background).force_running {
            cx.display(
                "status",
                json!("Nothing was removed: Force remove is already waiting for an answer in the inbox."),
            );
            return;
        }
        let _ = self.take_outcome();
        let (workspace, project, folder) = match self.workspace() {
            Ok(found) => (found.0.clone(), found.1, found.2),
            Err(message) => {
                cx.display("status", json!(format!("Nothing was removed: {message}")));
                return;
            }
        };
        if let Some(blocked) = Self::blocked_by_user(&folder) {
            cx.display("status", json!(format!("Nothing was removed: {blocked}")));
            return;
        }
        let before = match removal_state_of(&workspace, &project, &folder) {
            Ok(state) => state,
            Err(message) => {
                cx.display("status", json!(format!("Nothing was removed: {message}")));
                return;
            }
        };
        let runtime = match cx.runtime_arc() {
            Some(runtime) => runtime.clone(),
            None => {
                cx.display(
                    "status",
                    json!("Nothing was removed: confirming Force remove needs Silk's runtime."),
                );
                return;
            }
        };
        let delete_branch = self.settings.also_delete_branch;
        let lost = before.loss();
        let request = DecisionRequest {
            id: DecisionScope::next_id(),
            run_id: cx.node_uid().to_string(),
            chain: Vec::new(),
            tool: "Force remove a worktree".to_string(),
            call_id: String::new(),
            args_preview: format!(
                "Folder: {}\nBranch: {}\nWould lose: {}\nAlso delete the branch: {}",
                before.folder.display(),
                before.branch,
                lost,
                if delete_branch { "yes" } else { "no" }
            ),
            floor: Floor::Mutating,
            risk: Risk::from_floor(Floor::Mutating),
            reason: format!(
                "Remove the worktree at {} and lose {}?{}",
                before.folder.display(),
                lost,
                if delete_branch {
                    format!(" Branch '{}' will be deleted too.", before.branch)
                } else {
                    String::new()
                }
            ),
        };
        let ticket = runtime.decisions.open(request);
        background_lock(&self.background).force_running = true;
        let background = Arc::clone(&self.background);
        let folder_text = folder.display().to_string();
        runtime.handle().spawn(async move {
            let decision = tokio::time::timeout(FORCE_REMOVE_WAIT, ticket.wait())
                .await
                .unwrap_or_else(|_| Decision::deny("no answer in time"));
            let finalized = finalize_force(decision, delete_branch, workspace, project, folder, before).await;
            let mut state = background_lock(&background);
            state.force_running = false;
            state.outcome = Some(finalized.0);
            if finalized.1 {
                state.removed = Some(folder_text);
            }
        });
        cx.display(
            "status",
            json!(
                "Waiting for an answer to Force remove in the inbox. Nothing has been removed yet; \
                 the wait runs in the background."
            ),
        );
    }
}

async fn finalize_force(
    decision: Decision,
    delete_branch: bool,
    workspace: Workspace,
    project: PathBuf,
    folder: PathBuf,
    before: RemovalState,
) -> (String, bool) {
    match decision {
        Decision::AllowOnce => {}
        Decision::AllowRun | Decision::AllowAlways => {
            return (
                "Nothing was removed: Force remove needs Allow once from you, not a standing grant."
                    .to_string(),
                false,
            );
        }
        Decision::Deny { reason } => {
            let line = match reason.as_deref().map(str::trim).filter(|text| !text.is_empty()) {
                Some(reason) => format!("Nothing was removed: {reason}"),
                None => "Nothing was removed.".to_string(),
            };
            return (line, false);
        }
    }
    let task = tokio::task::spawn_blocking(move || {
        force_remove_now(&workspace, &project, &folder, &before, delete_branch)
    })
    .await;
    match task {
        Ok(outcome) => outcome,
        Err(error) => (format!("Nothing was removed: the removal task failed: {error}"), false),
    }
}

/// Do the final check and removal after Allow once. Returns the status line and
/// whether the worktree was removed.
fn force_remove_now(
    workspace: &Workspace,
    project: &Path,
    folder: &Path,
    before: &RemovalState,
    delete_branch: bool,
) -> (String, bool) {
    let _guard =
        match workspace::lease::registry().lock_exclusive(&workspace::path_key(folder), "Force remove") {
            Ok(guard) => guard,
            Err(user) => {
                return (format!("Nothing was removed: {}", blocked_text(folder, user)), false);
            }
        };
    let after = match removal_state_of(workspace, project, folder) {
        Ok(state) => state,
        Err(_) => {
            return (
                "Nothing was removed: the worktree changed while waiting. Press Force remove again to see what would be lost now."
                    .to_string(),
                false,
            );
        }
    };
    if !before.same_as(&after) {
        return (
            "Nothing was removed: the worktree changed while waiting. Press Force remove again to see what would be lost now."
                .to_string(),
            false,
        );
    }
    if let Err(error) = git::remove_worktree(project, folder, true) {
        return (error, false);
    }
    let _ = meta::remove(&before.container, folder);
    let mut line = format!("Removed the worktree at {}.", folder.display());
    if delete_branch {
        match before.branch_commit.as_deref() {
            Some(confirmed) => match git::branch_commit(project, &before.branch) {
                Ok(Some(current)) if current == confirmed => match git::delete_branch(project, &before.branch, true) {
                    Ok(()) => line.push_str(&format!(" Deleted branch '{}'.", before.branch)),
                    Err(error) => line.push_str(&format!(
                        " The worktree is gone, but branch '{}' was not deleted: {error}",
                        before.branch
                    )),
                },
                Ok(Some(_)) => line.push_str(&format!(
                    " The worktree is gone, but branch '{}' moved while waiting, so it was kept.",
                    before.branch
                )),
                Ok(None) => line.push_str(&format!(
                    " The worktree is gone; branch '{}' was not there to delete.",
                    before.branch
                )),
                Err(error) => line.push_str(&format!(
                    " The worktree is gone, but branch '{}' was kept: could not check it before deleting: {error}",
                    before.branch
                )),
            },
            None => line.push_str(&format!(
                " The worktree is gone; branch '{}' was not there to delete.",
                before.branch
            )),
        }
    } else {
        line.push_str(&format!(" Kept branch '{}'.", before.branch));
    }
    (line, true)
}

/// Delete a branch directly after a safe Remove, only after checking it is
/// fully in the base. Returns the sentence to append to the status line.
fn delete_after_remove(project: &Path, state: &RemovalState) -> String {
    match git::branch_commit(project, &state.branch) {
        Ok(Some(_)) => match git::branch_unmerged_count(project, &state.branch, &state.base) {
            Ok(0) => match git::delete_branch(project, &state.branch, true) {
                Ok(()) => format!(" Deleted branch '{}'.", state.branch),
                Err(error) => format!(
                    " The worktree is gone, but branch '{}' was not deleted: {error}",
                    state.branch
                ),
            },
            Ok(count) => format!(
                " The worktree is gone, but branch '{}' has {} unmerged commit{} into its base, so it was kept.",
                state.branch,
                count,
                if count == 1 { "" } else { "s" }
            ),
            Err(error) => format!(
                " The worktree is gone, but branch '{}' was kept: could not check it before deleting: {error}",
                state.branch
            ),
        },
        Ok(None) => format!(" The worktree is gone; branch '{}' was not there to delete.", state.branch),
        Err(error) => format!(
            " The worktree is gone, but branch '{}' was not deleted: {error}",
            state.branch
        ),
    }
}

/// What a worktree has now, for Remove and Force remove.
#[derive(Clone, Debug)]
struct RemovalState {
    container: PathBuf,
    folder: PathBuf,
    branch: String,
    base: String,
    branch_commit: Option<String>,
    /// The branch checked out in the worktree, or `None` when detached.
    worktree_branch: Option<String>,
    head: String,
    changed: Vec<String>,
    branch_unmerged: u64,
    detached_unmerged: u64,
}

impl RemovalState {
    fn unmerged(&self) -> u64 {
        self.branch_unmerged + self.detached_unmerged
    }

    fn loss(&self) -> String {
        let mut parts = Vec::new();
        if !self.changed.is_empty() {
            let where_ = match &self.worktree_branch {
                Some(branch) if branch != &self.branch => format!(" on branch '{branch}'"),
                None => " on detached HEAD".to_string(),
                _ => String::new(),
            };
            parts.push(format!(
                "{} changed file{}{}",
                self.changed.len(),
                if self.changed.len() == 1 { "" } else { "s" },
                where_
            ));
        }
        let unmerged = self.unmerged();
        if unmerged > 0 {
            let detail = match (self.branch_unmerged, self.detached_unmerged) {
                (a, 0) => format!("{} unmerged commit{}", a, if a == 1 { "" } else { "s" }),
                (0, b) => {
                    format!("{} unmerged commit{} on detached HEAD", b, if b == 1 { "" } else { "s" })
                }
                (a, b) => format!(
                    "{} unmerged commits ({} on branch '{}', {} on detached HEAD)",
                    a + b,
                    a,
                    self.branch,
                    b
                ),
            };
            parts.push(detail);
        }
        if parts.is_empty() {
            "nothing uncommitted or unmerged".to_string()
        } else {
            parts.join(", ")
        }
    }

    fn same_as(&self, other: &RemovalState) -> bool {
        self.folder == other.folder
            && self.branch == other.branch
            && self.base == other.base
            && self.branch_commit == other.branch_commit
            && self.worktree_branch == other.worktree_branch
            && self.head == other.head
            && self.changed == other.changed
            && self.branch_unmerged == other.branch_unmerged
            && self.detached_unmerged == other.detached_unmerged
    }
}

fn removal_state_of(workspace: &Workspace, project: &Path, folder: &Path) -> Result<RemovalState, String> {
    let container = folder
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| "the worktree has no container folder.".to_string())?;
    let record = meta::record(&container, folder)?
        .ok_or_else(|| "Silk did not make this worktree, so it will not remove it.".to_string())?;
    if workspace::path_key(Path::new(&record.project)) != workspace::path_key(project) {
        return Err("this worktree belongs to another project.".to_string());
    }
    let base = git::base_commit(project, &record.base, &record.base_commit);
    let branch = workspace.branch.clone();
    let branch_commit = git::branch_commit(project, &branch)?;
    let worktree_branch = git::worktree_branch(folder)?;
    let head = git::head(folder)?;
    let changed = git::status_lines(folder)?;
    let branch_unmerged = git::branch_unmerged_count(project, &branch, &base)?;
    let detached_unmerged = git::detached_unmerged_count(folder, &base)?;
    Ok(RemovalState {
        container,
        folder: folder.to_path_buf(),
        branch,
        base,
        branch_commit,
        worktree_branch,
        head,
        changed,
        branch_unmerged,
        detached_unmerged,
    })
}

impl SilkKernel for WorkspaceKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let previous = self.settings.clone();
        let previous_container = self.container.clone();
        let settings = Settings {
            project: controls::text_trimmed(inputs, PROJECT_PORT, "")?,
            branch: controls::text_trimmed(inputs, BRANCH_PORT, "")?,
            location: controls::text_trimmed(inputs, LOCATION_PORT, "")?,
            parallel: controls::flag(inputs, "parallel", false)?,
            smaller_builds: controls::flag(inputs, "smaller_builds", false)?,
            also_delete_branch: controls::flag(inputs, "also_delete_branch", false)?,
        };
        let mut pending_outcome = self.take_outcome();
        let same_triggers = previous.project == settings.project
            && previous.branch == settings.branch
            && previous.location == settings.location
            && previous.parallel == settings.parallel;
        let removed_folder = self.removed_folder();
        self.settings = settings.clone();
        if same_triggers {
            if let Some(folder) = removed_folder {
                self.workspace = None;
                let mut report = self.report(&settings);
                report.location = self.container.clone().unwrap_or_else(|| "—".to_string());
                let mut status =
                    pending_outcome.unwrap_or_else(|| format!("The worktree at {folder} was removed."));
                status.push_str(
                    " Press Refresh or change Project, Branch, Location or Work in parallel to make it again.",
                );
                report.status = status;
                report.show(cx);
                return Ok(nothing());
            }
        } else {
            if removed_folder.is_some() {
                self.clear_removed();
            }
            pending_outcome = None;
        }
        self.workspace = None;
        let mut report = self.report(&settings);

        if settings.project.is_empty() {
            return Ok(Self::fail(&mut report, cx, "Pick the project folder first."));
        }
        let asked = file_path::absolute(&file_path::expand_home(&settings.project));
        let project = match git::project_root(&asked) {
            Ok(project) => project,
            Err(error) => return Ok(Self::fail(&mut report, cx, error)),
        };
        if settings.branch.is_empty() {
            return Ok(Self::fail(&mut report, cx, "Type a branch name."));
        }
        if let Err(error) = git::check_branch(&settings.branch) {
            return Ok(Self::fail(&mut report, cx, error));
        }
        let container = if settings.location.is_empty() {
            let Some(parent) = project.parent() else {
                return Ok(Self::fail(
                    &mut report,
                    cx,
                    "This project has no parent folder to put worktrees beside.",
                ));
            };
            let name = project.file_name().and_then(|name| name.to_str()).unwrap_or("project");
            parent.join(format!("{name}-worktrees"))
        } else {
            file_path::absolute(&file_path::expand_home(&settings.location))
        };
        report.location = container.display().to_string();
        if git::overlaps(&container, &project) {
            return Ok(Self::fail(
                &mut report,
                cx,
                "Choose a Location outside the project and not a parent of it, so worktrees and their \
                 cargo settings never touch your own checkout.",
            ));
        }
        if let Err(error) = std::fs::create_dir_all(&container) {
            return Ok(Self::fail(
                &mut report,
                cx,
                format!("Could not make the Location folder {}: {error}", container.display()),
            ));
        }
        let mut notes: Vec<String> = Vec::new();
        let had_smaller_here = previous.smaller_builds
            && previous_container
                .as_deref()
                .is_some_and(|old| workspace::path_key(Path::new(old)) == workspace::path_key(&container));
        if settings.smaller_builds || had_smaller_here {
            match workspace::cargo::apply(&container, settings.smaller_builds) {
                Ok(Some(note)) => notes.push(note),
                Ok(None) => {}
                Err(error) => notes.push(format!("Could not update the cargo settings: {error}")),
            }
        }
        if std::env::var_os("CARGO_TARGET_DIR").is_some() {
            notes.push(
                "Warning: CARGO_TARGET_DIR is set in the environment, so cargo may share one target folder \
                 between worktrees."
                    .to_string(),
            );
        }

        let shared = !settings.parallel;
        let folder = if shared {
            container.join(git::SHARED_FOLDER)
        } else {
            let mut name = git::safe_folder_name(&settings.branch);
            if name.eq_ignore_ascii_case(git::SHARED_FOLDER) {
                name.push_str("-branch");
            }
            container.join(name)
        };
        let record = match meta::record(&container, &folder) {
            Ok(record) => record,
            Err(error) => return Ok(Self::fail(&mut report, cx, error)),
        };
        let record = match record {
            Some(mut record) => {
                if workspace::path_key(Path::new(&record.project)) != workspace::path_key(&project) {
                    return Ok(Self::fail(
                        &mut report,
                        cx,
                        format!("{} belongs to another project: {}.", folder.display(), record.project),
                    ));
                }
                match git::is_worktree_of(&project, &folder) {
                    Ok(true) => {}
                    Ok(false) => {
                        return Ok(Self::fail(
                            &mut report,
                            cx,
                            format!(
                                "{} is not a worktree of {} any more.",
                                folder.display(),
                                project.display()
                            ),
                        ));
                    }
                    Err(error) => return Ok(Self::fail(&mut report, cx, error)),
                }
                if !shared {
                    if !record.branch.is_empty() && record.branch != settings.branch {
                        return Ok(Self::fail(
                            &mut report,
                            cx,
                            format!(
                                "{} is the worktree for branch '{}', not '{}'. Two branch names can map \
                                 to one folder; choose another Branch or Location.",
                                folder.display(),
                                record.branch,
                                settings.branch
                            ),
                        ));
                    }
                    let current = match git::worktree_branch(&folder) {
                        Ok(branch) => branch,
                        Err(error) => return Ok(Self::fail(&mut report, cx, error)),
                    };
                    if current.as_deref() != Some(settings.branch.as_str()) {
                        let on = match current.as_deref() {
                            Some(branch) => format!("branch '{branch}'"),
                            None => "a detached HEAD".to_string(),
                        };
                        return Ok(Self::fail(
                            &mut report,
                            cx,
                            format!(
                                "{} is on {on}, not branch '{}'; Silk will not switch a parallel \
                                 worktree. Choose another Branch or Location.",
                                folder.display(),
                                settings.branch
                            ),
                        ));
                    }
                    if record.branch.is_empty() {
                        record.branch = settings.branch.clone();
                        let _ = meta::put(&container, &folder, record.clone());
                    }
                }
                let base = git::base_commit(&project, &record.base, &record.base_commit);
                if let Err(error) = git::ensure_branch(&project, &settings.branch, &base) {
                    return Ok(Self::fail(&mut report, cx, error));
                }
                record
            }
            None => {
                if folder.exists() {
                    return Ok(Self::fail(
                        &mut report,
                        cx,
                        format!(
                            "{} already exists and Silk did not make it there. Choose another Location or move \
                             that folder yourself.",
                            folder.display()
                        ),
                    ));
                }
                let base = match git::current_branch_or_commit(&project) {
                    Ok(base) => base,
                    Err(error) => return Ok(Self::fail(&mut report, cx, error)),
                };
                let base_commit = match git::resolve_commit(&project, &base) {
                    Ok(commit) => commit,
                    Err(error) => return Ok(Self::fail(&mut report, cx, error)),
                };
                if let Err(error) = git::ensure_branch(&project, &settings.branch, &base_commit) {
                    return Ok(Self::fail(&mut report, cx, error));
                }
                let made = if shared {
                    git::add_worktree_detached(&project, &folder, &base_commit)
                } else {
                    git::add_worktree_branch(&project, &folder, &settings.branch, &base_commit)
                };
                if let Err(error) = made {
                    return Ok(Self::fail(&mut report, cx, format!("Could not make the worktree: {error}")));
                }
                let record = meta::WorktreeRecord {
                    project: project.display().to_string(),
                    folder: folder.display().to_string(),
                    base,
                    base_commit,
                    shared,
                    branch: settings.branch.clone(),
                };
                if let Err(error) = meta::put(&container, &folder, record.clone()) {
                    return Ok(Self::fail(
                        &mut report,
                        cx,
                        format!("Made {} but could not remember it: {error}", folder.display()),
                    ));
                }
                record
            }
        };
        let changed = match git::status_lines(&folder) {
            Ok(lines) => lines.len(),
            Err(error) => return Ok(Self::fail(&mut report, cx, error)),
        };
        let base = git::base_commit(&project, &record.base, &record.base_commit);
        let unmerged = match git::node_unmerged_count(&project, &folder, &settings.branch, &base) {
            Ok(count) => count,
            Err(error) => return Ok(Self::fail(&mut report, cx, error)),
        };
        report.branch = settings.branch.clone();
        report.changes = changed.to_string();
        report.unmerged = unmerged.to_string();
        let refresh = std::mem::take(&mut self.refresh_size);
        report.size = match self.sizes.shown(&folder, refresh) {
            Shown::Measuring => "Measuring…".to_string(),
            Shown::Bytes(bytes) => size::format_bytes(bytes),
        };
        let mut status = if shared {
            "Ready. One shared worktree; agents take turns.".to_string()
        } else {
            "Ready. One worktree for this branch.".to_string()
        };
        for note in &notes {
            status.push(' ');
            status.push_str(note);
        }
        if let Some(outcome) = pending_outcome {
            status = outcome;
        }
        report.status = status;
        report.show(cx);
        let workspace = Workspace {
            project: project.display().to_string(),
            folder: folder.display().to_string(),
            branch: settings.branch.clone(),
            shared,
        };
        background_lock(&self.background).removed = None;
        self.workspace = Some(workspace.clone());
        self.container = Some(container.display().to_string());
        Ok(Outputs::new()
            .with(FOLDER_PORT, json!(workspace.folder))
            .with(WORKSPACE_PORT, workspace.to_value()))
    }

    fn on_action(&mut self, action: &str, cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        match action {
            REFRESH => {
                self.clear_removed();
                self.refresh_size = true;
                Ok(ActionOutcome::Reevaluate)
            }
            OPEN_FOLDER => {
                self.open_folder(cx);
                Ok(ActionOutcome::Continue)
            }
            REMOVE => {
                self.remove(cx);
                Ok(ActionOutcome::Continue)
            }
            FORCE_REMOVE => {
                self.force_remove(cx);
                Ok(ActionOutcome::Continue)
            }
            _ => Ok(ActionOutcome::Continue),
        }
    }

    fn get_state(&self) -> Value {
        let removed = self.removed_folder();
        if self.settings == Settings::default()
            && self.workspace.is_none()
            && self.container.is_none()
            && removed.is_none()
        {
            return Value::Null;
        }
        json!({
            "settings": self.settings,
            "workspace": self.workspace.as_ref().map(Workspace::to_value),
            "container": self.container,
            "removed": removed.is_some(),
            "removed_folder": removed,
        })
    }

    fn set_state(&mut self, state: &Value) {
        self.settings = state
            .get("settings")
            .cloned()
            .and_then(|value| serde_json::from_value::<Settings>(value).ok())
            .unwrap_or_default();
        self.workspace = state.get("workspace").and_then(|value| Workspace::from_value(value).ok().flatten());
        self.container = state.get("container").and_then(Value::as_str).map(str::to_string);
        let removed_folder = state.get("removed_folder").and_then(Value::as_str).map(str::to_string);
        let removed =
            state.get("removed").and_then(Value::as_bool).unwrap_or_else(|| removed_folder.is_some());
        let mut background = background_lock(&self.background);
        background.removed = if removed { Some(removed_folder.unwrap_or_default()) } else { None };
        background.outcome = None;
        background.force_running = false;
    }
}
