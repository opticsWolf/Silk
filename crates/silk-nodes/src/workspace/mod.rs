// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The git worktree model behind `silk.workspace` and the agent turns.
//!
//! Kept apart from the kernel so the rules can be tested on small temporary
//! repositories: [`git`] runs git through the sandbox's guarded children,
//! [`lease`] hands out a shared worktree one run at a time, [`meta`] remembers
//! which worktrees Silk made and from which base branch, and [`cargo`] owns the
//! optional settings file.

pub mod cargo;
pub mod git;
pub mod lease;
pub mod meta;
pub mod size;

use std::future::Future;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use silk_core::RunControl;

pub use lease::LeaseUser;

/// Who is using or waiting for a shared worktree, if anyone is.
pub fn lease_user(key: &str) -> Option<LeaseUser> {
    lease::registry().user_state(key)
}

/// The worktree one Workspace node hands downstream.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Workspace {
    /// The project checkout it branches from.
    pub project: String,
    /// The worktree folder.
    pub folder: String,
    /// The branch the run works on.
    pub branch: String,
    /// Whether several agents take turns in one shared worktree.
    pub shared: bool,
}

impl Workspace {
    pub fn to_value(&self) -> Value {
        json!({
            "project": self.project,
            "folder": self.folder,
            "branch": self.branch,
            "shared": self.shared,
        })
    }

    /// Read a workspace port value. `Null` and an empty map are nothing.
    pub fn from_value(value: &Value) -> Result<Option<Workspace>, String> {
        let empty = match value {
            Value::Null => true,
            Value::Object(map) => map.is_empty(),
            _ => false,
        };
        if empty {
            return Ok(None);
        }
        let Some(map) = value.as_object() else {
            return Err("needs a workspace map".to_string());
        };
        let text = |key: &str| -> Result<String, String> {
            map.get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .map(str::to_string)
                .ok_or_else(|| format!("needs \"{key}\": wire a Workspace node"))
        };
        let shared = map
            .get("shared")
            .and_then(Value::as_bool)
            .ok_or_else(|| "needs \"shared\": wire a Workspace node".to_string())?;
        Ok(Some(Workspace {
            project: text("project")?,
            folder: text("folder")?,
            branch: text("branch")?,
            shared,
        }))
    }
}

/// A path with one spelling for map keys and comparisons.
pub fn path_key(path: &Path) -> String {
    let text = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut key = text.to_string_lossy().replace('\\', "/");
    while key.len() > 1 && key.ends_with('/') {
        key.pop();
    }
    if cfg!(windows) {
        key = key.to_ascii_lowercase();
    }
    key
}

/// What a shared-worktree folder looks like when an agent got the folder but
/// not the workspace value.
pub fn shared_worktree_hint(folder: &Path) -> Option<String> {
    if let Ok(Some(record)) = meta::record_beside(folder) {
        if record.shared {
            return Some(record.folder);
        }
    }
    let named_shared = folder.file_name().and_then(|name| name.to_str()) == Some(git::SHARED_FOLDER);
    if named_shared && git::is_linked_worktree(folder) {
        return Some(folder.display().to_string());
    }
    None
}

/// The error an agent reports when it only got the folder of a shared
/// worktree.
pub fn shared_worktree_message(folder: &str) -> String {
    format!(
        "this folder is a shared worktree ({folder}), which one agent run at a time uses and switches \
         branches in. Connect the Workspace node's `workspace` output to this node (or to the ToolBox's \
         `workspace` input) so the run can take its turn."
    )
}

/// What a run holds while it works in a worktree.
#[derive(Debug)]
pub enum TurnLease {
    Shared(lease::LeaseGuard),
    Parallel(lease::ParallelGuard),
}

/// What a run holds while it works in a worktree.
#[derive(Debug)]
pub struct Turn {
    _lease: Option<TurnLease>,
}

/// Why a run could not take its turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TurnError {
    Stopped,
    Failed(String),
}

impl std::fmt::Display for TurnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TurnError::Stopped => f.write_str("stopped while waiting for the shared worktree"),
            TurnError::Failed(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for TurnError {}

impl From<String> for TurnError {
    fn from(message: String) -> Self {
        TurnError::Failed(message)
    }
}

/// Take the worktree for one run: wait for a shared worktree's turn, commit
/// the previous run's leftovers to its branch, and switch to *workspace*'s
/// branch. The returned guard keeps the turn until it is dropped.
///
/// *control* identifies the run as a lease holder; *parent* is a delegated
/// run's parent control, so a worker shares a turn its own orchestrator holds.
/// *on_wait* receives the line to show while waiting (the folder's holder).
pub async fn take_turn(
    workspace: &Workspace,
    agent: &str,
    control: Option<&RunControl>,
    parent: Option<&RunControl>,
    mut on_wait: impl FnMut(&str),
    cancel: impl Future<Output = ()>,
) -> Result<Turn, TurnError> {
    let project = PathBuf::from(&workspace.project);
    let folder = PathBuf::from(&workspace.folder);
    if !folder.is_dir() {
        return Err(TurnError::Failed(format!("the worktree folder {} is not there", folder.display())));
    }
    if !workspace.shared {
        // A parallel worktree belongs to one branch. It is never switched
        // here: two branch names that map to one folder must refuse clearly.
        let workspace_for_check = workspace.clone();
        let folder_for_check = folder.clone();
        let checked = tokio::task::spawn_blocking(move || -> Result<(), String> {
            if let Some(record) = meta::record_beside(&folder_for_check)? {
                if !record.branch.is_empty() && record.branch != workspace_for_check.branch {
                    return Err(format!(
                        "{} is the worktree for branch '{}', not '{}'. Two branch names can map to \
                         one folder; choose another Branch or Location.",
                        folder_for_check.display(),
                        record.branch,
                        workspace_for_check.branch
                    ));
                }
            }
            let current = git::worktree_branch(&folder_for_check)?;
            if current.as_deref() != Some(workspace_for_check.branch.as_str()) {
                let on = match current.as_deref() {
                    Some(branch) => format!("branch '{branch}'"),
                    None => "a detached HEAD".to_string(),
                };
                return Err(format!(
                    "{} is on {on}, not branch '{}'; Silk will not switch a parallel worktree. \
                     Choose another Branch or Location.",
                    folder_for_check.display(),
                    workspace_for_check.branch
                ));
            }
            Ok(())
        })
        .await
        .map_err(|error| TurnError::Failed(format!("could not check the worktree: {error}")))?;
        checked.map_err(TurnError::Failed)?;
        let guard =
            lease::registry().enter_parallel(&path_key(&folder), agent).map_err(|user| match user {
                LeaseUser::Removing => TurnError::Failed(format!(
                    "{} is being removed; try again after the removal.",
                    folder.display()
                )),
                LeaseUser::Working(agent) => TurnError::Failed(format!(
                    "{agent} is using {}; try again when it finishes.",
                    folder.display()
                )),
                LeaseUser::Waiting(agent) => TurnError::Failed(format!(
                    "{agent} is waiting to use {}; try again later.",
                    folder.display()
                )),
            })?;
        if !folder.is_dir() {
            drop(guard);
            return Err(TurnError::Failed(format!("the worktree folder {} is not there", folder.display())));
        }
        return Ok(Turn { _lease: Some(TurnLease::Parallel(guard)) });
    }
    let key = path_key(&folder);
    let registry = lease::registry();
    let acquired = registry
        .acquire(
            &key,
            agent,
            &workspace.branch,
            control,
            parent,
            |ahead| on_wait(&format!("Waiting for {ahead} to finish in the shared worktree…")),
            cancel,
        )
        .await
        .map_err(|error| match error {
            lease::AcquireError::Stopped => TurnError::Stopped,
            lease::AcquireError::OtherBranch { holder, branch } => TurnError::Failed(format!(
                "cannot use branch '{}': the shared worktree is held by {holder} on branch '{branch}'",
                workspace.branch
            )),
        })?;
    let guard = acquired.guard;
    if acquired.nested {
        return Ok(Turn { _lease: Some(TurnLease::Shared(guard)) });
    }
    let entered_workspace = workspace.clone();
    let entered_project = project.clone();
    let entered_folder = folder.clone();
    let previous_agent = acquired.previous_agent.clone();
    let switched = tokio::task::spawn_blocking(move || {
        switch_for_run(&entered_workspace, &entered_project, &entered_folder, previous_agent.as_deref())
    })
    .await;
    match switched {
        Ok(Ok(())) => Ok(Turn { _lease: Some(TurnLease::Shared(guard)) }),
        Ok(Err(error)) => {
            drop(guard);
            Err(TurnError::Failed(error))
        }
        Err(error) => {
            drop(guard);
            Err(TurnError::Failed(format!("the worktree could not switch branches: {error}")))
        }
    }
}

/// Commit uncommitted leftovers to the branch they are on, then switch the
/// shared worktree to this run's branch.
fn switch_for_run(
    workspace: &Workspace,
    project: &Path,
    folder: &Path,
    previous_agent: Option<&str>,
) -> Result<(), String> {
    let changed = git::status_lines(folder)?;
    if !changed.is_empty() {
        let Some(branch) = git::worktree_branch(folder)? else {
            return Err(
                "the shared worktree has uncommitted changes but is not on a branch; commit them by hand \
                 first"
                    .to_string(),
            );
        };
        let _ = branch;
        let agent = previous_agent.unwrap_or("agent");
        git::commit_wip(folder, agent)
            .map_err(|error| format!("could not commit the previous run's changes to its branch: {error}"))?;
    }
    let record = meta::record_beside(folder)
        .map_err(|error| format!("could not read the Workspace record: {error}"))?
        .ok_or_else(|| {
            format!(
                "{} is not a worktree Silk made, so it has no base branch to create a branch from",
                folder.display()
            )
        })?;
    let base = git::base_commit(project, &record.base, &record.base_commit);
    git::ensure_branch(project, &workspace.branch, &base)?;
    git::switch_branch(folder, &workspace.branch).map_err(|error| {
        format!("could not switch the shared worktree to branch '{}': {error}", workspace.branch)
    })?;
    Ok(())
}

#[cfg(test)]
mod tests;
