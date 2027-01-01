// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Git commands for the Workspace node and the agent turns that use it.
//!
//! Every command runs as a child of [`silk_sandbox::process`]: no shell string
//! is built, the environment is the scrubbed allow-list, and a command that
//! does not end kills its whole tree. Branch names are checked with
//! `git check-ref-format --branch` before any other command sees them, and are
//! never allowed to start with `-`, so a branch name cannot act as an option.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use silk_sandbox::process::{self, SpawnPolicy};

/// How long one git command may take. A commit hook may be slow; a wedged one
/// still has to end.
pub const GIT_TIMEOUT: Duration = Duration::from_secs(120);

/// How long a commit may take: a pre-commit hook (a formatter, a test gate)
/// can legitimately run for minutes.
pub const COMMIT_TIMEOUT: Duration = Duration::from_secs(600);

/// What `git check-ref-format --branch` allows and a branch folder must keep
/// out of the way of.
pub const SHARED_FOLDER: &str = "shared";

/// The result of one command.
#[derive(Clone, Debug)]
pub struct GitOutput {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

impl GitOutput {
    pub fn ok(&self) -> bool {
        self.code == 0
    }

    /// What to show a person when the command failed.
    pub fn failed(&self, what: &str) -> String {
        let detail = if !self.stderr.trim().is_empty() {
            self.stderr.trim().to_string()
        } else if !self.stdout.trim().is_empty() {
            self.stdout.trim().to_string()
        } else {
            format!("git exited with code {}", self.code)
        };
        format!("{what}: {detail}")
    }
}

/// One git command, without waiting on a shell.
pub fn run_git(cwd: &Path, args: &[&str]) -> Result<GitOutput, String> {
    run_git_timeout(cwd, args, GIT_TIMEOUT)
}

/// One git command with an explicit deadline.
pub fn run_git_timeout(cwd: &Path, args: &[&str], timeout: Duration) -> Result<GitOutput, String> {
    let owned: Vec<String> = args.iter().map(|arg| (*arg).to_string()).collect();
    let output = run_program("git", &owned, cwd, timeout)?;
    Ok(GitOutput { code: output.code.unwrap_or(-1), stdout: output.stdout, stderr: output.stderr })
}

/// One reading git command, with `--no-optional-locks` so it never takes
/// `index.lock` while an agent has the worktree open.
pub fn run_git_read(cwd: &Path, args: &[&str]) -> Result<GitOutput, String> {
    let mut all: Vec<&str> = Vec::with_capacity(args.len() + 1);
    all.push("--no-optional-locks");
    all.extend_from_slice(args);
    run_git(cwd, &all)
}

/// One git command that must succeed; its trimmed standard output.
pub fn git_ok(cwd: &Path, args: &[&str]) -> Result<String, String> {
    let output = run_git(cwd, args)?;
    if output.ok() {
        Ok(output.stdout.trim().to_string())
    } else {
        Err(output.failed(&format!("git {}", args.first().copied().unwrap_or(""))))
    }
}

/// One reading git command that must succeed; its trimmed standard output.
pub fn git_read_ok(cwd: &Path, args: &[&str]) -> Result<String, String> {
    let output = run_git_read(cwd, args)?;
    if output.ok() {
        Ok(output.stdout.trim().to_string())
    } else {
        Err(output.failed(&format!("git {}", args.first().copied().unwrap_or(""))))
    }
}

struct ProgramOutput {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

/// Run *program* with *args* in *cwd*, through the sandbox's guarded child.
fn run_program(
    program: &str,
    args: &[String],
    cwd: &Path,
    timeout: Duration,
) -> Result<ProgramOutput, String> {
    let program = PathBuf::from(program);
    let what = format!("'{}'", program.display());
    let build_program = program.clone();
    let build_args = args.to_vec();
    let build_cwd = cwd.to_path_buf();
    let mut env = process::scrubbed_env(&[]);
    // A hook or credential helper must never wait for a person on stdin.
    env.push(("GIT_TERMINAL_PROMPT".to_string(), "0".to_string()));
    env.push(("GIT_EDITOR".to_string(), "true".to_string()));
    let mut child = process::spawn_std(
        SpawnPolicy::FailClosed,
        move || {
            let mut command = std::process::Command::new(&build_program);
            command
                .args(&build_args)
                .current_dir(&build_cwd)
                .env_clear()
                .envs(env.clone())
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            command
        },
        &what,
    )?;
    let mut stdout = child.stdout().ok_or_else(|| format!("{what} has no stdout"))?;
    let mut stderr = child.stderr().ok_or_else(|| format!("{what} has no stderr"))?;
    let out_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = stdout.read_to_end(&mut bytes);
        bytes
    });
    let err_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = stderr.read_to_end(&mut bytes);
        bytes
    });
    let deadline = Instant::now() + timeout;
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.start_kill();
                    let _ = child.wait();
                    timed_out = true;
                    break None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(error) => return Err(format!("{what} could not be waited on: {error}")),
        }
    };
    let stdout = String::from_utf8_lossy(&out_reader.join().unwrap_or_default()).into_owned();
    let stderr = String::from_utf8_lossy(&err_reader.join().unwrap_or_default()).into_owned();
    if timed_out {
        return Err(format!("{what} did not finish within {}s", timeout.as_secs()));
    }
    Ok(ProgramOutput { code: status.and_then(|status| status.code()), stdout, stderr })
}

/// The repository root *folder* belongs to, or the reason it is not a git
/// checkout.
pub fn project_root(folder: &Path) -> Result<PathBuf, String> {
    if !folder.is_dir() {
        return Err(format!("{} is not a folder", folder.display()));
    }
    let output = run_git_read(folder, &["rev-parse", "--show-toplevel"])?;
    if !output.ok() {
        return Err(format!("{} is not a git checkout: {}", folder.display(), output.failed("git")));
    }
    let root = PathBuf::from(output.stdout.trim());
    Ok(std::path::absolute(&root).unwrap_or(root))
}

/// Check *branch* with git's own rule. A name that starts with `-` is refused
/// before git sees it, so it can never be parsed as an option.
pub fn check_branch(branch: &str) -> Result<(), String> {
    if branch.trim().is_empty() {
        return Err("the branch name is empty".to_string());
    }
    if branch.starts_with('-') {
        return Err(format!("'{branch}' is not a valid branch name: it starts with '-'"));
    }
    if branch.chars().any(|c| c.is_control()) {
        return Err(format!("'{branch}' is not a valid branch name: it has a control character"));
    }
    let output = run_git_read(Path::new("."), &["check-ref-format", "--branch", branch])?;
    if !output.ok() {
        let detail = output.failed("git check-ref-format");
        return Err(format!("'{branch}' is not a valid branch name: {detail}"));
    }
    if output.stdout.trim() != branch {
        return Err(format!("'{branch}' is not a valid branch name"));
    }
    Ok(())
}

/// The branch name as a folder name that is safe on every platform.
pub fn safe_folder_name(branch: &str) -> String {
    let mut out = String::new();
    for ch in branch.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            if !out.ends_with('-') {
                out.push('-');
            }
        }
    }
    let mut trimmed = out.trim_matches('-').trim_matches('.').to_string();
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        trimmed = "branch".to_string();
    }
    if trimmed.len() > 120 {
        trimmed.truncate(120);
    }
    let upper = trimmed.to_ascii_uppercase();
    let reserved = ["CON", "PRN", "AUX", "NUL"]
        .iter()
        .any(|name| upper == *name || upper.starts_with(&format!("{name}.")));
    if reserved {
        trimmed = format!("_{trimmed}");
    }
    trimmed
}

/// Whether branch *name* exists in the project.
pub fn branch_exists(project: &Path, branch: &str) -> Result<bool, String> {
    let output =
        run_git_read(project, &["show-ref", "--verify", "--quiet", &format!("refs/heads/{branch}")])?;
    match output.code {
        0 => Ok(true),
        1 => Ok(false),
        _ => Err(output.failed("git show-ref")),
    }
}

/// Create branch *branch* at *commit* in *project*, when it is not there yet.
pub fn ensure_branch(project: &Path, branch: &str, commit: &str) -> Result<(), String> {
    if branch_exists(project, branch)? {
        return Ok(());
    }
    git_ok(project, &["branch", branch, commit])?;
    Ok(())
}

/// The commit *reference* names.
pub fn resolve_commit(project: &Path, reference: &str) -> Result<String, String> {
    let reference = if reference.starts_with("refs/") || is_commit(reference) {
        reference.to_string()
    } else {
        format!("refs/heads/{reference}")
    };
    git_read_ok(project, &["rev-parse", "--verify", &format!("{reference}^{{commit}}")])
}

/// The commit `refs/heads/<branch>` points at, or `None` when it does not
/// exist.
pub fn branch_commit(project: &Path, branch: &str) -> Result<Option<String>, String> {
    let reference = format!("refs/heads/{branch}^{{commit}}");
    let output = run_git_read(project, &["rev-parse", "--verify", "--quiet", &reference])?;
    match output.code {
        0 => {
            let commit = output.stdout.trim();
            if commit.is_empty() {
                Ok(None)
            } else {
                Ok(Some(commit.to_string()))
            }
        }
        1 => Ok(None),
        _ => Err(output.failed("git rev-parse")),
    }
}

/// The project's current branch, or its commit when HEAD is detached.
pub fn current_branch_or_commit(project: &Path) -> Result<String, String> {
    let output = run_git_read(project, &["symbolic-ref", "--quiet", "--short", "HEAD"])?;
    if output.ok() {
        let branch = output.stdout.trim();
        if !branch.is_empty() {
            return Ok(branch.to_string());
        }
    }
    git_read_ok(project, &["rev-parse", "--verify", "HEAD"])
}

/// Whether *text* looks like a full commit hash.
pub fn is_commit(text: &str) -> bool {
    text.len() >= 7 && text.chars().all(|c| c.is_ascii_hexdigit())
}

/// The base revision to compare against: the branch when it still exists, else
/// the commit saved when the worktree was made.
pub fn base_commit(project: &Path, base: &str, saved: &str) -> String {
    if !is_commit(base) && branch_exists(project, base).unwrap_or(false) {
        format!("refs/heads/{base}")
    } else if is_commit(base) {
        base.to_string()
    } else if !saved.is_empty() {
        saved.to_string()
    } else {
        base.to_string()
    }
}

/// The current branch checked out in a worktree, or `None` when detached.
pub fn worktree_branch(folder: &Path) -> Result<Option<String>, String> {
    let output = run_git_read(folder, &["symbolic-ref", "--quiet", "--short", "HEAD"])?;
    if output.ok() {
        let branch = output.stdout.trim();
        Ok((!branch.is_empty()).then(|| branch.to_string()))
    } else {
        Ok(None)
    }
}

/// Read one line of `git worktree list --porcelain` entries.
pub fn worktrees(project: &Path) -> Result<Vec<(PathBuf, Option<String>)>, String> {
    let output = git_read_ok(project, &["worktree", "list", "--porcelain"])?;
    let mut entries = Vec::new();
    let mut path: Option<PathBuf> = None;
    let mut branch: Option<String> = None;
    let finish = |path: &mut Option<PathBuf>, branch: &mut Option<String>, entries: &mut Vec<_>| {
        if let Some(found) = path.take() {
            entries.push((found, branch.take()));
        }
    };
    for line in output.lines() {
        if line.is_empty() {
            finish(&mut path, &mut branch, &mut entries);
            continue;
        }
        if let Some(rest) = line.strip_prefix("worktree ") {
            path = Some(PathBuf::from(rest.trim()));
        } else if let Some(rest) = line.strip_prefix("branch ") {
            branch = rest.trim().strip_prefix("refs/heads/").map(str::to_string);
        }
    }
    finish(&mut path, &mut branch, &mut entries);
    Ok(entries)
}

/// Whether *folder* is a linked worktree of *project*.
pub fn is_worktree_of(project: &Path, folder: &Path) -> Result<bool, String> {
    if !folder.is_dir() {
        return Ok(false);
    }
    let project_key = crate::workspace::path_key(project);
    let folder_key = crate::workspace::path_key(folder);
    if project_key == folder_key {
        return Ok(false);
    }
    Ok(worktrees(project)?.into_iter().any(|(path, _)| crate::workspace::path_key(&path) == folder_key))
}

/// Whether *folder* is a linked git worktree (its git dir differs from the
/// common git dir), whichever repository it belongs to.
pub fn is_linked_worktree(folder: &Path) -> bool {
    if !folder.is_dir() {
        return false;
    }
    let git_dir = git_read_ok(folder, &["rev-parse", "--absolute-git-dir"]);
    let common = git_read_ok(folder, &["rev-parse", "--path-format=absolute", "--git-common-dir"]);
    match (git_dir, common) {
        (Ok(git_dir), Ok(common)) => {
            crate::workspace::path_key(Path::new(git_dir.trim()))
                != crate::workspace::path_key(Path::new(common.trim()))
        }
        _ => false,
    }
}

/// Add a worktree for *branch* at *folder*, creating the branch from *base*
/// when it does not exist yet.
pub fn add_worktree_branch(project: &Path, folder: &Path, branch: &str, base: &str) -> Result<(), String> {
    let folder_text = folder.to_string_lossy().into_owned();
    if branch_exists(project, branch)? {
        git_ok(project, &["worktree", "add", &folder_text, branch])?;
    } else {
        git_ok(project, &["worktree", "add", "-b", branch, &folder_text, base])?;
    }
    Ok(())
}

/// Add a detached worktree at *folder* from *base*.
pub fn add_worktree_detached(project: &Path, folder: &Path, base: &str) -> Result<(), String> {
    let folder_text = folder.to_string_lossy().into_owned();
    git_ok(project, &["worktree", "add", "--detach", &folder_text, base])?;
    Ok(())
}

/// Switch the worktree at *folder* to *branch*.
pub fn switch_branch(folder: &Path, branch: &str) -> Result<(), String> {
    let current = worktree_branch(folder)?;
    if current.as_deref() == Some(branch) {
        return Ok(());
    }
    git_ok(folder, &["switch", branch])?;
    Ok(())
}

/// Commit every uncommitted change in *folder* as a work-in-progress commit,
/// leaving all hooks in place.
pub fn commit_wip(folder: &Path, agent: &str) -> Result<(), String> {
    git_ok(folder, &["add", "-A"])?;
    let agent = agent.trim();
    let message = if agent.is_empty() {
        "Work in progress (agent)".to_string()
    } else {
        format!("Work in progress ({agent})")
    };
    let output = run_git_timeout(folder, &["commit", "-m", &message], COMMIT_TIMEOUT)?;
    if output.ok() {
        return Ok(());
    }
    // Leave the working tree as it was: a failed commit (a hook, a missing
    // identity) keeps its files, and the index goes back to unstaged.
    let _ = run_git(folder, &["reset", "--quiet"]);
    Err(output.failed("git commit"))
}

/// The uncommitted entries `git status` reports, untracked files included.
pub fn status_lines(folder: &Path) -> Result<Vec<String>, String> {
    let output = git_read_ok(folder, &["status", "--porcelain=v1", "--untracked-files=all"])?;
    Ok(output.lines().filter(|line| !line.trim().is_empty()).map(str::to_string).collect())
}

fn count_revs(cwd: &Path, args: &[&str]) -> Result<u64, String> {
    let output = run_git_read(cwd, args)?;
    if !output.ok() {
        return Err(output.failed("git rev-list"));
    }
    output.stdout.trim().parse::<u64>().map_err(|_| format!("git rev-list said '{}'", output.stdout.trim()))
}

/// How many commits `refs/heads/<branch>` has that *base* does not.
pub fn branch_unmerged_count(project: &Path, branch: &str, base: &str) -> Result<u64, String> {
    if branch_commit(project, branch)?.is_none() {
        return Ok(0);
    }
    let reference = format!("refs/heads/{branch}");
    count_revs(project, &["rev-list", "--count", &reference, "--not", base])
}

/// How many commits a detached worktree's HEAD has that no branch has and
/// *base* does not. Zero when the worktree is on a branch.
pub fn detached_unmerged_count(folder: &Path, base: &str) -> Result<u64, String> {
    if worktree_branch(folder)?.is_some() {
        return Ok(0);
    }
    count_revs(folder, &["rev-list", "--count", "HEAD", "--not", "--branches", base])
}

/// How many unmerged commits belong to *branch*, plus the commits of a
/// detached worktree HEAD that no branch has.
pub fn node_unmerged_count(project: &Path, folder: &Path, branch: &str, base: &str) -> Result<u64, String> {
    let branch_count = branch_unmerged_count(project, branch, base)?;
    let detached = detached_unmerged_count(folder, base)?;
    Ok(branch_count + detached)
}

/// How many commits *branch* has that *base* does not, or how many HEAD has
/// when attached. Kept for callers that only compare the checked-out HEAD.
pub fn unmerged_count(folder: &Path, base: &str) -> Result<u64, String> {
    count_revs(folder, &["rev-list", "--count", "HEAD", "--not", base])
}

/// The commit *folder* is on.
pub fn head(folder: &Path) -> Result<String, String> {
    git_read_ok(folder, &["rev-parse", "HEAD"])
}

/// Remove a worktree through git. `--force` is used only when *force* is true.
///
/// The error is a whole sentence for the person. Git unregisters a worktree
/// before it finds out that a file cannot be deleted, so a folder that another
/// program has open is refused first, while everything is still in place.
pub fn remove_worktree(project: &Path, folder: &Path, force: bool) -> Result<(), String> {
    check_not_in_use(folder)?;
    let folder_text = folder.to_string_lossy().into_owned();
    let mut args = vec!["worktree", "remove"];
    if force {
        args.push("--force");
    }
    args.push(&folder_text);
    git_ok(project, &args).map(|_| ()).map_err(|error| {
        if folder.join(".git").exists() {
            format!("Nothing was removed: {error}")
        } else {
            format!(
                "Git no longer knows the worktree, but files are left in {}: {error}. \
                 Close what uses them and delete the folder.",
                folder.display()
            )
        }
    })
}

/// Refuse a *folder* that some program works in. Windows deletes neither an
/// open file nor the folders above it, and it does not rename them either, so a
/// rename there and back tells without touching anything.
#[cfg(windows)]
fn check_not_in_use(folder: &Path) -> Result<(), String> {
    /// A virus scanner or an indexer holds a file for a moment only.
    const TRIES: u32 = 5;
    let Some(name) = folder.file_name() else {
        return Err(format!("Nothing was removed: {} is not a folder", folder.display()));
    };
    let mut aside = name.to_os_string();
    aside.push(format!(".silk-check-{}", std::process::id()));
    let aside = folder.with_file_name(aside);
    let retry = |from: &Path, to: &Path| {
        let mut last = std::fs::rename(from, to);
        for _ in 1..TRIES {
            if last.is_ok() {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
            last = std::fs::rename(from, to);
        }
        last
    };
    if retry(folder, &aside).is_err() {
        return Err(format!(
            "Nothing was removed: another program still has something open in {}. Close editors and \
             terminals that use it, then try again. After an agent's run its helper programs can take \
             up to ten minutes to end.",
            folder.display()
        ));
    }
    retry(&aside, folder).map_err(|error| {
        format!(
            "Nothing was removed, but the worktree is now called {} because it could not be renamed back \
             ({error}). Rename it to {}.",
            aside.display(),
            folder.display()
        )
    })
}

/// Elsewhere an open file does not keep its folder from being deleted.
#[cfg(not(windows))]
fn check_not_in_use(_folder: &Path) -> Result<(), String> {
    Ok(())
}

/// Delete *branch* in *project*. The caller decides whether it is safe to.
pub fn delete_branch(project: &Path, branch: &str, force: bool) -> Result<(), String> {
    let flag = if force { "-D" } else { "-d" };
    git_ok(project, &["branch", flag, branch])?;
    Ok(())
}

/// Whether *raw* path is inside *parent*, equal to it, or a parent of it.
pub fn overlaps(first: &Path, second: &Path) -> bool {
    let a = crate::workspace::path_key(first);
    let b = crate::workspace::path_key(second);
    a == b || a.starts_with(&format!("{b}/")) || b.starts_with(&format!("{a}/"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_branch_with_a_slash_gets_a_safe_folder_name() {
        assert_eq!(safe_folder_name("feature/my-change"), "feature-my-change");
        assert_eq!(safe_folder_name("fix\\thing"), "fix-thing");
        assert_eq!(safe_folder_name(".."), "branch");
        assert_eq!(safe_folder_name("CON"), "_CON");
    }

    #[test]
    fn a_base_commit_is_recognised() {
        assert!(is_commit("0123456789abcdef0123456789abcdef01234567"));
        assert!(!is_commit("main"));
        assert!(overlaps(Path::new("/a/b"), Path::new("/a")));
        assert!(overlaps(Path::new("/a"), Path::new("/a/b")));
        assert!(!overlaps(Path::new("/a/b"), Path::new("/a/bc")));
    }
}
