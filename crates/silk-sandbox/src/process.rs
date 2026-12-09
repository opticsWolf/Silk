// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Child processes Silk starts (§8.3, A5.4).
//!
//! One wrapper for one question — *does this child's whole tree die with the
//! tree that started it?* — because Silk used to answer it twice and both
//! answers were wrong in the same way:
//!
//! * The environment is cleared and rebuilt from an allow-list; anything
//!   whose name looks like a credential (`*KEY*`, `*TOKEN*`, `*SECRET*`,
//!   `*PASSWORD*`) is dropped even if allow-listed, unless the spec hands
//!   it over by name as a secret.
//! * The tree guard is now [`process_wrap`]'s, applied **before the child
//!   runs**: on Windows the child is created suspended, assigned to a Job
//!   Object with `KILL_ON_JOB_CLOSE`, and only then resumed; on Unix it is
//!   made a process-group leader at `exec` time. The old code adopted the
//!   child *after* `spawn`, which left a window in which a grandchild could
//!   escape the job — and passed the pid through `OpenProcess`, which a
//!   recycled pid defeats.
//! * What a failed guard *means* is a policy, not a silent `.ok()`
//!   ([`SpawnPolicy`]): an agent-run command refuses to spawn, a managed
//!   local sidecar logs a structured warning and runs unguarded, and the
//!   `okf serve` daemon is deliberately detached so it outlives Silk — which
//!   means leaving Silk's job object and process group, not merely skipping
//!   the wrappers (E2).
//! * A spawn that failed because there was no program to start is not a guard
//!   failure: the OS's own error is the answer, and no policy rewrites it
//!   (E1).
//! * Output is read concurrently and bounded per stream; the rest is
//!   drained and dropped so the child never blocks on a full pipe.
//! * A timeout or a cancellation kills the whole tree.
//!
//! [`Child`] is the tokio half. [`StdChild`] is the same guard and the same
//! policies over `std::process` pipes, for the callers that read a child's
//! pipes themselves and must not start a runtime to do it: `silk-tools`' Weave
//! transport speaks a line protocol and `silk-nodes`' toolchain probe polls
//! `try_wait` from a synchronous node (E3).

use std::future::Future;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use process_wrap::std::ChildWrapper as StdChildWrapper;
use process_wrap::std::CommandWrap as StdCommandWrap;
use process_wrap::tokio::{ChildWrapper, CommandWrap};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{ChildStderr, ChildStdin, ChildStdout, Command};

/// Per-stream output cap.
pub const OUTPUT_CAP: usize = 1024 * 1024;

const ALLOWED: [&str; 37] = [
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "COMMONPROGRAMFILES",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "OS",
    "LANG",
    "LANGUAGE",
    "LC_ALL",
    "LC_CTYPE",
    "LC_MESSAGES",
    "TZ",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "RUSTUP_TOOLCHAIN",
    "USER",
    "USERNAME",
    "LOGNAME",
    "TERM",
    "VIRTUAL_ENV",
    "PYTHONUTF8",
];

/// Whether a variable name looks like it holds a credential.
pub fn looks_secret(name: &str) -> bool {
    let n = name.to_uppercase();
    ["KEY", "TOKEN", "SECRET", "PASSWORD"].iter().any(|s| n.contains(s))
}

/// The environment a child gets: the allow-listed part of this process's,
/// minus anything credential-shaped, plus *secrets* handed over by name.
pub fn scrubbed_env(secrets: &[(String, String)]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| {
            let up = k.to_uppercase();
            ALLOWED.contains(&up.as_str()) && !looks_secret(k)
        })
        .collect();
    out.extend(secrets.iter().cloned());
    out
}

/// What a failed tree guard means for this child (A5.4).
///
/// There is no default answer to "the Job Object could not be assigned": the
/// caller says which one it wants, so nothing is silently `.ok()`ed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpawnPolicy {
    /// The child must not run unguarded: the spawn fails and the caller gets
    /// an [`Err`]. This is the default, and the only policy an agent-run
    /// command (a toolchain invocation, a `weave-dev` run) may use — a
    /// command an agent started must not be able to leave a process behind.
    #[default]
    FailClosed,
    /// A managed local sidecar (a `llama-server`, an `onnx` worker): say so
    /// loudly — one structured warning line — and run it unguarded rather
    /// than refuse to start the model. Explicit, never implicit.
    LogAndContinue,
    /// No guard on purpose: the child is meant to outlive Silk, so it is not
    /// put in a kill-on-close job at all. `okf serve` is the one caller.
    Detached,
}

impl SpawnPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            SpawnPolicy::FailClosed => "fail_closed",
            SpawnPolicy::LogAndContinue => "log_and_continue",
            SpawnPolicy::Detached => "detached",
        }
    }

    /// What this policy does with a guard that could not be established.
    fn on_guard_failure(self, error: &str, what: &str) -> Result<(), String> {
        match self {
            SpawnPolicy::FailClosed => Err(format!(
                "refusing to run {what}: {error} (SpawnPolicy::FailClosed). The command did not run."
            )),
            SpawnPolicy::LogAndContinue => {
                eprintln!(
                    "Silk: warning: {what} could not be put in its own process tree: {error}; \
                     it runs unguarded (SpawnPolicy::LogAndContinue), so a process it leaves behind \
                     will outlive Silk."
                );
                Ok(())
            }
            SpawnPolicy::Detached => Ok(()),
        }
    }
}

/// What to run.
#[derive(Clone, Debug)]
pub struct ChildSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub cwd: PathBuf,
    /// Variables the child may see although they look secret.
    pub secrets: Vec<(String, String)>,
    pub timeout: Duration,
    pub output_cap: usize,
    /// What a failed tree guard means. `FailClosed` unless a caller says
    /// otherwise: `silk-tools` and `silk-mcp` serve commands an agent starts.
    pub policy: SpawnPolicy,
}

impl ChildSpec {
    pub fn new(program: impl Into<PathBuf>, args: Vec<String>, cwd: impl Into<PathBuf>) -> Self {
        ChildSpec {
            program: program.into(),
            args,
            cwd: cwd.into(),
            secrets: vec![],
            timeout: Duration::from_secs(120),
            output_cap: OUTPUT_CAP,
            policy: SpawnPolicy::FailClosed,
        }
    }

    /// Explicitly choose what a failed tree guard means for this child.
    pub fn with_policy(mut self, policy: SpawnPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// The command this spec describes, rebuilt on demand: a guarded spawn
    /// may have to build it twice (see [`spawn`]).
    fn command(&self) -> Command {
        let mut cmd = Command::new(&self.program);
        cmd.args(&self.args)
            .current_dir(&self.cwd)
            .env_clear()
            .envs(scrubbed_env(&self.secrets))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        no_window(&mut cmd);
        cmd
    }
}

/// How it went.
#[derive(Clone, Debug, Default)]
pub struct ChildOutput {
    pub code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub truncated: bool,
    pub timed_out: bool,
    pub cancelled: bool,
}

/// A spawned child and the guard that may kill its whole tree.
///
/// Dropping it kills the tree (a `llama-server` that outlived its owner holds
/// VRAM and a port, and the next start then fails with an out-of-memory error
/// nobody can explain) — except under [`SpawnPolicy::Detached`], where the
/// child was never put in a job and is meant to keep running.
#[derive(Debug)]
pub struct Child {
    inner: Box<dyn ChildWrapper>,
    policy: SpawnPolicy,
}

impl Child {
    pub fn id(&self) -> Option<u32> {
        self.inner.id()
    }

    pub fn policy(&self) -> SpawnPolicy {
        self.policy
    }

    pub fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.inner.try_wait()
    }

    pub async fn wait(&mut self) -> std::io::Result<std::process::ExitStatus> {
        self.inner.wait().await
    }

    pub fn take_stdin(&mut self) -> Option<ChildStdin> {
        self.inner.stdin().take()
    }

    pub fn take_stdout(&mut self) -> Option<ChildStdout> {
        self.inner.stdout().take()
    }

    pub fn take_stderr(&mut self) -> Option<ChildStderr> {
        self.inner.stderr().take()
    }

    /// Wait for the child and collect up to *cap* bytes of each stream — the
    /// shape `tokio::process::Child::wait_with_output` has, for a child that
    /// carries a tree guard.
    pub async fn wait_with_output(mut self, cap: usize) -> std::io::Result<std::process::Output> {
        let out = self.take_stdout();
        let err = self.take_stderr();
        let reading = async { tokio::join!(bounded_option(out, cap), bounded_option(err, cap)) };
        let ((stdout, _), (stderr, _)) = reading.await;
        let status = self.wait().await?;
        Ok(std::process::Output { status, stdout, stderr })
    }

    /// Ask the whole tree to die. Idempotent; the wait is the caller's.
    pub fn start_kill(&mut self) -> std::io::Result<()> {
        self.inner.start_kill()
    }

    /// Kill the tree and wait (bounded) for it to be gone: a relaunch on a
    /// fixed port must not meet the server it replaced.
    pub async fn kill_and_wait(&mut self) {
        let _ = self.inner.start_kill();
        let _ = tokio::time::timeout(Duration::from_secs(5), self.inner.wait()).await;
    }
}

impl Drop for Child {
    fn drop(&mut self) {
        if self.policy != SpawnPolicy::Detached {
            let _ = self.inner.start_kill();
        }
    }
}

/// Wrap *command* so that its whole tree is Silk's to kill.
///
/// This is the seam for callers that spawn the child themselves — rmcp's
/// `TokioChildProcess` takes a [`CommandWrap`] — so there is exactly one
/// answer to "what happens to this process tree" in the workspace.
pub fn wrap(command: Command) -> CommandWrap {
    let mut wrapped = CommandWrap::from(command);
    #[cfg(windows)]
    {
        use process_wrap::tokio::{CreationFlags, JobObject, KillOnDrop};
        // No console window for a command that came from a graph, and the
        // job's `KILL_ON_JOB_CLOSE` (`KillOnDrop`) so the tree dies with the
        // last handle however this process ends.
        wrapped.wrap(CreationFlags(no_window_flags()));
        wrapped.wrap(JobObject);
        wrapped.wrap(KillOnDrop);
    }
    #[cfg(unix)]
    wrapped.wrap(process_wrap::tokio::ProcessGroup::leader());
    wrapped
}

/// Spawn *build*'s child under *policy*'s tree guard.
///
/// `build` is called again when a guard could not be established under
/// [`SpawnPolicy::LogAndContinue`]: `process_wrap` kills the half-started
/// child rather than hand back a suspending process, so the unguarded retry
/// is a fresh spawn of the same command.
pub fn spawn(policy: SpawnPolicy, build: impl Fn() -> Command, what: &str) -> Result<Child, String> {
    if policy == SpawnPolicy::Detached {
        return detached(build, what);
    }
    let mut wrapped = wrap(build());
    match wrapped.spawn() {
        Ok(inner) => Ok(Child { inner, policy }),
        // E1: nothing was ever started, so there is no process tree to guard
        // and no policy to consult — the OS's own answer is the answer.
        Err(error) if refused_the_program(&error) => Err(format!("cannot start {what}: {error}")),
        Err(error) => {
            policy.on_guard_failure(&error.to_string(), what)?;
            // LogAndContinue only: the child this platform could not guard is
            // gone, so run the command again without a guard.
            plain(build(), policy, what)
        }
    }
}

/// Whether a failed `spawn` is the platform refusing the *program* rather than
/// the process tree (E1).
///
/// `process_wrap` creates the child first and attaches the guard second, and it
/// hands back whichever `io::Error` failed without saying which half it came
/// from — so the kind is the only evidence there is, and these three are the OS
/// answering about the program itself: `NotFound` (no such image),
/// `PermissionDenied` (an image this user may not execute) and `InvalidInput`
/// (a command line the platform rejects). None of them is fixed by running the
/// same command again without a guard, and calling one "could not establish a
/// process-tree guard" sends the reader after the wrong problem.
///
/// The trade is deliberate: a job object's `ERROR_ACCESS_DENIED` reads the same
/// as an unexecutable image, and it is then reported as the program's refusal.
/// The platform's own text is in the message either way, and the guard's
/// failures are otherwise unchanged.
fn refused_the_program(error: &std::io::Error) -> bool {
    matches!(error.kind(), ErrorKind::NotFound | ErrorKind::PermissionDenied | ErrorKind::InvalidInput)
}

/// Start a child that must outlive Silk: no job to close, and as far out of
/// Silk's own process group as the platform allows.
///
/// This is all of [`SpawnPolicy::Detached`], which used to be a plain `spawn`:
/// on Windows a daemon started inside a job with kill-on-close (Weave's own
/// guard when Silk is its child, a CI runner) died with it, and on Unix a
/// terminal's `SIGHUP`/`SIGINT` reached the daemon in the foreground process
/// group, so `okf serve` was not detached in any sense the name promised.
fn detached(build: impl Fn() -> Command, what: &str) -> Result<Child, String> {
    let rounded = |inner: Box<dyn ChildWrapper>| Child { inner, policy: SpawnPolicy::Detached };
    let mut command = build();
    #[cfg(windows)]
    command.creation_flags(tree::CREATE_NO_WINDOW | tree::CREATE_BREAKAWAY_FROM_JOB);
    #[cfg(unix)]
    command.process_group(0);
    match command.spawn() {
        Ok(inner) => Ok(rounded(Box::new(inner))),
        // The job Silk runs in does not allow breakaway (`CreateProcess` says
        // `ERROR_ACCESS_DENIED`): the daemon still has to start, so it starts
        // inside the job as before, and the one line says so.
        #[cfg(windows)]
        Err(error) if breaks_away_denied(&error) => {
            eprintln!(
                "Silk: note: {what} cannot break away from Silk's job object ({error}); it starts \
                 inside it, so it ends when Silk does."
            );
            let mut again = build();
            again.creation_flags(tree::CREATE_NO_WINDOW);
            match again.spawn() {
                Ok(inner) => Ok(rounded(Box::new(inner))),
                Err(error) => Err(format!("cannot start {what}: {error}")),
            }
        }
        Err(error) => Err(format!("cannot start {what}: {error}")),
    }
}

/// Whether `CreateProcess` refused the breakaway flag rather than the program.
///
/// A job that does not set `JOB_OBJECT_LIMIT_BREAKAWAY_OK` makes the spawn fail
/// with `ERROR_ACCESS_DENIED`, and nothing else about it is wrong — which is
/// exactly the case [`detached`] falls back for.
#[cfg(windows)]
fn breaks_away_denied(error: &std::io::Error) -> bool {
    error.raw_os_error() == Some(windows_sys::Win32::Foundation::ERROR_ACCESS_DENIED as i32)
}

/// Spawn *command* with no tree guard at all.
fn plain(mut command: Command, policy: SpawnPolicy, what: &str) -> Result<Child, String> {
    let inner: Box<dyn ChildWrapper> =
        Box::new(command.spawn().map_err(|e| format!("cannot start {what}: {e}"))?);
    Ok(Child { inner, policy })
}

/// A child started with the blocking pipes of `std::process`.
///
/// The same guard and the same [`SpawnPolicy`] as [`Child`], for a caller that
/// reads the pipes itself and must not start a runtime to do it (E3):
/// `silk-tools`' Weave transport speaks a line protocol on a child's stdin and
/// stdout, and `silk-nodes`' toolchain probe polls [`try_wait`](Self::try_wait)
/// from a synchronous node.
///
/// Dropping it kills the tree, exactly as [`Child`] does, except under
/// [`SpawnPolicy::Detached`].
#[derive(Debug)]
pub struct StdChild {
    /// `None` only once [`wait_with_output`](Self::wait_with_output) has taken
    /// it: the box owns the job object, so it is moved, never copied.
    inner: Option<Box<dyn StdChildWrapper>>,
    policy: SpawnPolicy,
}

impl StdChild {
    fn child(&mut self) -> &mut Box<dyn StdChildWrapper> {
        self.inner.as_mut().expect("the child handle is present until it is consumed")
    }

    pub fn id(&self) -> Option<u32> {
        self.inner.as_ref().map(|inner| inner.id())
    }

    pub fn policy(&self) -> SpawnPolicy {
        self.policy
    }

    pub fn stdin(&mut self) -> Option<std::process::ChildStdin> {
        self.child().stdin().take()
    }

    pub fn stdout(&mut self) -> Option<std::process::ChildStdout> {
        self.child().stdout().take()
    }

    pub fn stderr(&mut self) -> Option<std::process::ChildStderr> {
        self.child().stderr().take()
    }

    pub fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.child().try_wait()
    }

    pub fn wait(&mut self) -> std::io::Result<std::process::ExitStatus> {
        self.child().wait()
    }

    /// Ask the whole tree to die. Idempotent; the wait is the caller's.
    pub fn start_kill(&mut self) -> std::io::Result<()> {
        self.child().start_kill()
    }

    /// Wait for the child and collect both streams, as
    /// `std::process::Child::wait_with_output` does. The two pipes are drained
    /// together, so a child that fills one while the other is being read cannot
    /// deadlock.
    pub fn wait_with_output(mut self) -> std::io::Result<std::process::Output> {
        let inner = self.inner.take().expect("the child handle is present until it is consumed");
        inner.wait_with_output()
    }
}

impl Drop for StdChild {
    fn drop(&mut self) {
        if self.policy == SpawnPolicy::Detached {
            return;
        }
        if let Some(inner) = &mut self.inner {
            let _ = inner.start_kill();
        }
    }
}

/// Spawn *build*'s child under *policy*'s tree guard, with blocking pipes.
///
/// The `std::process` half of [`spawn`]: the same guard, the same policy table
/// and the same refusal of a program that never started (E1). The creation
/// flags are this wrapper's (no console window, plus breakaway under
/// [`SpawnPolicy::Detached`]); a caller does not set them.
pub fn spawn_std(
    policy: SpawnPolicy,
    build: impl Fn() -> std::process::Command,
    what: &str,
) -> Result<StdChild, String> {
    if policy == SpawnPolicy::Detached {
        let inner = detached_std(build, what)?;
        return Ok(StdChild { inner: Some(inner), policy });
    }
    let mut wrapped = wrap_std(build());
    match wrapped.spawn() {
        Ok(inner) => Ok(StdChild { inner: Some(inner), policy }),
        Err(error) if refused_the_program(&error) => Err(format!("cannot start {what}: {error}")),
        Err(error) => {
            policy.on_guard_failure(&error.to_string(), what)?;
            let inner = plain_std(build, what)?;
            Ok(StdChild { inner: Some(inner), policy })
        }
    }
}

/// Wrap *command* so that its whole tree is Silk's to kill, for a caller that
/// spawns the child itself with `std::process` pipes. The blocking twin of
/// [`wrap`].
pub fn wrap_std(command: std::process::Command) -> StdCommandWrap {
    let mut wrapped = StdCommandWrap::from(command);
    #[cfg(windows)]
    {
        use process_wrap::std::{CreationFlags, JobObject};
        // `CreationFlags` replaces the command's own flags, so it goes first,
        // exactly as in `wrap`; the job then suspends, assigns and resumes.
        wrapped.wrap(CreationFlags(no_window_flags()));
        wrapped.wrap(JobObject);
    }
    #[cfg(unix)]
    wrapped.wrap(process_wrap::std::ProcessGroup::leader());
    wrapped
}

/// The detached half of [`spawn_std`]: no job, and its own process group.
fn detached_std(
    build: impl Fn() -> std::process::Command,
    what: &str,
) -> Result<Box<dyn StdChildWrapper>, String> {
    let mut command = build();
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(tree::CREATE_NO_WINDOW | tree::CREATE_BREAKAWAY_FROM_JOB);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    match command.spawn() {
        Ok(child) => Ok(Box::new(child)),
        #[cfg(windows)]
        Err(error) if breaks_away_denied(&error) => {
            eprintln!(
                "Silk: note: {what} cannot break away from Silk's job object ({error}); it starts \
                 inside it, so it ends when Silk does."
            );
            let mut again = build();
            no_window_std(&mut again);
            Ok(Box::new(again.spawn().map_err(|error| format!("cannot start {what}: {error}"))?))
        }
        Err(error) => Err(format!("cannot start {what}: {error}")),
    }
}

/// Spawn *command* with no tree guard at all, but with blocking pipes.
fn plain_std(
    build: impl Fn() -> std::process::Command,
    what: &str,
) -> Result<Box<dyn StdChildWrapper>, String> {
    let mut command = build();
    #[cfg(windows)]
    no_window_std(&mut command);
    Ok(Box::new(command.spawn().map_err(|e| format!("cannot start {what}: {e}"))?))
}

/// `CREATE_NO_WINDOW` for a `std::process::Command`.
#[cfg(windows)]
fn no_window_std(command: &mut std::process::Command) {
    use std::os::windows::process::CommandExt;
    command.creation_flags(tree::CREATE_NO_WINDOW);
}

/// The tree guard a caller can hand to [`spawn`] itself, for tests of the
/// failure path: `process_wrap` calls it while the child is already
/// suspended, and an error here is what `SpawnPolicy` decides about.
#[cfg(test)]
fn guarded(
    policy: SpawnPolicy,
    build: impl Fn() -> Command,
    what: &str,
    guard: impl process_wrap::tokio::CommandWrapper + Clone + 'static,
) -> Result<Child, String> {
    let mut wrapped = wrap(build());
    wrapped.wrap(guard);
    match wrapped.spawn() {
        Ok(inner) => Ok(Child { inner, policy }),
        Err(error) if refused_the_program(&error) => Err(format!("cannot start {what}: {error}")),
        Err(error) => {
            policy.on_guard_failure(&error.to_string(), what)?;
            plain(build(), policy, what)
        }
    }
}

/// No console window for a child started from a GUI: a tool run, a sidecar
/// or a probe must not flash a terminal. A no-op where there is no console to
/// hide.
pub fn no_console(command: &mut Command) {
    #[cfg(windows)]
    no_window(command);
    #[cfg(not(windows))]
    let _ = command;
}

/// `CREATE_NO_WINDOW` as the tokio command takes it.
#[cfg(windows)]
fn no_window(command: &mut Command) {
    command.creation_flags(tree::CREATE_NO_WINDOW);
}

/// The same flag, for [`process_wrap`]'s `CreationFlags` wrapper, which
/// replaces whatever the command carried.
#[cfg(windows)]
fn no_window_flags() -> windows::Win32::System::Threading::PROCESS_CREATION_FLAGS {
    windows::Win32::System::Threading::PROCESS_CREATION_FLAGS(tree::CREATE_NO_WINDOW)
}

#[cfg(windows)]
mod tree {
    pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    /// `CREATE_BREAKAWAY_FROM_JOB`: start the child outside whatever job the
    /// parent is in. `CreateProcess` refuses it with `ERROR_ACCESS_DENIED` when
    /// that job does not set `JOB_OBJECT_LIMIT_BREAKAWAY_OK`.
    pub const CREATE_BREAKAWAY_FROM_JOB: u32 = 0x0100_0000;
}

async fn bounded_option<R: AsyncRead + Unpin>(r: Option<R>, cap: usize) -> (Vec<u8>, bool) {
    match r {
        Some(r) => bounded(r, cap).await,
        None => (Vec::new(), false),
    }
}

async fn bounded<R: AsyncRead + Unpin>(mut r: R, cap: usize) -> (Vec<u8>, bool) {
    let mut out = Vec::new();
    let mut buf = vec![0u8; 16384];
    let mut cut = false;
    loop {
        match r.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let room = cap.saturating_sub(out.len());
                if n > room {
                    cut = true;
                }
                out.extend_from_slice(&buf[..n.min(room)]);
            }
        }
    }
    (out, cut)
}

/// Run *spec* to completion, a timeout or *cancel*, whichever is first.
/// `Err` only when the program could not be started (or, under
/// [`SpawnPolicy::FailClosed`], when its tree guard could not be established).
pub async fn run(spec: &ChildSpec, cancel: impl Future<Output = ()>) -> Result<ChildOutput, String> {
    let what = format!("'{}'", spec.program.display());
    let mut child = spawn(spec.policy, || spec.command(), &what)?;
    let out = child.take_stdout().expect("piped");
    let err = child.take_stderr().expect("piped");
    let cap = spec.output_cap;
    let reading = async { tokio::join!(bounded(out, cap), bounded(err, cap)) };
    let finished = async {
        let (o, e) = reading.await;
        let status = child.wait().await.ok();
        (o, e, status)
    };
    let mut result = ChildOutput::default();
    tokio::select! {
        (o, e, status) = finished => {
            result.code = status.and_then(|s| s.code());
            result.truncated = o.1 || e.1;
            result.stdout = String::from_utf8_lossy(&o.0).into_owned();
            result.stderr = String::from_utf8_lossy(&e.0).into_owned();
        }
        _ = tokio::time::sleep(spec.timeout) => { result.timed_out = true; }
        _ = cancel => { result.cancelled = true; }
    }
    if result.timed_out || result.cancelled {
        let _ = child.start_kill();
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use process_wrap::tokio::CommandWrapper;

    #[test]
    fn credential_names_are_dropped() {
        for n in ["OPENAI_API_KEY", "GH_TOKEN", "client_secret", "DB_PASSWORD", "KEYRING"] {
            assert!(looks_secret(n), "{n}");
        }
        assert!(!looks_secret("PATH"));
        let env = scrubbed_env(&[("MY_TOKEN".into(), "t".into())]);
        assert!(env.iter().any(|(k, _)| k == "MY_TOKEN"), "a named secret is handed over");
        assert!(env.iter().all(|(k, _)| ALLOWED.contains(&k.to_uppercase().as_str()) || k == "MY_TOKEN"));
    }

    #[test]
    fn a_failed_guard_is_a_policy_not_a_silent_ok() {
        // The policy table, checked without a process: this is what
        // `spawn`/`guarded` consult when `process_wrap` could not establish
        // the tree, and the only difference between an agent command and a
        // sidecar.
        assert_eq!(SpawnPolicy::default(), SpawnPolicy::FailClosed);
        let error = "AssignProcessToJobObject failed: access denied";
        assert!(SpawnPolicy::FailClosed.on_guard_failure(error, "'tofu'").is_err());
        assert!(SpawnPolicy::LogAndContinue.on_guard_failure(error, "'llama-server'").is_ok());
        assert!(SpawnPolicy::Detached.on_guard_failure(error, "'okf'").is_ok());
        // And a plain command is only ever built with the policy it was given.
        assert_eq!("fail_closed", SpawnPolicy::FailClosed.as_str());
    }

    /// A program that is not there is the OS's answer, not a guard problem:
    /// neither policy may dress it up as "could not establish a process-tree
    /// guard", and `LogAndContinue` may not run the same missing program a
    /// second time (E1).
    #[tokio::test]
    async fn a_missing_program_is_not_a_guard_failure() {
        let dir = tempfile::tempdir().unwrap();
        let name = if cfg!(windows) { "no-such-tool.exe" } else { "no-such-tool" };
        let missing = dir.path().join(name);
        for policy in [SpawnPolicy::FailClosed, SpawnPolicy::LogAndContinue] {
            let error = spawn(policy, || Command::new(&missing), "'no-such-tool'")
                .expect_err("a program that is not there cannot start");
            assert!(error.contains("cannot start"), "{policy:?}: {error}");
            assert!(!error.contains("process tree"), "{policy:?}: {error}");
            assert!(!error.contains("LogAndContinue"), "{policy:?}: {error}");
        }
        // The classification itself, which is what the two arms share.
        for kind in [ErrorKind::NotFound, ErrorKind::PermissionDenied, ErrorKind::InvalidInput] {
            assert!(refused_the_program(&std::io::Error::from(kind)), "{kind:?}");
        }
        assert!(
            !refused_the_program(&std::io::Error::other("AssignProcessToJobObject failed")),
            "a guard's own error stays a guard failure"
        );
    }

    /// E2 on Windows, without needing a parent job that denies breakaway: the
    /// flags a detached child is asked for, and the one error the fallback is
    /// for.
    #[cfg(windows)]
    #[test]
    fn a_detached_child_asks_to_break_away_from_the_job() {
        assert_eq!(tree::CREATE_BREAKAWAY_FROM_JOB, 0x0100_0000);
        let flags = tree::CREATE_NO_WINDOW | tree::CREATE_BREAKAWAY_FROM_JOB;
        assert_eq!(flags & 0x0100_0000, 0x0100_0000, "breakaway");
        assert_eq!(flags & tree::CREATE_NO_WINDOW, tree::CREATE_NO_WINDOW, "still no console window");
        let denied =
            std::io::Error::from_raw_os_error(windows_sys::Win32::Foundation::ERROR_ACCESS_DENIED as i32);
        assert!(breaks_away_denied(&denied), "a job that forbids breakaway is what we fall back for");
        assert!(!breaks_away_denied(&std::io::Error::from(ErrorKind::NotFound)));
    }

    /// E2 on Unix: the child leads its own process group, so a `SIGHUP` or
    /// `SIGINT` aimed at Silk's foreground group does not reach the daemon.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_detached_child_leads_its_own_process_group() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("ran.txt");
        let child = spawn(SpawnPolicy::Detached, || marker_command(&marker), "'okf'")
            .expect("a detached command starts");
        let pid = child.id().expect("a detached child has a pid") as i32;
        // The group is set in the child, so the very first look can be too
        // early; ask again rather than race the `exec`.
        let mut pgid = -1;
        for _ in 0..40 {
            // SAFETY: `getpgid` only reads the kernel's process table, and
            // `pid` names a child that is still running.
            pgid = unsafe { libc::getpgid(pid) };
            if pgid == pid {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(pgid, pid, "a detached child must lead its own process group");
        assert_ne!(pgid, std::process::id() as i32, "and not Silk's");
    }

    /// The blocking half runs the same command the same way, so the callers
    /// that read a child's pipes themselves still lose nothing (E3).
    #[test]
    fn the_blocking_half_captures_output() {
        let dir = tempfile::tempdir().unwrap();
        let child = spawn_std(SpawnPolicy::FailClosed, || echo_command(dir.path()), "'probe'")
            .expect("the platform can guard this command");
        assert!(child.id().is_some(), "a guarded blocking child has a pid");
        let out = child.wait_with_output().expect("the child exits");
        assert_eq!(out.status.code(), Some(0));
        assert!(String::from_utf8_lossy(&out.stdout).contains("hello"), "{:?}", out.stdout);
    }

    /// And a detached one is not killed by dropping its handle: `detached_std`
    /// asks for the same breakaway the tokio half does (E2).
    #[test]
    fn a_detached_blocking_child_outlives_its_handle() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("ran.txt");
        let child = spawn_std(SpawnPolicy::Detached, || std_marker_command(&marker), "'okf'")
            .expect("a detached command starts");
        drop(child);
        std::thread::sleep(Duration::from_millis(3500));
        assert!(marker.exists(), "a detached child outlives the handle that dropped");
    }

    /// A command that cannot be started is refused the same way by the blocking
    /// half (E1, the other spawn function).
    #[test]
    fn a_missing_program_is_not_a_guard_failure_blocking() {
        let dir = tempfile::tempdir().unwrap();
        let name = if cfg!(windows) { "no-such-tool.exe" } else { "no-such-tool" };
        let missing = dir.path().join(name);
        for policy in [SpawnPolicy::FailClosed, SpawnPolicy::LogAndContinue] {
            let error = spawn_std(policy, || std::process::Command::new(&missing), "'no-such-tool'")
                .expect_err("a program that is not there cannot start");
            assert!(error.contains("cannot start"), "{policy:?}: {error}");
            assert!(!error.contains("process tree"), "{policy:?}: {error}");
        }
    }

    /// A guard that cannot be established, on a platform where nothing else
    /// is wrong: `process_wrap` calls it with the child already suspended.
    #[derive(Clone, Copy, Debug)]
    struct Refused;

    impl CommandWrapper for Refused {
        fn pre_spawn(&mut self, _command: &mut Command, _core: &CommandWrap) -> std::io::Result<()> {
            Ok(())
        }

        fn wrap_child(
            &mut self,
            mut inner: Box<dyn ChildWrapper>,
            _core: &CommandWrap,
        ) -> std::io::Result<Box<dyn ChildWrapper>> {
            let _ = inner.start_kill();
            Err(std::io::Error::other("silk-test: the platform refused the process tree"))
        }
    }

    /// A command that writes *marker* once it has run for a moment, so a test
    /// can tell "the child ran" from "the child never got to run". It runs in
    /// the marker's own directory and names it without quotes: `cmd /c` has no
    /// escape for a quote inside the command line the parent builds.
    fn marker_command(marker: &std::path::Path) -> Command {
        let dir = marker.parent().expect("a marker has a directory");
        let name = marker.file_name().expect("a marker has a name");
        #[cfg(windows)]
        {
            let mut command = Command::new("cmd");
            command.current_dir(dir);
            let mut line = std::ffi::OsString::from("ping -n 3 127.0.0.1 > NUL & echo ran > ");
            line.push(name);
            command.args(["/c".as_ref(), line.as_os_str()]);
            command
        }
        #[cfg(unix)]
        {
            let mut command = Command::new("sh");
            command.current_dir(dir);
            let mut line = std::ffi::OsString::from("sleep 1; echo ran > ");
            line.push(name);
            command.args(["-c".as_ref(), line.as_os_str()]);
            command
        }
    }

    /// Wait long enough for a marker command that was *not* killed to write.
    async fn marker_window() {
        tokio::time::sleep(Duration::from_millis(3500)).await;
    }

    /// [`marker_command`], for the blocking half: the same marker, written by a
    /// `std::process::Command`.
    fn std_marker_command(marker: &std::path::Path) -> std::process::Command {
        let dir = marker.parent().expect("a marker has a directory");
        let name = marker.file_name().expect("a marker has a name");
        #[cfg(windows)]
        let command = {
            let mut command = std::process::Command::new("cmd");
            command.current_dir(dir);
            let mut line = std::ffi::OsString::from("ping -n 3 127.0.0.1 > NUL & echo ran > ");
            line.push(name);
            command.args(["/c".as_ref(), line.as_os_str()]);
            command
        };
        #[cfg(unix)]
        let command = {
            let mut command = std::process::Command::new("sh");
            command.current_dir(dir);
            let mut line = std::ffi::OsString::from("sleep 1; echo ran > ");
            line.push(name);
            command.args(["-c".as_ref(), line.as_os_str()]);
            command
        };
        command
    }

    /// `echo hello` as a blocking command, for the capture test.
    fn echo_command(dir: &std::path::Path) -> std::process::Command {
        #[cfg(windows)]
        let mut command = {
            let mut command = std::process::Command::new("cmd");
            command.args(["/c", "echo hello"]);
            command
        };
        #[cfg(unix)]
        let mut command = {
            let mut command = std::process::Command::new("sh");
            command.args(["-c", "echo hello"]);
            command
        };
        command.current_dir(dir).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        command
    }

    #[tokio::test]
    async fn an_agent_command_that_cannot_be_guarded_never_runs() {
        // A5.4, the whole point: an agent-run command whose tree guard fails
        // is refused, not run unguarded. `cursor` is `silk-tools`' shape.
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("ran.txt");
        let refused = guarded(SpawnPolicy::FailClosed, || marker_command(&marker), "'tofu'", Refused);
        let error = refused.expect_err("a failed guard must refuse the spawn");
        assert!(error.contains("SpawnPolicy::FailClosed"), "{error}");
        marker_window().await;
        assert!(!marker.exists(), "the command must not have run: {}", marker.display());
    }

    #[tokio::test]
    async fn a_sidecar_that_cannot_be_guarded_runs_unguarded_and_says_so() {
        // The other half of the policy: `llama_pool` may keep working, and
        // the warning is the whole difference — never a silent `.ok()`.
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("ran.txt");
        let mut child =
            guarded(SpawnPolicy::LogAndContinue, || marker_command(&marker), "'llama-server'", Refused)
                .expect("log-and-continue runs the command");
        let _ = child.wait().await;
        marker_window().await;
        assert!(marker.exists(), "the command ran unguarded: {}", marker.display());
    }

    #[tokio::test]
    async fn a_guarded_child_dies_with_its_handle() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("ran.txt");
        let child = spawn(SpawnPolicy::FailClosed, || marker_command(&marker), "'tofu'")
            .expect("the platform can guard this command");
        drop(child);
        marker_window().await;
        assert!(!marker.exists(), "a guarded child must die with its handle");
    }

    #[tokio::test]
    async fn a_detached_child_outlives_dropping_its_handle() {
        // `okf serve` must survive: no job, no kill-on-close, by design.
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("ran.txt");
        let child = spawn(SpawnPolicy::Detached, || marker_command(&marker), "'okf'")
            .expect("a detached command starts");
        drop(child);
        marker_window().await;
        assert!(marker.exists(), "a detached child outlives the handle that dropped");
    }

    #[tokio::test]
    async fn run_captures_output_under_the_fail_closed_policy() {
        let dir = tempfile::tempdir().unwrap();
        let spec = ChildSpec::new("cmd", vec!["/c".into(), "echo hello".into()], dir.path());
        #[cfg(unix)]
        let spec = ChildSpec::new("sh", vec!["-c".into(), "echo hello".into()], dir.path());
        let out = run(&spec, std::future::pending()).await.expect("a command runs");
        assert_eq!(out.code, Some(0));
        assert!(out.stdout.contains("hello"), "{:?}", out.stdout);
        assert!(out.stderr.is_empty(), "{:?}", out.stderr);
    }
}
