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

use std::ffi::{OsStr, OsString};
use std::future::Future;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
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
    scrubbed_env_from(std::env::vars(), secrets)
}

/// [`scrubbed_env`], over an environment handed in rather than over this
/// process's own.
///
/// The same scrub, asked about a list: a test that has to show what a child
/// does *not* inherit would otherwise `set_var` in a multi-threaded test
/// binary, where a concurrent `setenv` and `getenv` is undefined (N18).
pub fn scrubbed_env_from(
    vars: impl IntoIterator<Item = (String, String)>,
    secrets: &[(String, String)],
) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = vars
        .into_iter()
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
    ///
    /// A `PermissionDenied` from the guarded spawn is not taken as the
    /// program's own refusal, because it is two answers at once: an image this
    /// user may not execute, and the guard refusing — `AssignProcessToJobObject`
    /// says `ERROR_ACCESS_DENIED` when a parent job forbids nesting or
    /// breakaway, and `setpgid` says `EPERM` in the same position (N11). So
    /// this policy retries the command unguarded, and that retry is what
    /// settles it: it either runs (the guard was the problem) or reports the
    /// platform's own error (the program was). A `NotFound` or `InvalidInput`
    /// spawn never reaches here — nothing was started and no policy can fix it.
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

    /// The `PATH` [`ChildSpec::command`] hands the child, if the scrub leaves
    /// one: the same environment through the same scrub, so the spawn guard's
    /// classification cannot disagree with what the child resolves a bare
    /// program name against (R10). `None` is a child whose environment carries
    /// no `PATH` at all — which resolves no bare name, and is never a cue to
    /// fall back to Silk's.
    fn child_path(&self) -> Option<OsString> {
        scrubbed_env(&self.secrets)
            .into_iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("PATH"))
            .map(|(_, value)| value.into())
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
        // `resume::Resume` comes last: it starts the child the job now holds.
        wrapped.wrap(CreationFlags(guarded_flags()));
        wrapped.wrap(JobObject);
        wrapped.wrap(KillOnDrop);
        wrapped.wrap(resume::Resume);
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
///
/// A caller that knows which program the command names should use
/// [`spawn_program`] instead: a `PermissionDenied` is then settled by looking at
/// the program, rather than by the retry (N11).
pub fn spawn(policy: SpawnPolicy, build: impl Fn() -> Command, what: &str) -> Result<Child, String> {
    // No program to look at, so no `PATH` decides anything (E1): only a caller
    // that names its program says which one its child searches (R10).
    spawn_with(policy, None, ChildPath::Inherit, build, what)
}

/// [`spawn`], for a caller that knows the program the command names.
///
/// Nothing else changes: *program* is only consulted when the guarded spawn
/// fails with `PermissionDenied`, which is both "an image this user may not
/// execute" and the guard's own `ERROR_ACCESS_DENIED`/`EPERM`. A program that
/// is missing or not runnable is the program's answer and is reported as one; a
/// runnable one makes it the guard's, which is what
/// [`SpawnPolicy::LogAndContinue`] then runs unguarded (N11).
///
/// A child that does not inherit this process's environment resolves a bare
/// program name against its own `PATH`: say so with
/// [`spawn_program_with_path`].
pub fn spawn_program(
    policy: SpawnPolicy,
    program: &Path,
    build: impl Fn() -> Command,
    what: &str,
) -> Result<Child, String> {
    spawn_with(policy, Some(program), ChildPath::Inherit, build, what)
}

/// [`spawn_program`], with the `PATH` the child will be resolved against.
///
/// *child_path* is the `PATH` the command's own environment carries — the one
/// its builder set — and `None` is a child that inherits this process's, which
/// is what [`spawn_program`] passes. It is read only when the guarded spawn
/// fails with `PermissionDenied`, so the classification is the child's answer
/// rather than Silk's (R10).
pub fn spawn_program_with_path(
    policy: SpawnPolicy,
    program: &Path,
    child_path: Option<&OsStr>,
    build: impl Fn() -> Command,
    what: &str,
) -> Result<Child, String> {
    spawn_with(policy, Some(program), ChildPath::from_option(child_path), build, what)
}

/// The one spawn path: *program* is how a `PermissionDenied` is settled,
/// *child_path* the `PATH` that settles it, and `None` for either leaves the
/// question to `LogAndContinue`'s unguarded retry.
fn spawn_with(
    policy: SpawnPolicy,
    program: Option<&Path>,
    child_path: ChildPath<'_>,
    build: impl Fn() -> Command,
    what: &str,
) -> Result<Child, String> {
    if policy == SpawnPolicy::Detached {
        return detached(build, what);
    }
    let mut wrapped = wrap(build());
    match wrapped.spawn() {
        Ok(inner) => Ok(Child { inner, policy }),
        // E1: nothing was ever started, so there is no process tree to guard
        // and no policy to consult — the OS's own answer is the answer.
        Err(error) if refused_the_program(&error, program, child_path) => {
            Err(format!("cannot start {what}: {error}"))
        }
        Err(error) => {
            policy.on_guard_failure(&error.to_string(), what)?;
            // LogAndContinue only: the child this platform could not guard is
            // gone, so run the command again without a guard. Its own error is
            // then the program's, which is how a `PermissionDenied` with no
            // program path to look at is settled.
            plain(build(), policy, what)
        }
    }
}

/// Which `PATH` a bare program name is resolved against (R10).
///
/// The two cases are different questions, and conflating them made a child with
/// a rebuilt environment and no `PATH` at all be classified against Silk's own:
/// `ChildSpec` clears the environment and hands over [`scrubbed_env`], so its
/// child may inherit nothing — including no `PATH` — and then resolves no bare
/// name, whatever Silk could run.
#[derive(Clone, Copy)]
enum ChildPath<'a> {
    /// The child inherits this process's environment, so Silk's `PATH` is the
    /// one it searches.
    Inherit,
    /// The child gets an environment of its own: this is the `PATH` it carries,
    /// and `None` is one with no `PATH` in it.
    Explicit(Option<&'a OsStr>),
}

impl<'a> ChildPath<'a> {
    /// What a caller of [`spawn_program_with_path`] (or its blocking twin) said:
    /// there, `None` is a child that inherits this process's environment, which
    /// is what those functions have always promised.
    fn from_option(child_path: Option<&'a OsStr>) -> ChildPath<'a> {
        match child_path {
            Some(path) => ChildPath::Explicit(Some(path)),
            None => ChildPath::Inherit,
        }
    }
}

/// Whether a failed `spawn` is the platform refusing the *program* rather than
/// the process tree (E1, N11).
///
/// `process_wrap` creates the child first and attaches the guard second, and it
/// hands back whichever `io::Error` failed without saying which half it came
/// from — so the kind, and sometimes the program on disk, is all the evidence
/// there is.
///
/// Two kinds are unambiguous, because no guard can produce them and no retry
/// can fix them: `NotFound` (no such image) and `InvalidInput` (a command line
/// the platform rejects). Calling one of those "could not establish a
/// process-tree guard" sends the reader after the wrong problem.
///
/// `PermissionDenied` is *not* one of them. A job object's
/// `ERROR_ACCESS_DENIED` and `setpgid`'s `EPERM` arrive in exactly the same
/// place as an image this user may not execute, and treating the guard's as the
/// program's made a `LogAndContinue` sidecar fail to start instead of running
/// unguarded — the opposite of what the policy promises. So it is settled only
/// by evidence: a *program* that is missing or not runnable is the program's
/// answer; otherwise the guard's. Without a program path to look at (a caller
/// that only hands over a builder), `LogAndContinue`'s unguarded retry is the
/// arbiter instead — see [`SpawnPolicy::LogAndContinue`].
///
/// *child_path* is the `PATH` the child is resolved against, which is what makes
/// that evidence the child's: a bare program name is only "missing" relative to
/// the `PATH` the child will search (R10).
fn refused_the_program(error: &std::io::Error, program: Option<&Path>, child_path: ChildPath<'_>) -> bool {
    refused_the_program_with(error, program, child_path, std::env::var_os("PATH").as_deref())
}

/// [`refused_the_program`] with Silk's own `PATH` handed in, so a test can say
/// what an inheriting child would be resolved against without `set_var` (N18).
fn refused_the_program_with(
    error: &std::io::Error,
    program: Option<&Path>,
    child_path: ChildPath<'_>,
    silk_path: Option<&OsStr>,
) -> bool {
    match error.kind() {
        ErrorKind::NotFound | ErrorKind::InvalidInput => true,
        ErrorKind::PermissionDenied => {
            program.is_some_and(|program| !runnable_with(program, child_path, silk_path))
        }
        _ => false,
    }
}

/// Whether *program* looks like something this process could run at all: it is
/// there, it is a file, and the kernel would let this user execute it.
///
/// Only ever asked about a `PermissionDenied`, to tell an unexecutable image
/// from a guard that refused — so it is a classification, never a gate: the
/// spawn itself is what decides, and a program that passes here can still fail
/// to start for a reason of its own.
///
/// A bare name (`"git"`, `"python"`, the `"cmd"` of an agent command) names no
/// file by itself: the OS resolves it against `PATH` — and `PATHEXT` on Windows
/// — when it starts the child, not against Silk's working directory. Asking
/// `metadata("git")` relative to the cwd therefore found nothing for every
/// program started by bare name and handed the guard's refusal to the program
/// (P12). `PATH` is handed in rather than read, so a test can say what
/// resolution finds without `set_var` (N18).
///
/// *child_path* is the `PATH` the child itself gets: the one its builder set,
/// or [`ChildPath::Inherit`] for a child that inherits this process's
/// environment, which is the only case Silk's own `PATH` is the answer. Reading
/// Silk's `PATH` for a child whose environment was rebuilt (`env_clear` plus
/// [`scrubbed_env`], which is every `ChildSpec`) classified a bare name against
/// a `PATH` that child never sees — and made a child with no `PATH` at all look
/// like it could run what Silk can (R10).
///
/// *silk_path* is this process's own `PATH`, read only for an inheriting child,
/// and handed in rather than read so a test can say what that resolution finds
/// without `set_var` (N18).
fn runnable_with(program: &Path, child_path: ChildPath<'_>, silk_path: Option<&OsStr>) -> bool {
    match child_path {
        ChildPath::Explicit(path) => runnable_in(program, path),
        ChildPath::Inherit => runnable_in(program, silk_path),
    }
}

/// [`runnable_with`] with the value of `PATH` it should search, `None` standing
/// for a process whose environment has none.
fn runnable_in(program: &Path, path: Option<&OsStr>) -> bool {
    if !is_bare_name(program) {
        return executable(program);
    }
    let Some(path) = path else { return false };
    std::env::split_paths(path).any(|dir| in_directory(&dir, program))
}

/// Whether *program* is a bare command name — one ordinary component and no
/// directory part — which is the only case `PATH` decides.
fn is_bare_name(program: &Path) -> bool {
    let mut components = program.components();
    matches!(components.next(), Some(std::path::Component::Normal(_))) && components.next().is_none()
}

/// Whether *dir* holds a *name* this process could run, matching what Rust's
/// `Command` resolves: on Unix the exact file with `X_OK`, on Windows the exact
/// file or `<name>.exe` (not `.cmd`/`.bat`/`.com`, which `Command` does not
/// launch without `cmd.exe`, Q9).
fn in_directory(dir: &Path, name: &Path) -> bool {
    #[cfg(windows)]
    {
        if executable(&dir.join(name)) {
            return true;
        }
        let stem = name.to_string_lossy();
        executable(&dir.join(format!("{stem}.exe")))
    }
    #[cfg(not(windows))]
    {
        executable(&dir.join(name))
    }
}

/// Whether *path* is a file this user could execute.
fn executable(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else { return false };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        // `X_OK` is the question `exec` asks, which the mode bits alone do not
        // answer for root.
        let Ok(path) = std::ffi::CString::new(path.as_os_str().as_bytes()) else { return false };
        // SAFETY: `path` is NUL-terminated and `access` only reads it.
        unsafe { libc::access(path.as_ptr(), libc::X_OK) == 0 }
    }
    #[cfg(not(unix))]
    true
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
    spawn_std_with(policy, None, ChildPath::Inherit, build, what)
}

/// [`spawn_std`], for a caller that knows the program the command names: the
/// blocking half of [`spawn_program`] (N11).
pub fn spawn_std_program(
    policy: SpawnPolicy,
    program: &Path,
    build: impl Fn() -> std::process::Command,
    what: &str,
) -> Result<StdChild, String> {
    spawn_std_with(policy, Some(program), ChildPath::Inherit, build, what)
}

/// [`spawn_std_program`], with the `PATH` the child will be resolved against:
/// the blocking half of [`spawn_program_with_path`] (R10).
pub fn spawn_std_program_with_path(
    policy: SpawnPolicy,
    program: &Path,
    child_path: Option<&OsStr>,
    build: impl Fn() -> std::process::Command,
    what: &str,
) -> Result<StdChild, String> {
    spawn_std_with(policy, Some(program), ChildPath::from_option(child_path), build, what)
}

fn spawn_std_with(
    policy: SpawnPolicy,
    program: Option<&Path>,
    child_path: ChildPath<'_>,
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
        Err(error) if refused_the_program(&error, program, child_path) => {
            Err(format!("cannot start {what}: {error}"))
        }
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
        // exactly as in `wrap`; the job takes the suspended child, and
        // `resume::Resume` starts it.
        wrapped.wrap(CreationFlags(guarded_flags()));
        wrapped.wrap(JobObject);
        wrapped.wrap(resume::Resume);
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
    guarded_with(policy, None, ChildPath::Inherit, build, what, guard)
}

/// [`guarded`], with the program a caller knows and the `PATH` its child is
/// resolved against: the seam N11's and R10's classification is checked through,
/// without a parent job that really denies the assignment.
#[cfg(test)]
fn guarded_with(
    policy: SpawnPolicy,
    program: Option<&Path>,
    child_path: ChildPath<'_>,
    build: impl Fn() -> Command,
    what: &str,
    guard: impl process_wrap::tokio::CommandWrapper + Clone + 'static,
) -> Result<Child, String> {
    let mut wrapped = wrap(build());
    wrapped.wrap(guard);
    match wrapped.spawn() {
        Ok(inner) => Ok(Child { inner, policy }),
        Err(error) if refused_the_program(&error, program, child_path) => {
            Err(format!("cannot start {what}: {error}"))
        }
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
/// replaces whatever the command carried. Asking for `CREATE_SUSPENDED` here
/// makes the `JobObject` wrapper leave the resume to [`resume::Resume`].
#[cfg(windows)]
fn guarded_flags() -> windows::Win32::System::Threading::PROCESS_CREATION_FLAGS {
    use windows::Win32::System::Threading::{CREATE_SUSPENDED, PROCESS_CREATION_FLAGS};
    PROCESS_CREATION_FLAGS(tree::CREATE_NO_WINDOW) | CREATE_SUSPENDED
}

/// Starting a child that was created suspended and is now in its job.
///
/// `process_wrap` can do this itself, but it looks for the child's thread in a
/// snapshot of every thread on the machine, which took a quarter of a second
/// per child on a desktop with 8,600 threads. `NtResumeProcess` takes the
/// process handle we already hold. The order is unchanged: suspended, assigned
/// to the job, then resumed, so nothing runs outside the job.
#[cfg(windows)]
mod resume {
    use std::io::{Error, Result};
    use std::os::windows::io::{AsRawHandle, BorrowedHandle};

    #[link(name = "ntdll", kind = "raw-dylib")]
    extern "system" {
        fn NtResumeProcess(process: *mut std::ffi::c_void) -> i32;
    }

    /// Resume every thread of *process*.
    pub fn resume(process: BorrowedHandle<'_>) -> Result<()> {
        // SAFETY: the handle is borrowed, so it is open for the whole call, and
        // the call takes nothing else.
        let status = unsafe { NtResumeProcess(process.as_raw_handle()) };
        if status < 0 {
            return Err(Error::other(format!("NtResumeProcess failed: 0x{status:08x}")));
        }
        Ok(())
    }

    /// The last wrapper of a guarded command.
    #[derive(Clone, Copy, Debug)]
    pub struct Resume;

    macro_rules! resume_wrapper {
        ($side:ident) => {
            impl process_wrap::$side::CommandWrapper for Resume {
                fn wrap_child(
                    &mut self,
                    mut child: Box<dyn process_wrap::$side::ChildWrapper>,
                    _core: &process_wrap::$side::CommandWrap,
                ) -> Result<Box<dyn process_wrap::$side::ChildWrapper>> {
                    let resumed = match child.process_handle().or_else(|| {
                        child
                            .try_inner_child()
                            .and_then(|inner| process_wrap::$side::ChildWrapper::process_handle(inner))
                    }) {
                        Some(handle) => resume(handle),
                        None => Err(Error::other("the child has no process handle")),
                    };
                    if let Err(error) = resumed {
                        // Never leave a suspended process behind.
                        let _ = child.start_kill();
                        return Err(error);
                    }
                    Ok(child)
                }
            }
        };
    }

    resume_wrapper!(std);
    resume_wrapper!(tokio);

    #[cfg(test)]
    mod tests {
        use std::os::windows::io::AsHandle;

        /// A handle that is not a process is an error, not a silent success: a
        /// child that was not resumed would otherwise hang its caller.
        #[test]
        fn a_child_that_cannot_be_resumed_is_an_error() {
            let file = tempfile::tempfile().unwrap();
            assert!(super::resume(file.as_handle()).is_err());
        }
    }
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
    // This spec rebuilds the child's environment, so the `PATH` it carries is
    // the spec's own — and one with none at all is `ChildPath::Explicit(None)`,
    // never a fall back to Silk's (R10).
    let child_path = spec.child_path();
    let mut child = spawn_with(
        spec.policy,
        Some(&spec.program),
        ChildPath::Explicit(child_path.as_deref()),
        || spec.command(),
        &what,
    )?;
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
        // The same scrub over an environment handed in, so a test can say what
        // a child does not inherit without `set_var` (N18).
        let ambient = [("PATH".into(), "/bin".into()), ("SOME_KEY".into(), "k".into())];
        let env = scrubbed_env_from(ambient, &[]);
        assert_eq!(env, vec![("PATH".to_string(), "/bin".to_string())]);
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
        for kind in [ErrorKind::NotFound, ErrorKind::InvalidInput] {
            assert!(refused_the_program(&std::io::Error::from(kind), None, ChildPath::Inherit), "{kind:?}");
        }
        assert!(
            !refused_the_program(
                &std::io::Error::other("AssignProcessToJobObject failed"),
                None,
                ChildPath::Inherit
            ),
            "a guard's own error stays a guard failure"
        );
        // N11: `PermissionDenied` is the guard's as often as the program's, so
        // the kind alone never says it was the program...
        let denied = std::io::Error::from(ErrorKind::PermissionDenied);
        assert!(
            !refused_the_program(&denied, None, ChildPath::Inherit),
            "an unproven `PermissionDenied` is the guard's"
        );
        // ... a program that is not there, or is not a file this user could
        // run, is the program's answer ...
        let missing = dir.path().join(name);
        assert!(
            refused_the_program(&denied, Some(&missing), ChildPath::Inherit),
            "a missing program is the program's"
        );
        // ... and a program that is there and runnable is the guard's, which is
        // the side `LogAndContinue` has to act on.
        let runnable = std::env::current_exe().expect("this test binary");
        assert!(
            !refused_the_program(&denied, Some(&runnable), ChildPath::Inherit),
            "a runnable program is the guard's"
        );
    }

    /// P12: a bare program name is resolved the way the OS resolves it — against
    /// `PATH`, and through `PATHEXT` on Windows — never against Silk's working
    /// directory. `PATH` is handed in, because a test may not `set_var` (N18).
    #[test]
    fn a_bare_program_name_is_resolved_on_path() {
        let dir = tempfile::tempdir().unwrap();
        let empty = tempfile::tempdir().unwrap();
        // On Windows the loader appends `PATHEXT`, so the file carries one of
        // the extensions a bare name may resolve to.
        #[cfg(unix)]
        let file = dir.path().join("silk-bare-probe");
        #[cfg(windows)]
        let file = dir.path().join("silk-bare-probe.EXE");
        std::fs::write(&file, b"").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let name = Path::new("silk-bare-probe");
        // There, in the `PATH` handed in ...
        assert!(runnable_in(name, Some(dir.path().as_os_str())));
        // ... after any of its entries, so a later folder is searched too ...
        let both = std::env::join_paths([empty.path(), dir.path()]).unwrap();
        assert!(runnable_in(name, Some(&both)));
        // ... and nowhere else: the cwd is not consulted, which is the whole
        // difference from asking `metadata` on the bare name.
        assert!(!runnable_in(name, Some(empty.path().as_os_str())), "PATH decides, not the cwd");
        assert!(!runnable_in(name, None), "no PATH is no bare program");
        assert!(!runnable_in(Path::new("silk-bare-probe-missing"), Some(dir.path().as_os_str())));
        // A name with a directory part never goes through `PATH` at all.
        assert!(runnable_in(&file, Some(empty.path().as_os_str())), "a given path is asked as it is");
        assert!(!runnable_in(&empty.path().join("silk-bare-probe"), Some(dir.path().as_os_str())));
    }

    /// R10: the `PATH` a bare program name is classified against is the child's
    /// own, not Silk's. The probe is runnable in the first temporary directory
    /// and in neither the second nor Silk's `PATH`, so the answers below can
    /// only differ if the child's `PATH` is the one that is read. Failing-first:
    /// while `refused_the_program` still asked Silk's `PATH`, the first case
    /// classified a program the child could run as missing.
    #[test]
    fn a_child_with_its_own_path_is_classified_against_it() {
        let child = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        // On Windows the loader appends `PATHEXT`, so the file carries one of
        // the extensions a bare name may resolve to.
        #[cfg(unix)]
        let file = child.path().join("silk-child-probe");
        #[cfg(windows)]
        let file = child.path().join("silk-child-probe.EXE");
        std::fs::write(&file, b"").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let name = Path::new("silk-child-probe");
        let denied = std::io::Error::from(ErrorKind::PermissionDenied);
        // The child looks in a directory that holds it: the refusal was the
        // guard's, so `LogAndContinue` may run the command again.
        assert!(
            !refused_the_program(&denied, Some(name), ChildPath::Explicit(Some(child.path().as_os_str()))),
            "the child's own PATH decides"
        );
        // The same bare name under a `PATH` that does not hold it is the
        // program's answer, whoever the `PATH` belongs to.
        assert!(refused_the_program(
            &denied,
            Some(name),
            ChildPath::Explicit(Some(elsewhere.path().as_os_str()))
        ));
        // And a child that sets no `PATH` of its own inherits Silk's, which
        // holds no temporary directory either.
        assert!(
            refused_the_program(&denied, Some(name), ChildPath::Inherit),
            "an inheriting child is classified against Silk's PATH"
        );
    }

    /// R10, the residual: a child whose environment was rebuilt with no `PATH`
    /// in it at all resolves no bare name, and is never classified against
    /// Silk's. Failing-first: every `ChildSpec` has that environment, and while
    /// its absent `PATH` was passed as `None` — which meant "inherits" — the
    /// bare name was resolved against Silk's `PATH` and a program this child
    /// could never start was reported as the guard's failure, which
    /// `LogAndContinue` then retried unguarded.
    #[test]
    fn a_child_with_no_path_in_its_environment_does_not_inherit_silks() {
        let dir = tempfile::tempdir().unwrap();
        // On Windows the loader appends `PATHEXT`, so the file carries one of
        // the extensions a bare name may resolve to.
        #[cfg(unix)]
        let file = dir.path().join("silk-no-path-probe");
        #[cfg(windows)]
        let file = dir.path().join("silk-no-path-probe.EXE");
        std::fs::write(&file, b"").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let name = Path::new("silk-no-path-probe");
        // A `PATH` that does hold the probe, so the two answers below can only
        // differ in whose `PATH` was read.
        let silk_path = dir.path().as_os_str();
        let denied = std::io::Error::from(ErrorKind::PermissionDenied);

        // An inheriting child searches it, so this name is the guard's answer.
        assert!(
            !refused_the_program_with(&denied, Some(name), ChildPath::Inherit, Some(silk_path)),
            "an inheriting child searches Silk's PATH"
        );
        // A child of its own with no `PATH` searches nothing: the same name is
        // missing for it, and the answer is the program's.
        assert!(
            refused_the_program_with(&denied, Some(name), ChildPath::Explicit(None), Some(silk_path)),
            "a child with no PATH of its own does not fall back to Silk's"
        );
        // Which is the classification itself, not a side effect of the guard.
        assert!(runnable_with(name, ChildPath::Inherit, Some(silk_path)), "Silk's PATH holds the probe");
        assert!(!runnable_with(name, ChildPath::Explicit(None), Some(silk_path)), "no PATH resolves nothing");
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

    /// The same, refused the way a real job object refuses it: `ERROR_ACCESS_DENIED`
    /// on Windows, `EPERM` on Unix — a `PermissionDenied`, which is also what an
    /// image this user may not execute answers with (N11).
    #[derive(Clone, Copy, Debug)]
    struct Denied;

    impl CommandWrapper for Denied {
        fn pre_spawn(&mut self, _command: &mut Command, _core: &CommandWrap) -> std::io::Result<()> {
            Ok(())
        }

        fn wrap_child(
            &mut self,
            mut inner: Box<dyn ChildWrapper>,
            _core: &CommandWrap,
        ) -> std::io::Result<Box<dyn ChildWrapper>> {
            let _ = inner.start_kill();
            Err(std::io::Error::from(ErrorKind::PermissionDenied))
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

    /// N11: a job object that forbids nesting or breakaway refuses the
    /// assignment with `ERROR_ACCESS_DENIED`, which reaches `spawn` as a
    /// `PermissionDenied` — the very kind an unexecutable image answers with. It
    /// used to be read as the program's refusal, so a sidecar that could not be
    /// guarded was *not started at all*, the opposite of what
    /// [`SpawnPolicy::LogAndContinue`] promises. With the program known and
    /// runnable, the guard is what failed and the child runs unguarded.
    #[tokio::test]
    async fn a_sidecar_whose_guard_was_denied_by_the_platform_still_runs() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("ran.txt");
        let program = std::env::current_exe().expect("this test binary");
        let mut child = guarded_with(
            SpawnPolicy::LogAndContinue,
            Some(&program),
            ChildPath::Inherit,
            || marker_command(&marker),
            "'llama-server'",
            Denied,
        )
        .expect("a guard the platform denied does not refuse the program");
        let _ = child.wait().await;
        marker_window().await;
        assert!(marker.exists(), "the command ran unguarded: {}", marker.display());
    }

    /// The same refusal under `FailClosed`: still no unguarded run, and the
    /// message names the policy rather than the program — the program was
    /// there and runnable all along.
    #[tokio::test]
    async fn an_agent_command_whose_guard_was_denied_never_runs() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("ran.txt");
        let program = std::env::current_exe().expect("this test binary");
        let error = guarded_with(
            SpawnPolicy::FailClosed,
            Some(&program),
            ChildPath::Inherit,
            || marker_command(&marker),
            "'tofu'",
            Denied,
        )
        .expect_err("a guard the platform denied refuses the spawn");
        assert!(error.contains("SpawnPolicy::FailClosed"), "{error}");
        assert!(!error.contains("cannot start"), "the program started nothing: {error}");
        marker_window().await;
        assert!(!marker.exists(), "the command must not have run: {}", marker.display());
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
        #[cfg(windows)]
        let spec = ChildSpec::new("cmd", vec!["/c".into(), "echo hello".into()], dir.path());
        #[cfg(unix)]
        let spec = ChildSpec::new("sh", vec!["-c".into(), "echo hello".into()], dir.path());
        let out = run(&spec, std::future::pending()).await.expect("a command runs");
        assert_eq!(out.code, Some(0));
        assert!(out.stdout.contains("hello"), "{:?}", out.stdout);
        assert!(out.stderr.is_empty(), "{:?}", out.stderr);
    }
}
