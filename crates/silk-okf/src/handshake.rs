// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The start handshake: how [`crate::daemon::OkfDaemonManager`] starts one
//! `okf serve` and learns which owner it ended up with (§12.2 steps 2-3).
//!
//! [`StartHandshake`] owns everything between "nobody serves this database"
//! and "here is a client for its owner": the resolved `okf` binary and its
//! arguments, the stderr file the child writes (opened for appending, never
//! truncated — P5 — and rotated only under `<db>.serve.err.lock` when no live
//! owner holds the database — R1), the [`Tail`] that reads this start's own
//! lines (by file identity — R7), the reaped [`Exit`], and the poll for the
//! record this child publishes. What it hands back is a [`Found`] owner; the
//! manager takes the lease and builds the `Daemon`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use okfgraph::client::OkfClient;

use crate::binary::{self, OkfBinary, SessionServer};
use crate::daemon::DaemonOptions;
use crate::discovery::{DiscoveryRecord, LockedRefusal, LOCKED_EXIT};
use crate::error::{Error, Result};
use crate::lanes::LaneConfig;
use crate::log_tail::{open_stderr, rotate_if_due, rotation_lock_path, stderr_path, RotationLock, Tail};
use crate::paths;

/// How long the start loop looks for the record.
const POLL: Duration = Duration::from_millis(50);

/// What kind of server a start is choosing (M1b).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// A knowledge graph: `okf serve`, full mode, unchanged.
    Graph,
    /// The workspace session database: `canette`, or `okf serve --mode
    /// session` when no `canette` is found.
    Session,
}

/// An owner that answers for a database, ready to be leased.
pub(crate) struct Found {
    pub(crate) client: OkfClient,
    pub(crate) record: DiscoveryRecord,
    /// Whether this process started it.
    pub(crate) owned: bool,
    pub(crate) probed: Option<OkfBinary>,
}

impl Found {
    /// An owner discovery found (`connect` already proved it serves `db`).
    ///
    /// A record that vanished in between is rebuilt from the URL it answered
    /// on, so the caller still gets a whole `Daemon`.
    pub(crate) fn discovered(db: &Path, client: OkfClient) -> Result<Found> {
        let record = DiscoveryRecord::read(db)?
            .filter(|record| record.serves(db))
            .unwrap_or_else(|| DiscoveryRecord::synthetic(db, client.url()));
        Ok(Found { client, record, owned: false, probed: None })
    }
}

/// One start of `okf serve` for one database, from spawn to a settled owner.
pub(crate) struct StartHandshake {
    db: PathBuf,
    exe: PathBuf,
    args: Vec<String>,
    probed: OkfBinary,
    discover_timeout: Duration,
    start_timeout: Duration,
}

impl StartHandshake {
    /// Resolve and probe the binary, and write the lane's settings: everything
    /// a start needs before anything is spawned.
    pub(crate) async fn prepare(
        db: &Path,
        lane: Option<&LaneConfig>,
        options: &DaemonOptions,
        role: Role,
    ) -> Result<StartHandshake> {
        let (exe, session_server) = match role {
            Role::Graph => {
                let exe = match &options.exe {
                    Some(path) => path.clone(),
                    None => binary::find_okf()?,
                };
                (exe, None)
            }
            Role::Session => {
                let server = binary::find_session_server(options.canette.as_deref(), options.exe.as_deref())?;
                let exe = server.path().to_path_buf();
                (exe, Some(server))
            }
        };
        let probed = binary::probe(&exe).await?;
        // The chosen server is a fact about this start; write it down so a
        // person (or a CI log) can see whether canette or the okf fallback
        // served the session database.
        if let Some(server) = &session_server {
            eprintln!("Silk: session database {} uses {}", db.display(), server.describe());
        }
        let args = match &session_server {
            Some(SessionServer::Canette(_)) => session_args(db, options, true),
            Some(SessionServer::Okf(_)) => session_args(db, options, false),
            None => serve_args(db, lane, options)?,
        };
        Ok(StartHandshake {
            db: db.to_path_buf(),
            exe,
            args,
            probed,
            discover_timeout: options.discover_timeout,
            start_timeout: options.start_timeout,
        })
    }

    /// Spawn the owner, wait for it, and settle on whoever owns the database.
    /// The [`Tail`] comes back with the owner so a lease failure can quote
    /// what this start's child said.
    pub(crate) async fn run(self) -> Result<(Found, Tail)> {
        // Opened for appending, never truncated, and the byte this start's own
        // lines will begin at is what the handshake below reads (P5): a start
        // can be *refused* — another process owns the database and holds the
        // lock — and that owner is still writing this very file. Rotated first
        // only when no live owner holds the database (R1, `prepare_stderr`).
        let StderrStart { path: stderr, log, rotation } =
            StartHandshake::prepare_stderr(&self.db, self.discover_timeout).await;
        let start_offset = log.as_ref().map_or(0, |(_, start)| *start);
        let child = spawn_owner(&self.db, &self.exe, &self.args, log.as_ref().map(|(file, _)| file))?;
        // The pid this start must see in the record, taken before the child is
        // handed to the reaper: the record of *this* child is the only one a
        // start may attach to (G18).
        let child_pid = child.id();
        let tail = match &log {
            Some((file, _)) => Tail::of(stderr, start_offset, file),
            None => Tail::default(),
        };
        let exit = Exit::reap(child);
        let waiting = self.wait_for_owner(child_pid, &tail, &exit).await;
        // The rotation lock is held until this start's owner has published its
        // record (or gone): until then it is a live owner discovery cannot see
        // yet, and a concurrent start must not take the lock and rotate it. A
        // start whose wait timed out with the child still running keeps holding
        // it until that child goes (R1, §4.1 #1): `wait_for_owner` gave up, the
        // owner did not.
        release_rotation_after(rotation, &waiting, child_pid, &exit);
        let found = self.settle(waiting, &tail).await?;
        Ok((found, tail))
    }

    /// The stderr file a start hands its child, rotated first only when that
    /// is safe (R1, Plan 17 AM-1).
    ///
    /// Under the advisory lock `<db>.serve.err.lock`, taken without waiting:
    /// probe for a live owner, rotate `<db>.serve.err.log` to `.1` only when
    /// there is none and the file has reached the cap, then open it for
    /// appending. A start that cannot take the lock — another start is between
    /// these steps, or waiting for the owner it spawned — or that finds a live
    /// owner, skips rotation entirely and appends. The lock comes back in
    /// [`StderrStart::rotation`] so the caller holds it until its own child has
    /// published a record.
    pub(crate) async fn prepare_stderr(db: &Path, discover_timeout: Duration) -> StderrStart {
        let path = stderr_path(db);
        let rotation = RotationLock::try_acquire(&rotation_lock_path(db));
        if let Some(held) = &rotation {
            if !owner_alive(db, discover_timeout).await {
                rotate_if_due(&path, held);
            }
        }
        let log = open_stderr(&path).ok();
        StderrStart { path, log, rotation }
    }

    /// Wait for the record this child writes, or for it to say it is locked.
    ///
    /// `child_pid` is the process this start spawned, and only a record that
    /// names it is this start's: a crashed owner leaves `<db>.serve.json`
    /// behind (discovery ignores it, nothing removes it), and taking that
    /// corpse for the new child means connecting to a port nobody listens on
    /// and failing the first start after every crash (G18).
    async fn wait_for_owner(&self, child_pid: Option<u32>, tail: &Tail, exit: &Exit) -> Waiting {
        let db = self.db.as_path();
        let deadline = tokio::time::Instant::now() + self.start_timeout;
        loop {
            // A locked refusal is printed and the owner exits: look for it
            // first, because it is the answer that ends the wait early.
            if let Some(refusal) = tail.locked() {
                return Waiting::Locked(refusal);
            }
            if let Ok(Some(record)) = DiscoveryRecord::read(db) {
                if record.serves(db) && Some(record.pid) == child_pid {
                    return Waiting::Record(record);
                }
            }
            // A child that has gone will not write a record: report its exit
            // code rather than waiting out the whole start window.
            if let Some(status) = exit.code() {
                return match status {
                    Some(code) if code == LOCKED_EXIT => Waiting::Locked(tail.locked().unwrap_or_default()),
                    other => Waiting::Exited { status: other, detail: tail.read().unwrap_or_default() },
                };
            }
            if tokio::time::Instant::now() >= deadline {
                return Waiting::TimedOut;
            }
            tokio::time::sleep(POLL).await;
        }
    }

    /// What a start's wait came to, as an owner or the error that says why not.
    async fn settle(self, waiting: Waiting, tail: &Tail) -> Result<Found> {
        let db = self.db.as_path();
        match waiting {
            Waiting::Record(record) => {
                let client = connect_url(db, &record.url).await?;
                Ok(Found { client, record, owned: true, probed: Some(self.probed) })
            }
            Waiting::Locked(refusal) => holder(db, refusal).await,
            Waiting::Exited { status, detail } => {
                Err(Error::ServeFailed { db: db.to_path_buf(), status, detail })
            }
            Waiting::TimedOut => Err(Error::StartTimeout {
                db: db.to_path_buf(),
                waited: self.start_timeout,
                detail: tail.read().unwrap_or_default(),
            }),
        }
    }
}

/// Let go of the rotation lock this start took — or, when its wait timed out
/// with the child it spawned still alive, hand the lock to a small background
/// task that releases it only once that child has gone (R1, §4.1 #1).
///
/// A child that has not published a record by the deadline is a live owner that
/// discovery cannot see. Releasing the lock there lets the next start find no
/// live owner, rotate `<db>.serve.err.log` to `.1` under the slow child, and
/// carry off every line that child is still writing — the rotation R1 exists to
/// prevent. The lock therefore outlives the start's own wait and dies with the
/// child it was protecting. With no runtime to wait on, it goes with the start,
/// as it always did.
fn release_rotation_after(
    rotation: Option<RotationLock>,
    waiting: &Waiting,
    child_pid: Option<u32>,
    exit: &Exit,
) {
    let Some(rotation) = rotation else { return };
    let slow_child =
        matches!(waiting, Waiting::TimedOut) && exit.code().is_none() && child_pid.is_some_and(pid_alive);
    if !slow_child {
        return;
    }
    let Ok(handle) = tokio::runtime::Handle::try_current() else { return };
    let gone = exit.clone();
    handle.spawn(async move {
        gone.wait_gone().await;
        // The lock is released here: the child it protects has gone.
        let _held = rotation;
    });
}

/// A refused start: §12.2 connects to the holder instead of retrying. The
/// holder owns the database, so its record is the one on disk.
async fn holder(db: &Path, refusal: LockedRefusal) -> Result<Found> {
    if let Some(url) = refusal.url() {
        if let Ok(client) = connect_url(db, url).await {
            let record = DiscoveryRecord::read(db)?
                .filter(|record| record.serves(db))
                .unwrap_or_else(|| DiscoveryRecord::synthetic(db, url));
            return Ok(Found { client, record, owned: false, probed: None });
        }
    }
    Err(Error::Locked { db: db.to_path_buf(), refusal: Box::new(refusal) })
}

/// Whether some owner may be holding `db` (and so writing its stderr
/// file): a record for it naming a live pid, or an owner that answers
/// discovery. Every doubt — an unreadable record, a path that is not
/// UTF-8, an owner of another contract — counts as alive, because the cost
/// of a wrong "alive" is one rotation skipped, and the cost of a wrong
/// "dead" is a running owner's log carried off to `.1`.
async fn owner_alive(db: &Path, discover_timeout: Duration) -> bool {
    match DiscoveryRecord::read(db) {
        Ok(Some(record)) if record.serves(db) && pid_alive(record.pid) => return true,
        Ok(_) => {}
        Err(_) => return true,
    }
    let Some(text) = db.to_str() else { return true };
    !matches!(OkfClient::connect(text, discover_timeout).await, Ok(None))
}

/// A client for `url` that has proved it answers for `db`, retried briefly:
/// a holder named on stderr may still be binding its port.
async fn connect_url(db: &Path, url: &str) -> Result<OkfClient> {
    let token = db.to_str().and_then(okfgraph::client::token_for);
    let mut last = None;
    for _ in 0..10 {
        let client = OkfClient::with_timeout(url, Duration::from_secs(5))?.with_token(token.clone());
        match client.health().await {
            Ok(_) => return Ok(client),
            Err(err) => last = Some(err),
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    Err(match last {
        Some(err) => err.into(),
        None => Error::StartTimeout {
            db: db.to_path_buf(),
            waited: Duration::ZERO,
            detail: format!("{url} answered nothing"),
        },
    })
}

/// `okf serve`'s arguments for `db` on `lane` (okfgraph's defaults when none
/// is named), with the lane's settings file written first when it decides
/// anything.
fn serve_args(db: &Path, lane: Option<&LaneConfig>, options: &DaemonOptions) -> Result<Vec<String>> {
    let unwired;
    let lane = match lane {
        Some(lane) => lane,
        None => {
            unwired = LaneConfig::unwired();
            &unwired
        }
    };
    // A lane that decides nothing needs no file: `okf serve` then runs on
    // its own defaults, which is exactly lane A.
    let settings = if lane.settings().is_empty() {
        None
    } else {
        let path = paths::settings_path(db);
        lane.write_settings(&path)?;
        Some(path)
    };
    Ok(lane.serve_args(db, settings.as_deref(), options.idle_exit, options.log.as_deref()))
}

/// The session database's server arguments (M1b).
///
/// `canette` defaults to session mode and takes no `--log-file` flag; the
/// fallback `okf` serves the same session ops only when told `--mode session`.
fn session_args(db: &Path, options: &DaemonOptions, canette: bool) -> Vec<String> {
    let lane = LaneConfig::unwired();
    let log = if canette { None } else { options.log.as_deref() };
    let mut args = lane.serve_args(db, None, options.idle_exit, log);
    if !canette {
        args.push("--mode".into());
        args.push("session".into());
    }
    args
}

/// Spawn `exe args` as the owner of `db`, its stderr into `log`.
///
/// A daemon Silk starts outlives Silk on purpose (its `--idle-exit` ends it),
/// so it is spawned `Detached` (A5.4): no Job Object and no kill-on-close,
/// rather than a kill-on-close job that would end the owner of a database the
/// moment this process exits.
fn spawn_owner(
    db: &Path,
    exe: &Path,
    args: &[String],
    log: Option<&std::fs::File>,
) -> Result<silk_sandbox::process::Child> {
    let serve = || {
        let mut command = tokio::process::Command::new(exe);
        command.args(args);
        command.stdin(std::process::Stdio::null());
        command.stdout(std::process::Stdio::null());
        // The owner's own words, for the start-up handshake (a locked refusal
        // is printed, and a failed start is explained) — into a file, never a
        // pipe: the owner outlives Silk, and a pipe's read end closing with
        // Silk turns its next `eprintln!` into a panic on `EPIPE` (N13).
        match log.and_then(|file| file.try_clone().ok()) {
            Some(file) => command.stderr(std::process::Stdio::from(file)),
            // A capture Silk cannot open is worth no diagnostics, and not a
            // failed start either.
            None => command.stderr(std::process::Stdio::null()),
        };
        // From the database's own folder, so a relative `bundle_root` in the
        // settings means what it meant to whoever wrote it.
        if let Some(parent) = db.parent() {
            command.current_dir(parent);
        }
        silk_sandbox::process::no_console(&mut command);
        command
    };
    silk_sandbox::process::spawn(silk_sandbox::process::SpawnPolicy::Detached, serve, "okf serve").map_err(
        |err| Error::ServeFailed {
            db: db.to_path_buf(),
            status: None,
            detail: format!("cannot run {}: {err}", exe.display()),
        },
    )
}

/// What [`StartHandshake::prepare_stderr`] hands a start.
pub(crate) struct StderrStart {
    /// `<db>.serve.err.log`.
    pub(crate) path: PathBuf,
    /// The file opened for appending, and the byte this start's lines begin
    /// at; `None` when it could not be opened (the child's stderr is then
    /// discarded, not a failed start).
    pub(crate) log: Option<(std::fs::File, u64)>,
    /// The rotation lock, when this start got it: held until the child has
    /// published its record.
    pub(crate) rotation: Option<RotationLock>,
}

/// Whether a process with this pid exists. A pid that has been reused by an
/// unrelated process reads as alive, which only ever skips a rotation or a
/// reaping decision.
#[cfg(unix)]
pub fn pid_alive(pid: u32) -> bool {
    let Ok(pid) = libc::pid_t::try_from(pid) else { return false };
    if pid <= 0 {
        return false;
    }
    // SAFETY: signal 0 checks for existence and permission and sends nothing.
    if unsafe { libc::kill(pid, 0) } == 0 {
        return true;
    }
    // EPERM: it exists, it just is not ours to signal.
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(windows)]
pub fn pid_alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ACCESS_DENIED, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };

    // SAFETY: OpenProcess takes plain values and returns a handle or null.
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        // A process we may not query still exists.
        // SAFETY: reads this thread's last-error value.
        return unsafe { GetLastError() } == ERROR_ACCESS_DENIED;
    }
    let mut code = 0u32;
    // SAFETY: `handle` is the live process handle opened above and `code` a
    // valid out-parameter; the handle is closed exactly once.
    // A query that fails says nothing either way: count it as alive.
    unsafe {
        let queried = GetExitCodeProcess(handle, &mut code);
        CloseHandle(handle);
        queried == 0 || code == STILL_ACTIVE as u32
    }
}

/// No way to ask on this platform: assume alive, which only skips a rotation
/// or a reaping decision.
#[cfg(not(any(windows, unix)))]
pub fn pid_alive(_pid: u32) -> bool {
    true
}

/// What the wait for a record came to.
enum Waiting {
    Record(DiscoveryRecord),
    Locked(LockedRefusal),
    /// The owner exited before publishing anything.
    Exited {
        status: Option<i32>,
        detail: String,
    },
    TimedOut,
}

/// A child's exit status, shared with the start loop.
#[derive(Clone, Default)]
struct Exit {
    status: Arc<Mutex<Option<std::process::ExitStatus>>>,
    /// A wake-up for whoever is waiting on the exit, so the rotation lock a
    /// timed-out start holds is released the moment its child goes (R1).
    gone: Arc<tokio::sync::Notify>,
}

impl Exit {
    /// Reap `child` whenever it goes: a daemon Silk started outlives this
    /// process on purpose (its `--idle-exit` ends it), but its exit must be
    /// collected -- and its exit code is how a refused start says so at once,
    /// with 3 meaning "another process owns this database" (OKF-6).
    fn reap(mut child: silk_sandbox::process::Child) -> Exit {
        let exit = Exit::default();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let sink = exit.clone();
            handle.spawn(async move {
                if let Ok(status) = child.wait().await {
                    sink.set(status);
                }
            });
        }
        exit
    }

    fn set(&self, status: std::process::ExitStatus) {
        if let Ok(mut slot) = self.status.lock() {
            *slot = Some(status);
        }
        // After the status is in, so a waiter that is woken always reads it.
        self.gone.notify_one();
    }

    /// `Some(code)` once it has exited; `None` while it runs.
    fn code(&self) -> Option<Option<i32>> {
        self.status.lock().ok().and_then(|slot| slot.as_ref().map(|status| status.code()))
    }

    /// Wait until the child has exited, however long that is.
    async fn wait_gone(&self) {
        loop {
            // Checked with the wake-up already armed, so an exit that lands in
            // between leaves its permit for `notified` rather than a missed
            // signal.
            let notified = self.gone.notified();
            if self.code().is_some() {
                return;
            }
            notified.await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exit status of a child that has already gone, built portably: a real
    /// short-lived process is the only way to make one on Windows, and `cmd` /
    /// `sh` are the two this workspace already depends on.
    fn exited() -> std::process::ExitStatus {
        let mut command = if cfg!(windows) {
            let mut command = std::process::Command::new("cmd");
            command.args(["/c", "exit", "3"]);
            command
        } else {
            let mut command = std::process::Command::new("sh");
            command.args(["-c", "exit 3"]);
            command
        };
        command
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .expect("a command that exits at once")
    }

    fn lock_file() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::TempDir::new().expect("a temporary directory");
        let lock = dir.path().join("okfgraph.db.serve.err.lock");
        (dir, lock)
    }

    /// R1 (§4.1 #1): a start whose wait timed out with its `okf serve` child
    /// still running keeps `<db>.serve.err.lock` until that child has gone, so
    /// the next start cannot take the lock and rotate the stderr file out from
    /// under the slow owner. Failing-first: the lock used to be dropped the
    /// moment the wait returned, and the assertion below failed at once.
    #[tokio::test]
    async fn a_timed_out_start_holds_the_rotation_lock_until_its_child_goes() {
        let (_dir, path) = lock_file();
        let held = RotationLock::try_acquire(&path).expect("the first start takes the lock");
        // The child the wait gave up on, still alive: only "a process that
        // exists" is asked of the pid, so this test process stands in for it.
        let exit = Exit::default();
        release_rotation_after(Some(held), &Waiting::TimedOut, Some(std::process::id()), &exit);

        assert!(
            RotationLock::try_acquire(&path).is_none(),
            "a later start must not take the lock while the slow child is alive"
        );

        // The child goes, and the lock goes with it.
        exit.set(exited());
        let mut freed = false;
        for _ in 0..100 {
            if RotationLock::try_acquire(&path).is_some() {
                freed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(freed, "the lock is released once the child it protects has gone");
    }

    /// And a start that settled inside its window — a record, a refusal, an
    /// exit — has nothing left to protect: the lock is released at once, so the
    /// next rotation is not held up by a wait that already ended.
    #[tokio::test]
    async fn a_settled_start_releases_the_rotation_lock_at_once() {
        let (_dir, path) = lock_file();
        let held = RotationLock::try_acquire(&path).expect("the first start takes the lock");
        let exit = Exit::default();
        let settled = Waiting::Exited { status: Some(3), detail: String::new() };
        release_rotation_after(Some(held), &settled, Some(std::process::id()), &exit);
        assert!(
            RotationLock::try_acquire(&path).is_some(),
            "a start that settled releases the lock with its own wait"
        );
    }

    /// The session database's start arguments: `okf` gets `--mode session`,
    /// `canette` defaults to session mode and takes no `--log-file`.
    #[test]
    fn session_args_carry_mode_session_only_for_the_okf_fallback() {
        let db = Path::new("session.okf");
        let options = DaemonOptions {
            idle_exit: Duration::from_secs(30),
            log: Some(PathBuf::from("serve.log")),
            ..DaemonOptions::default()
        };
        let okf = session_args(db, &options, false);
        let flag = |args: &[String], name: &str, value: &str| {
            args.windows(2).any(|pair| pair[0] == name && pair[1] == value)
        };
        assert!(flag(&okf, "--mode", "session"), "{okf:?}");
        assert!(flag(&okf, "--log-file", "serve.log"), "{okf:?}");
        assert!(okf.iter().any(|arg| arg == "serve"), "{okf:?}");
        let canette = session_args(db, &options, true);
        assert!(!canette.iter().any(|arg| arg == "--mode" || arg == "--log-file"), "{canette:?}");
        assert!(flag(&canette, "--idle-exit", "30"), "{canette:?}");
    }

    /// A timed-out start whose child had already exited is the same case: there
    /// is no owner left to rotate anything out from under.
    #[tokio::test]
    async fn a_timed_out_start_whose_child_is_gone_releases_the_lock_at_once() {
        let (_dir, path) = lock_file();
        let held = RotationLock::try_acquire(&path).expect("the first start takes the lock");
        let exit = Exit::default();
        exit.set(exited());
        release_rotation_after(Some(held), &Waiting::TimedOut, Some(std::process::id()), &exit);
        assert!(RotationLock::try_acquire(&path).is_some(), "nothing left to protect");
    }
}
