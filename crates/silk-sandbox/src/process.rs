// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Child processes the toolchain engine runs (§8.3).
//!
//! * The environment is cleared and rebuilt from an allow-list; anything
//!   whose name looks like a credential (`*KEY*`, `*TOKEN*`, `*SECRET*`,
//!   `*PASSWORD*`) is dropped even if allow-listed, unless the spec hands
//!   it over by name as a secret.
//! * On Windows the child joins a Job Object that kills every process in
//!   it when the job closes, and gets no console window. On Unix it leads
//!   its own process group, which is killed as a whole.
//! * Output is read concurrently and bounded per stream; the rest is
//!   drained and dropped so the child never blocks on a full pipe.
//! * A timeout or a cancellation kills the whole tree.

use std::future::Future;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncReadExt};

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
        }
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

#[cfg(windows)]
mod tree {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_SET_QUOTA, PROCESS_TERMINATE};

    /// A job that kills its processes when dropped.
    pub struct Tree(HANDLE);

    // SAFETY: a job handle may be used from any thread.
    unsafe impl Send for Tree {}
    unsafe impl Sync for Tree {}

    impl Tree {
        pub fn adopt(pid: u32) -> Option<Tree> {
            // SAFETY: plain Win32 calls on handles this function owns;
            // every handle opened here is closed or moved into `Tree`.
            unsafe {
                let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if job.is_null() {
                    return None;
                }
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const _,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                );
                let proc_ = OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid);
                if !proc_.is_null() {
                    AssignProcessToJobObject(job, proc_);
                    CloseHandle(proc_);
                }
                Some(Tree(job))
            }
        }

        pub fn kill(&self) {
            // SAFETY: `self.0` is a live job handle.
            unsafe { TerminateJobObject(self.0, 1) };
        }
    }

    impl Drop for Tree {
        fn drop(&mut self) {
            // SAFETY: closing the last handle kills what is left in it.
            unsafe { CloseHandle(self.0) };
        }
    }

    pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
}

#[cfg(unix)]
mod tree {
    pub struct Tree(i32);

    impl Tree {
        pub fn adopt(pid: u32) -> Option<Tree> {
            Some(Tree(pid as i32))
        }

        pub fn kill(&self) {
            // SAFETY: signalling a process group this code made.
            unsafe { libc::killpg(self.0, libc::SIGKILL) };
        }
    }

    impl Drop for Tree {
        fn drop(&mut self) {
            self.kill();
        }
    }
}

/// Run *spec* to completion, a timeout or *cancel*, whichever is first.
/// `Err` only when the program could not be started.
pub async fn run(spec: &ChildSpec, cancel: impl Future<Output = ()>) -> Result<ChildOutput, String> {
    let mut cmd = tokio::process::Command::new(&spec.program);
    cmd.args(&spec.args)
        .current_dir(&spec.cwd)
        .env_clear()
        .envs(scrubbed_env(&spec.secrets))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(tree::CREATE_NO_WINDOW);
    #[cfg(unix)]
    cmd.process_group(0);
    let mut child = cmd.spawn().map_err(|e| format!("cannot start '{}': {e}", spec.program.display()))?;
    let tree = child.id().and_then(tree::Tree::adopt);
    let out = child.stdout.take().expect("piped");
    let err = child.stderr.take().expect("piped");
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
    if let Some(t) = &tree {
        if result.timed_out || result.cancelled {
            t.kill();
        }
    }
    drop(tree);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
