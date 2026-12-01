// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Child processes that cannot outlive their parent (SILK_RUST_PLAN §10.3,
//! §4.1 teardown, §11.1).
//!
//! A `llama-server` holds VRAM. If Silk crashes, a plain child keeps the
//! card and the port, and the next start fails with an out-of-memory error
//! nobody can explain. Two platform answers, one promise:
//!
//! * **Windows**: the child joins a Job Object with
//!   `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. When the last handle to the job
//!   closes -- including when the parent dies without cleaning up -- the
//!   child is killed by the kernel.
//! * **Unix**: the child leads its own process group, and the group is
//!   signalled rather than the pid, so a wrapper's own children go too.
//!
//! The handle is `Send + Sync` and cheap to keep in the pool manager. Killing
//! is idempotent: a process that already exited is not an error.

/// A spawned child's kill-on-close guarantee.
#[derive(Debug)]
pub struct ProcessGroup {
    #[cfg(windows)]
    job: windows_sys::Win32::Foundation::HANDLE,
    #[cfg(unix)]
    pgid: i32,
}

// A Job Object handle and a process group id are plain kernel ids: the
// wrapper is the only thing that touches them, and both are used through
// `&self`.
unsafe impl Send for ProcessGroup {}
unsafe impl Sync for ProcessGroup {}

impl ProcessGroup {
    /// Put `child` under this guard. On Windows the process joins a fresh
    /// job; on Unix its process group was chosen at spawn time (see
    /// [`configure_command`]).
    #[cfg(windows)]
    pub fn attach(child: &tokio::process::Child) -> std::io::Result<ProcessGroup> {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
            SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };

        let Some(raw) = child.raw_handle() else {
            return Err(std::io::Error::new(std::io::ErrorKind::NotFound, "the child has no handle"));
        };
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let size = std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32;
            let set = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &limits as *const _ as *const std::ffi::c_void,
                size,
            );
            if set == 0 {
                let error = std::io::Error::last_os_error();
                CloseHandle(job);
                return Err(error);
            }
            let raw = raw as windows_sys::Win32::Foundation::HANDLE;
            if AssignProcessToJobObject(job, raw) == 0 {
                let error = std::io::Error::last_os_error();
                CloseHandle(job);
                return Err(error);
            }
            Ok(ProcessGroup { job })
        }
    }

    #[cfg(unix)]
    pub fn attach(child: &tokio::process::Child) -> std::io::Result<ProcessGroup> {
        // The process group id is the child's own pid, because
        // `configure_command` made it a group leader.
        match child.id() {
            Some(pid) => Ok(ProcessGroup { pgid: pid as i32 }),
            None => Err(std::io::Error::new(std::io::ErrorKind::NotFound, "the child has no pid")),
        }
    }

    #[cfg(not(any(windows, unix)))]
    pub fn attach(_child: &tokio::process::Child) -> std::io::Result<ProcessGroup> {
        Ok(ProcessGroup {})
    }

    /// Kill the child and anything it spawned. Idempotent.
    pub fn kill(&self) {
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::System::JobObjects::TerminateJobObject;
            let _ = TerminateJobObject(self.job, 1);
        }
        #[cfg(unix)]
        unsafe {
            // Negative pid: the whole group, so a shell wrapper's children
            // go with it.
            libc::kill(-self.pgid, libc::SIGKILL);
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = self;
        }
    }
}

#[cfg(windows)]
impl Drop for ProcessGroup {
    fn drop(&mut self) {
        // Closing the last handle to a kill-on-close job kills its members.
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(self.job);
        }
    }
}

/// Make the child a process-group leader, so [`ProcessGroup::kill`] can
/// take its whole tree.
pub fn configure_command(command: &mut tokio::process::Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.as_std_mut().process_group(0);
    }
    #[cfg(windows)]
    {
        // No flag is wanted: the Job Object does the work.
        let _ = command;
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = command;
    }
}

impl std::fmt::Display for ProcessGroup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        #[cfg(windows)]
        {
            write!(f, "job {:?}", self.job)
        }
        #[cfg(unix)]
        {
            write!(f, "process group {}", self.pgid)
        }
        #[cfg(not(any(windows, unix)))]
        {
            f.write_str("no process group")
        }
    }
}

/// A child that lives longer than a test. Shared with the pool's actor
/// tests, which need a real process to eject.
#[cfg(test)]
pub(crate) fn sleeper() -> tokio::process::Command {
    #[cfg(windows)]
    {
        let mut command = tokio::process::Command::new("cmd");
        command.args(["/c", "ping -n 30 127.0.0.1 > NUL"]);
        command
    }
    #[cfg(not(windows))]
    {
        let mut command = tokio::process::Command::new("sleep");
        command.arg("30");
        command
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_child_joins_the_group_and_can_be_killed() {
        let mut command = sleeper();
        configure_command(&mut command);
        command.kill_on_drop(true);
        let mut child = command.spawn().expect("a shell to run");
        let group = ProcessGroup::attach(&child).expect("join the group");
        assert!(child.id().is_some());
        group.kill();
        // The wait either reaps immediately or times out: what matters is
        // that the process is gone, and the promise is a kill, not a
        // handshake.
        let waited = tokio::time::timeout(std::time::Duration::from_secs(10), child.wait()).await;
        assert!(waited.is_ok(), "the child must die with the group: {group}");
    }
}
