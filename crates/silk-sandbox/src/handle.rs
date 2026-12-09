// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What an open file handle really is: its final path and its link count.
//!
//! The check-then-open gap is closed after the open, not before it: the
//! sandbox opens the path it checked and then asks the handle where it
//! actually landed. A symlink or junction swapped in between is caught
//! there, because the handle names the file that was opened, whatever the
//! path said a moment earlier. A file with more than one hard link is
//! refused, since its other names may lie outside the grant.
//!
//! Asking a handle where it leads is a per-platform question, and exactly one
//! platform family cannot answer it: `GetFinalPathNameByHandleW` on Windows,
//! `/proc/self/fd` on Linux and `fcntl(F_GETPATH)` on macOS all name the file
//! an open descriptor is, and a Unix that is none of those has no equivalent.
//! There [`final_path`] returns `None` for every handle, and the callers that
//! depend on it refuse rather than pass — see [`uncheckable`].

use std::fs::File;
use std::path::PathBuf;

/// The final path of an open file, with links resolved, or `None` where
/// the platform cannot say.
pub fn final_path(file: &File) -> Option<PathBuf> {
    imp::final_path(file).map(crate::path::strip_verbatim)
}

/// How many hard links the open file has.
pub fn link_count(file: &File) -> Option<u64> {
    imp::link_count(file)
}

/// Open a directory as a handle (to ask where it really is).
pub fn open_dir(path: &std::path::Path) -> std::io::Result<File> {
    let mut o = std::fs::OpenOptions::new();
    o.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_BACKUP_SEMANTICS: required to open a directory.
        o.custom_flags(0x0200_0000);
    }
    o.open(path)
}

/// Whether this build can ask an open handle where it leads.
///
/// It must stay in step with the `imp` modules below: the three that can
/// answer are the ones named here.
pub const fn final_path_supported() -> bool {
    cfg!(any(windows, target_os = "linux", target_os = "macos"))
}

/// The refusal a build that cannot ask where a handle leads owes its callers,
/// or `None` where it can (which is every platform Silk ships on, so this is
/// compiled out there).
///
/// A check that cannot run must not look like a check that passed. Prevention
/// is unchanged on such a platform — every step of a write is a no-follow,
/// handle-relative open — but the after-the-fact comparison that catches a
/// swapped grant root cannot happen, so the sandbox says so and refuses the
/// write instead of quietly offering no protection at all.
pub fn uncheckable(what: &str) -> Option<String> {
    (!final_path_supported()).then(|| {
        format!(
            "cannot check {what}: this platform cannot report where an open handle leads \
             (silk-sandbox can on Windows, Linux and macOS), and a handle it cannot check is \
             refused rather than trusted."
        )
    })
}

#[cfg(windows)]
mod imp {
    use std::ffi::OsString;
    use std::fs::File;
    use std::os::windows::ffi::OsStringExt;
    use std::os::windows::io::AsRawHandle;
    use std::path::PathBuf;

    use windows_sys::Win32::Storage::FileSystem::{
        GetFileInformationByHandle, GetFinalPathNameByHandleW, BY_HANDLE_FILE_INFORMATION,
        FILE_NAME_NORMALIZED, VOLUME_NAME_DOS,
    };

    pub fn final_path(file: &File) -> Option<PathBuf> {
        let h = file.as_raw_handle();
        let mut buf = vec![0u16; 1024];
        loop {
            // SAFETY: `h` is a live handle owned by `file`; `buf` is a
            // writable buffer of the length passed.
            let n = unsafe {
                GetFinalPathNameByHandleW(
                    h,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                    FILE_NAME_NORMALIZED | VOLUME_NAME_DOS,
                )
            } as usize;
            if n == 0 {
                return None;
            }
            if n < buf.len() {
                return Some(PathBuf::from(OsString::from_wide(&buf[..n])));
            }
            buf.resize(n + 1, 0);
        }
    }

    pub fn link_count(file: &File) -> Option<u64> {
        let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: as above; `info` is a valid out pointer.
        let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
        (ok != 0).then_some(info.nNumberOfLinks as u64)
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use std::fs::File;
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::io::AsRawFd;
    use std::path::PathBuf;

    pub fn final_path(file: &File) -> Option<PathBuf> {
        std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd())).ok()
    }

    pub fn link_count(file: &File) -> Option<u64> {
        file.metadata().ok().map(|m| m.nlink())
    }
}

/// macOS: `F_GETPATH` is that platform's `/proc/self/fd` — it writes the path
/// of the file the descriptor was opened on into a caller's `MAXPATHLEN`
/// buffer, so a handle opened through a link reports where it really is. It is
/// the one call that closes B2's gap, where `final_path` used to be `None` and
/// a redirect was caught by nothing at all.
#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::OsString;
    use std::fs::File;
    use std::os::unix::ffi::OsStringExt;
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::io::AsRawFd;
    use std::path::PathBuf;

    pub fn final_path(file: &File) -> Option<PathBuf> {
        let mut buf = vec![0u8; libc::PATH_MAX as usize];
        // SAFETY: `file` owns a live descriptor and `buf` is a writable
        // buffer of `PATH_MAX` bytes, which is the size `F_GETPATH` fills.
        let ok = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETPATH, buf.as_mut_ptr()) };
        if ok == -1 {
            return None;
        }
        let end = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
        buf.truncate(end);
        Some(PathBuf::from(OsString::from_vec(buf)))
    }

    pub fn link_count(file: &File) -> Option<u64> {
        file.metadata().ok().map(|m| m.nlink())
    }
}

/// A Unix with neither `/proc/self/fd` nor `F_GETPATH`: there is no way to ask
/// a handle where it leads, so [`super::final_path`] answers nothing and
/// [`super::uncheckable`] is what the write path refuses with.
#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
mod imp {
    use std::fs::File;
    use std::os::unix::fs::MetadataExt;
    use std::path::PathBuf;

    pub fn final_path(_file: &File) -> Option<PathBuf> {
        None
    }

    pub fn link_count(file: &File) -> Option<u64> {
        file.metadata().ok().map(|m| m.nlink())
    }
}
