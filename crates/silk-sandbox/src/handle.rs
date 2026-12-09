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
//! There [`final_path`] returns `None` for every handle, which costs a refusal
//! its evidence and nothing else: where a handle leads is quoted, never tested.
//! The test is [`identity`] — `(st_dev, st_ino)`, which every Unix answers —
//! together with [`linked_above`], so a target that is neither Windows nor Unix
//! is the only one [`uncheckable`] still refuses (P10).
//!
//! A path is the wrong question on Unix, though, and macOS shows why: APFS is
//! case- and normalisation-insensitive but preserves whichever form was stored,
//! so `F_GETPATH` reports `notes.md` for a write the caller asked for as
//! `Notes.md`, and NFD `Müller` for an NFC request — the same file, and a
//! spelling comparison refuses it ([`identity`] exists for that reason). On
//! Windows the comparison is sound because `grants::key` folds case there.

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

/// The refusal for an open handle that is no longer the entry that was asked
/// about, *what* being the name to quote.
///
/// Where the handle leads is quoted where the platform can say it, as evidence
/// rather than as the test: the test is the identity comparison, and on a
/// platform where spelling means nothing (macOS) the lead is only what the
/// kernel resolved the descriptor to.
pub fn leads_elsewhere(what: &str, file: &File) -> String {
    match final_path(file) {
        Some(real) => format!(
            "{what} changed while it was being opened (it now leads to '{}'); refused.",
            real.to_string_lossy().replace('\\', "/")
        ),
        None => format!("{what} changed while it was being opened; refused."),
    }
}

/// What a file *is*, rather than what it is called: `(st_dev, st_ino)`.
///
/// Two names for one file report one identity, and one name for two files
/// reports two — which is the question every check here actually asks. It is
/// also the only question Unix can answer correctly: APFS is case- and
/// normalisation-insensitive and preserves the stored spelling, so `Notes.md`
/// and NFD `Müller` open files that `F_GETPATH` spells differently from the
/// request (N5). Windows needs no such helper: `grants::key` folds case there,
/// so comparing `final_path` with the asked path is already an identity
/// question.
#[cfg(unix)]
pub type Identity = (u64, u64);

/// The identity of an open handle.
#[cfg(unix)]
pub fn identity(file: &File) -> Option<Identity> {
    use std::os::unix::fs::MetadataExt;
    file.metadata().ok().map(|m| (m.dev(), m.ino()))
}

/// The identity of the entry at *path*, with a link at its last component left
/// un-followed: the no-follow `lstat` half of the pair [`identity`] is
/// compared against.
#[cfg(unix)]
pub fn identity_at(path: &std::path::Path) -> std::io::Result<Identity> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::symlink_metadata(path)?;
    Ok((meta.dev(), meta.ino()))
}

/// The identity of the entry *name* in the directory *dir*, with a link at
/// that name left un-followed — an `fstatat` relative to the handle, so the
/// answer cannot be redirected by a path.
#[cfg(unix)]
pub fn identity_in(dir: &cap_std::fs::Dir, name: &str) -> std::io::Result<Identity> {
    use cap_std::fs::MetadataExt;
    let meta = dir.symlink_metadata(name)?;
    Ok((meta.dev(), meta.ino()))
}

/// The nearest link at or above *path*, if there is one.
///
/// Identity answers whether the handle is still the entry at the end of *path*;
/// it cannot answer whether a directory *above* that entry has been swapped for
/// a link, because looking the path up again would follow the swap — `lstat`
/// does not follow the *last* component but follows every one above it, so the
/// swapped and unswapped paths report one identity (P2). So the components are
/// asked one at a time, each without following the last of them: a directory
/// that has become a link is then visible as itself.
///
/// *path* itself is asked first, because a grant root standing on a link is the
/// same question one level down — that root would be opened *through* the link.
/// *path* is canonical where it was checked, so any link on the way appeared
/// after it.
#[cfg(unix)]
pub fn linked_above(path: &std::path::Path) -> std::io::Result<Option<PathBuf>> {
    for directory in path.ancestors() {
        if directory.as_os_str().is_empty() {
            // A relative path's ancestors end in `""`, which is no entry.
            continue;
        }
        if std::fs::symlink_metadata(directory)?.file_type().is_symlink() {
            return Ok(Some(directory.to_path_buf()));
        }
    }
    Ok(None)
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
/// It must stay in step with the `imp` modules below: the three that can answer
/// are the ones named here. Nothing is gated on it — a build that cannot say
/// where a handle went can still ask whether it is the entry at a name
/// ([`identity`]) and whether a link stands on the way to it
/// ([`linked_above`]) — so it decides only whether a refusal can quote the
/// place a write was taken.
pub const fn final_path_supported() -> bool {
    cfg!(any(windows, target_os = "linux", target_os = "macos"))
}

/// The refusal a build with no identity check of its own owes its callers, or
/// `None` on every platform Silk can write on (so this is compiled out there).
///
/// A check that cannot run must not look like a check that passed. Prevention is
/// unchanged on any target — every step of a write is a no-follow,
/// handle-relative open — but where a handle cannot even be asked *what it is*,
/// the after-the-fact comparison that catches a swapped grant root cannot
/// happen either, so the sandbox says so and refuses the write instead of
/// quietly offering no protection at all.
///
/// Windows and Unix are both fine, and neither needs `final_path` for it:
/// Windows asks `GetFinalPathNameByHandleW`, and every Unix asks by identity
/// `(st_dev, st_ino)` plus [`linked_above`]. `/proc/self/fd` and `F_GETPATH` are
/// how Linux and macOS *spell* the answer, and no check is gated on that any
/// more — refusing every other Unix (FreeBSD, Android, the BSDs) was stricter
/// than the verifier it was left over from (P10).
pub fn uncheckable(what: &str) -> Option<String> {
    #[cfg(any(windows, unix))]
    {
        let _ = what;
        None
    }
    #[cfg(not(any(windows, unix)))]
    {
        Some(format!(
            "cannot check {what}: this platform is neither Windows nor Unix, so silk-sandbox has \
             no way to ask an open handle what it is, and a handle it cannot check is refused \
             rather than trusted."
        ))
    }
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
/// a handle where it leads, so [`super::final_path`] answers nothing. That costs
/// a refusal its evidence and nothing else — the write path asks by identity,
/// which every Unix answers — so this is not what [`super::uncheckable`] refuses
/// for (P10).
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
