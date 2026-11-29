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

#[cfg(all(unix, not(target_os = "linux")))]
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
