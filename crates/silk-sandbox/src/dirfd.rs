// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Directory handles for the sandbox's write paths (A2.3, W4.4).
//!
//! A path check is a statement about a name; a write is an operation on a
//! directory entry. Between the two, a name can be made to point somewhere
//! else — that is the whole of the parent-swap race, and it cannot be closed
//! by re-checking the path more carefully.
//!
//! So the write paths do not use paths after the check. They open the grant's
//! root directory **once**, then walk it one component at a time with
//! [`cap_std::fs::Dir`]:
//!
//! * every step is relative to the previous *handle*, so renaming a checked
//!   directory cannot redirect the next step — the handle is the directory,
//!   not a name for it;
//! * every step refuses to follow a link (`openat` with `O_NOFOLLOW |
//!   O_DIRECTORY` on Unix, a handle-relative open plus a reparse-point check
//!   on Windows), so a link *beside* the policy-approved directory — even one
//!   that points at another directory inside the same grant — is refused
//!   rather than traversed;
//! * the leaf is created and written through its own handle in that verified
//!   directory, and a temporary file is renamed over it *within the same
//!   handle*, so `write_atomic` cannot be redirected either;
//! * a file this code created and then refused is removed through the
//!   directory handle (or, on Windows, through the file handle), never by
//!   path — so a failed check cannot delete or strand somebody else's file.
//!
//! The handle is also asked *what it is*, not where it is called: on Unix by
//! identity — the handle's `(st_dev, st_ino)` against a no-follow `fstatat` of
//! the same name in the directory handle it came from
//! ([`crate::handle::identity`]) — and on Windows by `final_path`. A grant root
//! swapped for a link before the traversal began is therefore caught before
//! anything is written, without a name APFS stores in another case or Unicode
//! form being mistaken for a redirect (N5).

use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use cap_std::ambient_authority;
use cap_std::fs::{Dir, OpenOptions};

use crate::handle;
// Only the Windows comparison is by spelling; Unix asks by identity instead.
#[cfg(not(unix))]
use crate::path;

/// The directory a write lands in, as a handle.
pub struct Parent {
    pub dir: Dir,
    /// The same directory's canonical path, for messages and policy.
    pub path: PathBuf,
}

/// Open *dir* as a handle and make sure the handle is that directory.
pub fn open(dir: &Path) -> Result<Dir, String> {
    if let Some(why) = handle::uncheckable(&format!("the directory '{}'", display(dir))) {
        return Err(why);
    }
    let opened = Dir::open_ambient_dir(dir, ambient_authority())
        .map_err(|e| format!("cannot open the directory '{}': {e}", display(dir)))?;
    // A handle cannot be re-pointed, but the *open* could have been: ask it
    // what it is. `None` (a platform that cannot say) is not a refusal.
    if let Some(why) = not_that_directory(&opened, dir) {
        return Err(why);
    }
    Ok(opened)
}

/// Why the handle *opened* is not the directory at *dir*, if it is not.
///
/// Unix compares `(st_dev, st_ino)` with a no-follow `lstat` of *dir*, and then
/// asks whether a link stands on the way to it: the grant root this is called
/// with is canonical, so a link standing at its name — or a different directory
/// — is a swap, and identity says so without comparing spellings, which APFS may
/// store in another case or Unicode form than the one asked for while it is the
/// same directory (N5). Identity alone is not enough, though: `open_ambient_dir`
/// follows every link in *dir*, and so does `lstat` of *dir*, so a link placed on
/// a directory **above** the grant root is followed by both and the two still
/// agree — the check has to ask each component, as the read path's
/// `changed_under_hand` does (P2).
#[cfg(unix)]
fn not_that_directory(opened: &Dir, dir: &Path) -> Option<String> {
    // A path that cannot be asked about is not a path that passed.
    let Ok(at_name) = handle::identity_at(dir) else { return Some(changed(dir, opened)) };
    match opened_identity(opened) {
        Some(identity) if identity == at_name => {}
        _ => return Some(changed(dir, opened)),
    }
    match handle::linked_above(dir) {
        Ok(None) => None,
        Ok(Some(link)) => Some(format!(
            "'{}' is reached through a link ('{}' is a link now); refused.",
            display(dir),
            display(&link)
        )),
        Err(e) => Some(format!("cannot check '{}': {e}; refused.", display(dir))),
    }
}

/// Windows keeps the comparison it can make safely: `GetFinalPathNameByHandleW`
/// reports the path Windows resolves, and `path::same` folds case there.
#[cfg(not(unix))]
fn not_that_directory(opened: &Dir, dir: &Path) -> Option<String> {
    match asked_where(opened) {
        Some(real) if !path::same(&real, dir) => Some(changed(dir, opened)),
        _ => None,
    }
}

/// The refusal for a directory handle that is no longer the directory that was
/// opened: where it leads is quoted where the platform can say, as evidence
/// rather than as the test.
fn changed(dir: &Path, opened: &Dir) -> String {
    match asked_where(opened) {
        Some(real) => format!(
            "'{}' changed while it was being opened (it now leads to '{}'); refused.",
            display(dir),
            display(&real)
        ),
        None => format!("'{}' changed while it was being opened; refused.", display(dir)),
    }
}

/// The identity of a directory handle, by way of its file descriptor.
#[cfg(unix)]
fn opened_identity(dir: &Dir) -> Option<handle::Identity> {
    let file = dir.try_clone().ok()?.into_std_file();
    handle::identity(&file)
}

/// Walk *rest* from *base*, creating the directories that are missing.
///
/// `on_missing` is asked about each directory that has to be created (the
/// sandbox checks the grant and the switches there); an existing directory is
/// only opened, and a link in the way is refused rather than followed.
pub fn descend(
    base: &Path,
    rest: &[String],
    on_missing: impl Fn(&Path) -> Result<(), String>,
) -> Result<Parent, String> {
    let mut here = base.to_path_buf();
    // The walk holds one directory handle and takes each step from it; after
    // the base is opened no path is touched again.
    let mut dir = open(base)?.into_std_file();
    for name in rest {
        here.push(name);
        dir = match open_child(&dir, name) {
            Ok(child) => child,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                on_missing(&here)?;
                match cap_primitives::fs::create_dir(&dir, Path::new(name), &dir_options()) {
                    Ok(()) => {}
                    // Another writer made it first: not a failure, and the
                    // no-follow open below is what refuses a link left there —
                    // no path is consulted to decide either way (B4).
                    Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                    Err(e) => return Err(format!("cannot create '{}': {e}", display(&here))),
                }
                open_child(&dir, name).map_err(|e| not_a_directory(&here, &e))?
            }
            Err(e) => return Err(not_a_directory(&here, &e)),
        };
    }
    Ok(Parent { dir: Dir::from_std_file(dir), path: here })
}

/// Open *name* under *dir* as a directory, refusing a link at the name.
///
/// `cap_std::fs::Dir::open_dir` cannot be used for this: in cap-std 4.0.3 it
/// *follows* a symlink whenever the destination resolves inside the handle, so
/// a link standing beside the policy-approved directory (`allowed/sub ->
/// allowed/other`) would silently redirect every write below it — the policy
/// checked `allowed/sub/…` and the bytes land in `allowed/other/…` (B1). The
/// no-follow open is `cap-primitives`', the same call the `Dir` methods use:
/// `openat(O_NOFOLLOW | O_DIRECTORY)` on Unix, a
/// `FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS` open on
/// Windows. Windows also needs the second half, because a junction opens
/// successfully *as itself*: the handle is then asked what it is, and a
/// reparse point is refused before a single byte goes under it.
fn open_child(dir: &std::fs::File, name: &str) -> std::io::Result<std::fs::File> {
    let child = cap_primitives::fs::open_dir_nofollow(dir, Path::new(name))?;
    #[cfg(windows)]
    if leaf::is_reparse_point(&child)? {
        return Err(std::io::Error::other("it is a symlink or a junction"));
    }
    Ok(child)
}

/// A directory that is about to be made: the default mode, which is what
/// `Dir::create_dir` passes here.
fn dir_options() -> cap_primitives::fs::DirOptions {
    cap_primitives::fs::DirOptions::new()
}

/// Create *name* under *dir*, refusing to land on anything already there.
pub fn create_new(dir: &Dir, name: &str) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    leaf_flags(&mut options);
    #[cfg(windows)]
    delete_access(&mut options);
    dir.open_with(name, &options).map(|f| f.into_std())
}

/// Open *name* under *dir* for writing as it is: no truncation, and never
/// through a link at the name.
pub fn open_existing(dir: &Dir, name: &str) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create(false).truncate(false);
    leaf_flags(&mut options);
    #[cfg(windows)]
    delete_access(&mut options);
    dir.open_with(name, &options).map(|f| f.into_std())
}

/// Open *name* under *dir* for appending: it must already exist, and a link at
/// the name is refused rather than followed.
pub fn open_append(dir: &Dir, name: &str) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.append(true);
    leaf_flags(&mut options);
    dir.open_with(name, &options).map(|f| f.into_std())
}

/// Replace *to* with *from* inside one directory: `renameat`, so the rename
/// cannot leave the directory the handle names.
pub fn rename(dir: &Dir, from: &str, to: &str) -> std::io::Result<()> {
    dir.rename(from, dir, to)
}

/// Remove *name* from *dir* through the handle.
pub fn remove(dir: &Dir, name: &str) {
    let _ = dir.remove_file(name);
}

/// Refuse a leaf that is itself a link.
///
/// Unix refused it in the open (`O_NOFOLLOW`). Windows had to open the
/// reparse point to ask what it is, so it is asked here — the handle was
/// opened without truncation and without write-through, so nothing has been
/// created, emptied or written yet.
pub fn refuse_link(file: &File, rel: &str) -> Result<(), String> {
    #[cfg(windows)]
    {
        match leaf::is_reparse_point(file) {
            Ok(true) => {
                return Err(format!(
                    "refusing '{rel}': it is a symlink or reparse point, not a file to write through."
                ));
            }
            Ok(false) => {}
            Err(e) => return Err(format!("cannot inspect '{rel}' handle attributes: {e}")),
        }
    }
    #[cfg(not(windows))]
    let _ = (file, rel);
    Ok(())
}

/// Throw away a file this call made, and only ever a file this call made.
///
/// Windows marks it for deletion through its own handle (no name, no path);
/// Unix unlinks it through the parent's handle, which names exactly the entry
/// this call created in exactly the directory it was created in.
pub fn discard(dir: &Dir, name: &str, file: &File, rel: &str) {
    #[cfg(windows)]
    {
        if leaf::delete_on_close(file) {
            return;
        }
        eprintln!("Silk: '{rel}' could not be marked for deletion; it was unlinked by name instead.");
    }
    #[cfg(not(windows))]
    let _ = (file, rel);
    remove(dir, name);
}

/// Refuse a handle that is not the entry the sandbox checked.
///
/// The entry is asked about again *through the directory handle*, with a link at
/// the name left un-followed, and on Unix that answer is compared by identity:
/// APFS stores `notes.md` for a write asked for as `Notes.md`, and keeps NFD
/// `Müller` where the request was NFC, so a spelling comparison refuses the very
/// file the sandbox checked (N5). Windows compares `final_path`, which is sound
/// there because `grants::key` folds case.
pub fn verify(parent: &Parent, file: &File, name: &str, rel: &str) -> Result<(), String> {
    if let Some(why) = handle::uncheckable(&format!("'{rel}'")) {
        return Err(why);
    }
    if let Some(why) = changed_entry(parent, file, name, rel) {
        return Err(why);
    }
    let is_file = file.metadata().is_ok_and(|m| m.is_file());
    if is_file && handle::link_count(file).is_some_and(|n| n > 1) {
        return Err(format!(
            "'{rel}' has more than one hard link; its other names may lie outside the sandbox, so it is refused."
        ));
    }
    Ok(())
}

/// Why the open handle is not the entry *name* in *parent*, if it is not.
#[cfg(unix)]
fn changed_entry(parent: &Parent, file: &File, name: &str, rel: &str) -> Option<String> {
    let at_name = match handle::identity_in(&parent.dir, name) {
        Ok(identity) => identity,
        Err(e) => return Some(format!("'{rel}' vanished while it was being opened ({e}); refused.")),
    };
    match handle::identity(file) {
        Some(identity) if identity == at_name => None,
        _ => Some(handle::leads_elsewhere(&format!("'{rel}'"), file)),
    }
}

/// The `final_path` half, for the platform that has no identity check here.
#[cfg(not(unix))]
fn changed_entry(parent: &Parent, file: &File, name: &str, rel: &str) -> Option<String> {
    match handle::final_path(file) {
        Some(real) if !path::same(&real, &parent.path.join(name)) => {
            Some(handle::leads_elsewhere(&format!("'{rel}'"), file))
        }
        _ => None,
    }
}

/// A path for a message: forward slashes, as the model sees them.
fn display(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

fn not_a_directory(here: &Path, e: &std::io::Error) -> String {
    format!(
        "refusing '{}': it is a link or not a directory ({e}); no path component of a write is \
         followed.",
        display(here)
    )
}

/// Ask the handle where it is, on the platforms that can answer.
fn asked_where(dir: &Dir) -> Option<PathBuf> {
    let clone = dir.try_clone().ok()?;
    handle::final_path(&clone.into_std_file())
}

/// This platform's "do not follow a link at the leaf" flag.
fn leaf_flags(options: &mut OpenOptions) {
    #[cfg(unix)]
    {
        use cap_std::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    #[cfg(windows)]
    {
        use cap_std::fs::OpenOptionsExt;
        options.custom_flags(leaf::NOFOLLOW);
    }
    #[cfg(not(any(unix, windows)))]
    let _ = options;
}

/// Ask for `DELETE` beside the write access: marking a handle's file for
/// deletion needs it, and a plain write does not.
#[cfg(windows)]
fn delete_access(options: &mut OpenOptions) {
    use cap_std::fs::OpenOptionsExt;
    options.access_mode(leaf::GENERIC_WRITE | leaf::DELETE);
}

#[cfg(windows)]
mod leaf {
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;

    use windows_sys::Win32::Storage::FileSystem::{
        FileDispositionInfo, FileDispositionInfoEx, GetFileInformationByHandle, SetFileInformationByHandle,
        BY_HANDLE_FILE_INFORMATION, FILE_ATTRIBUTE_REPARSE_POINT, FILE_DISPOSITION_FLAG_DELETE,
        FILE_DISPOSITION_FLAG_POSIX_SEMANTICS, FILE_DISPOSITION_INFO, FILE_DISPOSITION_INFO_EX,
        FILE_FLAG_OPEN_REPARSE_POINT,
    };

    pub use windows_sys::Win32::Foundation::GENERIC_WRITE;
    pub use windows_sys::Win32::Storage::FileSystem::DELETE;

    /// `FILE_FLAG_OPEN_REPARSE_POINT`: open a leaf link as itself, never what
    /// it points at.
    pub const NOFOLLOW: u32 = FILE_FLAG_OPEN_REPARSE_POINT;

    /// Whether the open handle is itself a reparse point (a symlink, or a
    /// junction left at the leaf). Fails closed if the OS query fails.
    pub fn is_reparse_point(file: &File) -> std::io::Result<bool> {
        let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: the handle is live and owned by `file`; `info` is a valid out
        // pointer of exactly the size the call expects.
        let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
        if ok == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0)
    }

    /// Mark *file* to be deleted when its last handle closes, through that
    /// handle: no path is named, so no swapped parent can redirect it.
    pub fn delete_on_close(file: &File) -> bool {
        let h = file.as_raw_handle();
        let ex = FILE_DISPOSITION_INFO_EX {
            Flags: FILE_DISPOSITION_FLAG_DELETE | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS,
        };
        // SAFETY: as above; `ex` is alive for the call and its exact size is
        // passed.
        let ok = unsafe {
            SetFileInformationByHandle(
                h,
                FileDispositionInfoEx,
                std::ptr::from_ref(&ex).cast(),
                std::mem::size_of::<FILE_DISPOSITION_INFO_EX>() as u32,
            )
        };
        if ok != 0 {
            return true;
        }
        // `FileDispositionInfoEx` needs Windows 10 1709; older kernels only
        // know the plain form.
        let plain = FILE_DISPOSITION_INFO { DeleteFile: true };
        // SAFETY: as above.
        let ok = unsafe {
            SetFileInformationByHandle(
                h,
                FileDispositionInfo,
                std::ptr::from_ref(&plain).cast(),
                std::mem::size_of::<FILE_DISPOSITION_INFO>() as u32,
            )
        };
        ok != 0
    }
}
