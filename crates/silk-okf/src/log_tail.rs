// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A detached `okf serve` owner's stderr: the file it goes to, its rotation,
//! and the tail a start reads back out of it (N13, P5, Q5).
//!
//! Rotation is owner-safe (R1, Plan 17 AM-1): a start rotates the file only
//! while it holds the advisory lock `<db>.serve.err.lock` ([`RotationLock`])
//! and only once it has found no live owner for the database. A start that sees
//! a live owner, or cannot take the lock at once, leaves the file where it is
//! and appends. And a tail remembers *which* file it reads ([`FileId`]), so a
//! rotation between a start's open and its read cannot point it at a stranger's
//! log (R7, AM-3).
//!
//! A long-lived owner does **not** rotate its own log while it runs: nothing in
//! Silk can move the file under the handle it writes to without carrying that
//! owner's next lines away with it. `serve.err.log` therefore grows past
//! [`MAX_STDERR_BYTES`] for as long as one owner lives, and is rotated by the
//! first start that finds the database idle. Rotating during an owner's
//! lifetime would have to be okfgraph's own (`okf serve` reopening its stderr).

use std::path::{Path, PathBuf};

use crate::discovery::LockedRefusal;

/// How many stderr lines are kept for a failure report.
pub(crate) const TAIL_LINES: usize = 50;

/// The file a detached owner's stderr goes to, beside its record:
/// `<db>.serve.err.log`.
///
/// A file rather than a pipe, because the owner outlives Silk on purpose (E2)
/// and a pipe would not: its read end closes with Silk, and the owner's next
/// write to it fails (N13). Each start **appends** to it ([`open_stderr`]), so
/// the file is every owner this database has had, in order — the manager reads
/// only the bytes its own start wrote, while it waits for that owner's record,
/// and nothing Silk reads it afterwards. It has to append: a start can be
/// refused by the owner that is running, which is writing this very file, and
/// truncating it there would erase the log of the daemon that still holds the
/// lock (P5). `--log-file` is where a person makes a log durable.
pub(crate) fn stderr_path(db: &Path) -> PathBuf {
    let mut name = db.as_os_str().to_owned();
    name.push(".serve.err.log");
    PathBuf::from(name)
}

/// The advisory lock a start holds while it decides whether to rotate
/// `<db>.serve.err.log`: `<db>.serve.err.lock`.
///
/// Never deleted: removing a lock file another process has open (or is about
/// to open) would let two starts each hold "the" lock.
pub(crate) fn rotation_lock_path(db: &Path) -> PathBuf {
    let mut name = db.as_os_str().to_owned();
    name.push(".serve.err.lock");
    PathBuf::from(name)
}

/// Soft cap on `<db>.serve.err.log` before a start that finds the database idle
/// rotates it to `<db>.serve.err.log.1` (Q5).
///
/// Rotation is a rename, and a rename does not stop an owner that holds the
/// file open. On Unix its descriptor follows the inode; on Windows the rename
/// **succeeds** too, because `std::fs::File` opens with `FILE_SHARE_DELETE`.
/// Either way a running owner keeps writing into what is now `.1`, and its
/// lines leave `serve.err.log`. That is why [`rotate_if_due`] runs only under
/// [`RotationLock`] and only after the start has found no live owner (R1).
pub(crate) const MAX_STDERR_BYTES: u64 = 4 * 1024 * 1024;

/// Where a rotated stderr file goes: `<file>.1`, one generation kept.
pub(crate) fn rotated_path(file: &Path) -> PathBuf {
    let mut rotated = file.as_os_str().to_owned();
    rotated.push(".1");
    PathBuf::from(rotated)
}

/// Rotate *file* to `<file>.1` when it has reached [`MAX_STDERR_BYTES`]; say
/// whether it did.
///
/// `_held` is the proof the caller holds [`RotationLock`]: the caller must also
/// have found no live owner for the database while holding it (R1). Nothing
/// is truncated; a failed rename leaves the file to be appended to.
pub(crate) fn rotate_if_due(file: &Path, _held: &RotationLock) -> bool {
    match std::fs::metadata(file) {
        Ok(meta) if meta.len() >= MAX_STDERR_BYTES => std::fs::rename(file, rotated_path(file)).is_ok(),
        _ => false,
    }
}

/// An exclusive advisory lock on `<db>.serve.err.lock`, taken without waiting
/// and released when dropped (or when the process dies, so a crashed start
/// leaves no stale lock behind).
///
/// `std::fs::File::try_lock` would do this, but it arrived in Rust 1.89 and the
/// workspace's MSRV is 1.88: `LockFileEx` on Windows, `flock` elsewhere.
pub(crate) struct RotationLock {
    /// Owned only so the lock lives exactly as long as this guard.
    #[cfg_attr(not(any(windows, unix)), allow(dead_code))]
    file: std::fs::File,
}

impl RotationLock {
    /// The lock, or `None` when another start holds it (or it cannot be
    /// opened): a start that does not get it at once skips rotation.
    pub(crate) fn try_acquire(path: &Path) -> Option<RotationLock> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .ok()?;
        try_lock_exclusive(&file).then_some(RotationLock { file })
    }
}

#[cfg(windows)]
fn try_lock_exclusive(file: &std::fs::File) -> bool {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::Storage::FileSystem::{
        LockFileEx, LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY,
    };
    use windows_sys::Win32::System::IO::OVERLAPPED;

    // SAFETY: an all-zero `OVERLAPPED` is a valid value for a synchronous call.
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    // SAFETY: `file` owns a live handle for the duration of the call, and
    // `overlapped` is a valid `OVERLAPPED` the call may write.
    let locked = unsafe {
        LockFileEx(
            file.as_raw_handle() as HANDLE,
            LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
            0,
            u32::MAX,
            u32::MAX,
            &mut overlapped,
        )
    };
    locked != 0
}

#[cfg(unix)]
fn try_lock_exclusive(file: &std::fs::File) -> bool {
    use std::os::unix::io::AsRawFd;
    loop {
        // SAFETY: `file` keeps the descriptor open for the duration of the call.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            return true;
        }
        // `EINTR` is not an answer; `EWOULDBLOCK` (held elsewhere) and every
        // other failure are "not ours": skip rotation.
        if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            return false;
        }
    }
}

/// No advisory lock on this platform: never rotate.
#[cfg(not(any(windows, unix)))]
fn try_lock_exclusive(_file: &std::fs::File) -> bool {
    false
}

#[cfg(windows)]
impl Drop for RotationLock {
    fn drop(&mut self) {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::HANDLE;
        use windows_sys::Win32::Storage::FileSystem::UnlockFileEx;
        use windows_sys::Win32::System::IO::OVERLAPPED;

        // SAFETY: as in `try_lock_exclusive`. Closing the handle would release
        // the lock anyway; this releases it before the handle goes.
        let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
        // SAFETY: `self.file` still owns the handle the lock was taken on.
        unsafe {
            UnlockFileEx(self.file.as_raw_handle() as HANDLE, 0, u32::MAX, u32::MAX, &mut overlapped);
        }
    }
}

#[cfg(unix)]
impl Drop for RotationLock {
    fn drop(&mut self) {
        use std::os::unix::io::AsRawFd;
        // SAFETY: `self.file` still owns the descriptor.
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

/// Which file an open handle refers to, independent of its name: `(dev, ino)`
/// on Unix, `(volume serial, file id)` on Windows, with the file id wide enough
/// for a volume whose ids are not 64 bits (R7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FileId(u64, u128);

#[cfg(unix)]
pub(crate) fn file_id(file: &std::fs::File) -> Option<FileId> {
    use std::os::unix::fs::MetadataExt;
    let meta = file.metadata().ok()?;
    Some(FileId(meta.dev(), u128::from(meta.ino())))
}

#[cfg(windows)]
pub(crate) fn file_id(file: &std::fs::File) -> Option<FileId> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::Storage::FileSystem::{
        FileIdInfo, GetFileInformationByHandle, GetFileInformationByHandleEx, BY_HANDLE_FILE_INFORMATION,
        FILE_ID_INFO,
    };

    // `FileIdInfo` first: it is the only call that answers with the whole file
    // id, 128 bits of it next to a 64-bit volume serial. ReFS and Dev Drive
    // volumes issue ids that do not fit the older call's 32-bit index, so a
    // tail that identified itself by `nFileIndexHigh/Low` there could take
    // another file for its own (R7).
    let mut info = FILE_ID_INFO::default();
    // SAFETY: `file` owns a live handle for the duration of the call, and
    // `info` is a valid out-parameter of exactly the size passed.
    let asked = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle() as HANDLE,
            FileIdInfo,
            std::ptr::from_mut(&mut info).cast(),
            std::mem::size_of::<FILE_ID_INFO>() as u32,
        )
    };
    if asked != 0 {
        // The 16 bytes are compared as one number, which is all a `FileId` is
        // for: which handle refers to which file.
        return Some(FileId(info.VolumeSerialNumber, u128::from_le_bytes(info.FileId.Identifier)));
    }

    // A filesystem that does not answer `FileIdInfo` at all (FAT, and anything
    // else without 128-bit ids) still answers the older call, where the 64-bit
    // index is unique because there is nothing wider to confuse it with.
    // SAFETY: as above, for the older call's own out-parameter.
    let mut older: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: `file` owns a live handle, and `older` is a valid out-parameter.
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle() as HANDLE, &mut older) };
    (ok != 0).then(|| {
        let index = (u64::from(older.nFileIndexHigh) << 32) | u64::from(older.nFileIndexLow);
        FileId(u64::from(older.dwVolumeSerialNumber), u128::from(index))
    })
}

#[cfg(not(any(windows, unix)))]
pub(crate) fn file_id(_file: &std::fs::File) -> Option<FileId> {
    None
}

/// Open the stderr file for the child that is about to write it, and say where
/// its own bytes will begin.
///
/// Append mode, never truncation (P5): `File::create` truncated
/// `<db>.serve.err.log` under a *running* owner whenever a second start found
/// the lock taken and was refused, and that owner then kept writing at its old
/// offset — its log replaced by a hole, and its next refusal line written at
/// offset 0, outside the tail the manager reads. Appending leaves every byte
/// where it was, and the offset returned here is where this start's lines begin,
/// which is what [`Tail`] reads, so a refusal is still this start's answer.
///
/// It never rotates: that is [`rotate_if_due`]'s, under [`RotationLock`] and
/// only when no live owner holds the database (R1).
pub(crate) fn open_stderr(file: &Path) -> std::io::Result<(std::fs::File, u64)> {
    let opened = std::fs::OpenOptions::new().create(true).append(true).open(file)?;
    let start = opened.metadata()?.len();
    Ok((opened, start))
}

/// The last [`TAIL_LINES`] lines a child wrote to its stderr file.
#[derive(Clone, Default)]
pub(crate) struct Tail {
    file: Option<PathBuf>,
    /// The byte the start this tail belongs to began writing at: everything
    /// before it is an earlier owner's (P5).
    from: u64,
    /// The identity of the file `from` indexes into, when it was known at
    /// open time (R7): a file of another identity under the same name is not
    /// this tail's, whatever its length.
    id: Option<FileId>,
}

impl Tail {
    /// The tail of *file* from *from* on, read on demand: the owner writes it,
    /// Silk looks. Whatever file holds that name when it is read.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn at(file: impl Into<PathBuf>, from: u64) -> Tail {
        Tail { file: Some(file.into()), from, id: None }
    }

    /// The tail of the file *opened* refers to, named *file*, from *from* on.
    ///
    /// The file's identity is taken from the handle the child writes to, so a
    /// rotation between that open and a read cannot make the read index `from`
    /// into a different file: the read finds this start's file under its own
    /// name or as `<file>.1`, and otherwise reads nothing (R7, AM-3).
    pub(crate) fn of(file: impl Into<PathBuf>, from: u64, opened: &std::fs::File) -> Tail {
        Tail { file: Some(file.into()), from, id: file_id(opened) }
    }

    /// This tail's file, opened for reading: under its name, or — when it has
    /// been rotated aside since this start opened it — as `<file>.1`.
    fn open(&self) -> Option<std::fs::File> {
        let path = self.file.as_ref()?;
        let Some(id) = self.id else {
            return std::fs::File::open(path).ok();
        };
        [path.clone(), rotated_path(path)].into_iter().find_map(|candidate| {
            let file = std::fs::File::open(candidate).ok()?;
            (file_id(&file) == Some(id)).then_some(file)
        })
    }

    /// The tail as text, `None` when the child has said nothing.
    pub(crate) fn read(&self) -> Option<String> {
        use std::io::{Read, Seek, SeekFrom};
        // The tail is at the end of a file the owner may have been writing for
        // hours — and this start's half of it may sit behind an earlier owner's
        // — so only this start's bytes, and only the end of those, are read.
        const KEEP: u64 = 64 * 1024;
        let mut file = self.open()?;
        let length = file.metadata().ok()?.len();
        let from = self.from.min(length);
        let begin = from.max(length.saturating_sub(KEEP));
        file.seek(SeekFrom::Start(begin)).ok()?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).ok()?;
        // Whole lines only: when this start itself wrote more than KEEP bytes
        // (`begin > from`), the window may start mid-line, so drop the partial
        // first line unless the byte before `begin` is `\n`. When `begin ==
        // from`, `begin` is the exact offset this start began writing at — an
        // earlier owner ending mid-line before `from` must never drop this
        // start's own first line (Q5).
        let mut cut = false;
        if begin > from {
            let mut last = [0u8; 1];
            let read = file.seek(SeekFrom::Start(begin - 1)).and_then(|_| file.read_exact(&mut last));
            cut = read.map_or(true, |()| last[0] != b'\n');
        }
        let end = bytes.iter().rposition(|byte| *byte == b'\n')? + 1;
        let text = String::from_utf8_lossy(&bytes[..end]);
        let mut lines: Vec<&str> = text.lines().collect();
        if cut {
            // The first of them starts in the middle of an earlier one.
            lines.remove(0);
        }
        let kept = lines.len().saturating_sub(TAIL_LINES);
        let tail = lines[kept..].join("\n");
        (!tail.trim().is_empty()).then_some(tail)
    }

    /// The locked refusal in the tail, if `okf serve` printed one.
    pub(crate) fn locked(&self) -> Option<LockedRefusal> {
        let text = self.read()?;
        LockedRefusal::from_stderr(&text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db_in(dir: &Path) -> PathBuf {
        let db = dir.join(".okfgraph").join("okfgraph.db");
        std::fs::create_dir_all(db.parent().unwrap()).unwrap();
        std::fs::write(&db, b"").unwrap();
        db
    }

    /// N13: a detached owner's stderr is a file it owns, not a pipe of Silk's,
    /// and what the start loop decides on is read out of it — whole lines only,
    /// the last ones, and the locked refusal an owner prints before exiting 3.
    #[test]
    fn the_tail_of_a_detached_owners_stderr_is_read_from_its_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("okfgraph.db.serve.err.log");
        let tail = Tail::at(&file, 0);
        assert!(tail.read().is_none(), "an owner that has not spoken has no tail");
        assert!(tail.locked().is_none());

        // A half-written line is not a line: the manager waits for the newline
        // rather than parsing a fragment of a refusal.
        std::fs::write(&file, "{\"kind\":\"locked\",\"db_path\":\"g.db\"").unwrap();
        assert!(tail.read().is_none(), "half a line is not a line");

        let locked = "{\"kind\":\"locked\",\"code\":\"DB_LOCKED\",\"db_path\":\"g.db\",\
                      \"holder_pid\":42,\"holder_url\":\"http://127.0.0.1:9000\"}\n";
        std::fs::write(&file, locked).unwrap();
        let refusal = tail.locked().expect("the refusal is in the file");
        assert_eq!(refusal.url(), Some("http://127.0.0.1:9000"));
        assert!(tail.read().expect("a whole line reads").contains("DB_LOCKED"));

        // Only the last lines are kept, so a long-running owner cannot make the
        // manager read its whole log to find them.
        let mut long = String::new();
        for line in 0..TAIL_LINES + 20 {
            long.push_str(&format!("line {line}\n"));
        }
        std::fs::write(&file, &long).unwrap();
        let read = tail.read().expect("the last lines are read");
        assert!(!read.contains("line 0"), "the head is not the tail: {read}");
        assert!(read.ends_with(&format!("line {}", TAIL_LINES + 19)), "{read}");
        assert_eq!(read.lines().count(), TAIL_LINES);
    }

    /// P5: a start that is refused must not wipe the log of the owner that
    /// refused it. The stderr file is opened for appending, so a second attempt
    /// writes after everything the running owner has already said, and what the
    /// manager reads for *its* answer begins where that attempt began writing —
    /// not at the top of a file it just emptied.
    #[test]
    fn a_refused_second_start_appends_to_the_running_owners_log() {
        use std::io::Write;

        let dir = tempfile::TempDir::new().unwrap();
        let db = db_in(dir.path());
        let file = stderr_path(&db);
        // The owner that is running now, with more behind it than the tail Silk
        // reads: the offset is what decides, not the file's length.
        let mut owner = String::new();
        for line in 0..200 {
            owner.push_str(&format!("line {line} {}\n", "x".repeat(512)));
        }
        std::fs::write(&file, &owner).unwrap();
        assert!(owner.len() as u64 > 64 * 1024, "the owner's log is longer than the tail");

        // What a second start for the same database does with that file.
        let (mut log, from) = open_stderr(&file).expect("the stderr file opens");
        assert_eq!(from, owner.len() as u64, "the second start begins after the owner's bytes");
        let refusal = "{\"kind\":\"locked\",\"code\":\"DB_LOCKED\",\"db_path\":\"g.db\",\
                       \"holder_pid\":42,\"holder_url\":\"http://127.0.0.1:9000\"}\n";
        log.write_all(refusal.as_bytes()).unwrap();
        drop(log);
        let whole = std::fs::read_to_string(&file).unwrap();
        assert!(whole.starts_with(&owner), "the running owner's log is untouched");
        assert!(whole.ends_with(refusal), "the refusal is appended, not written over");

        // And the handshake reads this start's own words, and only them.
        let tail = Tail::at(&file, from);
        assert_eq!(tail.read().unwrap(), refusal.trim_end(), "only this start's line");
        let refusal = tail.locked().expect("the refusal is in the file");
        assert_eq!(refusal.url(), Some("http://127.0.0.1:9000"));
    }

    /// Q5: when an earlier owner's log ends mid-line without a trailing newline,
    /// this start's first line begins at `from` and must not be dropped as cut.
    #[test]
    fn a_refusal_after_an_earlier_owners_mid_line_is_not_dropped() {
        use std::io::Write;

        let dir = tempfile::TempDir::new().unwrap();
        let db = db_in(dir.path());
        let file = stderr_path(&db);
        std::fs::write(&file, "owner said something without a newline").unwrap();

        let (mut log, from) = open_stderr(&file).expect("the stderr file opens");
        let refusal = "{\"kind\":\"locked\",\"code\":\"DB_LOCKED\",\"db_path\":\"g.db\",\
                       \"holder_pid\":42,\"holder_url\":\"http://127.0.0.1:9000\"}\n";
        log.write_all(refusal.as_bytes()).unwrap();
        drop(log);

        let tail = Tail::at(&file, from);
        assert_eq!(tail.read().unwrap(), refusal.trim_end());
        let locked = tail.locked().expect("DB_LOCKED refusal must survive mid-line predecessor");
        assert_eq!(locked.url(), Some("http://127.0.0.1:9000"));
    }

    /// R7: the tail belongs to the file this start opened, not to whatever
    /// file holds its name when the tail is read. If `<db>.serve.err.log` is
    /// rotated aside between the open and the read, and a later start's file
    /// takes the name, `from` is an offset into the rotated file: the tail
    /// reads it there, rather than indexing `from` into a stranger's log.
    #[test]
    fn a_tail_follows_its_own_file_across_a_rotation() {
        use std::io::Write;

        let dir = tempfile::TempDir::new().unwrap();
        let db = db_in(dir.path());
        let file = stderr_path(&db);
        std::fs::write(&file, "an earlier owner's line\n").unwrap();

        let (mut log, from) = open_stderr(&file).expect("the stderr file opens");
        let tail = Tail::of(&file, from, &log);
        log.write_all(b"this start's first line\n").unwrap();

        // Rotated aside under the open handle, and a later start's file takes
        // the name -- longer than `from`, so a path-based read would index
        // into it and come back with somebody else's words.
        std::fs::rename(&file, rotated_path(&file)).unwrap();
        let mut later = String::new();
        for line in 0..20 {
            later.push_str(&format!("a later owner's line {line}\n"));
        }
        std::fs::write(&file, &later).unwrap();

        // The owner keeps writing through its handle, into the rotated file.
        let refusal = "{\"kind\":\"locked\",\"code\":\"DB_LOCKED\",\"db_path\":\"g.db\",\
                       \"holder_pid\":42,\"holder_url\":\"http://127.0.0.1:9000\"}\n";
        log.write_all(refusal.as_bytes()).unwrap();

        let read = tail.read().expect("this start's bytes are still read");
        assert_eq!(read, format!("this start's first line\n{}", refusal.trim_end()));
        assert!(!read.contains("later owner"), "never a stranger's log: {read}");
        let locked = tail.locked().expect("the refusal is found across the rotation");
        assert_eq!(locked.url(), Some("http://127.0.0.1:9000"));
    }

    /// R7: the identity a tail records is the file's own, not its name's. Two
    /// handles to one file agree, two files do not, and a file rotated aside
    /// keeps the identity it had. On Windows this is `FileIdInfo`'s 128-bit
    /// answer where the filesystem has one, which is what makes the id unique
    /// on ReFS and Dev Drive volumes — the older call's 32-bit index is not.
    #[test]
    fn a_file_is_identified_by_its_handle_not_its_name() {
        let dir = tempfile::TempDir::new().unwrap();
        let one = dir.path().join("one.log");
        let two = dir.path().join("two.log");
        std::fs::write(&one, b"one\n").unwrap();
        std::fs::write(&two, b"two\n").unwrap();

        let handle = std::fs::OpenOptions::new().append(true).open(&one).unwrap();
        let same = std::fs::OpenOptions::new().append(true).open(&one).unwrap();
        let other = std::fs::OpenOptions::new().append(true).open(&two).unwrap();
        let id = file_id(&handle).expect("an open file has an identity");
        assert_eq!(file_id(&same), Some(id), "two handles to one file agree");
        assert_ne!(file_id(&other), Some(id), "two files are not one file");

        // A rotation renames the file; the handle still names the same one.
        std::fs::rename(&one, rotated_path(&one)).unwrap();
        assert_eq!(file_id(&handle), Some(id), "a rotation does not change identity");
        assert!(Tail::of(&one, 0, &handle).open().is_some(), "the tail follows it");
    }
}
