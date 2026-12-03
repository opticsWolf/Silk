// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Durable standing grants in `~/.weave/silk/grants.json` (D10, D34, D35,
//! D77; Python `grants.py`).
//!
//! The file is Python Silk's, byte for byte: `{"version": 1, "grants":
//! [{tool_name, project, granted_at, granted_by, note}]}`, pretty-printed
//! with two spaces, rows sorted by `(project, tool_name)`. Two Silks, one
//! file: a grant made in Python is a grant in Rust, and the other way
//! round.
//!
//! Six rules keep that honest, each from a way this file gets hurt:
//!
//! 1. **One spelling per project.** [`project_key`] is `str(Path(p)
//!    .resolve())`: absolute, resolved on disk as far as it goes (a leaf that
//!    does not exist yet is appended to its resolved parent), verbatim
//!    prefixes stripped (Windows writes `\\?\C:\…`, Python does not), and a
//!    path that no longer exists keeps the spelling it had. Consent given in
//!    a scratch project must not leak into a sensitive one. Revocation still
//!    works for a deleted directory: recall is matched by the stored string
//!    too. The map is indexed by that key folded the way the platform folds
//!    paths (case on Windows), so one directory is one entry however a caller
//!    spells it.
//! 2. **A cache that notices other writers.** Every read stats the file
//!    (`mtime` + `len`) and reloads when either moved, so a grant revoked
//!    in the UI -- or by another process -- stops covering a call at once.
//!    A stamp is remembered only when the read *worked*: caching a failed
//!    one would keep its empty answer long after the file came back. And a
//!    stamp younger than [`SETTLE`] is not believed, because a file system's
//!    clock is coarser than its writes: a same-length edit in the same tick
//!    would otherwise go unseen, and a revoked grant would still cover.
//! 3. **Multi-process writes.** Writes take an advisory exclusive lock on
//!    `grants.json.lock` (`LockFileEx` / `flock`; not `File::lock`, which
//!    needs Rust 1.89 and this workspace is 1.88), retrying `EINTR`, re-read
//!    inside it, then write a same-directory temp file and rename it over the
//!    original. Two Agents granting at once lose neither grant.
//! 4. **A newer format is never downgraded.** `version > 1` reads as empty
//!    and refuses to write; a `version` that is not an integer, or `grants`
//!    that is not a list, is a schema we cannot read at all. A file we cannot
//!    read is copied to `grants.json.corrupt.<unix_secs>-<seq>` — but only
//!    when a write is actually about to replace it — so data a person cannot
//!    see is never silently destroyed.
//! 5. **Failures ask.** A missing, corrupt or unreadable store grants
//!    nothing: allow-only means every failure path leads to more prompting,
//!    never less.
//! 6. **The agent cannot author its own gate.** [`crate::Sandbox`] refuses
//!    this file, its lock, the pins and the secrets whatever the grants say.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use silk_core::toolbox::{newest_first, now_seconds, Grant, GrantStore, StandingGrantBackend};

use crate::path;

pub const FORMAT_VERSION: u32 = 1;
pub const GRANT_FILE: &str = "grants.json";
/// The file the advisory write lock is taken on, next to the store.
pub const LOCK_FILE: &str = "grants.json.lock";
/// Rename attempts when another process holds the target open for a moment.
const RENAME_ATTEMPTS: usize = 4;
const RENAME_BACKOFF: Duration = Duration::from_millis(15);
/// How long a write must be old before its `(mtime, len)` may be trusted.
///
/// A file system's timestamp is coarser than its writes (FAT keeps whole
/// seconds), so an edit that lands in the same tick and keeps the length
/// leaves the pair unchanged — and so does the state Python's
/// `write_text` leaves between the truncate and the write. Until a stamp is
/// this old, every lookup reads the file again: a few milliseconds of one
/// small file after a grant, against a cache that can answer from bytes that
/// no longer exist.
const SETTLE: Duration = Duration::from_secs(2);

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// The lookup key for a project root: `str(Path(root).resolve())`, as
/// Python spells it.
///
/// `None`, or an empty path, is the empty key -- a key of its own, because
/// there is no such thing as a grant that applies everywhere. Everything
/// else is made absolute and resolved on disk as far as it goes, and a root
/// that no longer exists (a deleted scratch directory) keeps the spelling it
/// was given, after the same verbatim-prefix strip, so its grant can still
/// be listed and revoked.
///
/// `std::fs::canonicalize` alone is not `resolve()`: it refuses a leaf that
/// is not there yet, which is every project a caller is about to create, and
/// the raw spelling it leaves comes back spelled through whatever junction
/// the caller used. One directory would then have two keys, and consent
/// given under one spelling would not cover the other. [`path::canonical`]
/// resolves the existing ancestors and appends the rest.
pub fn project_key(root: Option<&Path>) -> String {
    let Some(root) = root else { return String::new() };
    if root.as_os_str().is_empty() {
        return String::new();
    }
    let absolute = std::path::absolute(root).unwrap_or_else(|_| root.to_path_buf());
    match path::canonical(&absolute) {
        Ok(real) => path::strip_verbatim(real).to_string_lossy().into_owned(),
        // A dangling link, or a `..` below a directory that does not exist:
        // the spelling it was given is what a revocation surface must show.
        Err(_) => path::strip_verbatim(absolute).to_string_lossy().into_owned(),
    }
}

/// The key a grants map is indexed by: the project key folded the way the
/// platform's file system folds it, so one directory is one entry however it
/// is spelled. Two directories that differ only in case are two directories
/// on Linux, so the fold is Windows' alone.
///
/// The map is the only thing folded: the [`Grant`] keeps the canonical
/// spelling it was given, which is what lands in `grants.json` for Python to
/// read back unchanged (`grants.py` resolves every component it can, so it
/// only ever writes one case itself).
fn lookup(project: &str) -> String {
    if cfg!(windows) {
        project.to_lowercase()
    } else {
        project.to_string()
    }
}

/// `~/.weave/silk`, where `grants.json` lives.
pub fn default_dir() -> Option<PathBuf> {
    crate::pins::default_dir()
}

/// A [`GrantStore`] over the `grants.json` in *path* -- the directory it
/// lives in (normally [`default_dir`]), or the file itself.
pub fn open_grant_store(path: PathBuf) -> GrantStore {
    if path.file_name().is_some_and(|name| name == GRANT_FILE) {
        return open_grant_store_at(path);
    }
    GrantStore::with_backend(Arc::new(FileGrantStore::in_dir(&path)))
}

/// A [`GrantStore`] over one explicit `grants.json` path.
pub fn open_grant_store_at(file: PathBuf) -> GrantStore {
    GrantStore::with_backend(Arc::new(FileGrantStore::new(file)))
}

/// The document as Python writes it. A struct, not a map, so the keys come
/// out in this order whatever `serde_json`'s map does.
#[derive(Serialize, Deserialize)]
struct Document {
    version: u32,
    grants: Vec<Grant>,
}

/// What `grants.json` turned out to hold.
enum Loaded {
    /// No file at all: nothing is granted.
    Missing,
    /// Unreadable or unparseable: nothing is granted, and the bytes are
    /// kept as a backup before anything replaces them.
    Corrupt(String),
    /// A schema from a newer Silk: read as nothing, never written over.
    Newer(u64),
    Grants(BTreeMap<(String, String), Grant>, u32),
}

fn parse(text: &str, path: &Path) -> Loaded {
    let value: serde_json::Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(e) => return Loaded::Corrupt(e.to_string()),
    };
    let Some(object) = value.as_object() else {
        return Loaded::Corrupt("the top level is not a JSON object".into());
    };
    // A `version` that is not an integer is not version 0. Falling back to 0
    // made a store from a newer Silk readable *and* writable — a downgrade,
    // which is the one thing rule 4 forbids. A schema we cannot read is a
    // file we cannot read.
    let version = match object.get("version") {
        None | Some(serde_json::Value::Null) => 0,
        Some(value) => match value.as_u64() {
            Some(version) => version,
            None => return Loaded::Corrupt(format!("'version' is not an integer ({value})")),
        },
    };
    if version > u64::from(FORMAT_VERSION) {
        return Loaded::Newer(version);
    }
    let mut grants = BTreeMap::new();
    match object.get("grants") {
        None | Some(serde_json::Value::Null) => {}
        Some(serde_json::Value::Array(rows)) => {
            for row in rows {
                match serde_json::from_value::<Grant>(row.clone()) {
                    Ok(grant) => {
                        grants.insert((lookup(&grant.project), grant.tool_name.clone()), grant);
                    }
                    // `grants.py:138`: one bad row does not cost the rest.
                    Err(e) => eprintln!("Silk: skipping an invalid grant in '{}': {e}", path.display()),
                }
            }
        }
        // Neither the list of grants nor an absent key: a shape no Silk
        // writes, so its bytes are kept before anything replaces them, like
        // any other file this build cannot read.
        Some(other) => return Loaded::Corrupt(format!("'grants' is not a list ({other})")),
    }
    Loaded::Grants(grants, version as u32)
}

fn load(path: &Path) -> Loaded {
    match std::fs::read_to_string(path) {
        Ok(text) => parse(&text, path),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Loaded::Missing,
        Err(e) => Loaded::Corrupt(e.to_string()),
    }
}

type Map = BTreeMap<(String, String), Grant>;

#[derive(Debug, Default)]
struct Cache {
    /// `(mtime, len)` of the file the map came from, and only ever set by a
    /// read that *worked*: caching the stamp of a failed one would keep the
    /// empty map it left behind long after the file became readable again.
    stamp: Option<(SystemTime, u64)>,
    grants: Map,
    /// The `version` field the file carried, for diagnostics.
    version: Option<u32>,
    /// The stamp a warning was printed for, so an unreadable store warns once
    /// rather than on every gated call.
    warned: Option<(SystemTime, u64)>,
}

impl Cache {
    /// Forget what was read, keeping what was said about it. Nothing is
    /// cached afterwards, so the next lookup reads the file again.
    fn forget(&mut self) {
        self.stamp = None;
        self.grants.clear();
        self.version = None;
    }

    /// Print *line* unless this exact state of the file was already
    /// reported.
    fn warn_once(&mut self, stamp: (SystemTime, u64), line: impl FnOnce() -> String) {
        if self.warned != Some(stamp) {
            self.warned = Some(stamp);
            eprintln!("{}", line());
        }
    }
}

/// Standing grants in `grants.json`, shared by every run of every process
/// on this machine.
///
/// Reads are total and failure-safe (nothing granted); writes are
/// read-modify-write under an advisory lock, so a grant lost to a race is
/// only ever the *racing* grant -- and losing one costs one prompt.
#[derive(Debug)]
pub struct FileGrantStore {
    path: PathBuf,
    cache: Mutex<Cache>,
}

impl FileGrantStore {
    /// The store at this exact file path.
    pub fn new(path: PathBuf) -> Self {
        FileGrantStore { path, cache: Mutex::default() }
    }

    /// The store in *dir*, i.e. `<dir>/grants.json`.
    pub fn in_dir(dir: &Path) -> Self {
        FileGrantStore::new(dir.join(GRANT_FILE))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The advisory lock file beside the store.
    pub fn lock_path(&self) -> PathBuf {
        self.path.with_file_name(LOCK_FILE)
    }

    /// The `version` the file last read carried, once it has been read.
    pub fn format_version(&self) -> Option<u32> {
        self.refresh().version
    }

    fn cache(&self) -> MutexGuard<'_, Cache> {
        self.cache.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Bring the cache up to date with the file, by `mtime` + `len`, and
    /// hand it back. A file that is gone, unreadable or corrupt is no
    /// grants at all.
    ///
    /// A stamp is trusted only when it is (a) from a read that worked and
    /// (b) older than [`SETTLE`]. The first half is the wedge the empty cache
    /// used to keep: `refresh` saved the stamp *before* reading, so one
    /// failed read -- a virus scanner's hold, Python's `write_text` caught
    /// between truncate and write -- pinned "no grants" to that stamp for as
    /// long as the file kept it. The second half is the other direction: a
    /// same-length edit in the same timestamp tick moves neither half of the
    /// pair, so the cache answered from bytes that no longer existed, and a
    /// revoked grant kept covering calls. Reading a small file again for the
    /// couple of seconds after it was written costs nothing a person would
    /// notice; walking through a revoked gate costs exactly what the gate was
    /// for.
    fn refresh(&self) -> MutexGuard<'_, Cache> {
        let mut cache = self.cache();
        let Ok(meta) = std::fs::metadata(&self.path) else {
            // No file, or none that can be looked at: nothing is granted, and
            // nothing is remembered, so the next lookup reads again.
            cache.forget();
            return cache;
        };
        let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
        let stamp = (mtime, meta.len());
        let settled = SystemTime::now().duration_since(mtime).is_ok_and(|age| age >= SETTLE);
        if settled && cache.stamp == Some(stamp) {
            return cache;
        }
        match load(&self.path) {
            Loaded::Missing => cache.forget(),
            Loaded::Corrupt(why) => {
                cache.forget();
                cache.warn_once(stamp, || {
                    format!(
                        "Silk: grant store '{}' is unreadable ({why}); treating it as empty -- every gated call will ask.",
                        self.path.display()
                    )
                });
            }
            Loaded::Newer(version) => {
                // A schema from a newer Silk grants nothing either, but the
                // read worked: its stamp is safe to keep, and keeping it is
                // what stops a warning per gated call.
                cache.stamp = Some(stamp);
                cache.grants.clear();
                cache.version = None;
                cache.warn_once(stamp, || {
                    format!(
                        "Silk: grant store '{}' holds format version {version}, newer than this Silk's {FORMAT_VERSION}; treating it as empty.",
                        self.path.display()
                    )
                });
            }
            Loaded::Grants(grants, version) => {
                cache.stamp = Some(stamp);
                cache.grants = grants;
                cache.version = Some(version);
                cache.warned = None;
            }
        }
        cache
    }

    /// Read, change, and write under the advisory lock -- or write nothing
    /// when `change` says the file already says what it should.
    fn mutate<F>(&self, change: F) -> Result<bool, String>
    where
        F: FnOnce(&mut Map) -> bool,
    {
        let dir = self
            .path
            .parent()
            .ok_or_else(|| format!("grant store '{}' has no parent directory", self.path.display()))?;
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("cannot make the grant directory '{}': {e}", dir.display()))?;
        let _locked = FileLock::acquire(&self.lock_path())?;
        let (mut grants, corrupt) = match load(&self.path) {
            // A schema from a newer Silk is not ours to rewrite.
            Loaded::Newer(version) => {
                return Err(format!(
                    "the grant store '{}' holds format version {version}, newer than this Silk's {FORMAT_VERSION}; leaving it untouched",
                    self.path.display()
                ))
            }
            Loaded::Corrupt(why) => (Map::new(), Some(why)),
            Loaded::Missing => (Map::new(), None),
            Loaded::Grants(grants, _) => (grants, None),
        };
        if !change(&mut grants) {
            return Ok(false);
        }
        // Unreadable bytes a person may still want are kept first -- but only
        // now that there is something to replace them with. A mutation that
        // changes nothing (a revoke of a grant that is not there) writes
        // nothing, and must not leave a backup of a file it never touched.
        if let Some(why) = corrupt {
            self.backup_corrupt(dir, &why)?;
        }
        self.write(dir, &grants)?;
        let mut cache = self.cache();
        cache.grants = grants;
        cache.version = Some(FORMAT_VERSION);
        cache.stamp =
            std::fs::metadata(&self.path).ok().map(|m| (m.modified().unwrap_or(UNIX_EPOCH), m.len()));
        Ok(true)
    }

    /// Copy bytes we could not parse out of the way before replacing them.
    ///
    /// The name carries the second *and* a counter: two unreadable files in
    /// the same second (a crash and the restart's rewrite) are two things a
    /// person may want, and a timestamp alone has the second copy land on the
    /// first.
    fn backup_corrupt(&self, dir: &Path, why: &str) -> Result<(), String> {
        let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let backup = dir.join(format!("{GRANT_FILE}.corrupt.{secs}-{seq}"));
        eprintln!(
            "Silk: grant store '{}' is unreadable ({why}); copying it to '{}' before rewriting it.",
            self.path.display(),
            backup.display()
        );
        std::fs::copy(&self.path, &backup).map_err(|e| {
            format!("cannot back up '{}' to '{}': {e}", self.path.display(), backup.display())
        })?;
        Ok(())
    }

    /// Serialize and land the file: temp beside it, `sync_all`, rename.
    fn write(&self, dir: &Path, grants: &Map) -> Result<(), String> {
        // Sorted by `(project, tool_name)` on the *stored* spelling, which is
        // the order Python flushes in. The map is keyed by the folded
        // spelling, so its own order is not that order.
        let mut rows: Vec<Grant> = grants.values().cloned().collect();
        rows.sort_by(|a, b| (&a.project, &a.tool_name).cmp(&(&b.project, &b.tool_name)));
        let document = Document { version: FORMAT_VERSION, grants: rows };
        let text = serde_json::to_string_pretty(&document).map_err(|e| e.to_string())?;
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!("{GRANT_FILE}.tmp.{}.{seq}", std::process::id()));
        let landed = (|| -> Result<(), String> {
            let mut options = std::fs::OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let mut file =
                options.open(&tmp).map_err(|e| format!("cannot write '{}': {e}", tmp.display()))?;
            file.write_all(text.as_bytes()).map_err(|e| format!("cannot write '{}': {e}", tmp.display()))?;
            file.sync_all().map_err(|e| format!("cannot write '{}': {e}", tmp.display()))?;
            drop(file);
            rename_with_retry(&tmp, &self.path)
                .map_err(|e| format!("cannot write '{}': {e}", self.path.display()))
        })();
        if landed.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        landed
    }

    /// Remove every grant whose project is *project* (already folded into a
    /// map key); how many went.
    fn drop_project(grants: &mut Map, folded: &str) -> usize {
        let doomed: Vec<(String, String)> = grants.keys().filter(|(p, _)| p == folded).cloned().collect();
        for key in &doomed {
            grants.remove(key);
        }
        doomed.len()
    }
}

fn retryable(e: &std::io::Error) -> bool {
    // A reader or a virus scanner holding the target for a moment:
    // `PermissionDenied`, "sharing violation" (32) and "access denied" (5).
    e.kind() == std::io::ErrorKind::PermissionDenied || matches!(e.raw_os_error(), Some(5) | Some(32))
}

/// Rename over the store, retrying a few times when Windows says another
/// process has the target open right now.
fn rename_with_retry(from: &Path, to: &Path) -> std::io::Result<()> {
    for attempt in 0..RENAME_ATTEMPTS {
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) if attempt + 1 < RENAME_ATTEMPTS && retryable(&e) => std::thread::sleep(RENAME_BACKOFF),
            Err(e) => return Err(e),
        }
    }
    unreachable!("the loop returns on every path")
}

impl StandingGrantBackend for FileGrantStore {
    fn allows(&self, project: &str, tool_name: &str) -> bool {
        if tool_name.is_empty() {
            return false;
        }
        self.refresh().grants.contains_key(&(lookup(project), tool_name.to_string()))
    }

    fn grant(&self, mut grant: Grant) -> Result<Grant, String> {
        if grant.tool_name.is_empty() {
            return Err("a grant needs a tool name".into());
        }
        if grant.granted_at <= 0.0 {
            grant.granted_at = now_seconds();
        }
        let stored = grant.clone();
        let key = (lookup(&grant.project), grant.tool_name.clone());
        self.mutate(move |grants| {
            grants.insert(key, grant);
            true
        })?;
        Ok(stored)
    }

    fn revoke(&self, project: &str, tool_name: &str) -> Result<bool, String> {
        self.mutate(|grants| {
            if grants.remove(&(lookup(project), tool_name.to_string())).is_some() {
                return true;
            }
            // The grant may have been made under the canonical spelling of a
            // directory that has since moved or been deleted.
            if project.is_empty() {
                return false;
            }
            let key = project_key(Some(Path::new(project)));
            let key = lookup(&key);
            key != lookup(project) && grants.remove(&(key, tool_name.to_string())).is_some()
        })
    }

    fn revoke_project(&self, project: &str) -> Result<usize, String> {
        let mut gone = 0;
        self.mutate(|grants| {
            gone = Self::drop_project(grants, &lookup(project));
            if gone == 0 && !project.is_empty() {
                gone = Self::drop_project(grants, &lookup(&project_key(Some(Path::new(project)))));
            }
            gone > 0
        })?;
        Ok(gone)
    }

    fn for_project(&self, project: &str) -> Vec<Grant> {
        let folded = lookup(project);
        self.refresh().grants.iter().filter(|((p, _), _)| *p == folded).map(|(_, g)| g.clone()).collect()
    }

    fn projects(&self) -> Vec<String> {
        self.refresh()
            .grants
            .values()
            .map(|g| g.project.clone())
            .collect::<BTreeSet<String>>()
            .into_iter()
            .collect()
    }

    fn all(&self) -> Vec<Grant> {
        newest_first(self.refresh().grants.values().cloned().collect())
    }
}

// --------------------------------------------------------------- the lock

/// An advisory, exclusive lock on one file, released when dropped.
///
/// `std::fs::File::lock` would do this, but it arrived in Rust 1.89 and the
/// workspace's MSRV is 1.88: `LockFileEx` on Windows, `flock` elsewhere.
struct FileLock {
    /// Owned only so the lock lives exactly as long as this guard.
    #[cfg_attr(not(any(windows, unix)), allow(dead_code))]
    file: std::fs::File,
}

impl FileLock {
    #[cfg(windows)]
    fn acquire(path: &Path) -> Result<FileLock, String> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::HANDLE;
        use windows_sys::Win32::Storage::FileSystem::{LockFileEx, LOCKFILE_EXCLUSIVE_LOCK};
        use windows_sys::Win32::System::IO::OVERLAPPED;

        let file = open_lock_file(path)?;
        let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
        // SAFETY: `file` owns a live handle for the life of the lock, and
        // `overlapped` is a valid, zeroed `OVERLAPPED` the call may write.
        let locked = unsafe {
            LockFileEx(
                file.as_raw_handle() as HANDLE,
                LOCKFILE_EXCLUSIVE_LOCK,
                0,
                u32::MAX,
                u32::MAX,
                &mut overlapped,
            )
        };
        if locked == 0 {
            return Err(format!("cannot lock '{}': {}", path.display(), std::io::Error::last_os_error()));
        }
        Ok(FileLock { file })
    }

    #[cfg(unix)]
    fn acquire(path: &Path) -> Result<FileLock, String> {
        use std::os::unix::io::AsRawFd;
        let file = open_lock_file(path)?;
        loop {
            // SAFETY: `file` keeps the descriptor open for the life of the lock.
            if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } == 0 {
                return Ok(FileLock { file });
            }
            let err = std::io::Error::last_os_error();
            // `flock` is restartable: a signal that arrives while it waits
            // makes it return `EINTR` (`man 2 flock`), which is not a failure
            // to take the lock -- giving up there would let a write go
            // ahead unlocked.
            if err.kind() != std::io::ErrorKind::Interrupted {
                return Err(format!("cannot lock '{}': {err}", path.display()));
            }
        }
    }

    #[cfg(not(any(windows, unix)))]
    fn acquire(path: &Path) -> Result<FileLock, String> {
        Ok(FileLock { file: open_lock_file(path)? })
    }
}

fn open_lock_file(path: &Path) -> Result<std::fs::File, String> {
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|e| format!("cannot open the grant lock '{}': {e}", path.display()))
}

#[cfg(windows)]
impl Drop for FileLock {
    fn drop(&mut self) {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::HANDLE;
        use windows_sys::Win32::Storage::FileSystem::UnlockFileEx;
        use windows_sys::Win32::System::IO::OVERLAPPED;

        let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
        // SAFETY: as in `acquire`; closing the handle would release the
        // lock anyway, this just does it before the handle goes.
        unsafe {
            UnlockFileEx(self.file.as_raw_handle() as HANDLE, 0, u32::MAX, u32::MAX, &mut overlapped);
        }
    }
}

#[cfg(unix)]
impl Drop for FileLock {
    fn drop(&mut self) {
        use std::os::unix::io::AsRawFd;
        // SAFETY: `self.file` still owns the descriptor.
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}
