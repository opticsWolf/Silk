// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The file sandbox (§8.1; Python `file_sandbox.py`).
//!
//! A [`Sandbox`] holds a root and per-path modes on canonical paths; the
//! nearest rule wins. Every file tool goes through [`Sandbox::resolve`],
//! which checks the spelling, resolves the path on disk and looks up its
//! mode, and then through the handle-verified [`Sandbox::open_read`],
//! [`Sandbox::write_atomic`] or [`Sandbox::append`]: those open the path
//! and refuse the handle unless it names the path that was checked, so a
//! link swapped in after the check is caught (see [`crate::handle`]).
//!
//! Unlike Python's, this sandbox has no switch that turns confinement off
//! (D18): there is no way to make one that reaches outside its rules.

use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::grants::{FileGrants, Mode};
use crate::handle;
use crate::locks::PathLocks;
use crate::path;

/// What a resolution is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
    Delete,
}

/// A checked path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved {
    /// Canonical, on disk (or where it will be created).
    pub path: PathBuf,
    pub mode: Mode,
    /// As shown to the model: relative to the root with forward slashes,
    /// `.` for the root, or the full path outside it.
    pub rel: String,
}

/// Size limits and switches.
#[derive(Clone, Debug)]
pub struct Limits {
    pub max_read_bytes: u64,
    pub max_write_bytes: u64,
    pub read_enabled: bool,
    pub write_enabled: bool,
    pub delete_enabled: bool,
    /// Allowed extensions (lowercase, with the dot); `None` allows any.
    pub extensions: Option<Vec<String>>,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_read_bytes: 512 * 1024,
            max_write_bytes: 256 * 1024,
            read_enabled: true,
            write_enabled: true,
            delete_enabled: false,
            extensions: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Sandbox {
    root: PathBuf,
    rules: Vec<(PathBuf, Mode)>,
    /// Silk's own state, refused whatever the rules say: a durable
    /// "always allow `write_file`" record is exactly the thing an agent
    /// must not be able to author (`grants.py`, D34/D35).
    protected: Vec<PathBuf>,
    pub limits: Limits,
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn display(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

/// A path resolved as far as it exists, without refusing a path that does
/// not: the state directory may not have been made yet.
fn resolve_lenient(p: &Path) -> PathBuf {
    let absolute = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    path::canonical(&absolute).unwrap_or_else(|_| path::strip_verbatim(absolute))
}

/// `~/.weave/silk`: `grants.json`, `grants.json.lock`, `suite_pins.json`
/// and `secrets.json` all live here.
fn state_paths() -> Vec<PathBuf> {
    crate::pins::default_dir().map(|dir| resolve_lenient(&dir)).into_iter().collect()
}

impl Sandbox {
    /// A sandbox over *root*, read/write throughout.
    pub fn open(root: &Path) -> Result<Sandbox, String> {
        let root = path::canonical(&std::path::absolute(root).map_err(|e| e.to_string())?)?;
        if !root.is_dir() {
            return Err(format!("sandbox root '{}' is not a directory", root.display()));
        }
        PathLocks::global().register_root(&root);
        Ok(Sandbox {
            rules: vec![(root.clone(), Mode::ReadWrite)],
            root,
            protected: state_paths(),
            limits: Limits::default(),
        })
    }

    /// A sandbox over *root* with exactly the rules of *grants*. Relative
    /// grant paths are taken from the root; an empty grant grants nothing.
    pub fn with_grants(root: &Path, grants: &FileGrants) -> Result<Sandbox, String> {
        let mut sb = Sandbox::open(root)?;
        sb.rules = sb.rules_of(grants);
        sb.limits.write_enabled = sb.rules.iter().any(|(_, m)| m.writable());
        for r in grants.effective_roots() {
            if let Ok(p) = sb.absolute(&r) {
                PathLocks::global().register_root(&p);
            }
        }
        Ok(sb)
    }

    fn absolute(&self, raw: &str) -> Result<PathBuf, String> {
        let p = Path::new(raw.trim());
        path::canonical(&if p.is_absolute() { p.to_path_buf() } else { self.root.join(p) })
    }

    fn rules_of(&self, grants: &FileGrants) -> Vec<(PathBuf, Mode)> {
        grants.entries.iter().filter_map(|e| self.absolute(&e.path).ok().map(|p| (p, e.mode))).collect()
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn rules(&self) -> &[(PathBuf, Mode)] {
        &self.rules
    }

    /// The directories no tool may touch. Always includes Silk's own state
    /// directory; a test can stand a fake one up beside its root.
    pub fn protected(&self) -> &[PathBuf] {
        &self.protected
    }

    /// Also refuse *dir* and everything under it. Used by tests to put
    /// `~/.weave/silk` somewhere they own; the real one is protected
    /// already.
    pub fn with_protected_dir(mut self, dir: PathBuf) -> Self {
        let resolved = resolve_lenient(&dir);
        if !self.protected.iter().any(|p| path::same(p, &resolved)) {
            self.protected.push(resolved);
        }
        self
    }

    /// Whether *canonical* is Silk's own state. No rule, no grant and no
    /// narrowing ever makes this writable (`grants.py`, D34).
    pub fn is_protected(&self, canonical: &Path) -> bool {
        self.protected.iter().any(|p| path::under(canonical, p))
    }

    /// This sandbox narrowed by *grants* (I6): each asked path gets the
    /// lesser of its mode here and the mode asked, a path not covered here
    /// stays uncovered, and an asked block stays a block.
    pub fn narrowed(&self, grants: &FileGrants) -> Sandbox {
        let mut rules: Vec<(PathBuf, Mode)> = self
            .rules_of(grants)
            .into_iter()
            .filter_map(|(p, m)| {
                let mode = self.mode_of(&p).lesser(m);
                (mode != Mode::Blocked || m == Mode::Blocked).then_some((p, mode))
            })
            .collect();
        rules.dedup();
        let mut out = self.clone();
        out.limits.write_enabled = self.limits.write_enabled && rules.iter().any(|(_, m)| m.writable());
        out.rules = rules;
        out
    }

    /// The mode the rules give a canonical path: the nearest rule's, the
    /// lesser between equally near ones, `Blocked` when none covers it.
    /// Silk's own state is `Blocked` however near a rule is.
    pub fn mode_of(&self, canonical: &Path) -> Mode {
        if self.is_protected(canonical) {
            return Mode::Blocked;
        }
        let mut best: Option<(usize, Mode)> = None;
        for (p, m) in &self.rules {
            if !path::under(canonical, p) {
                continue;
            }
            let n = p.components().count();
            best = match best {
                Some((b, bm)) if b > n => Some((b, bm)),
                Some((b, bm)) if b == n => Some((b, bm.lesser(*m))),
                _ => Some((n, *m)),
            };
        }
        best.map_or(Mode::Blocked, |(_, m)| m)
    }

    /// Whether a path found on disk (a listing's entry) may be shown.
    pub fn visible(&self, p: &Path) -> bool {
        path::canonical(p).is_ok_and(|c| self.mode_of(&c).readable())
    }

    /// The path as shown to the model.
    pub fn rel(&self, p: &Path) -> String {
        path::relative(p, &self.root).unwrap_or_else(|| display(p))
    }

    /// Check *raw* for *access*: spelling, disk resolution, rules, switches.
    pub fn resolve(&self, raw: &str, access: Access) -> Result<Resolved, String> {
        let raw = raw.trim();
        let raw = if raw.is_empty() { "." } else { raw };
        path::spelling(raw)?;
        let p = self.absolute(raw)?;
        if self.is_protected(&p) {
            return Err(format!(
                "Path '{}' is Silk's own state (grants, pins, secrets); no tool reads or writes it, whatever is granted.",
                display(&p)
            ));
        }
        let mode = self.mode_of(&p);
        if !mode.readable() {
            return Err(format!(
                "Path '{}' is not covered by any granted permission (blocked or outside the selection).",
                display(&p)
            ));
        }
        match access {
            Access::Read if !self.limits.read_enabled => {
                return Err("Read operations are disabled by sandbox policy.".into())
            }
            Access::Write | Access::Delete if !self.limits.write_enabled => {
                return Err("Write operations are disabled by sandbox policy.".into())
            }
            _ => {}
        }
        if access == Access::Delete && !self.limits.delete_enabled {
            return Err("Delete operations are disabled by sandbox policy.".into());
        }
        if access != Access::Read && !mode.writable() {
            return Err(format!(
                "Path '{}' is read-only under the current sandbox policy (no read+write grant covers it).",
                display(&p)
            ));
        }
        let rel = self.rel(&p);
        Ok(Resolved { path: p, mode, rel })
    }

    /// Refuse an extension outside the allowed list.
    pub fn check_extension(&self, p: &Path) -> Result<(), String> {
        let Some(allowed) = &self.limits.extensions else { return Ok(()) };
        let Some(ext) = p.extension() else { return Ok(()) };
        let ext = format!(".{}", ext.to_string_lossy().to_lowercase());
        if allowed.iter().any(|a| a.to_lowercase() == ext) {
            Ok(())
        } else {
            Err(format!("File extension '{ext}' is not allowed. Allowed: {}", allowed.join(", ")))
        }
    }

    /// Refuse a handle that is not the checked path, or a file with other
    /// names.
    fn verify(&self, file: &File, r: &Resolved) -> Result<(), String> {
        if let Some(real) = handle::final_path(file) {
            if !path::same(&real, &r.path) {
                return Err(format!(
                    "'{}' changed while it was being opened (it now leads to '{}'); refused.",
                    r.rel,
                    display(&real)
                ));
            }
        }
        let is_file = file.metadata().is_ok_and(|m| m.is_file());
        if is_file && handle::link_count(file).is_some_and(|n| n > 1) {
            return Err(format!(
                "'{}' has more than one hard link; its other names may lie outside the sandbox, so it is refused.",
                r.rel
            ));
        }
        Ok(())
    }

    /// Open a checked path for reading.
    pub fn open_read(&self, r: &Resolved) -> Result<File, String> {
        let f = File::open(&r.path).map_err(|e| format!("cannot open '{}': {e}", r.rel))?;
        self.verify(&f, r)?;
        Ok(f)
    }

    /// Read a checked file whole, up to *cap* bytes. Returns the bytes and
    /// whether there were more.
    pub fn read_capped(&self, r: &Resolved, offset: u64, cap: u64) -> Result<(Vec<u8>, bool), String> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = self.open_read(r)?;
        if offset > 0 {
            f.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
        }
        let mut buf = Vec::new();
        (&mut f).take(cap + 1).read_to_end(&mut buf).map_err(|e| format!("cannot read '{}': {e}", r.rel))?;
        let more = buf.len() as u64 > cap;
        buf.truncate(cap as usize);
        Ok((buf, more))
    }

    /// Check that a directory handle is where the path says.
    pub fn verify_dir(&self, r: &Resolved) -> Result<(), String> {
        let d = handle::open_dir(&r.path).map_err(|e| format!("cannot open '{}': {e}", r.rel))?;
        self.verify(&d, r)
    }

    /// Make the parent directories of a checked write target, each checked
    /// for writing as it is made.
    pub fn ensure_parent(&self, r: &Resolved) -> Result<(), String> {
        let Some(parent) = r.path.parent() else { return Ok(()) };
        let mut missing = Vec::new();
        let mut cur = parent.to_path_buf();
        while !cur.exists() {
            missing.push(cur.clone());
            if !cur.pop() {
                break;
            }
        }
        for dir in missing.into_iter().rev() {
            let checked = self.resolve(&dir.to_string_lossy(), Access::Write)?;
            std::fs::create_dir(&checked.path).or_else(|e| {
                if checked.path.is_dir() {
                    Ok(())
                } else {
                    Err(format!("cannot create '{}': {e}", checked.rel))
                }
            })?;
            self.verify_dir(&checked)?;
        }
        Ok(())
    }

    /// Write *bytes* to a checked path atomically: a temp file next to it,
    /// verified, then renamed over it.
    pub fn write_atomic(&self, r: &Resolved, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() as u64 > self.limits.max_write_bytes {
            return Err(format!(
                "Content is {} bytes, over the sandbox's write limit of {} bytes.",
                bytes.len(),
                self.limits.max_write_bytes
            ));
        }
        if r.path.is_dir() {
            return Err(format!("'{}' is a directory.", r.rel));
        }
        self.ensure_parent(r)?;
        let parent = r.path.parent().ok_or_else(|| format!("'{}' has no parent", r.rel))?;
        let name = r.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".{name}.silk-{}-{seq}.tmp", std::process::id()));
        let tmp_checked = Resolved { path: tmp.clone(), mode: r.mode, rel: self.rel(&tmp) };
        let result = (|| {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)
                .map_err(|e| format!("cannot write '{}': {e}", r.rel))?;
            self.verify(&f, &tmp_checked)?;
            f.write_all(bytes).map_err(|e| format!("cannot write '{}': {e}", r.rel))?;
            f.sync_all().ok();
            drop(f);
            std::fs::rename(&tmp, &r.path).map_err(|e| format!("cannot write '{}': {e}", r.rel))
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    /// Open a checked path for writing from the start, creating it.
    ///
    /// Both attempts open the leaf without following a link at its name, the
    /// file is made by this call before anything else touches it
    /// (`create_new`, so an existing file is never created *or* truncated),
    /// and it is emptied only after the handle is verified. A link swapped in
    /// after the check therefore neither creates nor truncates what it
    /// points at, and a failed check only ever discards a file this call
    /// made — through its handle on Windows, never by path.
    pub fn open_write(&self, r: &Resolved) -> Result<File, String> {
        if r.path.is_dir() {
            return Err(format!("'{}' is a directory.", r.rel));
        }
        self.ensure_parent(r)?;
        // A: make the leaf ourselves. `create_new` cannot land on a file that
        // was already there, so nothing pre-existing is touched.
        let (f, created_by_us) = match leaf_create(&r.path) {
            Ok(f) => (f, true),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                // B: it is there already. Open it as it is — still without
                // following a link at the leaf, and without truncating.
                let mut existing = OpenOptions::new();
                existing.write(true).create(false).truncate(false);
                let f = leaf_open(&r.path, &mut existing)
                    .map_err(|e| format!("cannot write '{}': {e}", r.rel))?;
                (f, false)
            }
            Err(e) => return Err(format!("cannot write '{}': {e}", r.rel)),
        };
        // C: a leaf that is itself a link. Unix refuses it in the open
        // (`O_NOFOLLOW`); Windows had to open the reparse point to ask what
        // it is, and it is closed here before anything is written.
        refuse_leaf_link(&f, &r.rel)?;
        // D: the handle must be the path that was checked. A file that was
        // already there is never touched; only one this call made is
        // discarded, and only through its handle.
        if let Err(e) = self.verify(&f, r) {
            if created_by_us {
                discard_created(&f, &r.rel);
            }
            return Err(e);
        }
        // E: only now, with the handle verified, is the file emptied.
        f.set_len(0).map_err(|e| format!("cannot write '{}': {e}", r.rel))?;
        Ok(f)
    }

    /// Open an existing checked path for appending, verifying the opened handle
    /// against the sandbox ceiling (same TOCTOU guard as [`open_write`](Self::open_write),
    /// without the text tools' `max_write_bytes` cap so large download resumes work).
    /// The leaf is opened without following a link at its name, so a link
    /// swapped in after the check cannot take the append outside the grant.
    pub fn open_append(&self, r: &Resolved) -> Result<File, String> {
        if r.path.is_dir() {
            return Err(format!("'{}' is a directory.", r.rel));
        }
        let mut options = OpenOptions::new();
        options.append(true);
        let f = leaf_open(&r.path, &mut options).map_err(|e| format!("cannot open '{}': {e}", r.rel))?;
        refuse_leaf_link(&f, &r.rel)?;
        self.verify(&f, r)?;
        Ok(f)
    }

    /// Whether every rule beneath *dir* grants read/write, so the whole
    /// subtree may be moved or deleted without touching a narrower grant —
    /// and nothing protected lies under it.
    ///
    /// The two clauses are different questions. The rules one is about a
    /// narrower grant inside *dir*: moving `a/` takes `a/secret/` with it,
    /// and at the new name no rule covers it. The protected one is about a
    /// *hole*: `move_file(".weave", "x")` renames the state directory out of
    /// the span its protection is spelled in, and nothing but "Silk's own
    /// state is not under here" can refuse it — the rules say `~` is
    /// read/write, and `x/silk/secrets.json` is covered by that same rule
    /// afterwards. Deleting the ancestor loses it just as finally (C1).
    pub fn subtree_writable(&self, dir: &Path) -> bool {
        self.mode_of(dir).writable()
            // `under` includes equality: a protected *dir* is refused here
            // too, beside the `Blocked` that `mode_of` already gives it.
            && !self.protected.iter().any(|p| path::under(p, dir))
            && self.rules.iter().all(|(p, m)| !path::under(p, dir) || path::same(p, dir) || m.writable())
    }

    /// Whether *dir* or something beneath it is readable (a walk descends
    /// into a blocked directory only to reach a grant inside it).
    ///
    /// Never for a protected directory: a rule naming it (a hand-edited
    /// `grants.json` can add one) would otherwise make a walk descend into
    /// the state directory and list it, and a caller that descends does not
    /// go through [`Sandbox::resolve`] for each entry.
    pub fn reachable(&self, dir: &Path) -> bool {
        !self.is_protected(dir)
            && (self.mode_of(dir).readable()
                || self.rules.iter().any(|(p, m)| m.readable() && path::under(p, dir)))
    }

    /// Append to an existing checked file.
    pub fn append(&self, r: &Resolved, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() as u64 > self.limits.max_write_bytes {
            return Err(format!(
                "Content is {} bytes, over the sandbox's write limit of {} bytes.",
                bytes.len(),
                self.limits.max_write_bytes
            ));
        }
        let mut f = OpenOptions::new()
            .append(true)
            .open(&r.path)
            .map_err(|e| format!("cannot open '{}': {e}", r.rel))?;
        self.verify(&f, r)?;
        f.write_all(bytes).map_err(|e| format!("cannot write '{}': {e}", r.rel))
    }

    /// The policy, for the system prompt.
    pub fn describe_policy(&self) -> String {
        let mut rules: Vec<String> =
            self.rules.iter().map(|(p, m)| format!("{} → {}", display(p), m.as_str())).collect();
        rules.sort();
        let grants = if rules.is_empty() { "(nothing granted)".to_string() } else { rules.join("; ") };
        let onoff = |b: bool| if b { "enabled" } else { "disabled" };
        let state = if self.protected.is_empty() {
            "(no home directory known)".to_string()
        } else {
            self.protected.iter().map(|p| display(p)).collect::<Vec<_>>().join("; ")
        };
        let mut lines = vec![
            format!("Sandbox root: {}", display(&self.root)),
            format!("Granted paths (subtrees inherit; new files included): {grants}"),
            format!("Silk's own state (never readable or writable by tools): {state}"),
            format!("Read: {}", onoff(self.limits.read_enabled)),
            format!("Write: {}", onoff(self.limits.write_enabled)),
            format!("Delete: {}", onoff(self.limits.delete_enabled)),
            format!("Max read size: {} bytes", self.limits.max_read_bytes),
            format!("Max write size: {} bytes", self.limits.max_write_bytes),
        ];
        if let Some(ext) = &self.limits.extensions {
            lines.push(format!("Allowed extensions: {}", ext.join(", ")));
        }
        lines.join("\n")
    }
}

/// Open *path* with *options*, plus this platform's leaf non-follow flag: the
/// leaf is opened as itself, never what a link at its name points at.
fn leaf_open(path: &Path, options: &mut OpenOptions) -> std::io::Result<File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(leaf::NOFOLLOW);
    }
    options.open(path)
}

/// Open *path* to create it ourselves (`create_new`, so an existing file is
/// refused rather than reopened). On Windows the handle also asks for
/// `DELETE`, which is what lets a file this call made be discarded through
/// the handle alone after a failed check.
fn leaf_create(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(windows)]
    leaf::write_and_delete(&mut options);
    leaf_open(path, &mut options)
}

/// Refuse a leaf that is itself a link. Unix already refused it in the open;
/// Windows had to open the reparse point behind `FILE_FLAG_OPEN_REPARSE_POINT`
/// to ask what it is, so it is asked here and closed — never truncated,
/// written or deleted.
fn refuse_leaf_link(f: &File, rel: &str) -> Result<(), String> {
    #[cfg(windows)]
    {
        match leaf::is_reparse_point(f) {
            Ok(true) => {
                return Err(format!(
                    "refusing '{rel}': it is a symlink or reparse point, not a file to write through."
                ));
            }
            Ok(false) => {}
            Err(e) => {
                return Err(format!("cannot inspect '{rel}' handle attributes: {e}"));
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (f, rel);
    }
    Ok(())
}

/// Throw away a file a failed check left behind — and only ever a file this
/// call made.
///
/// Windows marks it for deletion through the open handle, so no path is named
/// and a swapped parent directory cannot point the delete at somebody else's
/// file. Unix has no such handle mark, and unlinking by path after a failed
/// check is exactly the bug this guards against (a swapped parent would name a
/// victim outside the grant), so the empty file this call made is left where
/// it was created. That residue — an empty file outside the grant, never a
/// changed or deleted one — is closed completely by the directory-handle
/// (`openat`/`cap-std`) write path in W4.4.
fn discard_created(f: &File, rel: &str) {
    #[cfg(windows)]
    if !leaf::delete_on_close(f) {
        eprintln!("Silk: '{rel}' was made but could not be marked for deletion; it is left empty.");
    }
    #[cfg(not(windows))]
    {
        let _ = (f, rel);
    }
}

#[cfg(windows)]
mod leaf {
    use std::fs::{File, OpenOptions};
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;

    use windows_sys::Win32::Foundation::GENERIC_WRITE;
    use windows_sys::Win32::Storage::FileSystem::{
        FileDispositionInfo, FileDispositionInfoEx, GetFileInformationByHandle, SetFileInformationByHandle,
        BY_HANDLE_FILE_INFORMATION, DELETE, FILE_ATTRIBUTE_REPARSE_POINT, FILE_DISPOSITION_FLAG_DELETE,
        FILE_DISPOSITION_FLAG_POSIX_SEMANTICS, FILE_DISPOSITION_INFO, FILE_DISPOSITION_INFO_EX,
        FILE_FLAG_OPEN_REPARSE_POINT,
    };

    /// `FILE_FLAG_OPEN_REPARSE_POINT`: open a leaf link as itself, never what
    /// it points at.
    pub const NOFOLLOW: u32 = FILE_FLAG_OPEN_REPARSE_POINT;

    /// Ask for `DELETE` beside `GENERIC_WRITE`: marking a handle's file for
    /// deletion needs it, and plain `write(true)` does not ask for it.
    pub fn write_and_delete(options: &mut OpenOptions) {
        options.access_mode(GENERIC_WRITE | DELETE);
    }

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grants::FileGrant;

    #[test]
    fn modes_and_switches_gate_resolution() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("ro/inner")).unwrap();
        std::fs::create_dir_all(dir.path().join("hidden")).unwrap();
        let g = FileGrants {
            entries: vec![
                FileGrant::new(".", Mode::ReadWrite),
                FileGrant::new("ro", Mode::Read),
                FileGrant::new("hidden", Mode::Blocked),
            ],
            ..Default::default()
        };
        let sb = Sandbox::with_grants(dir.path(), &g).unwrap();
        assert_eq!(sb.resolve("a.txt", Access::Write).unwrap().rel, "a.txt");
        assert_eq!(sb.resolve("", Access::Read).unwrap().rel, ".");
        assert!(sb.resolve("ro/inner/x", Access::Read).is_ok());
        assert!(sb.resolve("ro/inner/x", Access::Write).unwrap_err().contains("read-only"));
        assert!(sb.resolve("hidden/x", Access::Read).unwrap_err().contains("not covered"));
        assert!(sb.resolve("../outside", Access::Read).unwrap_err().contains("not covered"));
        assert!(sb.resolve("a.txt", Access::Delete).unwrap_err().contains("Delete operations"));
        let narrow = sb.narrowed(&FileGrants {
            entries: vec![FileGrant::new("ro", Mode::ReadWrite)],
            ..Default::default()
        });
        assert_eq!(
            narrow.mode_of(&dir.path().canonicalize().map(path::strip_verbatim).unwrap().join("ro")),
            Mode::Read
        );
        assert!(!narrow.limits.write_enabled);
        assert!(narrow.resolve("a.txt", Access::Read).is_err(), "narrowing drops what was not asked for");
    }

    #[test]
    fn atomic_writes_land_and_make_parents() {
        let dir = tempfile::tempdir().unwrap();
        let sb = Sandbox::open(dir.path()).unwrap();
        let r = sb.resolve("deep/er/f.txt", Access::Write).unwrap();
        sb.write_atomic(&r, b"one").unwrap();
        sb.write_atomic(&r, b"two").unwrap();
        sb.append(&r, b"!").unwrap();
        let (bytes, more) =
            sb.read_capped(&sb.resolve("deep/er/f.txt", Access::Read).unwrap(), 1, 2).unwrap();
        assert_eq!((bytes.as_slice(), more), (&b"wo"[..], true));
        let leftovers: Vec<_> = std::fs::read_dir(dir.path().join("deep/er")).unwrap().collect();
        assert_eq!(leftovers.len(), 1, "no temp file is left behind");
    }

    /// A fake `~/.weave/silk` inside a root granted read/write: the grants
    /// file, its lock, the pins and the secrets stay refused, or the agent
    /// could author the "always allow `write_file`" record that is supposed
    /// to be a person's (`grants.py`, D34).
    #[test]
    fn silks_own_state_is_refused_inside_a_granted_parent() {
        let dir = tempfile::tempdir().unwrap();
        let silk = dir.path().join(".weave").join("silk");
        std::fs::create_dir_all(&silk).unwrap();
        std::fs::create_dir_all(dir.path().join("work")).unwrap();
        let state = ["grants.json", "grants.json.lock", "suite_pins.json", "secrets.json"];
        for name in state {
            std::fs::write(silk.join(name), b"{}").unwrap();
        }
        let grants = FileGrants { entries: vec![FileGrant::new(".", Mode::ReadWrite)], ..Default::default() };
        let sb = Sandbox::with_grants(dir.path(), &grants).unwrap().with_protected_dir(silk.clone());

        for name in state {
            let rel = format!(".weave/silk/{name}");
            for access in [Access::Read, Access::Write, Access::Delete] {
                let err = sb.resolve(&rel, access).unwrap_err();
                assert!(err.contains("Silk's own state"), "{rel} {access:?}: {err}");
            }
        }
        let canonical = path::canonical(&silk).unwrap();
        assert_eq!(sb.mode_of(&canonical), Mode::Blocked, "not even a rule covers it");
        assert!(!sb.visible(&silk.join("grants.json")), "nor is it listed");

        // The rest of the root stays usable, and narrowing keeps the guard.
        assert!(sb.resolve("work/a.txt", Access::Write).is_ok());
        let narrow = sb.narrowed(&grants);
        assert!(narrow.resolve(".weave/silk/grants.json", Access::Read).is_err());
        assert!(sb.is_protected(&canonical));
    }

    /// A WASI guest gets whole directories, so a granted parent that holds
    /// the state directory is split rather than handed over with it inside.
    #[test]
    fn silks_state_is_never_preopened_to_a_guest() {
        let dir = tempfile::tempdir().unwrap();
        let silk = dir.path().join(".weave").join("silk");
        std::fs::create_dir_all(&silk).unwrap();
        std::fs::create_dir_all(dir.path().join("work")).unwrap();
        std::fs::write(silk.join("grants.json"), b"{}").unwrap();
        let grants = FileGrants { entries: vec![FileGrant::new(".", Mode::ReadWrite)], ..Default::default() };
        let sb = Sandbox::with_grants(dir.path(), &grants).unwrap().with_protected_dir(silk);
        let guests: Vec<String> = crate::reach::preopens(&sb).into_iter().map(|p| p.guest).collect();
        assert_eq!(guests, vec!["/project/work".to_string()]);
    }
}
