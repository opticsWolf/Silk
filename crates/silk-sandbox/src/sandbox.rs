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

use std::fs::File;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::dirfd;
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

/// The name a checked write target ends in.
fn leaf_name(r: &Resolved) -> Result<String, String> {
    r.path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .ok_or_else(|| format!("'{}' names no file to write.", r.rel))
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
        if let Some(why) = handle::uncheckable(&format!("'{}'", r.rel)) {
            return Err(why);
        }
        if let Some(why) = changed_under_hand(file, r) {
            return Err(why);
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
        self.write_parent(r).map(|_| ())
    }

    /// The directory a write to *r* lands in, as a handle, with every missing
    /// parent made (A2.3).
    ///
    /// The handle is opened on the deepest granted directory that contains the
    /// target — canonical, and asked where it is — and the rest of the path is
    /// walked one component at a time relative to it. After that first open
    /// nothing here touches a path again: a directory renamed or replaced by a
    /// link mid-write cannot redirect a step, because a step is taken from a
    /// handle, and the walk refuses to follow a link at any component.
    fn write_parent(&self, r: &Resolved) -> Result<dirfd::Parent, String> {
        let parent = r.path.parent().ok_or_else(|| format!("'{}' has no parent", r.rel))?;
        let base = self.write_base(parent, &r.rel)?;
        let rest: Vec<String> = path::relative(parent, &base)
            .filter(|rel| rel != ".")
            .map(|rel| rel.split('/').map(str::to_string).collect())
            .unwrap_or_default();
        dirfd::descend(&base, &rest, |made| self.check_new_dir(made))
    }

    /// Where the write walk starts: the deepest rule (or the sandbox root)
    /// that contains *target* and exists as a directory.
    fn write_base(&self, target: &Path, rel: &str) -> Result<PathBuf, String> {
        let mut anchors: Vec<&PathBuf> =
            self.rules.iter().map(|(p, _)| p).filter(|p| path::under(target, p)).collect();
        if path::under(target, &self.root) && !anchors.iter().any(|p| path::same(p, &self.root)) {
            anchors.push(&self.root);
        }
        anchors.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
        if let Some(anchor) = anchors.into_iter().find(|p| p.is_dir()) {
            return Ok(anchor.clone());
        }
        // No granted directory exists yet (a grant may name a directory that is
        // created later): begin at the deepest existing ancestor. Every
        // component the walk then has to make is checked by `check_new_dir`, so
        // this widens nothing.
        match target.ancestors().find(|p| p.is_dir()) {
            Some(dir) => Ok(dir.to_path_buf()),
            None => Err(format!("cannot write '{rel}': it has no existing ancestor directory")),
        }
    }

    /// Whether a directory the walk had to create may be created: the grant and
    /// the switches decide, exactly as they do for the file itself.
    fn check_new_dir(&self, made: &Path) -> Result<(), String> {
        if self.is_protected(made) {
            return Err(format!(
                "Path '{}' is Silk's own state (grants, pins, secrets); no tool reads or writes it, whatever is granted.",
                display(made)
            ));
        }
        if !self.limits.write_enabled {
            return Err("Write operations are disabled by sandbox policy.".into());
        }
        if !self.mode_of(made).writable() {
            return Err(format!(
                "Path '{}' is read-only under the current sandbox policy (no read+write grant covers it).",
                display(made)
            ));
        }
        Ok(())
    }

    /// Write *bytes* to a checked path atomically: a temp file beside it, in
    /// the same verified directory handle, then renamed over it there.
    ///
    /// Both halves are relative to the handle, so neither the temp file nor the
    /// rename can land outside the grant: a parent directory swapped for a link
    /// between the check and the write is refused by the walk, and one swapped
    /// after the handle is open is not the directory the handle names.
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
        let parent = self.write_parent(r)?;
        let name = leaf_name(r)?;
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = format!(".{name}.silk-{}-{seq}.tmp", std::process::id());
        match self.write_through(&parent, r, &tmp, &name, bytes) {
            Ok(()) => Ok(()),
            Err(e) => {
                // Only ever the name this call made, in the directory it made
                // it in: never a path, never somebody else's file.
                dirfd::remove(&parent.dir, &tmp);
                Err(e)
            }
        }
    }

    fn write_through(
        &self,
        parent: &dirfd::Parent,
        r: &Resolved,
        tmp: &str,
        name: &str,
        bytes: &[u8],
    ) -> Result<(), String> {
        let file =
            dirfd::create_new(&parent.dir, tmp).map_err(|e| format!("cannot write '{}': {e}", r.rel))?;
        dirfd::verify(parent, &file, tmp, &r.rel)?;
        (&file).write_all(bytes).map_err(|e| format!("cannot write '{}': {e}", r.rel))?;
        file.sync_all().ok();
        drop(file);
        dirfd::rename(&parent.dir, tmp, name).map_err(|e| format!("cannot write '{}': {e}", r.rel))
    }

    /// Open a checked path for writing from the start, creating it.
    ///
    /// The leaf is made (or opened) **inside the verified directory handle**:
    /// the file is this call's own creation before anything else can touch it
    /// (`create_new`, so an existing file is never created *or* truncated), a
    /// link at the name is refused by the open itself (and, on Windows, the
    /// reparse point is then discarded through its own handle), and it is
    /// emptied only once the handle is verified to be the entry the sandbox
    /// checked. A failed check therefore neither creates nor truncates
    /// anything outside the grant, and a file this call made is removed through
    /// the directory handle rather than by path.
    pub fn open_write(&self, r: &Resolved) -> Result<File, String> {
        if r.path.is_dir() {
            return Err(format!("'{}' is a directory.", r.rel));
        }
        let parent = self.write_parent(r)?;
        let name = leaf_name(r)?;
        // A: make the leaf ourselves. `create_new` cannot land on a file that
        // was already there, so nothing pre-existing is touched.
        let (file, created) = match dirfd::create_new(&parent.dir, &name) {
            Ok(file) => (file, true),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                // B: it is there already. Open it as it is — still without
                // following a link at the leaf, and without truncating.
                let file = dirfd::open_existing(&parent.dir, &name)
                    .map_err(|e| format!("cannot write '{}': {e}", r.rel))?;
                (file, false)
            }
            Err(e) => return Err(format!("cannot write '{}': {e}", r.rel)),
        };
        // C: the leaf must not be a link, and the handle must be the entry that
        // was checked. Only a file this call made is discarded.
        if let Err(e) =
            dirfd::refuse_link(&file, &r.rel).and_then(|()| dirfd::verify(&parent, &file, &name, &r.rel))
        {
            if created {
                dirfd::discard(&parent.dir, &name, &file, &r.rel);
            }
            return Err(e);
        }
        // D: only now, with the handle verified, is the file emptied.
        file.set_len(0).map_err(|e| format!("cannot write '{}': {e}", r.rel))?;
        Ok(file)
    }

    /// Open an existing checked path for appending, verifying the opened handle
    /// against the sandbox ceiling (same TOCTOU guard as [`open_write`](Self::open_write),
    /// without the text tools' `max_write_bytes` cap so large download resumes work).
    /// The leaf is opened through the verified directory handle and without
    /// following a link at its name, so a link swapped in after the check cannot
    /// take the append outside the grant.
    pub fn open_append(&self, r: &Resolved) -> Result<File, String> {
        if r.path.is_dir() {
            return Err(format!("'{}' is a directory.", r.rel));
        }
        let parent = self.write_parent(r)?;
        let name = leaf_name(r)?;
        let file =
            dirfd::open_append(&parent.dir, &name).map_err(|e| format!("cannot open '{}': {e}", r.rel))?;
        dirfd::refuse_link(&file, &r.rel)?;
        dirfd::verify(&parent, &file, &name, &r.rel)?;
        Ok(file)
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
    ///
    /// The file is opened through [`open_append`](Self::open_append) — the same
    /// verified directory handle and the same leaf-link refusal a write gets —
    /// so nothing is appended until the handle is known to be the entry the
    /// sandbox checked. Opening by path here would follow a leaf link and only
    /// report the escape after the bytes had landed.
    pub fn append(&self, r: &Resolved, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() as u64 > self.limits.max_write_bytes {
            return Err(format!(
                "Content is {} bytes, over the sandbox's write limit of {} bytes.",
                bytes.len(),
                self.limits.max_write_bytes
            ));
        }
        let mut f = self.open_append(r)?;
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

/// Why the open handle is not the entry at the checked path, if it is not.
///
/// Unix asks by identity: the handle's `(st_dev, st_ino)` against a no-follow
/// `lstat` of the path, and then whether any component on the way to it has
/// become a link — identity alone cannot see that, because looking the path up
/// again would follow the swap. No spelling is ever compared, so a name APFS
/// stores in another case or Unicode form than the one asked for is the same
/// file and passes (N5). Windows keeps `final_path`, whose comparison is sound
/// there because `grants::key` folds case.
#[cfg(unix)]
fn changed_under_hand(file: &File, r: &Resolved) -> Option<String> {
    let at_path = match handle::identity_at(&r.path) {
        Ok(identity) => identity,
        Err(e) => return Some(format!("'{}' vanished while it was being opened ({e}); refused.", r.rel)),
    };
    if handle::identity(file) != Some(at_path) {
        return Some(handle::leads_elsewhere(&format!("'{}'", r.rel), file));
    }
    match handle::linked_above(&r.path) {
        Ok(None) => None,
        Ok(Some(link)) => Some(format!(
            "'{}' changed while it was being opened ('{}' is a link now); refused.",
            r.rel,
            display(&link)
        )),
        Err(e) => Some(format!("cannot check '{}': {e}; refused.", r.rel)),
    }
}

/// The `final_path` half, for the platform that has no identity check.
#[cfg(not(unix))]
fn changed_under_hand(file: &File, r: &Resolved) -> Option<String> {
    match handle::final_path(file) {
        Some(real) if !path::same(&real, &r.path) => {
            Some(handle::leads_elsewhere(&format!("'{}'", r.rel), file))
        }
        _ => None,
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
