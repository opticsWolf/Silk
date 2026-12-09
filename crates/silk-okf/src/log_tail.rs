// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A detached `okf serve` owner's stderr: the file it goes to, its rotation,
//! and the tail a start reads back out of it (N13, P5, Q5).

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

/// Soft cap on `<db>.serve.err.log` before a fresh start rotates it to
/// `<db>.serve.err.log.1` via rename (Q5). Rename never truncates an open file
/// descriptor on Unix, and on Windows fails harmlessly if a running owner still
/// holds the handle open.
const MAX_STDERR_BYTES: u64 = 4 * 1024 * 1024;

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
pub(crate) fn open_stderr(file: &Path) -> std::io::Result<(std::fs::File, u64)> {
    if let Ok(meta) = std::fs::metadata(file) {
        if meta.len() >= MAX_STDERR_BYTES {
            let mut rotated = file.as_os_str().to_owned();
            rotated.push(".1");
            let _ = std::fs::rename(file, PathBuf::from(rotated));
        }
    }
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
}

impl Tail {
    /// The tail of *file* from *from* on, read on demand: the owner writes it,
    /// Silk looks.
    pub(crate) fn at(file: impl Into<PathBuf>, from: u64) -> Tail {
        Tail { file: Some(file.into()), from }
    }

    /// The tail as text, `None` when the child has said nothing.
    pub(crate) fn read(&self) -> Option<String> {
        use std::io::{Read, Seek, SeekFrom};
        // The tail is at the end of a file the owner may have been writing for
        // hours — and this start's half of it may sit behind an earlier owner's
        // — so only this start's bytes, and only the end of those, are read.
        const KEEP: u64 = 64 * 1024;
        let mut file = std::fs::File::open(self.file.as_ref()?).ok()?;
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
}
