// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `grants.json` (D10, D34, D35): the file Python and Rust share, the
//! scoping that keeps consent from travelling, the cache that notices other
//! writers, the lock that loses nothing, and the two formats we must not
//! destroy (a corrupt one, a newer one).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use silk_core::toolbox::{now_seconds, Grant, GrantStore, StandingGrantBackend};
use silk_sandbox::grant_store::{open_grant_store, project_key, FileGrantStore, FORMAT_VERSION, GRANT_FILE};
use silk_sandbox::path;

fn grant(tool: &str, project: &str, at: f64) -> Grant {
    Grant {
        tool_name: tool.into(),
        project: project.into(),
        granted_at: at,
        granted_by: "tester".into(),
        note: String::new(),
    }
}

fn at(dir: &Path) -> FileGrantStore {
    FileGrantStore::in_dir(dir)
}

fn raw(dir: &Path) -> String {
    std::fs::read_to_string(dir.join(GRANT_FILE)).unwrap()
}

/// A directory junction at *link* to *target* (no privilege needed).
#[cfg(windows)]
fn junction(link: &Path, target: &Path) {
    let out = std::process::Command::new("cmd")
        .args(["/c", "mklink", "/J"])
        .arg(link)
        .arg(target)
        .output()
        .unwrap();
    assert!(out.status.success(), "mklink /J: {}", String::from_utf8_lossy(&out.stderr));
}

#[cfg(unix)]
fn junction(link: &Path, target: &Path) {
    std::os::unix::fs::symlink(target, link).unwrap();
}

/// The file's `(mtime, len)`, which is all the cache can see.
fn stamp(path: &Path) -> (std::time::SystemTime, u64) {
    let meta = std::fs::metadata(path).unwrap();
    (meta.modified().unwrap(), meta.len())
}

/// Put *bytes* where the store is and make it look untouched: the same
/// length as before, and the `mtime` it had. This is what any writer leaves
/// behind on a file system whose timestamps are coarser than its writes (FAT
/// keeps whole seconds), and how a partial write looks to the next reader:
/// an edit `(mtime, len)` cannot see.
fn replace_unseen(path: &Path, bytes: &[u8], before: (std::time::SystemTime, u64)) {
    assert_eq!(bytes.len(), before.1 as usize, "the replacement keeps the length");
    std::fs::write(path, bytes).unwrap();
    let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_modified(before.0).unwrap();
    assert_eq!(stamp(path), before, "and the stamp it had");
}

// ------------------------------------------- 1. Python ↔ Rust, byte for byte

#[test]
fn the_file_is_pythons_shape_and_order() {
    let dir = tempfile::tempdir().unwrap();
    let store = at(dir.path());
    // Out of order on purpose: the flush sorts by (project, tool_name).
    store.grant(grant("write_file", r"C:\work\b", 200.0)).unwrap();
    store.grant(grant("run_python", r"C:\work\a", 100.5)).unwrap();
    store.grant(grant("write_file", r"C:\work\a", 50.25)).unwrap();

    // Exactly `json.dumps(document, indent=2, ensure_ascii=False)`.
    let expected = r#"{
  "version": 1,
  "grants": [
    {
      "tool_name": "run_python",
      "project": "C:\\work\\a",
      "granted_at": 100.5,
      "granted_by": "tester",
      "note": ""
    },
    {
      "tool_name": "write_file",
      "project": "C:\\work\\a",
      "granted_at": 50.25,
      "granted_by": "tester",
      "note": ""
    },
    {
      "tool_name": "write_file",
      "project": "C:\\work\\b",
      "granted_at": 200.0,
      "granted_by": "tester",
      "note": ""
    }
  ]
}"#;
    assert_eq!(raw(dir.path()), expected);
    assert_eq!(FORMAT_VERSION, 1);
}

#[test]
fn a_python_written_file_reads_the_same_in_rust() {
    let dir = tempfile::tempdir().unwrap();
    // `GrantStore._flush` output, unicode and a whole-second timestamp.
    let python = r#"{
  "version": 1,
  "grants": [
    {
      "tool_name": "edit_file",
      "project": "C:\\Users\\someone\\proj",
      "granted_at": 1767225600.0,
      "granted_by": "user",
      "note": "asked twice"
    },
    {
      "tool_name": "write_file",
      "project": "C:\\Users\\someone\\proj",
      "granted_at": 1767225500.5,
      "granted_by": "",
      "note": "café"
    }
  ]
}"#;
    std::fs::create_dir_all(dir.path()).unwrap();
    std::fs::write(dir.path().join(GRANT_FILE), python).unwrap();

    let store = at(dir.path());
    let read = store.all();
    assert_eq!(read.len(), 2);
    assert_eq!(read[0].tool_name, "edit_file", "newest granted_at first");
    assert_eq!(read[0].granted_at, 1_767_225_600.0);
    assert_eq!(read[0].granted_by, "user");
    assert_eq!(read[0].note, "asked twice");
    assert_eq!(read[1].note, "café", "ensure_ascii=False keeps the bytes");
    assert!(store.allows(r"C:\Users\someone\proj", "write_file"));
    assert!(!store.allows(r"C:\Users\someone\other", "write_file"));

    // A Rust row added to it keeps Python's rows and their fields.
    store.grant(grant("run_python", "C:\\Users\\someone\\proj", 1.0)).unwrap();
    let text = raw(dir.path());
    assert!(text.contains(r#""granted_at": 1767225600.0"#), "{text}");
    assert!(text.contains("café"), "{text}");
    assert_eq!(store.all().len(), 3);
}

#[test]
fn a_row_missing_a_field_is_skipped_not_fatal() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join(GRANT_FILE),
        r#"{"version": 1, "grants": [
            {"tool_name": "good", "project": "p", "granted_at": 1.0},
            {"tool_name": "no_project"},
            5,
            {"project": "p"}
        ]}"#,
    )
    .unwrap();
    let store = at(dir.path());
    assert_eq!(store.all().len(), 1, "one readable row survives three bad ones");
    assert!(store.allows("p", "good"));
    assert_eq!(store.format_version(), Some(1));
}

// --------------------------------------------- Edge Case 1: project spelling

#[test]
fn the_project_key_is_python_resolve_without_a_verbatim_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let canonical = path::strip_verbatim(std::fs::canonicalize(dir.path()).unwrap());
    let key = project_key(Some(dir.path()));
    assert_eq!(key, canonical.to_string_lossy());
    if cfg!(windows) {
        assert!(!key.starts_with(r"\\?\"), "a Windows path is spelled the way Python spells it: {key}");
        assert!(!key.starts_with(r"\\?\UNC"), "{key}");
        // `str(Path(p).resolve())` keeps the drive and the backslashes.
        assert!(key.contains(r":\"), "{key}");
    }

    assert_eq!(project_key(None), "");
    assert_eq!(project_key(Some(Path::new(""))), "");

    // Gone from disk: the spelling it had is what a revocation surface
    // still shows and revokes by.
    let gone = dir.path().join("deleted-scratch");
    assert_eq!(project_key(Some(&gone)), gone.to_string_lossy());

    // A verbatim spelling loses its prefix even when nothing is there. Windows
    // only: elsewhere `\\?\` is not a prefix but four characters of a relative
    // name, which resolves against the working directory as Python's would.
    if cfg!(windows) {
        let verbatim = PathBuf::from(format!(r"\\?\{}", gone.display()));
        assert_eq!(project_key(Some(&verbatim)), gone.to_string_lossy());
    }
}

#[test]
fn a_grant_made_through_the_key_matches_its_project() {
    let dir = tempfile::tempdir().unwrap();
    let project = dir.path().join("proj");
    std::fs::create_dir_all(&project).unwrap();
    let key = project_key(Some(&project));
    let store = at(dir.path());
    store.grant(grant("write_file", &key, 1.0)).unwrap();

    // The same directory spelled differently resolves to the same key.
    let spelled = project.join(".");
    assert_eq!(project_key(Some(&spelled)), key);
    assert!(store.allows(&key, "write_file"));
    assert_eq!(store.for_project(&key).len(), 1);
    assert_eq!(store.projects(), vec![key.clone()]);
    assert!(store.for_project(&project_key(Some(&spelled))).len() == 1);
}

#[test]
fn a_grant_for_a_deleted_project_can_still_be_revoked() {
    let dir = tempfile::tempdir().unwrap();
    let project = dir.path().join("scratch");
    std::fs::create_dir_all(&project).unwrap();
    let key = project_key(Some(&project));
    let store = at(dir.path());
    store.grant(grant("write_file", &key, 1.0)).unwrap();
    store.grant(grant("run_python", &key, 2.0)).unwrap();

    std::fs::remove_dir_all(&project).unwrap();
    assert!(!project.exists());

    // By the exact stored string: what the dock lists, and what
    // `silk.grants.revoke` is handed.
    assert!(store.revoke(&key, "write_file").unwrap());
    assert!(!store.revoke(&key, "write_file").unwrap());
    assert_eq!(store.all().len(), 1);
    assert_eq!(store.revoke_project(&key).unwrap(), 1);
    assert!(store.all().is_empty());
    assert!(store.projects().is_empty());
}

#[test]
fn revoking_by_another_spelling_of_the_same_directory_works() {
    let dir = tempfile::tempdir().unwrap();
    let project = dir.path().join("proj");
    std::fs::create_dir_all(&project).unwrap();
    let key = project_key(Some(&project));
    let store = at(dir.path());
    store.grant(grant("write_file", &key, 1.0)).unwrap();

    // The stale spelling a UI or a remote caller may still hold: the exact
    // string is not in the file, the canonical one is.
    let stale = project.join(".");
    assert_ne!(stale.to_string_lossy(), key);
    assert!(store.revoke(&stale.to_string_lossy(), "write_file").unwrap());
    assert!(store.all().is_empty());

    store.grant(grant("edit_file", &key, 2.0)).unwrap();
    assert_eq!(store.revoke_project(&stale.to_string_lossy()).unwrap(), 1);
    assert!(store.all().is_empty());
}

#[test]
fn a_project_that_does_not_exist_yet_gets_its_resolved_key() {
    let dir = tempfile::tempdir().unwrap();
    let base = path::strip_verbatim(dir.path().canonicalize().unwrap());
    let real = base.join("real");
    std::fs::create_dir_all(&real).unwrap();
    // A junction, so one directory has two spellings and the leaf below
    // them does not exist yet -- which is every project a caller is about to
    // create, and the one case `canonicalize` refuses outright.
    junction(&base.join("link"), &real);

    let through_link = base.join("link").join("made-up-project");
    let straight = real.join("made-up-project");
    assert!(!through_link.exists(), "the leaf does not exist yet");
    assert_eq!(
        project_key(Some(&through_link)),
        project_key(Some(&straight)),
        "one project has one key, or consent given in one spelling leaks into the other"
    );
    assert_eq!(project_key(Some(&through_link)), straight.to_string_lossy());

    // And it is the key a grant made there is found by.
    let store = at(dir.path());
    let key = project_key(Some(&through_link));
    store.grant(grant("write_file", &key, 1.0)).unwrap();
    assert!(store.allows(&project_key(Some(&straight)), "write_file"));
    assert_eq!(store.for_project(&project_key(Some(&straight))).len(), 1);
}

#[test]
fn a_project_key_matches_however_the_platform_folds_it() {
    let dir = tempfile::tempdir().unwrap();
    let project = dir.path().join("Proj");
    std::fs::create_dir_all(&project).unwrap();
    let key = project_key(Some(&project));
    let store = at(dir.path());
    store.grant(grant("write_file", &key, 1.0)).unwrap();
    // Whatever the fold, what lands on disk keeps the canonical spelling, so
    // Python reads it back unchanged.
    let written = raw(dir.path());
    assert!(written.replace(r"\\", r"\").contains(&key), "{written}");

    // Windows' file system ignores case, so a caller (a remote `silk.grants`
    // call, a hand-typed path, a UI holding an older spelling) that spells
    // the same directory with another case is asking about the same
    // directory. Every lookup folds the same way.
    let shouted = key.to_uppercase();
    if cfg!(windows) {
        assert!(store.allows(&shouted, "write_file"), "allows: {shouted}");
        assert_eq!(store.for_project(&shouted).len(), 1, "for_project: {shouted}");
        assert!(store.revoke(&shouted, "write_file").unwrap(), "revoke: {shouted}");
        assert!(store.all().is_empty());
        store.grant(grant("edit_file", &key, 2.0)).unwrap();
        assert_eq!(store.revoke_project(&shouted).unwrap(), 1, "revoke_project: {shouted}");
        assert!(store.all().is_empty());
    } else {
        // Two directories that differ only in case are two directories.
        assert!(!store.allows(&shouted, "write_file"));
        assert!(store.for_project(&shouted).is_empty());
        assert!(!store.revoke(&shouted, "write_file").unwrap());
        assert_eq!(store.all().len(), 1);
    }
}

// ------------------------------------ Edge Case 2: the cache notices others

#[test]
fn an_external_revoke_is_seen_without_reopening_the_store() {
    let dir = tempfile::tempdir().unwrap();
    let store = at(dir.path());
    store.grant(grant("write_file", "p", 1.0)).unwrap();
    store.grant(grant("run_python", "p", 2.0)).unwrap();
    assert!(store.allows("p", "write_file"));
    assert_eq!(store.all().len(), 2);

    // Another Silk -- the Python UI, another process -- revokes one.
    let shortened = r#"{
  "version": 1,
  "grants": [
    {
      "tool_name": "run_python",
      "project": "p",
      "granted_at": 2.0,
      "granted_by": "tester",
      "note": ""
    }
  ]
}"#;
    assert!(shortened.len() < raw(dir.path()).len(), "the stamp moves too");
    std::fs::write(dir.path().join(GRANT_FILE), shortened).unwrap();

    assert!(!store.allows("p", "write_file"), "the revoked grant stopped covering at once");
    assert!(store.allows("p", "run_python"));
    assert_eq!(store.all().len(), 1);
}

#[test]
fn an_external_grant_and_a_deleted_file_are_both_seen() {
    let dir = tempfile::tempdir().unwrap();
    let store = at(dir.path());
    assert!(!store.allows("p", "write_file"));

    let other = at(dir.path());
    other.grant(grant("write_file", "p", 1.0)).unwrap();
    assert!(store.allows("p", "write_file"), "a grant written by another instance covers here");

    std::fs::remove_file(dir.path().join(GRANT_FILE)).unwrap();
    assert!(!store.allows("p", "write_file"), "a deleted store grants nothing");
    assert!(store.all().is_empty());
    assert_eq!(store.format_version(), None);

    // And it comes back when the file does.
    other.grant(grant("write_file", "p", 1.0)).unwrap();
    assert!(store.allows("p", "write_file"));
}

// ------------------------------------------ Edge Case 5a: a corrupt file

/// The backups the store leaves beside a file it could not read.
fn backups(dir: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("grants.json.corrupt."))
        })
        .collect();
    found.sort();
    found
}

#[test]
fn a_grants_value_that_is_not_a_list_is_corrupt_not_empty() {
    let dir = tempfile::tempdir().unwrap();
    // A shape neither Silk writes: not the list of grants, not an absent key.
    // Read as "no grants" it would be replaced by the next write without
    // anyone seeing the bytes that were there, which is the one thing rule 4
    // forbids.
    let odd = r#"{"version": 1, "grants": {"write_file": {"tool_name": "write_file", "project": "p"}}}"#;
    std::fs::write(dir.path().join(GRANT_FILE), odd).unwrap();

    let store = at(dir.path());
    assert!(!store.allows("p", "write_file"), "nothing is granted from a shape we cannot read");
    store.grant(grant("edit_file", "p", 1.0)).unwrap();
    let kept = backups(dir.path());
    assert_eq!(kept.len(), 1, "the unreadable bytes are beside the new file: {kept:?}");
    assert_eq!(std::fs::read_to_string(&kept[0]).unwrap(), odd);
}

#[test]
fn a_version_that_is_not_an_integer_is_corrupt_too() {
    let dir = tempfile::tempdir().unwrap();
    let row =
        r#"{"tool_name": "write_file", "project": "p", "granted_at": 1.0, "granted_by": "", "note": ""}"#;
    let odd = format!(r#"{{"version": "2", "grants": [{row}]}}"#);
    std::fs::write(dir.path().join(GRANT_FILE), &odd).unwrap();

    let store = at(dir.path());
    // Version 0 (what an unreadable field used to fall back to) is a schema
    // this Silk would read *and* write over: a newer store downgraded.
    assert!(!store.allows("p", "write_file"), "a version we cannot read is not a version 1 store");
    assert!(store.all().is_empty());
    store.grant(grant("edit_file", "p", 2.0)).unwrap();
    let kept = backups(dir.path());
    assert_eq!(kept.len(), 1, "the bytes are kept before anything replaces them: {kept:?}");
    assert_eq!(std::fs::read_to_string(&kept[0]).unwrap(), odd);
    assert!(store.allows("p", "edit_file"), "the store is usable again once the bytes are kept");
}

#[test]
fn a_mutation_that_writes_nothing_leaves_no_backup() {
    let dir = tempfile::tempdir().unwrap();
    let unreadable = "{not json at all";
    std::fs::write(dir.path().join(GRANT_FILE), unreadable).unwrap();
    let store = at(dir.path());

    assert!(!store.revoke("p", "write_file").unwrap(), "there was nothing to revoke");
    assert_eq!(store.revoke_project("p").unwrap(), 0);
    assert!(
        backups(dir.path()).is_empty(),
        "no write happened, so there was nothing to back up: {:?}",
        backups(dir.path())
    );
    assert_eq!(raw(dir.path()), unreadable, "and the bytes are still where they were");
}

#[test]
fn two_unreadable_states_in_one_second_keep_two_backups() {
    let dir = tempfile::tempdir().unwrap();
    let store = at(dir.path());
    let mut written = Vec::new();
    for round in 0..4 {
        let bytes = format!("{{not json, round {round}");
        std::fs::write(dir.path().join(GRANT_FILE), &bytes).unwrap();
        store.grant(grant("write_file", "p", round as f64)).unwrap();
        written.push(bytes);
    }
    let kept = backups(dir.path());
    assert_eq!(kept.len(), written.len(), "one backup per unreadable file: {kept:?}");
    let contents: Vec<String> = kept.iter().map(|p| std::fs::read_to_string(p).unwrap()).collect::<Vec<_>>();
    for bytes in &written {
        assert!(contents.contains(bytes), "{bytes:?} was not kept: {contents:?}");
    }
}

#[test]
fn a_read_that_failed_is_not_remembered_as_the_files_state() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join(GRANT_FILE);
    let store = at(dir.path());
    store.grant(grant("write_file", "p", 1.0)).unwrap();
    let good = std::fs::read(&file).unwrap();
    let unharmed = stamp(&file);

    // Two ways the same file answers a read with an error and then, once
    // whatever took it away lets go, with the grants it always held: a shape
    // no reader accepts (a top level that is not an object), and bytes that
    // are not UTF-8. A virus scanner's hold, or Python's `write_text` caught
    // between truncate and write, leaves the same thing behind.
    let mut not_an_object = good.clone();
    not_an_object[0] = b'[';
    let mut not_utf8 = good.clone();
    not_utf8[0] = 0xFF;

    for broken in [not_an_object, not_utf8] {
        replace_unseen(&file, &broken, unharmed);
        assert!(!store.allows("p", "write_file"), "an unreadable store grants nothing");
        replace_unseen(&file, &good, unharmed);
        assert!(
            store.allows("p", "write_file"),
            "the cache kept the failed read's stamp, so the file that is readable again stays empty"
        );
    }
}

#[test]
fn a_corrupt_file_reads_empty_and_is_backed_up_before_a_write() {
    let dir = tempfile::tempdir().unwrap();
    let store = at(dir.path());
    std::fs::write(dir.path().join(GRANT_FILE), "{not json at all").unwrap();
    assert!(!store.allows("p", "write_file"), "a corrupt store grants nothing");
    assert!(store.all().is_empty());

    store.grant(grant("write_file", "p", 1.0)).unwrap();
    assert!(store.allows("p", "write_file"));

    let backups: Vec<PathBuf> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("grants.json.corrupt."))
        })
        .collect();
    assert_eq!(backups.len(), 1, "the unreadable bytes were kept");
    assert_eq!(std::fs::read_to_string(&backups[0]).unwrap(), "{not json at all");
    assert!(raw(dir.path()).contains("\"write_file\""));
}

#[test]
fn a_top_level_that_is_not_an_object_is_corrupt_too() {
    let dir = tempfile::tempdir().unwrap();
    let store = at(dir.path());
    std::fs::write(dir.path().join(GRANT_FILE), "[1, 2, 3]").unwrap();
    assert!(store.all().is_empty());
    store.grant(grant("write_file", "p", 1.0)).unwrap();
    assert!(store.allows("p", "write_file"));
    let kept = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .any(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains(".corrupt.")));
    assert!(kept, "the old bytes are beside the new file");
}

// ------------------------------------------- Edge Case 5b: a newer format

#[test]
fn a_newer_format_reads_empty_and_is_never_written_over() {
    let dir = tempfile::tempdir().unwrap();
    let v2 = r#"{"version": 2, "grants": [{"tool_name": "write_file", "project": "p", "granted_at": 1.0, "granted_by": "", "note": "", "expires_at": 2.0}]}"#;
    std::fs::write(dir.path().join(GRANT_FILE), v2).unwrap();

    let store = at(dir.path());
    assert!(store.all().is_empty(), "a format we do not know grants nothing");
    assert!(!store.allows("p", "write_file"));

    let attempted = store.grant(grant("write_file", "p", 3.0));
    assert!(attempted.is_err(), "an older binary never downgrades a newer store: {attempted:?}");
    assert!(store.revoke("p", "write_file").is_err());
    assert!(store.revoke_project("p").is_err());
    assert_eq!(raw(dir.path()), v2, "the newer file is untouched, byte for byte");
}

// ------------------------------------ Edge Case 4: concurrent writers

#[test]
fn eight_threads_of_ten_grants_lose_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let shared = Arc::new(at(dir.path()));
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let key = project_key(Some(&project));
    let base = dir.path().to_path_buf();

    std::thread::scope(|scope| {
        for thread in 0..8 {
            let key = key.clone();
            let shared = Arc::clone(&shared);
            let base = base.clone();
            scope.spawn(move || {
                // Every other thread writes through its own instance, so
                // the file lock -- not just the mutex -- is what is tested.
                let own = (thread % 2 == 1).then(|| FileGrantStore::in_dir(&base));
                for i in 0..10 {
                    let tool = format!("tool_{thread}_{i}");
                    match &own {
                        Some(own) => own.grant(grant(&tool, &key, 1.0)).unwrap(),
                        None => shared.grant(grant(&tool, &key, 1.0)).unwrap(),
                    };
                }
            });
        }
    });

    let read = at(dir.path());
    assert_eq!(read.all().len(), 80, "8 threads x 10 grants, none lost");
    assert_eq!(read.for_project(&key).len(), 80);
    for thread in 0..8 {
        for i in 0..10 {
            assert!(read.allows(&key, &format!("tool_{thread}_{i}")));
        }
    }
    // No temp file outlives a write.
    let leftovers: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(".tmp."))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

#[test]
fn concurrent_revokes_and_grants_leave_a_readable_file() {
    let dir = tempfile::tempdir().unwrap();
    let shared = Arc::new(at(dir.path()));
    shared.grant(grant("keep", "p", 1.0)).unwrap();
    std::thread::scope(|scope| {
        for thread in 0..4 {
            let shared = Arc::clone(&shared);
            scope.spawn(move || {
                for i in 0..5 {
                    let tool = format!("t{thread}_{i}");
                    shared.grant(grant(&tool, "p", 1.0)).unwrap();
                    if i % 2 == 0 {
                        shared.revoke("p", &tool).unwrap();
                    }
                }
            });
        }
    });
    let read = at(dir.path());
    assert!(read.allows("p", "keep"));
    // Four threads, five rounds each: the odd rounds' grants were never
    // revoked, the even rounds' were.
    assert_eq!(read.all().len(), 1 + 4 * 2, "uncancelled grants survive");
    assert_eq!(read.format_version(), Some(FORMAT_VERSION));
}

// ------------------------------------------------- the store, and its API

#[test]
fn a_grant_without_a_timestamp_is_stamped() {
    let dir = tempfile::tempdir().unwrap();
    let store = at(dir.path());
    let stored = store.grant(grant("write_file", "p", 0.0)).unwrap();
    assert!(stored.granted_at > now_seconds() - 60.0, "a fresh stamp: {}", stored.granted_at);
    assert!(store.all()[0].granted_at > 0.0);
    assert!(store.grant(grant("", "p", 1.0)).is_err(), "a grant needs a tool name");
}

#[test]
fn the_grant_store_wrapper_grants_and_revokes_through_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let store = GrantStore::with_backend(Arc::new(FileGrantStore::in_dir(dir.path())));
    store
        .grant_scoped(
            "p",
            "run-a",
            "write_file",
            silk_core::Floor::Mutating,
            &silk_core::Decision::AllowAlways,
            "user",
            "",
        )
        .unwrap()
        .expect("a standing grant");
    assert!(store.covers_scoped("p", "run-b", "write_file", silk_core::Floor::Mutating));
    assert_eq!(store.all_grants().len(), 1);

    // A second store over the same directory sees it, and its revocation
    // reaches the first (the cache checks the file every read).
    let other = open_grant_store(dir.path().to_path_buf());
    assert!(other.covers_scoped("p", "run-c", "write_file", silk_core::Floor::Mutating));
    assert!(other.revoke_in("p", "write_file").unwrap());
    assert!(!store.covers_scoped("p", "run-d", "write_file", silk_core::Floor::Mutating));
}

#[test]
fn the_unnamed_project_is_its_own_key() {
    let dir = tempfile::tempdir().unwrap();
    let store = at(dir.path());
    store.grant(grant("write_file", "", 1.0)).unwrap();
    assert!(store.allows("", "write_file"));
    assert!(!store.allows(&project_key(Some(dir.path())), "write_file"));
    assert_eq!(store.projects(), vec![String::new()]);
    assert_eq!(store.revoke_project("").unwrap(), 1);
}
