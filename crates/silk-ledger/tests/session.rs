// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! D4: with no `okf` or `canette` binary, opening the session database
//! refuses with the reason and the fix text, and writes nothing.

use std::time::Duration;

use silk_ledger::{LedgerError, LedgerKind, LedgerRegistry, SessionStore, TranscriptLedger};
use silk_okf::binary::{CANETTE_ENV, ENV};
use silk_okf::DaemonOptions;

fn entries(dir: &std::path::Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_okf_binary_refuses_and_writes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let workspace = tmp.path().join("project");
    std::fs::create_dir_all(&workspace).unwrap();
    let empty_home = tmp.path().join("home");
    std::fs::create_dir_all(&empty_home).unwrap();
    // No binary anywhere §12.2 looks. This test is its own process, so the
    // process-wide environment is safe to set for the one open below.
    std::env::set_var(ENV, tmp.path().join("missing-okf.exe"));
    std::env::set_var(CANETTE_ENV, tmp.path().join("missing-canette.exe"));
    std::env::set_var("USERPROFILE", &empty_home);
    std::env::set_var("HOME", &empty_home);
    std::env::set_var("PATH", "");

    let options = DaemonOptions {
        discover_timeout: Duration::from_millis(50),
        start_timeout: Duration::from_millis(200),
        ..Default::default()
    };
    let err = SessionStore::open_with_options(&workspace, options)
        .await
        .err()
        .expect("no okf binary means no session database");
    assert!(matches!(err, LedgerError::Session { .. }), "{err:?}");
    assert!(err.to_string().contains("could not be opened"), "{err}");
    assert!(
        err.to_string().contains("install okf") || err.fix().contains("install okf"),
        "the D4 refusal says why and what to change: {err}"
    );
    assert!(err.fix().contains("SILK_OKF"), "{}", err.fix());
    assert!(err.fix().contains("SILK_CANETTE"), "{}", err.fix());
    assert_eq!(entries(&workspace), Vec::<String>::new(), "nothing was written");

    // The same through the registry and ledger path a chat opens with.
    let reg = LedgerRegistry::with_options(DaemonOptions {
        discover_timeout: Duration::from_millis(50),
        start_timeout: Duration::from_millis(200),
        ..Default::default()
    });
    let path = LedgerKind::Transcript.path_in(&workspace);
    let err = TranscriptLedger::open_at(&reg, &path).await.err().expect("the transcript refuses too");
    assert!(matches!(err, LedgerError::Session { .. }), "{err:?}");
    assert!(err.to_string().contains("install okf") || err.fix().contains("install okf"), "{err}");
    assert_eq!(entries(&workspace), Vec::<String>::new(), "nothing was written by the ledger path");
    assert!(!reg.is_open(&path).await);
}
