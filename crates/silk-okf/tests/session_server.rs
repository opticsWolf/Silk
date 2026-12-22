// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! M1b: the session database prefers `canette`, and falls back to `okf serve
//! --mode session` when no `canette` is found.
//!
//! This is its own integration test binary (one test, process-wide env set
//! once) and uses the scripted `fake-okf-serve` child so it needs no real
//! okfgraph release.

use std::path::{Path, PathBuf};
use std::time::Duration;

use silk_okf::binary::{CANETTE_ENV, ENV};
use silk_okf::{DaemonOptions, OkfDaemonManager};

fn fake_okf() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_fake-okf-serve"))
}

fn db_in(dir: &Path) -> PathBuf {
    let db = dir.join(".silk").join("session.okf");
    std::fs::create_dir_all(db.parent().expect("a session folder")).expect("the session folder");
    db
}

fn options() -> DaemonOptions {
    DaemonOptions {
        idle_exit: Duration::from_secs(1),
        discover_timeout: Duration::from_secs(5),
        start_timeout: Duration::from_secs(30),
        ..DaemonOptions::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn session_prefers_canette_and_falls_back_to_okf_session_mode() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    std::env::set_var("HOME", &home);
    std::env::set_var("USERPROFILE", &home);
    std::env::set_var("PATH", "");
    std::env::remove_var(ENV);
    std::env::remove_var(CANETTE_ENV);

    // An explicit missing SILK_CANETTE fails hard instead of falling through.
    let missing_canette = tmp.path().join("missing-canette.exe");
    std::env::set_var(CANETTE_ENV, &missing_canette);
    let err = silk_okf::find_session_server(None, Some(&fake_okf())).unwrap_err();
    assert!(
        matches!(err, silk_okf::Error::NoBinary { looked } if looked == vec![missing_canette]),
        "missing SILK_CANETTE must fail hard"
    );
    std::env::remove_var(CANETTE_ENV);

    // No canette anywhere: the okf fallback starts in session mode.
    let fallback_db = db_in(&tmp.path().join("fallback"));
    let manager = OkfDaemonManager::with_options(DaemonOptions { exe: Some(fake_okf()), ..options() });
    let daemon = manager.ensure_session(&fallback_db).await.expect("okf fallback starts");
    let binary = daemon.binary().expect("Silk started it").clone();
    assert!(!binary.is_canette(), "without canette the okf fallback is used: {}", binary.path.display());
    assert_eq!(binary.path, fake_okf());
    assert!(daemon.alive().await);
    let _ = manager.shutdown().await;

    // A canette beside the okf sidecar layout wins; here it is configured
    // explicitly, which is the first place the lookup checks.
    let canette = tmp.path().join(if cfg!(windows) { "canette.exe" } else { "canette" });
    std::fs::copy(fake_okf(), &canette).expect("a copied scripted canette");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&canette, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let canette_db = db_in(&tmp.path().join("preferred"));
    let manager = OkfDaemonManager::with_options(DaemonOptions {
        canette: Some(canette.clone()),
        exe: Some(fake_okf()),
        ..options()
    });
    let daemon = manager.ensure_session(&canette_db).await.expect("canette starts");
    let binary = daemon.binary().expect("Silk started it").clone();
    assert!(binary.is_canette(), "canette is preferred over okf: {}", binary.path.display());
    assert_eq!(binary.path, canette);
    assert!(daemon.alive().await);
    let _ = manager.shutdown().await;
}
