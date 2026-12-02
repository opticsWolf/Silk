// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The first start after a crash (§12.2, G18).
//!
//! A crashed owner leaves `<db>.serve.json` behind: discovery ignores it
//! (`/health` does not answer), but nothing removes it. The start loop polls
//! for "the record" and used to accept any record that names this database --
//! including that corpse -- on its first poll, before the child it had just
//! spawned had written its own. `connect_url` then failed ten times against a
//! dead port, and `ensure` errored on the first start after every crash.
//!
//! These tests start a real child ([`fake_okf`], a scripted `okf` in
//! `src/bin/`) because the invariant under test is about the child's own
//! record; `src/fake.rs` covers what can be answered in this process.

use std::path::{Path, PathBuf};
use std::time::Duration;

use silk_okf::{paths, DaemonOptions, OkfDaemonManager};

/// The scripted `okf` this crate builds for its tests.
fn fake_okf() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_fake-okf-serve"))
}

fn db_in(dir: &Path) -> PathBuf {
    let db = dir.join(".okfgraph").join("okfgraph.db");
    std::fs::create_dir_all(db.parent().expect("a graph folder")).expect("the graph folder");
    std::fs::write(&db, b"").expect("an empty database");
    db
}

/// A record a crashed owner left: a dead pid and a port nothing listens on.
fn a_crashed_owners_record(db: &Path) {
    std::fs::write(
        paths::record_path(db),
        serde_json::json!({
            "format": 1,
            "url": "http://127.0.0.1:1",
            "pid": 4,
            "db_path": db.display().to_string(),
            "started_at": 1,
            "version": "0.18.0",
            "contract": "okf-ops/1",
            "auth": false,
        })
        .to_string(),
    )
    .expect("the stale record");
}

fn options() -> DaemonOptions {
    DaemonOptions {
        exe: Some(fake_okf()),
        // Generous: these tests share the box with the rest of the suite.
        discover_timeout: Duration::from_secs(5),
        start_timeout: Duration::from_secs(30),
        // One second: the scripted owner leaves on it once the lease is back
        // (§12.2's `--idle-exit`, not a kill), so the run does not carry a
        // child past the test. It cannot fire while a lease is held.
        idle_exit: Duration::from_secs(1),
        ..DaemonOptions::default()
    }
}

#[tokio::test]
async fn a_start_ignores_the_record_a_crashed_owner_left() {
    let dir = tempfile::TempDir::new().expect("a temporary project");
    let db = db_in(dir.path());
    a_crashed_owners_record(&db);

    let manager = OkfDaemonManager::with_options(options());
    let daemon = manager
        .ensure(&db)
        .await
        .expect("the start must wait for the child's own record, not attach to the corpse's dead port");

    assert!(daemon.owned(), "Silk started this owner");
    assert_ne!(daemon.url(), "http://127.0.0.1:1", "the child's record replaces the corpse's URL");
    assert!(daemon.alive().await, "the child answers /health for this database");
    let status = daemon.status().await;
    assert_eq!(
        status.pid,
        Some(daemon.record().pid),
        "the record the manager accepted is the child's: {:?}",
        status.pid
    );
    assert_ne!(daemon.record().pid, 4, "not the dead owner's pid");
    assert_eq!(status.leases, Some(1), "attaching takes a lease (OKF-6)");

    // Teardown: the lease goes back, and the scripted owner exits on its own
    // `--idle-exit` rather than being killed (§12.2).
    let stops = manager.shutdown().await;
    assert_eq!(stops.len(), 1);
}
