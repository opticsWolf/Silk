// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The M-S8 gate against a **real** `okf serve` (SILK_RUST_PLAN §12, §19.6,
//! §20).
//!
//! Every test here is `#[ignore]`: they start a process, open a graph database
//! and take seconds, so they run deliberately, not on every `cargo test`.
//! Nothing is hard-coded; the environment says where the binary is:
//!
//! ```text
//! SILK_OKF                 path to `okf` 0.18 (or the directory holding it)
//! SILK_TEST_TIMEOUT_SECS   how long a start may take (default 60)
//! ```
//!
//! A test whose environment is missing prints what it needed and returns; it
//! does not fail, because "this machine has no okf" is not a bug in the crate. A
//! test whose environment is set fails when its daemon will not start: a gate
//! that was asked to run must not pass by skipping. Everything a test starts, it
//! stops — and stopping means releasing a lease, never killing a daemon (§12.2).
//!
//! Run them with:
//!
//! ```text
//! SILK_OKF=/path/to/okf cargo test -p silk-okf --test okf_gate -- --ignored --nocapture --test-threads=1
//! ```
//!
//! The unit tests in `src/` cover the same paths against a scripted `okf serve`
//! (`src/fake.rs`), so this file is only about what a real daemon does that a
//! script cannot: pick a port, publish the record, lock the database, lease,
//! stream events, and go away on its own idle timer.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use silk_okf::{binary, find_okf, DaemonOptions, LaneConfig, OkfDaemonManager, OkfVersion, Stop};

// -- environment ------------------------------------------------------------

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.trim().is_empty())
}

fn timeout() -> Duration {
    Duration::from_secs(env("SILK_TEST_TIMEOUT_SECS").and_then(|value| value.parse().ok()).unwrap_or(60))
}

/// The `okf` to test, `None` (with the reason printed) when this machine has
/// none.
fn okf() -> Option<PathBuf> {
    match find_okf() {
        Ok(path) => Some(path),
        Err(err) => {
            println!("skipped: {err}\n  {}", err.fix());
            None
        }
    }
}

fn options(idle_exit: Duration) -> DaemonOptions {
    DaemonOptions { idle_exit, start_timeout: timeout(), ..DaemonOptions::default() }
}

/// A temporary project with a graph folder in it, kept alive for the test.
struct Project {
    dir: tempfile::TempDir,
}

impl Project {
    fn new() -> Project {
        Project { dir: tempfile::TempDir::new().expect("a temporary project") }
    }

    /// `<tmp>/.okfgraph/okfgraph.db`: the graph `okf serve` creates.
    fn db(&self) -> PathBuf {
        let db = self.dir.path().join(".okfgraph").join("okfgraph.db");
        std::fs::create_dir_all(db.parent().expect("a parent")).expect("the graph folder");
        db
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }
}

/// Poll `check` until it answers true or the deadline passes.
async fn eventually(what: &str, within: Duration, mut check: impl FnMut() -> bool) {
    let deadline = Instant::now() + within;
    while Instant::now() < deadline {
        if check() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("{what} did not happen within {:.0}s", within.as_secs_f64());
}

// -- the gate ---------------------------------------------------------------

/// M-S8's first line: the binary Silk would run is the release it links.
#[tokio::test]
#[ignore = "needs a real okf 0.18 (SILK_OKF)"]
async fn live_binary_is_the_release_silk_links() {
    let Some(path) = okf() else { return };
    let probed = binary::probe(&path).await.expect("the binary answers --version");
    println!("okf: {}", probed.describe());
    assert!(
        probed.version.compatible(OkfVersion::linked()),
        "okf {} is not okfgraph {}",
        probed.version,
        OkfVersion::linked()
    );
    // OKF-10: the JSON form names the contract and what the build has.
    assert_eq!(probed.contract.as_deref(), Some(silk_okf::CONTRACT), "a 0.18 build speaks okf-ops/1");
    assert!(probed.supports("embed"), "a release owner has the embed engine: {:?}", probed.features);
    println!("features: {:?}, ort {:?}, lbug {:?}", probed.features, probed.ort, probed.lbug);
}

/// §12.2, from the start side: Silk starts the owner, takes a lease, uses the
/// typed ops, and lets it idle out afterwards.
#[tokio::test]
#[ignore = "starts a real okf serve (SILK_OKF)"]
async fn live_manager_starts_a_daemon_and_holds_a_lease() {
    if okf().is_none() {
        return;
    }
    let project = Project::new();
    let db = project.db();
    let manager = OkfDaemonManager::with_options(options(Duration::from_secs(3)));
    let daemon = manager.ensure(&db).await.expect("a daemon starts");
    println!("started {}", daemon.status().await.describe());
    assert!(daemon.owned(), "nobody else served this graph");
    assert!(db.is_file(), "the owner created the database");

    let health = daemon.health().await.expect("/health answers");
    assert_eq!(health.contract.as_deref(), Some(silk_okf::CONTRACT));
    assert_eq!(health.leases, Some(1), "Silk holds exactly one lease");
    let serve = silk_okf::DiscoveryRecord::read(&db).expect("the record reads").expect("a record exists");
    println!("record: {}", serve.describe());
    assert!(serve.serves(&db));
    assert!(serve.auth, "0.18 writes a token unless --no-auth");

    // A read op that needs no engine: an empty graph has no concepts.
    let ops = daemon.ops();
    let listed = ops.list_directory(&Default::default()).await.expect("list_directory answers");
    assert!(listed.is_empty(), "a fresh graph lists nothing: {listed:?}");
    // The pins are readable before any op fails (OKF-8).
    let pins = daemon.pins().await.expect("pins answer");
    println!("{}", silk_okf::lanes::describe_pins(pins.as_ref()));
    let pin_info = ops.pin_info(&Default::default()).await.expect("pin_info answers");
    assert!(pin_info.get("configured").is_some(), "pin_info names the configured lane: {pin_info}");
    let lanes = ops.lanes(&Default::default()).await.expect("lanes answers");
    assert!(lanes.get("embed").is_some(), "lanes names the embed lane: {lanes}");

    // Teardown: the lease goes back and the owner exits on its own timer.
    let stops = manager.shutdown().await;
    assert_eq!(stops.len(), 1);
    assert_eq!(stops[0].1, Stop::Released, "nothing else needed it");
    eventually("the record to be removed by the idle exit", Duration::from_secs(30), || {
        silk_okf::DiscoveryRecord::read(&db).expect("the record reads").is_none()
    })
    .await;
}

/// §12.2, from the other side: a daemon someone else started is used, not
/// replaced, and a second `okf serve` on the same database is refused.
#[tokio::test]
#[ignore = "starts a real okf serve (SILK_OKF)"]
async fn live_discovers_a_daemon_someone_else_started() {
    let Some(path) = okf() else { return };
    let project = Project::new();
    let db = project.db();
    // The `okf` CLI's own owner, as a person would leave it running.
    let mut child = std::process::Command::new(&path)
        .arg("--db-path")
        .arg(&db)
        .args(["serve", "--port", "0", "--idle-exit", "60", "-q"])
        .current_dir(project.path())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("okf serve starts");
    eventually("the CLI's owner to publish its record", timeout(), || {
        silk_okf::DiscoveryRecord::read(&db).ok().flatten().is_some()
    })
    .await;
    let published = silk_okf::DiscoveryRecord::read(&db).expect("the record reads").expect("a record");

    let manager = OkfDaemonManager::with_options(options(Duration::from_secs(3)));
    let daemon = manager.ensure(&db).await.expect("the live owner is found");
    assert!(!daemon.owned(), "Silk attaches instead of starting a second owner");
    assert_eq!(daemon.url(), published.url);
    assert_eq!(daemon.health().await.expect("/health").leases, Some(1));

    // A second `okf serve` on the same database is refused with exit code 3 and
    // the holder's URL, which the manager is expected to reach (OKF-6).
    let second = std::process::Command::new(&path)
        .arg("--db-path")
        .arg(&db)
        .args(["serve", "--port", "0", "-q"])
        .current_dir(project.path())
        .stdin(Stdio::null())
        .output()
        .expect("the second owner runs and exits");
    println!(
        "second owner: status {:?}, stderr {}",
        second.status.code(),
        String::from_utf8_lossy(&second.stderr)
    );
    assert_eq!(second.status.code(), Some(3), "a locked database is exit code 3");
    let refusal = silk_okf::LockedRefusal::from_stderr(&String::from_utf8_lossy(&second.stderr))
        .expect("one JSON line on stderr names the holder");
    assert_eq!(refusal.holder_url.as_deref(), Some(published.url.as_str()));

    // Teardown: our lease goes back; the CLI's owner stays, because it is not
    // Silk's to stop, and the test's own child stops it.
    let stops = manager.shutdown().await;
    assert_eq!(stops[0].1, Stop::Released);
    let _ = child.kill();
    let _ = child.wait();
}

/// OKF-5: a long op as a job, with its live event stream.
#[tokio::test]
#[ignore = "starts a real okf serve (SILK_OKF)"]
async fn live_job_streams_to_done() {
    if okf().is_none() {
        return;
    }
    let project = Project::new();
    let db = project.db();
    let manager = OkfDaemonManager::with_options(options(Duration::from_secs(3)));
    let daemon = manager.ensure(&db).await.expect("a daemon starts");
    let ops = daemon.ops();

    // `export_bundle` writes markdown for an empty graph in one step: a job that
    // needs no model, so it works on a machine without ONNX Runtime.
    let out = project.path().join("export");
    let params = okfgraph::meta::contract::ExportBundleParams {
        output_dir: out.display().to_string(),
        ..Default::default()
    };
    let mut watch = ops.export_bundle_job(&params).await.expect("the job is accepted");
    println!("job {} ({}) submitted", watch.id(), watch.op());
    let mut events = 0;
    let final_view = loop {
        match watch.next().await {
            Some(Ok(event)) => {
                events += 1;
                println!("  {} {:?} {:?}", event.event, event.job.progress, event.job.status);
                if event.is_final() {
                    break event.job;
                }
            }
            Some(Err(err)) => panic!("the event stream failed: {err}"),
            None => break watch.status().await.expect("the job's record answers"),
        }
    };
    assert!(events >= 1, "at least the final event arrived");
    assert_eq!(final_view.status, okfgraph::meta::contract::JobState::Done, "{:?}", final_view.error);
    assert!(
        final_view.result.get("output_dir").is_some(),
        "a done export names its folder: {}",
        final_view.result
    );
    assert!(ops.jobs().await.expect("jobs answers").iter().any(|job| job.id == *watch.id()));

    let _ = manager.shutdown().await;
}

/// §12.3: a lane writes a settings file the daemon accepts, and the lane it
/// reports back is that lane.
#[tokio::test]
#[ignore = "starts a real okf serve (SILK_OKF)"]
async fn live_lane_settings_reach_the_daemon() {
    if okf().is_none() {
        return;
    }
    let project = Project::new();
    let db = project.db();
    let bundle = project.path().join("bundle");
    std::fs::create_dir_all(&bundle).expect("a bundle folder");
    // Lane A with an explicit width, bundle root and device: the three settings
    // a node's own rows decide without wiring an embedder.
    let lane = LaneConfig::unwired().with_bundle_root(&bundle).with_embedding_dim(256).with_device("cpu");
    lane.validate().expect("okfgraph accepts this lane");

    let manager = OkfDaemonManager::with_options(options(Duration::from_secs(3)));
    let daemon = manager.ensure_with(&db, Some(&lane)).await.expect("a lane A daemon starts");
    assert!(silk_okf::paths::settings_path(&db).is_file(), "the lane was written beside the database");
    let health = daemon.health().await.expect("/health answers");
    assert_eq!(health.contract.as_deref(), Some(silk_okf::CONTRACT));
    let lanes = daemon.ops().lanes(&Default::default()).await.expect("lanes answers");
    println!("lanes: {lanes}");
    assert_eq!(lanes["embed"]["backend"], serde_json::json!("embroider"), "lane A is okf's own engine");
    // An empty graph takes the first engine's pins, so nothing is refused.
    daemon.check_pins(&lane).await.expect("a fresh graph accepts the lane");
    let _ = manager.shutdown().await;
}
