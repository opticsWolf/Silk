// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! M-S9's second gate: `OnnxSidecarManager` against the **real**
//! `silk-onnx-serve` (§11.2).
//!
//! These are live tests: they spawn the built binary, so `target/debug` must
//! hold it (the workspace gate builds it first). What they pin is what the
//! design decisions say, in the order they would break:
//!
//! * `auto` and the explicit device it resolved to share **one** process;
//! * a lease that goes away arms the manager's idle timer, the host is asked
//!   to stop (`/admin/shutdown`) and the port is closed afterwards;
//! * a binary whose `--version` reports another embroider is refused before a
//!   process is bound;
//! * `SilkRuntime::shutdown()` stops an active host inside the 5 s sidecar
//!   bound and says so in `ShutdownReport`.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use silk_runtime::{OnnxConfig, OnnxDevicePolicy, OnnxError, OnnxSidecarManager};
use silk_runtime::{RuntimeConfig, ShutdownStep, SilkRuntime, StepOutcome};

/// The sidecar this test build must have: `target/debug/silk-onnx-serve[.exe]`.
///
/// Named explicitly (`OnnxConfig::exe`) rather than discovered, because cargo
/// decides where a test executable lives (`deps/` on most hosts, a
/// `build/<pkg>/<hash>/out` directory on this one) and the point of these
/// tests is the sidecar, not the search. The search's own step is pinned by
/// `discovery_falls_back_to_the_state_directory_bin`.
fn binary() -> PathBuf {
    let name = if cfg!(windows) { "silk-onnx-serve.exe" } else { "silk-onnx-serve" };
    let exe = std::env::current_exe().expect("the test executable has a path");
    for dir in exe.ancestors().skip(1) {
        for candidate in [dir.join(name), dir.join("debug").join(name)] {
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    panic!("build the sidecar first: cargo build -p silk-onnx-serve (no {name} above {})", exe.display());
}

/// A manager over a fresh temporary root, running `exe` with `idle`.
fn sidecars(root: &Path, exe: PathBuf, idle: Duration) -> OnnxSidecarManager {
    let config = OnnxConfig::default().with_root(root).exe(exe).idle(idle);
    OnnxSidecarManager::with_config(idle, config)
}

/// A `/health` answer from `base_url`, or the reason there is none: after a
/// stop the port is closed, which is how "the process exited" is observable
/// from outside.
async fn health(base_url: &str) -> Result<serde_json::Value, String> {
    let client =
        reqwest::Client::builder().timeout(Duration::from_secs(5)).build().map_err(|err| err.to_string())?;
    let answer = client.get(format!("{base_url}/health")).send().await.map_err(|err| err.to_string())?;
    if !answer.status().is_success() {
        return Err(format!("{} {}", base_url, answer.status()));
    }
    answer.json().await.map_err(|err| err.to_string())
}

#[tokio::test(flavor = "multi_thread")]
async fn auto_and_the_device_it_resolved_to_share_one_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let manager = sidecars(tmp.path(), binary(), Duration::from_secs(600));

    let leased = manager.ensure_converter(OnnxDevicePolicy::Auto).await.expect("a host starts");
    let device = manager.resolved_auto().expect("auto is resolved from /health, not kept as auto");
    assert_ne!(device.as_str(), "auto", "a sidecar is never keyed by `auto`");
    // The host itself agrees, and so does the row a dock would show.
    let answered = health(&leased.base_url).await.expect("the host answers /health");
    assert_eq!(answered["device"], device.as_str(), "{answered}");
    assert_eq!(answered["requested_device"], "auto", "it was started with --device auto");
    assert_eq!(answered["engine_version"], silk_runtime::EXPECTED_EMBROIDER_VERSION);

    // The explicit request for the *resolved* device must reuse that process:
    // a second one would hold a second session on the same card.
    let first = manager.status().await;
    assert_eq!(first.len(), 1, "one host, one row: {first:?}");
    let pid = first[0].pid;
    assert!(pid.is_some(), "the announcement line carries the pid");
    let explicit = manager.ensure_converter(device.into()).await.expect("the same host serves it");
    assert_eq!(explicit.base_url, leased.base_url, "one process per resolved device");
    let base_url = leased.base_url.clone();
    let rows = manager.status().await;
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].device, device.as_str());
    assert_eq!(rows[0].leases, 2, "two leases, one host");
    assert_eq!(rows[0].state, "ready");
    assert_eq!(rows[0].pid, pid, "the same pid: `auto` and its resolved device share the sidecar");

    leased.release().await;
    explicit.release().await;
    assert_eq!(manager.status().await[0].leases, 0, "both leases went back");
    assert_eq!(manager.shutdown(Duration::from_secs(5)).await, 1, "the host is stopped on the way out");
    assert!(manager.status().await.is_empty());
    assert!(health(&base_url).await.is_err(), "the port is closed: the process exited");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_manager_idle_timer_stops_a_host_nobody_holds() {
    let tmp = tempfile::tempdir().unwrap();
    // `onnx_idle` down to 100 ms: the timer this test exists to see.
    let manager = sidecars(tmp.path(), binary(), Duration::from_millis(100));

    let lease = manager.ensure_converter(OnnxDevicePolicy::Auto).await.expect("a host starts");
    let base_url = lease.base_url.clone();
    assert_eq!(manager.status().await.len(), 1, "a host is up while the lease is held");

    // A warm host with a lease must outlive the idle window: the timer is
    // armed by the *release*, not by the clock.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(manager.status().await.len(), 1, "a lease keeps the host warm past onnx_idle");

    let released = Instant::now();
    lease.release().await;
    // Ready -> Draining -> gone: the row disappears only after the host has
    // been asked to stop (`/admin/shutdown`) and the process has exited. The
    // `draining` row is a window of milliseconds, so nothing here demands to
    // see it.
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let rows = manager.status().await;
        if rows.is_empty() {
            break;
        }
        assert!(Instant::now() < deadline, "the idle timer did not fire: {rows:?}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    // Well inside `shutdown_timeout` (5 s): the host left when it was asked
    // to, not when the kill would have cut it.
    assert!(
        released.elapsed() < Duration::from_secs(4),
        "the host stopped on /admin/shutdown, not on the kill: {:?}",
        released.elapsed()
    );
    assert!(health(&base_url).await.is_err(), "the process exited, so its port is closed");

    // A new lease after the idle stop starts a fresh host: the manager owns
    // the lifecycle, so nothing is left half-stopped.
    let again = manager.ensure_converter(OnnxDevicePolicy::Auto).await.expect("a fresh host starts");
    assert_ne!(again.base_url, base_url, "a stopped host's port is not reused");
    again.release().await;
    assert_eq!(manager.shutdown(Duration::from_secs(5)).await, 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn two_auto_requests_never_leave_two_hosts_behind() {
    let tmp = tempfile::tempdir().unwrap();
    let manager = sidecars(tmp.path(), binary(), Duration::from_secs(600));

    // The race rule 1 exists for: both requests are the first `auto`, so both
    // start a host; one of them loses its slot and is stopped rather than
    // serving beside the winner.
    let (one, two) = tokio::join!(
        manager.ensure_converter(OnnxDevicePolicy::Auto),
        manager.ensure_converter(OnnxDevicePolicy::Auto),
    );
    let one = one.expect("the first lease");
    let two = two.expect("the second lease");
    assert_eq!(one.base_url, two.base_url, "whichever request won the start serves both");
    let rows = manager.status().await;
    assert_eq!(rows.len(), 1, "one sidecar per resolved device: {rows:?}");
    assert_eq!(rows[0].leases, 2);
    one.release().await;
    two.release().await;
    assert_eq!(manager.shutdown(Duration::from_secs(5)).await, 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_lease_dropped_without_release_still_counts_away() {
    let tmp = tempfile::tempdir().unwrap();
    // A long idle, so the host stays warm: this test is about the count.
    let manager = sidecars(tmp.path(), binary(), Duration::from_secs(600));
    let lease = manager.ensure_converter(OnnxDevicePolicy::Auto).await.expect("a host starts");
    let base_url = lease.base_url.clone();
    assert_eq!(manager.status().await[0].leases, 1);

    // A caller that forgets (or a prompt future that is dropped mid-call)
    // still gives its lease back: the fallback release runs on the manager's
    // runtime, not on the drop.
    drop(lease);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let rows = manager.status().await;
        if rows[0].leases == 0 {
            break;
        }
        assert!(Instant::now() < deadline, "the dropped lease was never released: {rows:?}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(health(&base_url).await.is_ok(), "the host itself is still warm (onnx_idle is 10 min)");
    assert_eq!(manager.shutdown(Duration::from_secs(5)).await, 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_binary_that_reports_another_embroider_is_refused_before_it_binds() {
    let tmp = tempfile::tempdir().unwrap();
    let dummy = version_script(tmp.path(), "silk-onnx-serve 0.2.0-dev (embroider 0.15.9)");
    let manager = sidecars(&tmp.path().join("state"), dummy, Duration::from_secs(600));

    let err = manager.ensure_converter(OnnxDevicePolicy::Auto).await.expect_err("the pin refuses it");
    let text = err.to_string();
    match &err {
        OnnxError::VersionMismatch { expected, found, exe } => {
            assert_eq!(expected, "0.16.1");
            assert_eq!(found, "0.15.9", "the answer names what the binary reports");
            assert!(exe.contains("dummy"), "{exe}");
        }
        other => panic!("a version mismatch, not {other:?}"),
    }
    assert!(text.contains("embroider 0.16.1"), "the refusal is actionable: {text}");
    assert!(text.contains("SILK_ONNX_SERVE"), "and says how to point Silk at a right one: {text}");
    assert!(manager.status().await.is_empty(), "nothing was started, so nothing is up");

    // A version that only *starts* with the pin is refused too: 0.16.10 is a
    // different engine, and every graph's space would be wrong.
    let near = version_script(tmp.path(), "silk-onnx-serve 0.2.0-dev (embroider 0.16.10)");
    let manager = sidecars(&tmp.path().join("state"), near, Duration::from_secs(600));
    let err = manager.ensure_converter(OnnxDevicePolicy::Auto).await.expect_err("still refused");
    assert!(matches!(err, OnnxError::VersionMismatch { .. }), "{err:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn discovery_falls_back_to_the_state_directory_bin_and_refuses_a_missing_exe() {
    // §11.2 step 3: `<root>/bin/silk-onnx-serve[.exe]`, which is where `silk
    // install` puts it. A root that holds one wins over `PATH`.
    let tmp = tempfile::tempdir().unwrap();
    let name = if cfg!(windows) { "silk-onnx-serve.exe" } else { "silk-onnx-serve" };
    let installed = tmp.path().join("bin").join(name);
    std::fs::create_dir_all(installed.parent().unwrap()).unwrap();
    // Discovery only looks for the file; `--version` is a separate step.
    std::fs::write(&installed, b"not a program").unwrap();
    let manager = OnnxSidecarManager::with_config(
        Duration::from_secs(600),
        OnnxConfig::default().with_root(tmp.path()),
    );
    assert_eq!(manager.discover().expect("the installed sidecar"), installed);

    // A configured binary that is not there is an error, never a silent
    // fall-through to whatever `PATH` has.
    let missing = tmp.path().join("nowhere").join(name);
    let manager = OnnxSidecarManager::with_config(
        Duration::from_secs(600),
        OnnxConfig::default().with_root(tmp.path()).exe(&missing),
    );
    let err = manager.discover().expect_err("a configured binary must exist");
    assert!(matches!(err, OnnxError::NotFound { .. }), "{err:?}");
    assert!(err.to_string().contains(&missing.display().to_string()), "{err}");
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_stops_an_active_sidecar_inside_the_bound_and_reports_it() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("silk");
    let runtime = SilkRuntime::builder()
        .config(RuntimeConfig::at(&root).environment_only())
        .handle(tokio::runtime::Handle::current())
        .onnx_config(OnnxConfig::default().with_root(&root).exe(binary()).idle(Duration::from_secs(600)))
        .build()
        .expect("the runtime builds");

    let lease = runtime.onnx.ensure_converter(OnnxDevicePolicy::Auto).await.expect("a host starts");
    let base_url = lease.base_url.clone();
    let status = runtime.status().await;
    assert_eq!(status.onnx.len(), 1, "§17.3 reports the sidecar");
    assert_eq!(status.onnx[0].url, base_url);
    assert_eq!(status.onnx[0].engine_version, silk_runtime::EXPECTED_EMBROIDER_VERSION);
    assert!(status.describe().contains("onnx: 1 sidecar(s)"), "{}", status.describe());
    lease.release().await;

    let started = Instant::now();
    let report = runtime.shutdown().await;
    let sidecars = report.step(ShutdownStep::Sidecars).expect("the sidecars step ran");
    assert_eq!(sidecars.outcome, StepOutcome::Done, "{}", report.describe());
    assert!(
        sidecars.detail.contains("1 onnx sidecar(s) stopped"),
        "the report says what it stopped: {}",
        sidecars.detail
    );
    assert!(started.elapsed() < Duration::from_secs(5), "§4.1's sidecar bound: {:?}", started.elapsed());
    assert!(health(&base_url).await.is_err(), "the process is gone");
}

/// A stand-in for `silk-onnx-serve` whose `--version` says whatever the test
/// wants. A script, because the point is a *binary that lies*, not a second
/// Rust build.
#[cfg(windows)]
fn version_script(dir: &Path, reported: &str) -> PathBuf {
    let path = dir.join("dummy-onnx-serve.cmd");
    std::fs::write(&path, format!("@echo off\r\necho {reported}\r\n")).expect("the dummy script");
    path
}

#[cfg(unix)]
fn version_script(dir: &Path, reported: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join("dummy-onnx-serve");
    std::fs::write(&path, format!("#!/bin/sh\necho '{reported}'\n")).expect("the dummy script");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("executable");
    path
}
