// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! M-S9's second gate: `OnnxSidecarManager` against the **real** Weave plugin
//! binaries (`embroider` for models, `bobine-plugin` for conversion) and fake
//! hosts for the shapes no real host gives.
//!
//! Tests that need a real plugin binary skip with a clear message when it is
//! not installed (`~/.weave/plugins/opticswolf/<plugin>/bin/`, `PATH`, or
//! `SILK_EMBROIDER` / `SILK_BOBINE`): Silk does not build the plugins, they
//! live in the weave-plugins repo. What the suite pins is:
//!
//! * `auto` and the explicit device it resolved to share **one** process;
//! * a lease that goes away arms the manager's idle timer, the host is asked
//!   to stop (`/admin/shutdown`) and the port is closed afterwards;
//! * a binary whose `--version` reports another embroider is refused before a
//!   process is bound;
//! * a running plugin's discovery record is joined only when its pid is alive
//!   and `/health` agrees, and a joined host is never stopped by Silk;
//! * `SilkRuntime::shutdown()` stops active hosts inside the 5 s sidecar bound
//!   and says so in `ShutdownReport`.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use silk_runtime::{OnnxConfig, OnnxDevicePolicy, OnnxError, OnnxSidecarManager, PluginKind};
use silk_runtime::{RuntimeConfig, ShutdownStep, SilkRuntime, StepOutcome};

/// The binary a real-plugin test needs, if it is installed on this machine.
fn plugin_binary(plugin: PluginKind) -> Option<PathBuf> {
    let name = if cfg!(windows) { format!("{}.exe", plugin.binary()) } else { plugin.binary().to_string() };
    if let Some(raw) = std::env::var_os(plugin.env_var()) {
        let path = PathBuf::from(raw);
        if path.is_file() {
            return Some(path);
        }
    }
    if let Some(home) = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()))
    {
        let root = PathBuf::from(home).join(".weave").join("plugins").join("opticswolf").join(plugin.id());
        for candidate in [root.join("bin").join(&name), root.join(&name)] {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            let candidate = dir.join(&name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// A real plugin binary, or a clear skip message (a test that returns early is
/// the workspace gate's "skipped").
fn require_plugin(plugin: PluginKind, test: &str) -> Option<PathBuf> {
    match plugin_binary(plugin) {
        Some(exe) => Some(exe),
        None => {
            eprintln!(
                "skipping {test}: the {} plugin binary was not found; build it in weave-plugins \
                 (cargo build -p {}), install the plugin under ~/.weave/plugins/opticswolf/{}/bin/, \
                 or set {}",
                plugin.plugin_id(),
                plugin.package(),
                plugin.id(),
                plugin.env_var()
            );
            None
        }
    }
}

/// Whether `bobine-plugin` can find an ONNX Runtime library here (it resolves
/// one before serving; embroider warns and still starts).
fn ort_available() -> bool {
    if std::env::var_os("ORT_DYLIB_PATH").is_some_and(|value| !value.is_empty()) {
        return true;
    }
    let Some(home) = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()))
    else {
        return false;
    };
    let root = PathBuf::from(home).join(".weave").join("plugins").join("opticswolf").join("embroider");
    let names: &[&str] = if cfg!(windows) {
        &["onnxruntime.dll"]
    } else if cfg!(target_os = "macos") {
        &["libonnxruntime.dylib"]
    } else {
        &["libonnxruntime.so"]
    };
    [root.clone(), root.join("bin"), root.join("lib")]
        .iter()
        .any(|dir| names.iter().any(|name| dir.join(name).is_file()))
}

/// A manager over a fresh temporary root, running `exe` with `idle`.
fn sidecars(root: &Path, exe: PathBuf, idle: Duration) -> OnnxSidecarManager {
    sidecars_for(root, PluginKind::Embroider, exe, idle)
}

fn sidecars_for(root: &Path, plugin: PluginKind, exe: PathBuf, idle: Duration) -> OnnxSidecarManager {
    let config = OnnxConfig::default()
        .with_root(root)
        .plugin(plugin)
        .exe(exe)
        .idle(idle)
        .discovery_dir(root.join("discovery"));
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
    let Some(exe) =
        require_plugin(PluginKind::Embroider, "auto_and_the_device_it_resolved_to_share_one_sidecar")
    else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let manager = sidecars(tmp.path(), exe, Duration::from_secs(600));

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
    assert_eq!(first[0].plugin, "embroider");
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
    let Some(exe) = require_plugin(PluginKind::Embroider, "the_manager_idle_timer_stops_a_host_nobody_holds")
    else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    // `onnx_idle` down to 100 ms: the timer this test exists to see.
    let manager = sidecars(tmp.path(), exe, Duration::from_millis(100));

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
    let Some(exe) = require_plugin(PluginKind::Embroider, "two_auto_requests_never_leave_two_hosts_behind")
    else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let manager = sidecars(tmp.path(), exe, Duration::from_secs(600));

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
    let Some(exe) =
        require_plugin(PluginKind::Embroider, "a_lease_dropped_without_release_still_counts_away")
    else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    // A long idle, so the host stays warm: this test is about the count.
    let manager = sidecars(tmp.path(), exe, Duration::from_secs(600));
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
    let dummy = version_script(tmp.path(), "embroider-plugin 0.1.0 (embroider 0.15.9)");
    let manager = manager_for(config(tmp.path(), dummy));

    let err = manager.ensure_converter(OnnxDevicePolicy::Auto).await.expect_err("the pin refuses it");
    let text = err.to_string();
    match &err {
        OnnxError::VersionMismatch { plugin, expected, found, exe } => {
            assert_eq!(plugin, "embroider");
            assert_eq!(expected, "0.17.1");
            assert_eq!(found, "0.15.9", "the answer names what the binary reports");
            assert!(exe.contains("dummy"), "{exe}");
        }
        other => panic!("a version mismatch, not {other:?}"),
    }
    assert!(text.contains("embroider 0.17.1"), "the refusal is actionable: {text}");
    assert!(text.contains("SILK_EMBROIDER"), "and says how to point Silk at a right one: {text}");
    assert!(text.contains("opticswolf/embroider"), "and names the plugin: {text}");
    assert!(manager.status().await.is_empty(), "nothing was started, so nothing is up");

    // A version that only *starts* with the pin is refused too: 0.17.10 is a
    // different engine, and every graph's space would be wrong.
    let near = version_script(tmp.path(), "embroider-plugin 0.1.0 (embroider 0.17.10)");
    let manager = manager_for(config(tmp.path(), near));
    let err = manager.ensure_converter(OnnxDevicePolicy::Auto).await.expect_err("still refused");
    assert!(matches!(err, OnnxError::VersionMismatch { .. }), "{err:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn discovery_uses_the_installed_weave_plugin_dir_and_refuses_a_missing_exe() {
    // The installed layout Weave's provisioning unpacks:
    // `~/.weave/plugins/opticswolf/embroider/bin/embroider[.exe]`.
    let tmp = tempfile::tempdir().unwrap();
    let name = if cfg!(windows) { "embroider.exe" } else { "embroider" };
    let plugins = tmp.path().join("plugins");
    let installed = plugins.join("opticswolf").join("embroider").join("bin").join(name);
    std::fs::create_dir_all(installed.parent().unwrap()).unwrap();
    // Discovery only looks for the file; `--version` is a separate step.
    std::fs::write(&installed, b"not a program").unwrap();
    let manager = OnnxSidecarManager::with_config(
        Duration::from_secs(600),
        OnnxConfig::default()
            .with_root(tmp.path())
            .discovery_dir(tmp.path().join("state"))
            .plugin_root(&plugins),
    );
    // If the local environment explicitly points at another binary, the
    // environment step wins; otherwise the installed plugin dir is step 2.
    let env_set = std::env::var_os("SILK_EMBROIDER").is_some_and(|value| !value.is_empty());
    if !env_set {
        assert_eq!(manager.discover().expect("the installed plugin"), installed);
    }

    // A configured binary that is not there is an error, never a silent
    // fall-through to whatever `PATH` has.
    let missing = tmp.path().join("nowhere").join(name);
    let manager = OnnxSidecarManager::with_config(
        Duration::from_secs(600),
        OnnxConfig::default()
            .with_root(tmp.path())
            .discovery_dir(tmp.path().join("state"))
            .plugin_root(&plugins)
            .exe(&missing),
    );
    let err = manager.discover().expect_err("a configured binary must exist");
    assert!(matches!(err, OnnxError::NotFound { .. }), "{err:?}");
    assert!(err.to_string().contains(&missing.display().to_string()), "{err}");
    assert!(err.to_string().contains("opticswolf/embroider"), "names the plugin: {err}");
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_stops_an_active_sidecar_inside_the_bound_and_reports_it() {
    let Some(exe) = require_plugin(
        PluginKind::Embroider,
        "shutdown_stops_an_active_sidecar_inside_the_bound_and_reports_it",
    ) else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("silk");
    let runtime = SilkRuntime::builder()
        .config(RuntimeConfig::at(&root).environment_only())
        .handle(tokio::runtime::Handle::current())
        .onnx_config(
            OnnxConfig::default()
                .with_root(&root)
                .plugin(PluginKind::Embroider)
                .discovery_dir(tmp.path().join("discovery"))
                .exe(exe)
                .idle(Duration::from_secs(600)),
        )
        .build()
        .expect("the runtime builds");

    let lease = runtime.onnx.ensure_converter(OnnxDevicePolicy::Auto).await.expect("a host starts");
    let base_url = lease.base_url.clone();
    let status = runtime.status().await;
    assert_eq!(status.onnx.len(), 1, "§17.3 reports the sidecar");
    assert_eq!(status.onnx[0].url, base_url);
    assert_eq!(status.onnx[0].plugin, "embroider");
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

// --------------------------------------------------------------------- C4

/// C4.1: `ShuttingDown` is a state a manager is really in, not a variant
/// nothing constructs. A lease asked for after `shutdown()` returns has to be
/// refused: it may not start a fresh host after step 4 has finished.
#[tokio::test(flavor = "multi_thread")]
async fn a_manager_that_shut_down_starts_no_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let served = Health::serve(healthy("cpu")).await;
    let exe = honest_fake(tmp.path(), "closable-onnx-serve", &announce_and_wait(&served.url));
    let manager = manager_for(config(tmp.path(), exe));
    let lease = manager.ensure_converter(OnnxDevicePolicy::Auto).await.expect("a host starts");
    lease.release().await;
    assert_eq!(manager.shutdown(Duration::from_secs(5)).await, 1, "the host is stopped");
    assert!(manager.status().await.is_empty());

    let err = manager
        .ensure_converter(OnnxDevicePolicy::Auto)
        .await
        .expect_err("a closed manager takes nothing new");
    assert!(matches!(err, OnnxError::ShuttingDown), "not {err:?}");
    assert!(manager.status().await.is_empty(), "and no host was started behind the refusal");
}

/// C4.2: a start in flight holds no slot lock, so a status snapshot answers
/// while the host is still being waited for, and the teardown's own drain is
/// not queued behind it.
#[tokio::test(flavor = "multi_thread")]
async fn a_start_in_flight_does_not_stall_status_or_shutdown() {
    let tmp = tempfile::tempdir().unwrap();
    let marker = tmp.path().join("started");
    let exe =
        honest_fake(tmp.path(), "hung-onnx-serve", &format!("{}{}", record_start(&marker), wait_forever()));
    let mut settings = config(tmp.path(), exe);
    settings.start_timeout = Duration::from_secs(30);
    settings.shutdown_timeout = Duration::from_secs(1);
    let manager = manager_for(settings);

    let asking = tokio::spawn({
        let manager = manager.clone();
        async move { manager.ensure_converter(OnnxDevicePolicy::Cuda).await.map(|lease| lease.base_url.clone()) }
    });
    assert!(wait_for(|| marker.is_file(), Duration::from_secs(10)), "the fake sidecar started");

    // The start is waiting for an announcement that never comes. A snapshot
    // must not wait with it.
    let snapshot = tokio::time::timeout(Duration::from_secs(2), manager.status()).await;
    assert!(snapshot.is_ok(), "a start in flight must not stall `status()`");
    let stopped =
        tokio::time::timeout(Duration::from_secs(3), manager.shutdown(Duration::from_secs(1))).await;
    assert!(stopped.is_ok(), "nor the teardown's own drain");

    // And the start is cancelled rather than left waiting 30 s for a host the
    // shutdown already refused: its lease comes back as an error.
    let asked = tokio::time::timeout(Duration::from_secs(10), asking)
        .await
        .expect("the start is cancelled, not left waiting")
        .expect("the task ran");
    assert!(asked.is_err(), "a cancelled start owes an error, not a host: {asked:?}");
}

/// C4.3: a host that ignores `/admin/shutdown` is killed inside the stop's
/// budget. The courtesy gets about a second; the kill and the reap keep the
/// rest, so the outer bound never cuts the stop before the process is gone.
#[tokio::test(flavor = "multi_thread")]
async fn a_wedged_sidecar_is_killed_inside_the_stop_budget() {
    let tmp = tempfile::tempdir().unwrap();
    let health = Health::serve(healthy("cpu")).await;
    let exe = honest_fake(tmp.path(), "wedged-onnx-serve", &announce_and_wait(&health.url));
    let mut settings = config(tmp.path(), exe);
    settings.shutdown_timeout = Duration::from_millis(1500);
    let bound = settings.shutdown_timeout;
    let manager = manager_for(settings);

    let lease = manager.ensure_converter(OnnxDevicePolicy::Cpu).await.expect("a host starts");
    lease.release().await;
    let pid = manager.status().await[0].pid.expect("the row carries a pid");
    assert!(alive(pid), "the fake host is up");

    let started = Instant::now();
    let stopped = manager.shutdown(bound).await;
    let elapsed = started.elapsed();
    assert_eq!(stopped, 1, "the wedged host is stopped, not abandoned in `Draining`");
    assert!(elapsed < bound, "inside the bound, not cut by it: {elapsed:?}");
    assert!(!alive(pid), "the process was killed and reaped");
    assert!(manager.status().await.is_empty());
}

/// C4.4: a host that died is replaced, not served. A `Ready` slot checks the
/// process before it hands the URL out again, so a crash does not mean a dead
/// endpoint for the next 10 minutes.
#[tokio::test(flavor = "multi_thread")]
async fn a_crashed_sidecar_is_replaced_instead_of_served() {
    let Some(exe) = require_plugin(PluginKind::Embroider, "a_crashed_sidecar_is_replaced_instead_of_served")
    else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let manager = manager_for(config(tmp.path(), exe));
    let first = manager.ensure_converter(OnnxDevicePolicy::Auto).await.expect("a host starts");
    let device = manager.resolved_auto().expect("auto is resolved from /health");
    let pid = manager.status().await[0].pid.expect("the row carries a pid");
    kill(pid);
    assert!(wait_for(|| !alive(pid), Duration::from_secs(10)), "the host crashed");

    // The slot still says `Ready`; the lease it hands out must not be the dead
    // host's endpoint.
    let second = manager.ensure_converter(device.into()).await.expect("a fresh host starts");
    assert_ne!(second.base_url, first.base_url, "the dead host's port is not handed out again");
    let rows = manager.status().await;
    assert_eq!(rows.len(), 1, "one host per resolved device: {rows:?}");
    assert_ne!(rows[0].pid, Some(pid), "the row is the new process: {rows:?}");

    second.release().await;
    first.release().await;
    assert_eq!(manager.shutdown(Duration::from_secs(5)).await, 1);
}

// --------------------------------------------------------------------- H2

/// H2: a sidecar learns its parent is gone from its own stdin, on all three
/// platforms, and not from a signal that follows the OS thread that spawned it.
///
/// The manager writes the token on the host's stdin and then *keeps the pipe
/// open* for the host's whole life, so EOF on it is the parent closing — or
/// dying. The host watches it and stops itself; nothing here depends on
/// `PR_SET_PDEATHSIG` (Linux, per-thread) or on a job object (Windows, killed
/// parents only).
#[tokio::test(flavor = "multi_thread")]
async fn a_sidecar_exits_when_its_parent_closes_its_stdin() {
    use std::io::{BufRead, Write};

    let Some(exe) = require_plugin(PluginKind::Embroider, "a_sidecar_exits_when_its_parent_closes_its_stdin")
    else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let child = std::process::Command::new(exe)
        .args(["--listen", "127.0.0.1:0", "--device", "cpu", "--idle", "0", "--token-stdin"])
        .env("WEAVE_PLUGINS_STATE_DIR", tmp.path())
        .env("WEAVE_STATE_DIR", tmp.path())
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("the sidecar starts");
    // The guard kills it whatever this test says, so a failure leaves no host
    // holding a port.
    let mut child = ChildGuard(child);
    let mut stdin = child.0.stdin.take().expect("its stdin is piped");
    stdin.write_all(b"00112233445566778899aabbccddeeff\n").expect("the token line");
    stdin.flush().expect("flushed");

    let mut announcement = String::new();
    std::io::BufReader::new(child.0.stdout.take().expect("its stdout is piped"))
        .read_line(&mut announcement)
        .expect("the announcement line");
    let announced: serde_json::Value =
        serde_json::from_str(announcement.trim()).expect("the {url, pid} line");
    let url = announced["url"].as_str().expect("the announced url").to_string();
    assert!(health(&url).await.is_ok(), "the host is serving before its parent goes: {url}");

    // The parent goes away. EOF is what it leaves behind.
    drop(stdin);
    let gone = wait_for(|| !matches!(child.0.try_wait(), Ok(None)), Duration::from_secs(20));
    assert!(gone, "the host exited on stdin EOF within 20 s");
}

/// A child process the test owns: killed when the guard drops, whatever the
/// assertions did.
struct ChildGuard(std::process::Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

// --------------------------------------------------------------------- M1

/// M1: the first `auto` is resolved **once**. Two requests racing for it share
/// one host; when both started one, the loser was a second process that had to
/// be stopped — and, if the two landed on different devices, one filed under
/// the other's key, which is a `space` that lies.
#[tokio::test(flavor = "multi_thread")]
async fn the_first_auto_resolves_once_however_many_ask() {
    let tmp = tempfile::tempdir().unwrap();
    let health = Health::serve(healthy("dml")).await;
    let starts = tmp.path().join("starts.txt");
    let body = format!("{}{}", record_start(&starts), announce_and_wait(&health.url));
    let exe = honest_fake(tmp.path(), "counting-onnx-serve", &body);
    let mut settings = config(tmp.path(), exe);
    settings.shutdown_timeout = Duration::from_millis(500);
    let manager = manager_for(settings);

    let (one, two) = tokio::join!(
        manager.ensure_converter(OnnxDevicePolicy::Auto),
        manager.ensure_converter(OnnxDevicePolicy::Auto),
    );
    let one = one.expect("the first lease");
    let two = two.expect("the second lease");
    assert_eq!(one.base_url, two.base_url, "one host serves both requests");
    let rows = manager.status().await;
    assert_eq!(rows.len(), 1, "one sidecar per resolved device: {rows:?}");
    assert_eq!(rows[0].leases, 2);

    // The count is the point: a cold `auto` that is not serialized starts two
    // processes, and the second one is the loser of the race.
    let started = std::fs::read_to_string(&starts).unwrap_or_default();
    assert_eq!(
        started.lines().count(),
        1,
        "the cold `auto` started {} host(s), not one: {:?}",
        started.lines().count(),
        started
    );

    one.release().await;
    two.release().await;
    assert_eq!(manager.shutdown(Duration::from_secs(5)).await, 1);
}

// --------------------------------------------------------------------- M2

/// M2: a host that dies on its way up fails in milliseconds, not at the
/// `START_TIMEOUT` bound. `/health` is retried for a minute because a start is
/// slow; a process that is already gone is not slow, it is over.
#[tokio::test(flavor = "multi_thread")]
async fn a_host_that_dies_on_its_way_up_fails_fast() {
    let tmp = tempfile::tempdir().unwrap();
    // Announces a port nothing serves, then exits: the shape of a host that
    // crashes after the bind and before the router answers.
    let body = format!("{}{}", announce("http://127.0.0.1:9"), exit_now(3));
    let exe = honest_fake(tmp.path(), "crashing-onnx-serve", &body);
    let mut settings = config(tmp.path(), exe);
    settings.start_timeout = Duration::from_secs(20);
    let manager = manager_for(settings);

    let started = Instant::now();
    let err = manager.ensure_converter(OnnxDevicePolicy::Cpu).await.expect_err("a dead host is not a lease");
    let elapsed = started.elapsed();
    // Ten seconds against a twenty second bound: what this rules out is a crash
    // answered at `start_timeout`, not a machine's own pace. The floor is not
    // the manager's to choose — the `--version` probe and the host spawn ahead
    // of the wait, plus one `/health` that spends its whole budget because
    // Windows keeps a dead loopback port hanging instead of refusing it — and
    // under a loaded suite those add up past five.
    assert!(elapsed < Duration::from_secs(10), "a crash must not wait for the bound: {elapsed:?}");
    assert!(err.to_string().contains("exited"), "the failure says what happened: {err}");
    assert!(manager.status().await.is_empty());
}

/// M2: `--version` is the pin's own probe, and a probe that failed did not
/// answer. A binary that prints the right build and exits non-zero is refused.
#[tokio::test(flavor = "multi_thread")]
async fn a_version_probe_that_failed_is_not_an_answer() {
    let tmp = tempfile::tempdir().unwrap();
    let exe = fake(tmp.path(), "failing-onnx-serve", FAKE_VERSION, 1, "");
    let manager = manager_for(config(tmp.path(), exe));

    let err =
        manager.ensure_converter(OnnxDevicePolicy::Cpu).await.expect_err("a failed --version is not a host");
    let text = err.to_string();
    assert!(text.contains("--version"), "the refusal names the probe: {text}");
    // `ExitStatus` prints "exit code: 1" on Windows and "exit status: 1" on Unix.
    assert!(text.contains("exit code") || text.contains("exit status"), "and what it exited with: {text}");
    assert!(manager.status().await.is_empty());
}

/// M2: `/health`'s `device` is what the host really landed on. A word the
/// manager does not know is a refusal, not a silent `cpu`.
#[tokio::test(flavor = "multi_thread")]
async fn a_health_answer_with_an_unknown_device_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let health = Health::serve(healthy("tpu")).await;
    let exe = honest_fake(tmp.path(), "tpu-onnx-serve", &announce_and_wait(&health.url));
    let manager = manager_for(config(tmp.path(), exe));

    let err = manager
        .ensure_converter(OnnxDevicePolicy::Auto)
        .await
        .expect_err("an unknown device is not a CPU host");
    let text = err.to_string();
    assert!(text.contains("tpu"), "the refusal names the word: {text}");
    assert!(text.contains("cpu, cuda, dml"), "and the words it takes: {text}");
    assert!(manager.status().await.is_empty(), "nothing was filed under a guessed device");
}

// ------------------------------------------------------- discovery and bobine

/// A running plugin found through its discovery file is joined, not duplicated
/// — after the recorded pid is alive and `/health` answers — and a joined host
/// is never stopped by Silk. A stale dead-pid record is removed instead.
#[tokio::test(flavor = "multi_thread")]
async fn a_discovered_running_host_is_joined_and_never_stopped_by_silk() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("discovery");
    std::fs::create_dir_all(&dir).unwrap();
    let served = Health::serve(healthy("cpu")).await;
    let record = serde_json::json!({
        "url": served.url,
        "pid": std::process::id(),
        "version": "0.1.0",
        "engine_version": silk_runtime::EXPECTED_EMBROIDER_VERSION,
        "ort_version": null,
        "started_at": 1,
    });
    std::fs::write(dir.join("embroider.json"), record.to_string()).unwrap();
    let manager = OnnxSidecarManager::with_config(
        Duration::from_secs(600),
        OnnxConfig::default()
            .with_root(tmp.path())
            .plugin(PluginKind::Embroider)
            .discovery_dir(&dir)
            .idle(Duration::from_secs(600)),
    );

    let lease = manager.ensure_converter(OnnxDevicePolicy::Auto).await.expect("joins the running host");
    assert_eq!(lease.base_url, served.url);
    let rows = manager.status().await;
    assert_eq!(rows.len(), 1, "one row for the joined host: {rows:?}");
    assert_eq!(rows[0].pid, Some(std::process::id()));
    assert_eq!(rows[0].plugin, "embroider");
    lease.release().await;
    assert_eq!(manager.shutdown(Duration::from_secs(5)).await, 0, "a joined host is not Silk's to stop");
    assert!(health(&served.url).await.is_ok(), "the external host is still serving");
    assert!(manager.status().await.is_empty());

    // A record whose pid is gone is stale (removed), and with no binary to
    // spawn the manager fails naming the plugin instead of trusting the file.
    let stale = serde_json::json!({"url": served.url, "pid": u32::MAX, "version": "0.1.0"});
    std::fs::write(dir.join("embroider.json"), stale.to_string()).unwrap();
    let manager = OnnxSidecarManager::with_config(
        Duration::from_secs(600),
        OnnxConfig::default()
            .with_root(tmp.path())
            .plugin(PluginKind::Embroider)
            .discovery_dir(&dir)
            .exe(tmp.path().join("nowhere").join("embroider")),
    );
    let err =
        manager.ensure_converter(OnnxDevicePolicy::Auto).await.expect_err("the stale record is ignored");
    assert!(matches!(err, OnnxError::NotFound { .. }), "{err:?}");
    assert!(!dir.join("embroider.json").exists(), "the dead pid's record is removed");
}

/// bobine has its own `/health` shape (`engine`, `bobine_version`,
/// `embroider_version`, `warm_converters[]`): the manager accepts it and
/// refuses a mismatched embroider version.
#[tokio::test(flavor = "multi_thread")]
async fn a_bobine_host_is_checked_by_its_own_health_shape() {
    let tmp = tempfile::tempdir().unwrap();
    let served = Health::serve(bobine_healthy("cpu")).await;
    let exe = fake(tmp.path(), "bobine-honest", BOBINE_FAKE_VERSION, 0, &announce_and_wait(&served.url));
    let manager = manager_for(config_for(tmp.path(), PluginKind::Bobine, exe));
    let lease = manager.ensure_converter(OnnxDevicePolicy::Auto).await.expect("the bobine shape is accepted");
    assert_eq!(lease.base_url, served.url);
    let rows = manager.status().await;
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].plugin, "bobine");
    assert_eq!(rows[0].engine_version, silk_runtime::EXPECTED_EMBROIDER_VERSION);
    let body = lease.health().await.expect("the lease reads /health");
    assert_eq!(body["engine"], "bobine");
    assert_eq!(body["warm_converters"].as_array().map(Vec::len), Some(0));
    lease.release().await;
    assert_eq!(manager.shutdown(Duration::from_secs(5)).await, 1);

    let wrong = serde_json::json!({
        "ok": true, "engine": "bobine", "engine_version": "0.13.0",
        "bobine_version": "0.13.0", "embroider_version": "0.15.9",
        "device": "cpu", "requested_device": "auto", "warm_converters": []
    });
    let served = Health::serve(wrong).await;
    let exe = fake(tmp.path(), "bobine-wrong", BOBINE_FAKE_VERSION, 0, &announce_and_wait(&served.url));
    let manager = manager_for(config_for(tmp.path(), PluginKind::Bobine, exe));
    let err =
        manager.ensure_converter(OnnxDevicePolicy::Auto).await.expect_err("another embroider is refused");
    let text = err.to_string();
    assert!(text.contains("embroider_version"), "the refusal names bobine's field: {text}");
    assert!(text.contains("0.17.1"), "and the version it needs: {text}");
}

/// Decision #1: a locally spawned embroider has open loopback admin routes and
/// is started without `--token-stdin` (and gets no token line on stdin); a
/// spawned bobine still receives its minted token over stdin.
#[tokio::test(flavor = "multi_thread")]
async fn embroider_spawns_without_token_stdin_and_bobine_with_it() {
    let tmp = tempfile::tempdir().unwrap();

    let served = Health::serve(healthy("cpu")).await;
    let args = tmp.path().join("embroider-args.txt");
    let body = format!("{}{}", record_args(&args), announce_and_wait(&served.url));
    let exe = honest_fake(tmp.path(), "embroider-args", &body);
    let manager = manager_for(config(tmp.path(), exe));
    let lease = manager.ensure_converter(OnnxDevicePolicy::Cpu).await.expect("embroider starts");
    let recorded = std::fs::read_to_string(&args).unwrap_or_default();
    assert!(recorded.contains("--listen"), "the spawn args were recorded: {recorded:?}");
    assert!(
        !recorded.contains("--token-stdin"),
        "embroider's loopback admin is open, so it gets no --token-stdin: {recorded:?}"
    );
    lease.release().await;
    assert_eq!(manager.shutdown(Duration::from_secs(5)).await, 1);

    let served = Health::serve(bobine_healthy("cpu")).await;
    let args = tmp.path().join("bobine-args.txt");
    let token_file = tmp.path().join("bobine-token.txt");
    let body =
        format!("{}{}{}", record_args(&args), read_stdin_token(&token_file), announce_and_wait(&served.url));
    let exe = fake(tmp.path(), "bobine-args", BOBINE_FAKE_VERSION, 0, &body);
    let manager = manager_for(config_for(tmp.path(), PluginKind::Bobine, exe));
    let lease = manager.ensure_converter(OnnxDevicePolicy::Cpu).await.expect("bobine starts");
    let recorded = std::fs::read_to_string(&args).unwrap_or_default();
    assert!(recorded.contains("--token-stdin"), "bobine reads its token over stdin: {recorded:?}");
    let token = std::fs::read_to_string(&token_file).unwrap_or_default();
    let token = token.trim();
    assert_eq!(token.len(), 64, "bobine read a 64-hex token line from stdin: {token:?}");
    assert!(token.chars().all(|c| c.is_ascii_hexdigit()), "not hex: {token:?}");
    lease.release().await;
    assert_eq!(manager.shutdown(Duration::from_secs(5)).await, 1);
}

/// Live check against the real `bobine-plugin`: its `--version` line parses,
/// its own `/health` shape passes the pin, and shutdown stops it. Skips with a
/// message when the plugin or its ONNX Runtime library is not installed.
#[tokio::test(flavor = "multi_thread")]
async fn the_real_bobine_plugin_starts_and_reports_its_own_health() {
    let Some(exe) =
        require_plugin(PluginKind::Bobine, "the_real_bobine_plugin_starts_and_reports_its_own_health")
    else {
        return;
    };
    if !ort_available() {
        eprintln!(
            "skipping the_real_bobine_plugin_starts_and_reports_its_own_health: no ONNX Runtime \
             library found (set ORT_DYLIB_PATH or install opticswolf/embroider with its library)"
        );
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let manager = manager_for(config_for(tmp.path(), PluginKind::Bobine, exe));
    let lease = manager.ensure_converter(OnnxDevicePolicy::Auto).await.expect("bobine starts");
    let body = lease.health().await.expect("bobine /health");
    assert_eq!(body["engine"], "bobine");
    assert_eq!(body["bobine_version"], silk_runtime::EXPECTED_BOBINE_VERSION);
    assert_eq!(body["embroider_version"], silk_runtime::EXPECTED_EMBROIDER_VERSION);
    assert!(body["warm_converters"].is_array(), "{body}");
    lease.release().await;
    assert_eq!(manager.shutdown(Duration::from_secs(5)).await, 1);
}

// ------------------------------------------------------------------ fakes

/// A manager over a fresh `config`.
fn manager_for(config: OnnxConfig) -> OnnxSidecarManager {
    let idle = config.idle.unwrap_or(Duration::from_secs(600));
    OnnxSidecarManager::with_config(idle, config)
}

/// The knobs every test here starts from: the binary under test, a long idle,
/// and an isolated discovery directory under *root*.
fn config(root: &Path, exe: PathBuf) -> OnnxConfig {
    config_for(root, PluginKind::Embroider, exe)
}

fn config_for(root: &Path, plugin: PluginKind, exe: PathBuf) -> OnnxConfig {
    OnnxConfig::default()
        .with_root(root)
        .plugin(plugin)
        .exe(exe)
        .idle(Duration::from_secs(600))
        .discovery_dir(root.join("discovery"))
}

/// A `/health` answer a fake `embroider` host gives: the fields `start()` reads.
fn healthy(device: &str) -> serde_json::Value {
    serde_json::json!({
        "ok": true,
        "engine": "embroider",
        "device": device,
        "engine_version": silk_runtime::EXPECTED_EMBROIDER_VERSION,
        "providers": [],
        "views": [],
        "pins": [],
    })
}

/// A `/health` answer a fake `bobine-plugin` host gives: its own shape.
fn bobine_healthy(device: &str) -> serde_json::Value {
    serde_json::json!({
        "ok": true,
        "status": "ok",
        "engine": "bobine",
        "engine_version": silk_runtime::EXPECTED_BOBINE_VERSION,
        "crate_version": "0.1.0",
        "bobine_version": silk_runtime::EXPECTED_BOBINE_VERSION,
        "embroider_version": silk_runtime::EXPECTED_EMBROIDER_VERSION,
        "providers": [],
        "device": device,
        "requested_device": "auto",
        "warm_converters": [],
    })
}

/// The HTTP half of a fake host, served by the test.
///
/// A fake process announces whatever URL it is told, so the answers can be
/// the ones no real host gives: a device the pin does not know, a
/// `/admin/shutdown` that never completes.
struct Health {
    url: String,
    stop: tokio::sync::watch::Sender<bool>,
    task: tokio::task::JoinHandle<()>,
}

impl Health {
    async fn serve(body: serde_json::Value) -> Health {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.expect("a loopback port");
        let address = listener.local_addr().expect("the bound address");
        let (stop, mut stopped) = tokio::sync::watch::channel(false);
        let answer = body.to_string();
        let task = tokio::spawn(async move {
            loop {
                let accepted = tokio::select! {
                    _ = stopped.changed() => break,
                    accepted = listener.accept() => accepted,
                };
                let Ok((mut socket, _)) = accepted else { break };
                let answer = answer.clone();
                tokio::spawn(async move {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let mut request = vec![0u8; 2048];
                    let read = socket.read(&mut request).await.unwrap_or(0);
                    if read == 0 {
                        return;
                    }
                    let head = String::from_utf8_lossy(&request[..read]).to_string();
                    if !head.starts_with("GET /health") && !head.starts_with("GET /v1/models") {
                        // A stop that never comes: the manager's own bound is
                        // what has to end it, not a courtesy answer.
                        tokio::time::sleep(Duration::from_secs(3600)).await;
                        return;
                    }
                    let response = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                         content-length: {}\r\nconnection: close\r\n\r\n{answer}",
                        answer.len()
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        });
        Health { url: format!("http://{address}"), stop, task }
    }
}

impl Drop for Health {
    fn drop(&mut self) {
        self.stop.send_replace(true);
        self.task.abort();
    }
}

/// The pin a fake reports at `--version`.
const FAKE_VERSION: &str = "embroider-plugin 0.1.0 (embroider 0.17.1)";
const BOBINE_FAKE_VERSION: &str = "bobine-plugin 0.1.0 (bobine 0.13.0, embroider 0.17.1)";

/// A fake plugin as a script: a real process that answers `--version` (the
/// pin's own probe) and then runs `body`.
///
/// A script and not a second Rust build: what these tests need is a process
/// the manager really spawns, kills and reaps, and the answers can come from
/// the test's own [`Health`].
fn honest_fake(dir: &Path, name: &str, body: &str) -> PathBuf {
    fake(dir, name, FAKE_VERSION, 0, body)
}

/// [`honest_fake`], with the version line and its exit code in the test's
/// hands.
fn fake(dir: &Path, name: &str, version: &str, version_exit: u32, body: &str) -> PathBuf {
    let (path, text) = if cfg!(windows) {
        let text = format!(
            "@echo off\r\nif \"%1\"==\"--version\" goto silkfake_version\r\n{}\r\nexit /b 0\r\n\
             :silkfake_version\r\necho {version}\r\nexit /b {version_exit}\r\n",
            body.replace('\n', "\r\n")
        );
        (dir.join(format!("{name}.cmd")), text)
    } else {
        let text = format!(
            "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then\n  echo '{version}'\n  exit {version_exit}\nfi\n{body}\n"
        );
        (dir.join(name), text)
    };
    std::fs::write(&path, text).expect("the fake sidecar script");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("executable");
    }
    path
}

/// "Announce this URL and stay up": `start()` reads the line and then polls
/// `/health`, so a fake has to outlive the announcement.
fn announce_and_wait(url: &str) -> String {
    format!("{}{}", announce(url), wait_forever())
}

/// The `{url}` line a host prints first. `sh` strips bare double quotes, so
/// the Unix line is single-quoted; `cmd`'s `echo` prints them as they are.
fn announce(url: &str) -> String {
    if cfg!(windows) {
        format!("echo {{\"url\":\"{url}\"}}\n")
    } else {
        format!("echo '{{\"url\":\"{url}\"}}'\n")
    }
}

/// A line in a file, so a test can see that the process really ran.
fn record_start(marker: &Path) -> String {
    #[cfg(windows)]
    {
        format!("echo started>>\"{}\"\n", marker.display())
    }
    #[cfg(unix)]
    {
        format!("echo started >> '{}'\n", marker.display())
    }
}

/// Record the fake host's arguments, one line, so a test can see how Silk
/// spawned it.
fn record_args(marker: &Path) -> String {
    #[cfg(windows)]
    {
        format!(">\"{}\" echo %*\n", marker.display())
    }
    #[cfg(unix)]
    {
        format!("printf '%s\\n' \"$@\" > '{}'\n", marker.display())
    }
}

/// Read the token line Silk writes to stdin and save it, so a test can assert
/// what the host received.
fn read_stdin_token(marker: &Path) -> String {
    #[cfg(windows)]
    {
        format!(
            "set \"SILK_TOKEN=\"\r\nset /p SILK_TOKEN=\r\n>\"{}\" echo(%SILK_TOKEN%\r\n",
            marker.display()
        )
    }
    #[cfg(unix)]
    {
        format!("IFS= read -r SILK_TOKEN || true\nprintf '%s' \"$SILK_TOKEN\" > '{}'\n", marker.display())
    }
}

/// The body of a script that never announces, or never exits.
fn wait_forever() -> String {
    if cfg!(windows) {
        "ping -n 60 127.0.0.1 >NUL\n".to_string()
    } else {
        "sleep 60\n".to_string()
    }
}

/// The fragment that ends a script with `code`.
fn exit_now(code: u32) -> String {
    if cfg!(windows) {
        format!("exit /b {code}\n")
    } else {
        format!("exit {code}\n")
    }
}

/// Whether a pid is still in the process table, without a syscall of our own.
fn alive(pid: u32) -> bool {
    #[cfg(windows)]
    {
        let out = std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
            .output()
            .expect("tasklist runs");
        String::from_utf8_lossy(&out.stdout).contains(&format!("\"{pid}\""))
    }
    #[cfg(unix)]
    {
        // Not `kill -0`: it succeeds on a zombie, and a killed host stays one
        // until the manager reaps it, which is the very thing being tested.
        let out = std::process::Command::new("ps")
            .args(["-o", "stat=", "-p", &pid.to_string()])
            .output()
            .expect("ps runs");
        let stat = String::from_utf8_lossy(&out.stdout);
        let stat = stat.trim();
        !stat.is_empty() && !stat.starts_with('Z')
    }
}

/// Kill a pid from outside the manager: a crash, which is what a slot has to
/// notice.
fn kill(pid: u32) {
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("taskkill")
            .args(["/F", "/PID", &pid.to_string()])
            .output()
            .expect("taskkill runs");
    }
    #[cfg(unix)]
    {
        let _ = std::process::Command::new("kill").args(["-9", &pid.to_string()]).status();
    }
}

/// Poll `ready` until it is true or `bound` runs out.
fn wait_for(mut ready: impl FnMut() -> bool, bound: Duration) -> bool {
    let deadline = Instant::now() + bound;
    while Instant::now() < deadline {
        if ready() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    ready()
}

/// A stand-in for a plugin whose `--version` says whatever the test wants. A
/// script, because the point is a *binary that lies*, not a second Rust build.
fn version_script(dir: &Path, reported: &str) -> PathBuf {
    fake_version_script(dir, reported, 0, "")
}

fn fake_version_script(dir: &Path, reported: &str, exit: u32, body: &str) -> PathBuf {
    #[cfg(windows)]
    let path = dir.join(format!("dummy-{}.cmd", reported.len()));
    #[cfg(unix)]
    let path = dir.join(format!("dummy-{}", reported.len()));
    if cfg!(windows) {
        std::fs::write(&path, format!("@echo off\r\necho {reported}\r\nexit /b {exit}\r\n{body}"))
            .expect("the dummy script");
    } else {
        std::fs::write(&path, format!("#!/bin/sh\necho '{reported}'\nexit {exit}\n{body}"))
            .expect("the dummy script");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("executable");
        }
    }
    path
}
