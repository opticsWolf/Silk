// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Live gate for the session database's server (M1b): `canette` when available,
//! otherwise `okf serve --mode session`.
//!
//! Run with SILK_CANETTE set to test the canette path, and without it (only
//! SILK_OKF set) to test the okf fallback:
//!
//! ```text
//! SILK_CANETTE=/path/to/canette SILK_OKF=/path/to/okf \
//!     cargo test -p silk-okf --test session_gate -- --ignored --nocapture --test-threads=1
//! ```
//!
//! `SILK_EXPECT_SESSION_SERVER=canette|okf` makes the test assert which server
//! was used, so CI cannot silently test the wrong path.

use std::time::{Duration, Instant};

use silk_okf::contract::TranscriptCreateParams;
use silk_okf::{DaemonOptions, Error, OkfDaemonManager};

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.trim().is_empty())
}

fn timeout() -> Duration {
    Duration::from_secs(env("SILK_TEST_TIMEOUT_SECS").and_then(|value| value.parse().ok()).unwrap_or(60))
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

#[tokio::test]
#[ignore = "starts canette or okf serve --mode session (SILK_CANETTE / SILK_OKF)"]
async fn live_session_server_serves_session_ops_and_refuses_graph_ops() {
    let project = tempfile::TempDir::new().expect("a temporary project");
    let db = project.path().join(".silk").join("session.okf");
    std::fs::create_dir_all(db.parent().expect("a session folder")).expect("the session folder");

    let manager = OkfDaemonManager::with_options(DaemonOptions {
        idle_exit: Duration::from_secs(3),
        start_timeout: timeout(),
        ..DaemonOptions::default()
    });
    let daemon = manager.ensure_session(&db).await.expect("a session server starts");
    let binary = daemon.binary().expect("Silk started the session server").clone();
    println!("session server: {} at {}", binary.describe(), binary.path.display());
    assert!(daemon.owned(), "nobody else served this session database");
    match env("SILK_EXPECT_SESSION_SERVER").as_deref() {
        Some("canette") => assert!(binary.is_canette(), "expected canette, used {}", binary.path.display()),
        Some("okf") => assert!(!binary.is_canette(), "expected okf fallback, used {}", binary.path.display()),
        Some(other) => panic!("SILK_EXPECT_SESSION_SERVER must be canette or okf, got {other:?}"),
        None => {}
    }

    let health = daemon.health().await.expect("/health answers");
    assert_eq!(health.contract.as_deref(), Some(silk_okf::CONTRACT));
    assert_eq!(
        health.rest.get("mode").and_then(|mode| mode.as_str()),
        Some("session"),
        "a session server names itself in /health: {:?}",
        health.rest
    );
    assert_eq!(health.leases, Some(1), "Silk holds exactly one lease");

    // A session op works on both servers.
    let ops = daemon.ops();
    let created = ops
        .transcript_create(&TranscriptCreateParams {
            title: Some("session gate".into()),
            agent: Some("silk".into()),
            ..Default::default()
        })
        .await
        .expect("transcript_create answers");
    assert!(!created.conv_id.is_empty(), "a conversation id came back");

    // A graph op sent to the session server is a typed Silk bug, not a retry.
    let params = serde_json::Map::from_iter([("directory_id".to_string(), serde_json::json!("root"))]);
    let err = ops.call_raw("list_directory", &params).await.expect_err("session mode refuses graph ops");
    assert!(matches!(err, Error::SessionModeRefused { .. }), "{err:?}");
    assert_eq!(err.code(), Some("FEATURE_DISABLED"));
    assert_eq!(err.category(), Some(okfgraph::error::ErrorCategory::FeatureDisabled));
    assert!(err.to_string().contains("Silk bug"), "{err}");
    assert!(err.fix().contains("not a retry"), "{}", err.fix());

    let stops = manager.shutdown().await;
    assert_eq!(stops.len(), 1);
    assert_eq!(stops[0].1, silk_okf::Stop::Released, "nothing else needed it");
    eventually("the record to be removed by the idle exit", Duration::from_secs(30), || {
        silk_okf::DiscoveryRecord::read(&db).expect("the record reads").is_none()
    })
    .await;
}
