// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! How a session database server is started, and how long Silk waits for it.
//!
//! This is a leaf module: [`DaemonOptions`] is read by both the manager and the
//! start handshake, so keeping it here lets the handshake depend on the options
//! without depending on the manager that owns it.

use std::path::PathBuf;
use std::time::Duration;

/// The name a lease carries: what the daemon's `/health` and its logs show
/// (OKF-6's `client` field).
pub const CLIENT_NAME: &str = "weave-gpui";

/// How long discovery may take: long enough for a loopback `/health`, short
/// enough that "no owner" stays a decision rather than a wait (§12.2).
pub const DISCOVER_TIMEOUT: Duration = Duration::from_millis(300);

/// How long a spawned owner may take to publish its record. A cold graph on a
/// slow disk is seconds, not minutes, but LadybugDB's first open can be slow;
/// the owner either writes the record or exits with something to say.
pub const START_TIMEOUT: Duration = Duration::from_secs(60);

/// How long Silk's daemons linger with nobody attached (they are started with
/// `--idle-exit`). Comfortably longer than a lease's 60 s ttl, so a live lease
/// always outlasts the window.
pub const DEFAULT_IDLE_EXIT: Duration = Duration::from_secs(600);

/// How a daemon is started, and how long Silk waits for it.
#[derive(Clone, Debug)]
pub struct DaemonOptions {
    /// `okf serve --idle-exit`: Silk never has to stop an owner (§12.2).
    pub idle_exit: Duration,
    /// How long discovery gets (`OkfClient::connect`).
    pub discover_timeout: Duration,
    /// How long a spawned owner gets to publish its record.
    pub start_timeout: Duration,
    /// The name a lease carries.
    pub client: String,
    /// `okf` to run as the session fallback. `None` resolves `SILK_OKF`, the
    /// sidecar folder, then `PATH`.
    pub exe: Option<PathBuf>,
    /// `canette` to run for the workspace session database. `None` resolves
    /// `SILK_CANETTE`, the sidecar folder, then `PATH`, and falls back to
    /// `okf serve --mode session` when no `canette` is found.
    pub canette: Option<PathBuf>,
    /// Where the owner's log goes, when it should be kept.
    pub log: Option<PathBuf>,
}

impl Default for DaemonOptions {
    fn default() -> Self {
        DaemonOptions {
            idle_exit: DEFAULT_IDLE_EXIT,
            discover_timeout: DISCOVER_TIMEOUT,
            start_timeout: START_TIMEOUT,
            client: CLIENT_NAME.to_string(),
            exe: None,
            canette: None,
            log: None,
        }
    }
}
