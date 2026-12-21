// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `OkfDaemonManager`: one `okf serve` per graph database (§12.2, OKF-6).
//!
//! LadybugDB locks its file, so a database has exactly one owner and every
//! client in the machine shares it: the `okf` CLI, `okf-mcp` in an IDE, another
//! Weave window, and Silk. The manager's job is therefore not "start a server"
//! but **find the owner and attach to it**, and start one only when nobody has
//! it:
//!
//! 1. `ensure(db)` asks `OkfClient::connect(db, 300 ms)`, which reads
//!    `<db>.serve.json` and believes it only if `/health` answers **for that
//!    database** — a record left behind by a killed owner is ignored, and a
//!    reused pid cannot fool it. A live daemon is used whoever started it.
//! 2. No owner: the manager runs `okf serve --db-path <db> --settings <file>
//!    serve --port 0 --idle-exit <secs>`. `--port 0` makes the owner pick a
//!    free port and publish it; the record is written atomically *after* the
//!    lock is held, so waiting for the file to exist is waiting for readiness.
//! 3. Another process holding the lock: `okf serve` exits with code 3 and one
//!    JSON line on stderr naming the holder. The manager connects to the holder
//!    instead of retrying. An owner Silk started writes its stderr to a file
//!    beside its record (`<db>.serve.err.log`, see `stderr_path` below) rather than
//!    to a pipe of Silk's, because it outlives Silk (N13); one somebody else
//!    started is read through its record and `/health` alone.
//! 4. Attached, it takes a lease (OKF-6, [`crate::lease`]) so the daemon knows
//!    a Silk window needs it. **It never kills a daemon**: Silk's daemons carry
//!    `--idle-exit` and leave by themselves once no lease, no job and no request
//!    remain, while a daemon a person started by hand keeps running after Weave
//!    closes.
//!
//! The key is the canonical database path ([`crate::paths::canonical`]), so two
//! nodes naming one graph through different spellings share one daemon, one
//! lease and one client.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use okfgraph::client::OkfClient;
use okfgraph::meta::contract::{Health, PinReport};

use crate::binary::OkfBinary;
use crate::discovery::DiscoveryRecord;
use crate::error::{Error, Result};
use crate::handshake::{Found, Role, StartHandshake};
use crate::lanes::LaneConfig;
use crate::lease::{Attachments, LeaseKeeper};
use crate::log_tail::Tail;
use crate::ops::Ops;
use crate::paths;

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
    /// `okf` to run. `None` resolves per §12.2 on every start.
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

/// The manager: cheap to clone, one per Silk process.
#[derive(Clone)]
pub struct OkfDaemonManager {
    inner: Arc<Inner>,
}

struct Inner {
    options: DaemonOptions,
    /// One slot per canonical database path. A slot's gate is held across a
    /// start, so two nodes asking for one graph at once start one daemon and
    /// both get it.
    slots: tokio::sync::Mutex<HashMap<PathBuf, Arc<Slot>>>,
}

#[derive(Default)]
struct Slot {
    gate: tokio::sync::Mutex<Option<Daemon>>,
}

impl Default for OkfDaemonManager {
    fn default() -> Self {
        OkfDaemonManager::new()
    }
}

impl OkfDaemonManager {
    /// A manager with §12.2's defaults.
    pub fn new() -> OkfDaemonManager {
        OkfDaemonManager::with_options(DaemonOptions::default())
    }

    pub fn with_options(options: DaemonOptions) -> OkfDaemonManager {
        OkfDaemonManager {
            inner: Arc::new(Inner { options, slots: tokio::sync::Mutex::new(HashMap::new()) }),
        }
    }

    pub fn options(&self) -> &DaemonOptions {
        &self.inner.options
    }

    /// The live owner of `db`, started on okfgraph's defaults if there is none.
    ///
    /// This is the knowledge-graph path: `okf` is looked up and started in its
    /// full mode. The session database uses [`ensure_session`](Self::ensure_session).
    pub async fn ensure(&self, db: &Path) -> Result<Daemon> {
        self.ensure_role(db, None, Role::Graph).await
    }

    /// The live owner of a **session** database (`<workspace>/.silk/session.okf`,
    /// M1b): `canette` is preferred, with `okf serve --mode session` as the
    /// fallback when no `canette` is found. A live owner is attached to
    /// whoever started it.
    pub async fn ensure_session(&self, db: &Path) -> Result<Daemon> {
        self.ensure_role(db, None, Role::Session).await
    }

    /// The live owner of `db`, checked against a lane (§12.3).
    ///
    /// A daemon that is already up keeps the lane it was started with — another
    /// window may own it — so `lane` is not applied to it; instead its
    /// `/health.pins` are compared with the lane, and a disagreement is the
    /// typed refusal the node turns into *Re-embed*. A daemon this call starts
    /// is started with `lane`'s settings file.
    pub async fn ensure_with(&self, db: &Path, lane: Option<&LaneConfig>) -> Result<Daemon> {
        self.ensure_role(db, lane, Role::Graph).await
    }

    async fn ensure_role(&self, db: &Path, lane: Option<&LaneConfig>, role: Role) -> Result<Daemon> {
        if let Some(lane) = lane {
            // Refuse an impossible lane before a process is started: okfgraph's
            // own validation, in okf's words.
            lane.validate()?;
        }
        let key = paths::canonical(db);
        let slot = self.slot(&key).await;
        let mut gate = slot.gate.lock().await;
        if let Some(existing) = gate.as_ref() {
            if existing.alive().await {
                if let Some(lane) = lane {
                    existing.check_pins(lane).await?;
                }
                return Ok(existing.clone());
            }
            // The owner went away under us (a person stopped it, a crash):
            // forget it and start again.
            *gate = None;
        }
        let daemon = self.attach(&key, lane, role).await?;
        *gate = Some(daemon.clone());
        Ok(daemon)
    }

    /// What Silk is attached to, one entry per graph, without starting anything.
    pub async fn status(&self) -> Vec<DaemonStatus> {
        let slots: Vec<Arc<Slot>> = {
            let map = self.inner.slots.lock().await;
            map.values().cloned().collect()
        };
        let mut out = Vec::new();
        for slot in slots {
            let gate = slot.gate.lock().await;
            if let Some(daemon) = gate.as_ref() {
                out.push(daemon.status().await);
            }
        }
        out.sort_by(|left, right| left.db.cmp(&right.db));
        out
    }

    /// Teardown (§4.1): give every lease back, and let the daemons go.
    ///
    /// Nothing is killed. A daemon Silk started exits on its own `--idle-exit`
    /// once the lease is gone and no job runs; one that is kept up by another
    /// client, or by a job, stays up and says so in the returned [`Stop`].
    pub async fn shutdown(&self) -> Vec<(PathBuf, Stop)> {
        let slots: Vec<(PathBuf, Arc<Slot>)> = {
            let map = self.inner.slots.lock().await;
            map.iter().map(|(key, slot)| (key.clone(), slot.clone())).collect()
        };
        let mut out = Vec::new();
        for (key, slot) in slots {
            let daemon = slot.gate.lock().await.take();
            if let Some(daemon) = daemon {
                let stop = daemon.release().await;
                out.push((key, stop));
            }
        }
        self.inner.slots.lock().await.clear();
        out
    }

    async fn slot(&self, key: &Path) -> Arc<Slot> {
        let mut map = self.inner.slots.lock().await;
        map.entry(key.to_path_buf()).or_default().clone()
    }

    /// Discover a live owner, or start one.
    async fn attach(&self, db: &Path, lane: Option<&LaneConfig>, role: Role) -> Result<Daemon> {
        match self.discover(db).await? {
            Some(daemon) => {
                if role == Role::Session {
                    eprintln!("Silk: session database {} uses live owner at {}", db.display(), daemon.url());
                }
                if let Some(lane) = lane {
                    daemon.check_pins(lane).await?;
                }
                Ok(daemon)
            }
            None => self.start(db, lane, role).await,
        }
    }

    /// A live owner for `db`, `None` when nobody serves it (§12.2 step 1).
    async fn discover(&self, db: &Path) -> Result<Option<Daemon>> {
        let Some(text) = db.to_str() else { return Ok(None) };
        match OkfClient::connect(text, self.inner.options.discover_timeout).await {
            Ok(Some(client)) => {
                let found = Found::discovered(db, client)?;
                Ok(Some(self.attach_record(db, found, &Tail::default()).await?))
            }
            Ok(None) => Ok(None),
            // CONTRACT_MISMATCH is not "no owner": that daemon holds the lock,
            // and starting a second one would only meet it.
            Err(err) => Err(err.into()),
        }
    }

    /// Start `okf serve` for `db` and attach to it (§12.2 steps 2-3): the
    /// handshake ([`StartHandshake`]) settles on an owner, the manager leases it.
    async fn start(&self, db: &Path, lane: Option<&LaneConfig>, role: Role) -> Result<Daemon> {
        let handshake = StartHandshake::prepare(db, lane, &self.inner.options, role).await?;
        let (found, tail) = handshake.run().await?;
        self.attach_record(db, found, &tail).await
    }

    async fn attach_record(&self, db: &Path, found: Found, tail: &Tail) -> Result<Daemon> {
        let Found { client, record, owned, probed } = found;
        let lease = LeaseKeeper::take(client.clone(), &self.inner.options.client).await.map_err(|err| {
            // The owner answered `/health` but would not lease: say what its
            // stderr added, if this start produced it.
            match tail.read() {
                Some(text) if !text.trim().is_empty() => Error::StartTimeout {
                    db: db.to_path_buf(),
                    waited: self.inner.options.start_timeout,
                    detail: format!("{err}; okf serve said: {text}"),
                },
                _ => err,
            }
        })?;
        Ok(Daemon(Arc::new(DaemonInner {
            db: db.to_path_buf(),
            record,
            ops: Ops::new(client),
            lease,
            owned,
            probed,
        })))
    }
}

/// One attached `okf serve`. Cloning is cheap; every clone shares the lease, so
/// a graph with four nodes on it holds one lease.
#[derive(Clone)]
pub struct Daemon(Arc<DaemonInner>);

struct DaemonInner {
    db: PathBuf,
    record: DiscoveryRecord,
    ops: Ops,
    lease: LeaseKeeper,
    /// Whether this process started the daemon (a hint for status and for
    /// shutdown: a daemon someone else started is never Silk's to stop).
    owned: bool,
    probed: Option<OkfBinary>,
}

impl Daemon {
    /// The canonical database path this daemon owns.
    pub fn db(&self) -> &Path {
        &self.0.db
    }

    /// The address it answers on.
    pub fn url(&self) -> &str {
        &self.0.record.url
    }

    pub fn record(&self) -> &DiscoveryRecord {
        &self.0.record
    }

    /// The typed ops of this graph (§12.4).
    pub fn ops(&self) -> Ops {
        self.0.ops.clone()
    }

    /// Whether Silk started this daemon.
    pub fn owned(&self) -> bool {
        self.0.owned
    }

    /// The binary Silk started it with, when it was Silk's start.
    pub fn binary(&self) -> Option<&OkfBinary> {
        self.0.probed.as_ref()
    }

    /// The lease Silk holds on it (OKF-6).
    pub fn lease_id(&self) -> Option<String> {
        self.0.lease.lease_id()
    }

    pub async fn health(&self) -> Result<Health> {
        self.0.ops.health().await
    }

    /// `/health.pins`, the graph's space beside the engine's (OKF-8).
    pub async fn pins(&self) -> Result<Option<PinReport>> {
        Ok(self.health().await?.pins)
    }

    /// Refuse `lane` when the graph is pinned to another space (§12.3).
    pub async fn check_pins(&self, lane: &LaneConfig) -> Result<()> {
        let health = self.health().await?;
        lane.check_pins(&health)
    }

    /// Whether the owner still answers for this database.
    pub async fn alive(&self) -> bool {
        match self.health().await {
            Ok(health) => {
                let serves = paths::same_file(Path::new(&health.db_path), &self.0.db);
                serves && health.contract.as_deref().is_some_and(okfgraph::meta::ops::contract_compatible)
            }
            Err(_) => false,
        }
    }

    /// What this daemon is doing, for a status field.
    pub async fn status(&self) -> DaemonStatus {
        let health = self.health().await.ok();
        DaemonStatus {
            db: self.0.db.clone(),
            url: self.0.record.url.clone(),
            owned: self.0.owned,
            version: health
                .as_ref()
                .and_then(|h| h.version.clone())
                .or_else(|| self.0.record.version.clone()),
            contract: health
                .as_ref()
                .and_then(|h| h.contract.clone())
                .or_else(|| self.0.record.contract.clone()),
            pid: health.as_ref().and_then(|h| h.pid).or(Some(self.0.record.pid)),
            leases: health.as_ref().and_then(|h| h.leases),
            jobs: health.as_ref().and_then(|h| h.jobs),
            idle_exit: health.as_ref().and_then(|h| h.idle_exit),
        }
    }

    /// Give the lease back and say what happens to the daemon (§12.2, OKF-6).
    ///
    /// Never kills anything: with the lease gone, an owner Silk started exits
    /// on its own `--idle-exit`, and one that is still needed keeps running.
    pub async fn release(&self) -> Stop {
        self.0.lease.release().await;
        match self.health().await {
            Ok(health) => {
                let attachments =
                    Attachments { leases: health.leases.unwrap_or(0), jobs: health.jobs.unwrap_or(0) };
                if attachments.others_need_it_after_release() {
                    Stop::Left { leases: attachments.leases, jobs: attachments.jobs }
                } else {
                    Stop::Released
                }
            }
            Err(_) => Stop::AlreadyGone,
        }
    }
}

impl std::fmt::Debug for Daemon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Daemon")
            .field("db", &self.0.db)
            .field("url", &self.0.record.url)
            .field("owned", &self.0.owned)
            .field("lease", &self.0.lease.lease_id())
            .finish()
    }
}

/// What [`OkfDaemonManager::shutdown`] did with one daemon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// The lease is back and nothing else needs the daemon: it exits on its own
    /// idle timer, which is why Silk never has to kill it.
    Released,
    /// Another client (or a job) still needs it, so it stays.
    Left { leases: u64, jobs: u64 },
    /// It had already gone.
    AlreadyGone,
}

impl std::fmt::Display for Stop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Stop::Released => f.write_str("lease released; the owner exits on its idle timer"),
            Stop::Left { leases, jobs } => {
                write!(f, "left running: {leases} lease(s) and {jobs} job(s) still need it")
            }
            Stop::AlreadyGone => f.write_str("already gone"),
        }
    }
}

/// What one attached graph is doing, for a node's status row.
#[derive(Clone, Debug, PartialEq)]
pub struct DaemonStatus {
    pub db: PathBuf,
    pub url: String,
    /// Whether Silk started it (§12.2: whoever started it, it is used).
    pub owned: bool,
    pub version: Option<String>,
    pub contract: Option<String>,
    pub pid: Option<u32>,
    pub leases: Option<u64>,
    pub jobs: Option<u64>,
    pub idle_exit: Option<f64>,
}

impl DaemonStatus {
    /// One line: who serves this graph, and for how long it will.
    pub fn describe(&self) -> String {
        let version = self.version.as_deref().unwrap_or("version unknown");
        let contract = self.contract.as_deref().unwrap_or("no contract");
        let leases = self.leases.map(|n| n.to_string()).unwrap_or_else(|| "?".into());
        let jobs = self.jobs.map(|n| n.to_string()).unwrap_or_else(|| "?".into());
        let idle = match self.idle_exit {
            Some(seconds) => format!("{seconds:.0}s idle exit"),
            None => "no idle exit".into(),
        };
        format!(
            "okf {version} ({contract}) at {} — {}, {leases} lease(s), {jobs} job(s), {idle}",
            self.url,
            if self.owned { "started by Silk" } else { "found live" },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::{FakeOwner, State};
    use crate::log_tail::{stderr_path, RotationLock};

    fn db_in(dir: &Path) -> PathBuf {
        let db = dir.join(".okfgraph").join("okfgraph.db");
        std::fs::create_dir_all(db.parent().unwrap()).unwrap();
        std::fs::write(&db, b"").unwrap();
        db
    }

    fn options() -> DaemonOptions {
        DaemonOptions {
            // Generous on purpose: these tests run in parallel with the rest of
            // the suite, and a 300 ms discovery budget is for production, not
            // for a loaded CI box.
            discover_timeout: Duration::from_secs(5),
            start_timeout: Duration::from_secs(2),
            idle_exit: Duration::from_secs(60),
            ..DaemonOptions::default()
        }
    }

    #[tokio::test]
    async fn a_live_owner_is_found_not_started() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = db_in(dir.path());
        let owner = FakeOwner::start(State::for_db(&db));
        std::fs::write(
            paths::record_path(&db),
            serde_json::json!({
                "format": 1,
                "url": owner.url(),
                "pid": std::process::id(),
                "db_path": db.display().to_string(),
                "started_at": 1,
                "version": "0.18.0",
                "contract": "okf-ops/1",
                "auth": true,
                "token_file": paths::token_path(&db).display().to_string(),
            })
            .to_string(),
        )
        .unwrap();

        let manager = OkfDaemonManager::with_options(options());
        let daemon = manager.ensure(&db).await.unwrap();
        assert!(!daemon.owned(), "someone else's owner is used, not replaced");
        assert_eq!(daemon.url(), owner.url());
        assert!(daemon.lease_id().is_some(), "attaching takes a lease (§12.2)");
        assert!(daemon.alive().await);
        assert_eq!(owner.leases(), 1);

        // The status names the owner and its lease.
        let status = manager.status().await;
        assert_eq!(status.len(), 1);
        assert_eq!(status[0].db, paths::canonical(&db));
        assert!(!status[0].owned);
        assert_eq!(status[0].contract.as_deref(), Some("okf-ops/1"));
        assert!(status[0].describe().contains("found live"));

        // Teardown gives the lease back and leaves the daemon alone.
        let stops = manager.shutdown().await;
        assert_eq!(stops.len(), 1);
        assert_eq!(stops[0].1, Stop::Released);
        assert_eq!(owner.leases(), 0);
        assert!(!owner.killed(), "Silk never stops someone else's owner");
    }

    #[tokio::test]
    async fn a_daemon_another_client_holds_is_left_running() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = db_in(dir.path());
        let owner = FakeOwner::start(State::for_db(&db));
        std::fs::write(
            paths::record_path(&db),
            serde_json::json!({
                "format": 1, "url": owner.url(), "pid": 1, "db_path": db.display().to_string(),
                "started_at": 1, "version": "0.18.0", "contract": "okf-ops/1", "auth": true,
            })
            .to_string(),
        )
        .unwrap();
        owner.add_other_lease();

        let manager = OkfDaemonManager::with_options(options());
        let daemon = manager.ensure(&db).await.unwrap();
        assert!(daemon.alive().await);

        let stops = manager.shutdown().await;
        assert_eq!(stops[0].1, Stop::Left { leases: 1, jobs: 0 }, "another client still needs it");
    }

    #[tokio::test]
    async fn a_stale_record_is_not_a_daemon() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = db_in(dir.path());
        // Port 1 on loopback: nothing listens, so the record is a corpse.
        std::fs::write(
            paths::record_path(&db),
            serde_json::json!({
                "format": 1, "url": "http://127.0.0.1:1", "pid": 1,
                "db_path": db.display().to_string(), "started_at": 1,
                "version": "0.18.0", "contract": "okf-ops/1", "auth": false,
            })
            .to_string(),
        )
        .unwrap();
        let manager = OkfDaemonManager::with_options(options());
        let discovered = manager.discover(&db).await.unwrap();
        assert!(discovered.is_none(), "a dead owner is no owner");
    }

    #[tokio::test]
    async fn a_record_for_another_database_is_not_ours() {
        let dir = tempfile::TempDir::new().unwrap();
        let ours = db_in(dir.path());
        let other = dir.path().join("elsewhere").join("okfgraph.db");
        std::fs::create_dir_all(other.parent().unwrap()).unwrap();
        std::fs::write(&other, b"").unwrap();
        let owner = FakeOwner::start(State::for_db(&other));
        // A record beside our database that names another one: the owner does
        // not answer /health for us, so it must not be adopted.
        std::fs::write(
            paths::record_path(&ours),
            serde_json::json!({
                "format": 1, "url": owner.url(), "pid": 1, "db_path": other.display().to_string(),
                "started_at": 1, "contract": "okf-ops/1",
            })
            .to_string(),
        )
        .unwrap();
        let manager = OkfDaemonManager::with_options(options());
        assert!(manager.discover(&ours).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn a_contract_from_another_release_is_an_error_not_a_start() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = db_in(dir.path());
        let mut state = State::for_db(&db);
        state.contract = "okf-ops/2".into();
        let owner = FakeOwner::start(state);
        std::fs::write(
            paths::record_path(&db),
            serde_json::json!({
                "format": 1, "url": owner.url(), "pid": 1, "db_path": db.display().to_string(),
                "started_at": 1, "contract": "okf-ops/2",
            })
            .to_string(),
        )
        .unwrap();
        let manager = OkfDaemonManager::with_options(options());
        let err = manager.ensure(&db).await.unwrap_err();
        assert_eq!(err.code(), Some("CONTRACT_MISMATCH"), "{err}");
        assert!(err.fix().contains("op contract major"));
    }

    #[tokio::test]
    async fn a_lane_whose_pins_disagree_is_refused_before_it_is_used() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = db_in(dir.path());
        let mut state = State::for_db(&db);
        state.pins_mismatch = true;
        let owner = FakeOwner::start(state);
        std::fs::write(
            paths::record_path(&db),
            serde_json::json!({
                "format": 1, "url": owner.url(), "pid": 1, "db_path": db.display().to_string(),
                "started_at": 1, "contract": "okf-ops/1",
            })
            .to_string(),
        )
        .unwrap();
        let manager = OkfDaemonManager::with_options(options());
        let lane = LaneConfig::gguf("http://127.0.0.1:1/v1", "/m/jina.gguf");
        let err = manager.ensure_with(&db, Some(&lane)).await.unwrap_err();
        let refusal = err.refusal().expect("a pin disagreement is a lane refusal");
        assert_eq!(refusal.db_pin.as_deref(), Some("embroider/gemma@fp32:512"));
        assert!(refusal.fix.contains("re-embed into"));
    }

    #[tokio::test]
    async fn a_refused_attach_gives_the_lease_back() {
        // G17's real path: `ensure_with` attaches to a live owner (taking a
        // lease), `check_pins` refuses the lane, and the `Daemon` -- the lease
        // with it -- is dropped without `release()`. The owner must see the
        // lease go, or it renews a lease nobody holds and never idles out.
        let dir = tempfile::TempDir::new().unwrap();
        let db = db_in(dir.path());
        let mut state = State::for_db(&db);
        state.pins_mismatch = true;
        let owner = FakeOwner::start(state);
        std::fs::write(
            paths::record_path(&db),
            serde_json::json!({
                "format": 1, "url": owner.url(), "pid": 1, "db_path": db.display().to_string(),
                "started_at": 1, "contract": "okf-ops/1",
            })
            .to_string(),
        )
        .unwrap();
        let manager = OkfDaemonManager::with_options(options());
        let lane = LaneConfig::gguf("http://127.0.0.1:1/v1", "/m/jina.gguf");
        assert!(manager.ensure_with(&db, Some(&lane)).await.is_err());
        assert_eq!(owner.renewals(), 0, "the refusal is before the first renewal");

        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while owner.leases() > 0 && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(owner.leases(), 0, "a dropped Daemon gives its lease back");
    }

    #[tokio::test]
    async fn two_asks_for_one_graph_reach_one_daemon() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = db_in(dir.path());
        let owner = FakeOwner::start(State::for_db(&db));
        std::fs::write(
            paths::record_path(&db),
            serde_json::json!({
                "format": 1, "url": owner.url(), "pid": 1, "db_path": db.display().to_string(),
                "started_at": 1, "contract": "okf-ops/1",
            })
            .to_string(),
        )
        .unwrap();
        let manager = OkfDaemonManager::with_options(options());
        let (left, right) = tokio::join!(manager.ensure(&db), manager.ensure(&db));
        let (left, right) = (left.unwrap(), right.unwrap());
        assert_eq!(left.url(), right.url());
        assert_eq!(left.lease_id(), right.lease_id(), "one graph, one lease");
        assert_eq!(owner.leases(), 1);
    }

    /// A record for `db` naming `url` and this test's (live) pid.
    fn write_live_record(db: &Path, url: &str) {
        std::fs::write(
            paths::record_path(db),
            serde_json::json!({
                "format": 1, "url": url, "pid": std::process::id(),
                "db_path": db.display().to_string(), "started_at": 1, "contract": "okf-ops/1",
            })
            .to_string(),
        )
        .unwrap();
    }

    /// A `serve.err.log` past the rotation cap.
    fn oversized_log(file: &Path) -> u64 {
        let mut text = String::new();
        let line = format!("{}\n", "x".repeat(1023));
        while (text.len() as u64) <= crate::log_tail::MAX_STDERR_BYTES {
            text.push_str(&line);
        }
        std::fs::write(file, &text).unwrap();
        text.len() as u64
    }

    /// R1 (AM-1, AM-2): a start that runs while a live owner holds the
    /// database must not rotate that owner's `serve.err.log` aside. The owner
    /// keeps writing through the handle it was spawned with, so a rename would
    /// carry every line it writes afterwards into `.1` -- and on Windows the
    /// rename succeeds, because `std::fs::File` opens with `FILE_SHARE_DELETE`.
    #[tokio::test]
    async fn a_start_beside_a_live_owner_does_not_rotate_its_log() {
        use std::io::Write;

        let dir = tempfile::TempDir::new().unwrap();
        let db = db_in(dir.path());
        let owner = FakeOwner::start(State::for_db(&db));
        write_live_record(&db, owner.url());
        let file = stderr_path(&db);
        let before = oversized_log(&file);
        // The owner's own stderr handle, held open as a running owner holds it.
        let mut owner_log = std::fs::OpenOptions::new().append(true).open(&file).unwrap();

        let manager = OkfDaemonManager::with_options(options());
        let start = StartHandshake::prepare_stderr(&db, manager.options().discover_timeout).await;
        owner_log.write_all(b"the owner is still talking\n").unwrap();
        drop(owner_log);

        assert!(!crate::log_tail::rotated_path(&file).exists(), "a live owner's log is not rotated aside");
        let whole = std::fs::read_to_string(&file).unwrap();
        assert!(whole.ends_with("the owner is still talking\n"), "the owner's line is in serve.err.log");
        assert_eq!(whole.len() as u64, before + "the owner is still talking\n".len() as u64);
        let (_, from) = start.log.expect("the start still opens the log, for appending");
        assert_eq!(from, before, "append, never truncate (P5)");
    }

    /// R1: with no owner and the lock free, an oversized log is still rotated
    /// (Q5), the new file is opened empty for this start, and the lock comes
    /// back to the caller held.
    #[tokio::test]
    async fn an_idle_databases_oversized_log_is_rotated_under_the_lock() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = db_in(dir.path());
        let file = stderr_path(&db);
        let before = oversized_log(&file);

        let manager = OkfDaemonManager::with_options(options());
        let start = StartHandshake::prepare_stderr(&db, manager.options().discover_timeout).await;
        let rotated = crate::log_tail::rotated_path(&file);
        assert_eq!(std::fs::metadata(&rotated).unwrap().len(), before, "the old log is kept as .1");
        assert_eq!(start.log.as_ref().map(|(_, from)| *from), Some(0), "a fresh file for this start");
        assert!(start.rotation.is_some(), "the start holds the rotation lock");
        let lock = crate::log_tail::rotation_lock_path(&db);
        assert!(RotationLock::try_acquire(&lock).is_none(), "nobody else gets it meanwhile");
        drop(start);
        assert!(RotationLock::try_acquire(&lock).is_some(), "dropped with the start");
    }

    /// R1: a start that cannot take the rotation lock (another start holds
    /// it, between its probe and its spawn or waiting for its child's record)
    /// skips rotation entirely and appends.
    #[tokio::test]
    async fn a_start_without_the_rotation_lock_never_rotates() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = db_in(dir.path());
        let file = stderr_path(&db);
        let before = oversized_log(&file);
        let other = RotationLock::try_acquire(&crate::log_tail::rotation_lock_path(&db)).unwrap();

        let manager = OkfDaemonManager::with_options(options());
        let start = StartHandshake::prepare_stderr(&db, manager.options().discover_timeout).await;
        assert!(!crate::log_tail::rotated_path(&file).exists(), "no rotation without the lock");
        assert!(start.rotation.is_none());
        assert_eq!(start.log.as_ref().map(|(_, from)| *from), Some(before), "appended, not truncated");
        drop(other);
    }
}
