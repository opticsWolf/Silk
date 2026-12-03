// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Why a shared daemon stays up, and when it may go (OKF-6).
//!
//! Silk **never kills** an `okf serve`: another window, the `okf` CLI or an
//! IDE's `okf-mcp` may be using the same database, and LadybugDB allows one
//! owner per file, so a killed daemon takes their graph with it. Instead:
//!
//! * Silk's daemons start with `--idle-exit`, so an owner exits by itself once
//!   nothing needs it;
//! * Silk takes a **lease** (`POST /leases`) while it is attached, renews it
//!   every `ttl / 3` (60 s → 20 s), and releases it on shutdown;
//! * `--idle-exit` ignores `GET /health`, so a manager watching the daemon does
//!   not keep it alive;
//! * a daemon a person started by hand, or one `okf-mcp` holds a lease on,
//!   keeps running after Weave closes — which is the behaviour a person who
//!   typed `okf serve` expects.
//!
//! The keeper is one lease per attached daemon, shared by every Silk handle
//! that uses it (an `Arc` behind [`crate::daemon::Daemon`]), so a graph with
//! four nodes on it still holds one lease and the daemon's `/health.leases`
//! counts one client.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use okfgraph::client::OkfClient;
use okfgraph::error::ErrorCategory;
use okfgraph::meta::contract::Lease;

use crate::error::Result;

/// How often a lease is renewed, from its own `ttl`: a third of it, so two
/// renewals may be missed before the owner would drop the lease.
///
/// The floor keeps a test server that answers `ttl = 0.3` from spinning.
pub fn renew_interval(ttl_seconds: f64) -> Duration {
    let seconds = (ttl_seconds / 3.0).max(0.05);
    Duration::from_secs_f64(seconds)
}

/// One live lease on one `okf serve`, renewed until it is released.
#[derive(Clone)]
pub struct LeaseKeeper {
    inner: Arc<Keeper>,
}

/// One lease and the task that renews it.
///
/// Nothing but the [`LeaseKeeper`]s sharing it keeps this alive: the renewer
/// upgrades a `Weak` for the length of one renewal, so the last keeper to go
/// takes the lease — and the reason the daemon stays up — with it.
struct Keeper {
    client: OkfClient,
    lease: Mutex<Option<Lease>>,
    stop: AtomicBool,
    renewer: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl std::fmt::Debug for LeaseKeeper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LeaseKeeper").field("lease", &self.lease_id()).finish()
    }
}

impl LeaseKeeper {
    /// Take a lease for this client and start renewing it (OKF-6).
    ///
    /// `client` is the name the daemon's `/health` and logs show —
    /// `weave-gpui`, not a pid nobody can read.
    pub async fn take(client: OkfClient, name: &str) -> Result<LeaseKeeper> {
        let lease = client.take_lease(name).await?;
        let keeper = LeaseKeeper {
            inner: Arc::new(Keeper {
                client,
                lease: Mutex::new(Some(lease)),
                stop: AtomicBool::new(false),
                renewer: Mutex::new(None),
            }),
        };
        keeper.start_renewer();
        Ok(keeper)
    }

    fn start_renewer(&self) {
        let interval = renew_interval(self.inner.ttl().unwrap_or(60.0));
        // A `Weak`, not a clone: a renewer holding the keeper alive would keep
        // the lease (and so the daemon's `--idle-exit`) alive for as long as
        // this process runs, and `Drop for Keeper` -- the last chance to give
        // the lease back -- could never run.
        let inner = Arc::downgrade(&self.inner);
        // `tokio::spawn` needs a runtime; a caller without one keeps the lease
        // until it expires, which is the honest degradation (it says so in the
        // daemon's logs, not in a panic here).
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        let handle = tokio::spawn(async move {
            loop {
                tokio::time::sleep(interval).await;
                // Upgraded for this renewal only, and dropped before the next
                // sleep, so a keeper dropped while the renewer sleeps is
                // really gone.
                let Some(keeper) = inner.upgrade() else { return };
                if keeper.stop.load(Ordering::SeqCst) {
                    return;
                }
                keeper.renew().await;
                drop(keeper);
            }
        });
        if let Ok(mut slot) = self.inner.renewer.lock() {
            *slot = Some(handle);
        }
    }

    /// The lease as the daemon wrote it, when one is still held.
    pub fn lease(&self) -> Option<Lease> {
        self.inner.lease.lock().ok().and_then(|slot| slot.clone())
    }

    pub fn lease_id(&self) -> Option<String> {
        self.lease().map(|lease| lease.lease_id)
    }

    /// When the next renewal is due.
    pub fn interval(&self) -> Duration {
        renew_interval(self.inner.ttl().unwrap_or(60.0))
    }

    /// Give the lease back now: the daemon may then idle out (OKF-6).
    ///
    /// Idempotent, and the second call is what a shutdown racing a drop sees.
    pub async fn release(&self) {
        self.inner.stop_renewer();
        let lease = self.inner.lease.lock().ok().and_then(|mut slot| slot.take());
        if let Some(lease) = lease {
            // An expired lease is already gone: releasing it is not an error,
            // because the outcome (this client holds none) is what was wanted.
            let _ = self.inner.client.release_lease(&lease).await;
        }
    }

    /// The daemon client this lease belongs to.
    pub fn client(&self) -> &OkfClient {
        &self.inner.client
    }
}

impl Keeper {
    fn ttl(&self) -> Option<f64> {
        self.lease.lock().ok().and_then(|slot| slot.as_ref().map(|lease| lease.ttl))
    }

    async fn renew(&self) {
        if self.stop.load(Ordering::SeqCst) {
            return;
        }
        let Some(current) = self.lease.lock().ok().and_then(|slot| slot.clone()) else { return };
        match self.client.renew_lease(&current).await {
            // A refused renewal answer is the lease `release()` already gave
            // back under the same id: dropping it is right, releasing it twice
            // is not.
            Ok(fresh) => drop(self.store(fresh)),
            // The owner forgot the lease (it restarted, or the ttl ran out while
            // the process was stopped): take a new one rather than sit on a
            // daemon that no longer counts us.
            Err(err) if err.category() == ErrorCategory::InvalidParams => {
                let name = retake_name(&current);
                if let Ok(fresh) = self.client.take_lease(&name).await {
                    // The retake can land after `release()` set `stop`. Then
                    // `store` refuses it, and a lease dropped on the floor
                    // keeps the daemon's `--idle-exit` away for a whole ttl,
                    // so give it back now: nobody is attached to it. If
                    // `store` keeps it instead, `release()` has not taken the
                    // slot yet and gives it back itself (see `store`).
                    if let Some(refused) = self.store(fresh) {
                        let _ = self.client.release_lease(&refused).await;
                    }
                }
            }
            // Any other failure is a daemon on its way out, or a transient
            // transport error: the next tick tries again, and if the daemon has
            // gone, `--idle-exit` is moot because the lease died with it.
            Err(_) => {}
        }
    }

    fn stop_renewer(&self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Ok(mut slot) = self.renewer.lock() {
            if let Some(handle) = slot.take() {
                handle.abort();
            }
        }
    }

    /// Keep a renewal's answer, unless the lease was released while the
    /// renewal was in flight: `release` took the lease out of the slot, and a
    /// late answer must not put it back on a daemon nobody is attached to.
    /// Returns the lease it refused, for the caller to dispose of.
    ///
    /// `stop` is read **under the slot lock**. `release()` sets `stop` before
    /// it takes the slot, so either this store runs first (and `release()`
    /// then takes, and gives back, what it wrote) or it sees `stop` and
    /// refuses. No interleaving leaves a lease in a slot nobody will empty.
    fn store(&self, lease: Lease) -> Option<Lease> {
        let Ok(mut slot) = self.lease.lock() else { return Some(lease) };
        if self.stop.load(Ordering::SeqCst) {
            return Some(lease);
        }
        *slot = Some(lease);
        None
    }
}

/// The name to retake a lease under: the one the daemon already answered with
/// (`Lease` keeps it in its flattened `rest` map), else Silk's own.
///
/// A lease says "a Silk window is attached", so the name is Silk's either way;
/// keeping the daemon's copy means a renamed client does not appear as a second
/// one in its logs after a renewal miss.
fn retake_name(lease: &Lease) -> String {
    lease
        .rest
        .get("client")
        .and_then(|value| value.as_str())
        .unwrap_or(crate::daemon::CLIENT_NAME)
        .to_string()
}

impl Drop for Keeper {
    fn drop(&mut self) {
        self.stop_renewer();
        let Some(lease) = self.lease.lock().ok().and_then(|mut slot| slot.take()) else { return };
        // Drop cannot await, and leaving the lease to expire would keep a
        // daemon alive for a minute longer than Silk needed it. Give it back on
        // the runtime if there is one.
        let Ok(handle) = tokio::runtime::Handle::try_current() else { return };
        let client = self.client.clone();
        handle.spawn(async move {
            let _ = client.release_lease(&lease).await;
        });
    }
}

/// A daemon's own view of who is attached (`/health`'s `leases` and `jobs`).
///
/// The manager decides with this whether a daemon it started may be left to
/// idle out: someone else's lease, or a running job, means it must not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Attachments {
    pub leases: u64,
    pub jobs: u64,
}

impl Attachments {
    /// Whether another client (or a job) still needs the daemon.
    pub fn others_need_it(&self) -> bool {
        self.jobs > 0 || self.leases > 1
    }

    /// The same, once this client's own lease is released: any lease left is
    /// somebody else's.
    pub fn others_need_it_after_release(&self) -> bool {
        self.jobs > 0 || self.leases > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::{FakeOwner, State};

    fn client(url: &str) -> OkfClient {
        OkfClient::at(url).unwrap()
    }

    #[tokio::test]
    async fn a_lease_is_renewed_while_held_and_given_back_once() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join("okfgraph.db");
        let mut state = State::for_db(&db);
        // A ttl short enough for a test: a renewal every third of it, so half a
        // second must show several.
        state.ttl = 0.3;
        let owner = FakeOwner::start(state);

        let keeper = LeaseKeeper::take(client(owner.url()), "weave-gpui").await.unwrap();
        assert_eq!(owner.leases(), 1);
        assert_eq!(keeper.interval(), Duration::from_millis(100), "a third of the ttl");
        // Wait for the renewals rather than sleeping a fixed time: a loaded
        // test box may starve the renewer for a while, and two renewals are the
        // behaviour under test.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while owner.renewals() < 2 && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(owner.renewals() >= 2, "the keeper renewed {} times", owner.renewals());

        keeper.release().await;
        assert_eq!(owner.leases(), 0, "the lease is given back, not left to expire");
        assert_eq!(owner.releases(), 1);
        // Idempotent: a shutdown racing a drop must not release twice.
        keeper.release().await;
        assert_eq!(owner.releases(), 1);
        assert!(keeper.lease_id().is_none());
    }

    #[tokio::test]
    async fn dropping_the_last_keeper_gives_the_lease_back() {
        // G17: the renewer held a strong `Arc<Keeper>`, so `Drop` could never
        // run and a daemon dropped without `release()` -- an attach whose
        // `check_pins` refused it, the old daemon `ensure_with` replaces --
        // renewed its lease for ever and never reached `--idle-exit`.
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join("okfgraph.db");
        let mut state = State::for_db(&db);
        state.ttl = 0.3;
        let owner = FakeOwner::start(state);

        let keeper = LeaseKeeper::take(client(owner.url()), "weave-gpui").await.unwrap();
        assert_eq!(owner.leases(), 1);
        drop(keeper);

        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while owner.leases() > 0 && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(owner.leases(), 0, "dropping the last keeper gives the lease back");
        assert_eq!(owner.releases(), 1, "the release is the daemon's to see, not a ttl's to expire");

        // And the renewer is gone with it: a keeper still alive would renew
        // every 100 ms here (and, its lease released, retake one).
        let settled = owner.renewals();
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert_eq!(owner.renewals(), settled, "a dropped keeper must not keep renewing");
        assert_eq!(owner.leases(), 0, "and must not take the lease back");
    }

    #[tokio::test]
    async fn a_lease_retaken_while_releasing_is_given_back_at_once() {
        // M7: `renew` retakes a lease when the daemon has forgotten the old
        // one, and `release` sets `stop` underneath that retake. The keeper's
        // slot is closed by then, so the fresh lease was dropped on the floor
        // -- and the daemon, which counts leases to decide whether it may idle
        // out, waited a whole ttl for a Silk that had already gone.
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join("okfgraph.db");
        let mut state = State::for_db(&db);
        // Long enough that the background renewer never fires: this test
        // drives the one renewal it is about.
        state.ttl = 60.0;
        // And the retake hangs, so `release` lands while it is in flight
        // rather than after it (a race, made deterministic).
        state.lease_delay = Duration::from_millis(300);
        let owner = FakeOwner::start(state);

        let keeper = LeaseKeeper::take(client(owner.url()), "weave-gpui").await.unwrap();
        assert_eq!(owner.leases(), 1);
        // The daemon forgot it: the next renewal answers "no lease", so the
        // keeper takes a new one.
        owner.forget_leases();

        let inner = keeper.inner.clone();
        let renewing = tokio::spawn(async move { inner.renew().await });
        tokio::time::sleep(Duration::from_millis(100)).await;
        keeper.release().await;
        renewing.await.unwrap();

        assert_eq!(
            owner.leases(),
            0,
            "the retaken lease was left on the daemon to expire instead of being given back"
        );
        assert!(owner.releases() >= 1, "the release reached the daemon");
        assert!(keeper.lease_id().is_none());
    }

    #[tokio::test]
    async fn a_daemon_that_wants_a_token_refuses_a_lease_without_one() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join("okfgraph.db");
        let mut state = State::for_db(&db);
        state.token = Some("secret".into());
        let owner = FakeOwner::start(state);

        let err = LeaseKeeper::take(client(owner.url()), "weave-gpui").await.unwrap_err();
        assert_eq!(err.code(), Some("AUTH_REQUIRED"), "{err}");
        assert_eq!(owner.leases(), 0);

        // With the token the same owner answers: `OkfClient::connect` reads it
        // from the record's token file (OKF-7).
        let keeper = LeaseKeeper::take(client(owner.url()).with_token(Some("secret".into())), "weave-gpui")
            .await
            .unwrap();
        assert_eq!(owner.leases(), 1);
        keeper.release().await;
        assert_eq!(owner.leases(), 0);
    }

    #[test]
    fn a_lease_is_renewed_three_times_per_ttl() {
        assert_eq!(renew_interval(60.0), Duration::from_secs(20));
        assert_eq!(renew_interval(30.0), Duration::from_secs(10));
        // Short ttls come from test servers; the floor keeps them sane.
        assert_eq!(renew_interval(0.3), Duration::from_secs_f64(0.1));
        assert_eq!(renew_interval(0.0), Duration::from_millis(50));
    }

    #[test]
    fn another_lease_or_a_job_keeps_a_daemon_up() {
        assert!(!Attachments { leases: 1, jobs: 0 }.others_need_it());
        assert!(Attachments { leases: 2, jobs: 0 }.others_need_it());
        assert!(Attachments { leases: 1, jobs: 1 }.others_need_it());
        // Once ours is gone, any lease at all is someone else's.
        assert!(!Attachments { leases: 0, jobs: 0 }.others_need_it_after_release());
        assert!(Attachments { leases: 1, jobs: 0 }.others_need_it_after_release());
        assert!(Attachments { leases: 0, jobs: 1 }.others_need_it_after_release());
    }
}
