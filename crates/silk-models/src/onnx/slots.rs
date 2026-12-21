// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The slot table: one slot per **resolved** device, the closing flag, and the
//! transitions that move a host between `Empty`, `Starting`, `Ready` and
//! `Draining`.
//!
//! The table owns the protocol and nothing else: it says which host a drain has
//! to take out, and is told when that stop is done. So a stop that never came
//! back leaves a `Draining` slot the table still hands over, a start whose task
//! went away is a `Starting` slot it can settle, and a snapshot never waits on a
//! process the table does not own.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use tokio::sync::{watch, Mutex};

use super::client::SidecarClient;
use super::supervisor::Sidecar;
use super::{OnnxDevice, OnnxError, OnnxSidecarStatus};

/// One device's sidecar slot: the process, whether a start or a stop is in
/// flight, and the counter that cancels a stale idle timer.
pub(super) struct Slot {
    /// `Empty`, `Starting`, `Ready(sidecar)` or `Draining(sidecar)`. This lock
    /// is what makes a lease and a stop impossible to interleave wrongly — and
    /// it is never held across a start or a stop, which is what keeps a
    /// snapshot and the teardown from queueing behind one.
    pub(super) state: Mutex<SlotState>,
    /// Bumped whenever the state a waiter is watching changes: a start that
    /// finished, a start that was given up, a drain that finished. Waiting on
    /// this instead of the lock is what makes a slot a queue and not a hotspot.
    pub(super) changed: watch::Sender<u64>,
    /// Distinguishes two starts of one device, so a start that comes back
    /// after its slot was taken over does not adopt its own host into it.
    starts: AtomicU64,
    /// Bumped on every lease (acquire and release) and by every idle timer it
    /// arms: a timer that carries an older generation is a no-op.
    generation: AtomicU64,
}

impl Slot {
    pub(super) fn new() -> Slot {
        Slot {
            state: Mutex::new(SlotState::Empty),
            changed: watch::Sender::new(0),
            starts: AtomicU64::new(0),
            generation: AtomicU64::new(0),
        }
    }

    /// Claim the next start of this device, and the ticket that names it.
    pub(super) fn claim(&self) -> u64 {
        self.starts.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Arm an idle timer: the generation it carries, which every later lease or
    /// release makes stale.
    pub(super) fn arm_idle(&self) -> u64 {
        self.generation.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Make every armed idle timer stale: a lease is held again, or a host was
    /// just filed as `Ready`.
    pub(super) fn disarm_idle(&self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
    }

    /// Whether a timer armed with `generation` is still this slot's own.
    pub(super) fn armed(&self, generation: u64) -> bool {
        self.generation.load(Ordering::SeqCst) == generation
    }

    /// Wake everyone waiting on this slot's next change.
    pub(super) fn notify(&self) {
        self.changed.send_modify(|generation| *generation += 1);
    }
}

pub(super) enum SlotState {
    /// Nobody has a host up for this device.
    Empty,
    /// A start is under way, claimed by the ticket it carries. A caller that
    /// finds this waits for [`Slot::changed`]; the process is not announced
    /// anywhere until it is `Ready`, so a snapshot has nothing to report yet.
    Starting(u64),
    /// A host serves this device.
    Ready(Arc<Sidecar>),
    /// A stop is in flight. A caller waits, then starts fresh; the process is
    /// still reported (a status row says `draining`) until it is gone.
    Draining(Arc<Sidecar>),
}

/// One slot per **resolved** device (never `Auto`), and the flag that closes
/// them all.
pub(super) struct SlotTable {
    slots: Mutex<BTreeMap<OnnxDevice, Arc<Slot>>>,
    /// The teardown's own flag, set once by [`SlotTable::close`]. A `watch` and
    /// not an `AtomicBool` alone, because a caller waiting for a start has to
    /// be woken by it.
    closing: watch::Sender<bool>,
}

impl SlotTable {
    pub(super) fn new() -> SlotTable {
        SlotTable { slots: Mutex::new(BTreeMap::new()), closing: watch::Sender::new(false) }
    }

    /// Whether the teardown has begun.
    pub(super) fn is_closing(&self) -> bool {
        *self.closing.borrow()
    }

    /// The slot for `device`, made when this is the first lease for it.
    pub(super) async fn slot(&self, device: OnnxDevice) -> Arc<Slot> {
        let mut slots = self.slots.lock().await;
        slots.entry(device).or_insert_with(|| Arc::new(Slot::new())).clone()
    }

    /// The slot for `device`, when this table has one.
    pub(super) async fn find(&self, device: OnnxDevice) -> Option<Arc<Slot>> {
        self.slots.lock().await.get(&device).cloned()
    }

    /// Every slot, for a snapshot or the teardown.
    async fn all(&self) -> Vec<Arc<Slot>> {
        self.slots.lock().await.values().cloned().collect()
    }

    /// Close the table: the flag up, and every device that has a slot. A lease
    /// asked for from here on starts nothing.
    pub(super) async fn close(&self) -> Vec<OnnxDevice> {
        self.closing.send_replace(true);
        self.slots.lock().await.keys().copied().collect()
    }

    /// The future a wait selects on: it completes once the teardown has begun.
    /// `()` and not the flag, so a waiter never holds the watch's lock across a
    /// wait of its own.
    pub(super) async fn closing_signal(&self) {
        let mut closing = self.closing.subscribe();
        let _ = closing.wait_for(|down| *down).await;
    }

    /// Wait for a slot's next change, and give up when the table starts
    /// closing: a lease that arrived during a start must not sit out the
    /// teardown it was asked in.
    pub(super) async fn changed_or_closing(
        &self,
        changed: &mut watch::Receiver<u64>,
    ) -> Result<(), OnnxError> {
        tokio::select! {
            _ = self.closing_signal() => Err(OnnxError::ShuttingDown),
            _ = changed.changed() => Ok(()),
        }
    }

    /// A `Starting` slot: wait for the start to finish.
    ///
    /// A start is at most two bounds (its announcement, then `/health`), so a
    /// waiter that outlives them is looking at one whose caller is gone: it
    /// takes the slot over rather than waiting for ever.
    pub(super) async fn wait_for_start(
        &self,
        slot: &Arc<Slot>,
        ticket: u64,
        changed: &mut watch::Receiver<u64>,
        bound: Duration,
    ) -> Result<(), OnnxError> {
        match tokio::time::timeout(bound, self.changed_or_closing(changed)).await {
            Ok(waited) => waited,
            Err(_) => {
                self.settle(slot, ticket).await;
                Ok(())
            }
        }
    }

    /// A `Draining` slot: wait for the drain to clear it.
    ///
    /// The drain bumps `changed` after it clears the slot, and a `watch` keeps
    /// the change, so this cannot miss it. Every drain is bounded by the stop
    /// budget, so a waiter that outlives twice that is looking at a drain whose
    /// task was cut (an aborted shutdown step) — and a slot that stayed
    /// `Draining` forever would hang every later request, so this caller takes
    /// it over.
    pub(super) async fn wait_for_drain(
        &self,
        slot: &Arc<Slot>,
        draining: &Arc<Sidecar>,
        changed: &mut watch::Receiver<u64>,
        bound: Duration,
    ) -> Result<(), OnnxError> {
        match tokio::time::timeout(bound, self.changed_or_closing(changed)).await {
            Ok(waited) => waited,
            Err(_) => {
                self.abandon(slot, draining).await;
                Ok(())
            }
        }
    }

    /// File a started host as `Ready` with its first lease — unless the slot
    /// was taken over while the start ran (a waiter gave up on it, or the
    /// teardown cleared it): `false` then, and the host belongs to nobody.
    pub(super) async fn commit(&self, slot: &Arc<Slot>, ticket: u64, sidecar: &Arc<Sidecar>) -> bool {
        let mut state = slot.state.lock().await;
        if !matches!(&*state, SlotState::Starting(current) if *current == ticket) {
            return false;
        }
        sidecar.leases.store(1, Ordering::SeqCst);
        slot.disarm_idle();
        *state = SlotState::Ready(Arc::clone(sidecar));
        drop(state);
        slot.notify();
        true
    }

    /// Clear a `Starting` slot whose start never came back, so the next request
    /// starts a host instead of waiting on a task that no longer exists.
    pub(super) async fn settle(&self, slot: &Arc<Slot>, ticket: u64) {
        let mut state = slot.state.lock().await;
        let still = matches!(&*state, SlotState::Starting(current) if *current == ticket);
        if still {
            *state = SlotState::Empty;
        }
        drop(state);
        if still {
            slot.notify();
        }
    }

    /// Clear a `Draining` slot whose drain never came back, so the next request
    /// starts a fresh host instead of waiting on a task that no longer exists.
    /// The process is dropped with the entry, and `kill_on_drop` is what a stop
    /// that was interrupted owes the machine.
    pub(super) async fn abandon(&self, slot: &Arc<Slot>, draining: &Arc<Sidecar>) {
        let mut state = slot.state.lock().await;
        let still = matches!(&*state, SlotState::Draining(current) if Arc::ptr_eq(current, draining));
        if still {
            *state = SlotState::Empty;
        }
        drop(state);
        if still {
            slot.notify();
        }
    }

    /// `Ready -> Draining` for `device`, answering the slot and the host the
    /// caller has to stop.
    ///
    /// `only_if` is the idle timer's generation: with it, the host goes only
    /// when nobody has asked since the timer was armed *and* no lease is held,
    /// both read under the same lock the lease path counts under.
    pub(super) async fn begin_drain(
        &self,
        device: OnnxDevice,
        only_if: Option<u64>,
    ) -> Option<(Arc<Slot>, Arc<Sidecar>)> {
        let slot = self.find(device).await?;
        let sidecar = {
            let mut state = slot.state.lock().await;
            let SlotState::Ready(sidecar) = &*state else { return None };
            if let Some(generation) = only_if {
                if sidecar.leases.load(Ordering::SeqCst) > 0 || !slot.armed(generation) {
                    return None;
                }
            }
            let sidecar = Arc::clone(sidecar);
            *state = SlotState::Draining(Arc::clone(&sidecar));
            sidecar
        };
        Some((slot, sidecar))
    }

    /// `Draining -> Empty` for the host that was just stopped.
    ///
    /// Only this drain's own entry is cleared: a waiter that outlived the bound
    /// may have taken the slot over and started a fresh host, and wiping that
    /// would kill a lease's host from behind.
    pub(super) async fn finish_drain(&self, slot: &Arc<Slot>, sidecar: &Arc<Sidecar>) {
        let mut state = slot.state.lock().await;
        let still = matches!(&*state, SlotState::Draining(current) if Arc::ptr_eq(current, sidecar));
        if still {
            *state = SlotState::Empty;
        }
        drop(state);
        if still {
            // Everyone who found `Draining` starts fresh from here.
            slot.notify();
        }
    }

    /// Every host still in a slot, killed and its slot cleared: the fallback
    /// §4.1's bound owes the machine. Answers how many went.
    ///
    /// A drain cut by the bound leaves its process behind in `Draining`, and a
    /// `Starting` slot whose task was dropped leaves one in flight; neither can
    /// be reached by the polite path any more, so this one does not announce and
    /// does not wait.
    pub(super) async fn kill_all(&self) -> usize {
        let mut killed = 0;
        for slot in self.all().await {
            let sidecar = {
                let mut state = slot.state.lock().await;
                let sidecar = match &*state {
                    SlotState::Empty => continue,
                    // Nothing to kill yet: the start's own task owns the child,
                    // and `closing` is what stops it.
                    SlotState::Starting(_) => None,
                    SlotState::Ready(current) | SlotState::Draining(current) => Some(Arc::clone(current)),
                };
                *state = SlotState::Empty;
                sidecar
            };
            slot.notify();
            let Some(sidecar) = sidecar else { continue };
            let Some(mut process) = sidecar.process.lock().await.take() else { continue };
            process.child.kill_and_wait().await;
            killed += 1;
        }
        killed
    }

    /// One row per live host, for `silk.runtime.status` (§17.3).
    pub(super) async fn status(&self, client: &SidecarClient) -> Vec<OnnxSidecarStatus> {
        let mut out = Vec::new();
        for slot in self.all().await {
            let (sidecar, draining) = {
                let state = slot.state.lock().await;
                match &*state {
                    // A host that has not announced itself yet has no row: a
                    // snapshot reports what is up, not what is coming up.
                    SlotState::Empty | SlotState::Starting(_) => continue,
                    SlotState::Ready(sidecar) => (Arc::clone(sidecar), false),
                    SlotState::Draining(sidecar) => (Arc::clone(sidecar), true),
                }
            };
            // A snapshot refreshes the host's own numbers; a host that does not
            // answer keeps its last ones, and never holds the caller longer
            // than `HEALTH_TIMEOUT`.
            if !draining {
                refresh_views(client, &sidecar).await;
            }
            out.push(sidecar.status(draining));
        }
        out.sort_by(|left, right| left.device.cmp(&right.device));
        out
    }
}

/// The host's own view count, from `/health`, when it answers: `views[]` on
/// embroider, `warm_converters[]` on the bobine converter host.
async fn refresh_views(client: &SidecarClient, sidecar: &Sidecar) {
    if let Ok(health) = client.health(&sidecar.base_url).await {
        let field = match sidecar.plugin {
            super::PluginKind::Embroider => "views",
            super::PluginKind::Bobine => "warm_converters",
        };
        if let Some(views) = health.get(field).and_then(Value::as_array) {
            sidecar.views.store(views.len(), Ordering::SeqCst);
        }
    }
}
