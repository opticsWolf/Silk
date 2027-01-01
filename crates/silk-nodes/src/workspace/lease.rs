// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Who holds a shared worktree, and who is waiting for it.
//!
//! There is one registry for the process, so two nodes that point at the same
//! shared folder (two Workspace nodes with different branches, for example)
//! still take turns. A holder keeps the lease until its guard drops; a waiter
//! can be cancelled while it waits, and the turn passes to the next waiter in
//! order. A delegated worker whose parent run already holds the lease is nested
//! into the same turn instead of waiting for the run that is waiting for it.

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use silk_core::RunControl;
use tokio::sync::Notify;

struct Holder {
    agent: String,
    branch: String,
    control: Option<RunControl>,
    /// Controls of delegated runs that share this holder's turn.
    nested: Vec<RunControl>,
}

struct WaiterData {
    agent: String,
    branch: String,
    control: Option<RunControl>,
    granted: AtomicBool,
    cancelled: AtomicBool,
    previous: OnceLock<Option<String>>,
}

struct Waiter {
    data: Arc<WaiterData>,
}

/// Removes a waiter if the future waiting for its turn is dropped before it is
/// handed the turn (a stopped or aborted run).
struct WaitGuard {
    registry: LeaseRegistry,
    slot: Arc<Mutex<Slot>>,
    data: Arc<WaiterData>,
    armed: bool,
}

impl Drop for WaitGuard {
    fn drop(&mut self) {
        if self.armed {
            self.registry.cancel_waiter(&self.slot, &self.data);
        }
    }
}

struct ParallelUse {
    id: u64,
    agent: String,
}

struct Slot {
    holder: Option<Holder>,
    waiters: VecDeque<Waiter>,
    /// Runs in a folder nobody waits turns for (`Work in parallel` on).
    parallel: Vec<ParallelUse>,
    /// Set while Remove or Force remove holds the folder for its final check
    /// and removal.
    exclusive: Option<String>,
    last_finished: Option<String>,
    notify: Arc<Notify>,
}

impl Default for Slot {
    fn default() -> Self {
        Slot {
            holder: None,
            waiters: VecDeque::new(),
            parallel: Vec::new(),
            exclusive: None,
            last_finished: None,
            notify: Arc::new(Notify::new()),
        }
    }
}

static NEXT_PARALLEL: AtomicU64 = AtomicU64::new(1);

/// The process's shared-worktree registry.
#[derive(Clone)]
pub struct LeaseRegistry {
    slots: Arc<Mutex<HashMap<String, Arc<Mutex<Slot>>>>>,
}

impl Default for LeaseRegistry {
    fn default() -> Self {
        LeaseRegistry { slots: Arc::new(Mutex::new(HashMap::new())) }
    }
}

impl std::fmt::Debug for LeaseRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LeaseRegistry").finish_non_exhaustive()
    }
}

/// Who is using or waiting for a worktree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LeaseUser {
    Working(String),
    Waiting(String),
    /// Remove or Force remove is holding the folder.
    Removing,
}

/// Why a turn could not be taken.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AcquireError {
    /// The waiter was stopped while it waited; it never entered the folder.
    Stopped,
    /// A parent run already holds the shared worktree on another branch.
    OtherBranch { holder: String, branch: String },
}

impl std::fmt::Display for AcquireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AcquireError::Stopped => f.write_str("stopped while waiting for the shared worktree"),
            AcquireError::OtherBranch { holder, branch } => write!(
                f,
                "the shared worktree is held by {holder} on branch '{branch}', so this worker cannot switch it"
            ),
        }
    }
}

impl std::error::Error for AcquireError {}

/// A held turn. Dropping it releases the shared worktree; a nested turn shares
/// its parent's and releases nothing.
#[derive(Debug)]
pub struct LeaseGuard {
    registry: LeaseRegistry,
    key: String,
    nested: bool,
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        if !self.nested {
            self.registry.release(&self.key);
        }
    }
}

/// A run working in a parallel (`Work in parallel` on) worktree. Several runs
/// may hold one at once; it only records presence so Remove refuses while a run
/// is in the folder.
#[derive(Debug)]
pub struct ParallelGuard {
    registry: LeaseRegistry,
    key: String,
    id: u64,
}

impl Drop for ParallelGuard {
    fn drop(&mut self) {
        self.registry.leave_parallel(&self.key, self.id);
    }
}

/// Exclusive access to one folder while Remove or Force remove checks and
/// removes it. Dropping it releases the folder on every path.
#[derive(Debug)]
pub struct ExclusiveGuard {
    registry: LeaseRegistry,
    key: String,
    owner: String,
}

impl Drop for ExclusiveGuard {
    fn drop(&mut self) {
        self.registry.release_exclusive(&self.key, &self.owner);
    }
}

/// A taken turn, and who held the folder before.
#[derive(Debug)]
pub struct Acquired {
    pub guard: LeaseGuard,
    pub previous_agent: Option<String>,
    pub nested: bool,
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

impl LeaseRegistry {
    fn slot(&self, key: &str) -> Arc<Mutex<Slot>> {
        let mut slots = lock(&self.slots);
        slots.entry(key.to_string()).or_insert_with(|| Arc::new(Mutex::new(Slot::default()))).clone()
    }

    /// Take the turn for *key* for *agent* on *branch*.
    ///
    /// *parent* is the delegating run's control when this run is a worker; if
    /// that control (or one of its parents) already holds the turn on the same
    /// branch, the worker shares it. *cancel* ends a wait with
    /// [`AcquireError::Stopped`]. *on_wait* is told whom the waiter is behind.
    #[allow(clippy::too_many_arguments)]
    pub async fn acquire(
        &self,
        key: &str,
        agent: &str,
        branch: &str,
        control: Option<&RunControl>,
        parent: Option<&RunControl>,
        mut on_wait: impl FnMut(&str),
        cancel: impl Future<Output = ()>,
    ) -> Result<Acquired, AcquireError> {
        let slot = self.slot(key);
        let notify = {
            let state = lock(&slot);
            state.notify.clone()
        };
        let waiter_data = {
            let mut state = lock(&slot);
            if let Some(nested) = self.nested(&state, branch, parent) {
                match nested {
                    Ok(()) => {
                        let previous = state.last_finished.clone();
                        if let (Some(holder), Some(control)) = (state.holder.as_mut(), control) {
                            if !holder.nested.iter().any(|known| known.same(control)) {
                                holder.nested.push(control.clone());
                            }
                        }
                        return Ok(Acquired {
                            guard: LeaseGuard { registry: self.clone(), key: key.to_string(), nested: true },
                            previous_agent: previous,
                            nested: true,
                        });
                    }
                    Err(error) => return Err(error),
                }
            }
            if state.holder.is_none() && state.waiters.is_empty() && state.exclusive.is_none() {
                let previous = state.last_finished.clone();
                state.holder = Some(Holder {
                    agent: agent.to_string(),
                    branch: branch.to_string(),
                    control: control.cloned(),
                    nested: Vec::new(),
                });
                return Ok(Acquired {
                    guard: LeaseGuard { registry: self.clone(), key: key.to_string(), nested: false },
                    previous_agent: previous,
                    nested: false,
                });
            }
            let data = Arc::new(WaiterData {
                agent: agent.to_string(),
                branch: branch.to_string(),
                control: control.cloned(),
                granted: AtomicBool::new(false),
                cancelled: AtomicBool::new(false),
                previous: OnceLock::new(),
            });
            state.waiters.push_back(Waiter { data: Arc::clone(&data) });
            data
        };
        let mut waiter_guard = WaitGuard {
            registry: self.clone(),
            slot: Arc::clone(&slot),
            data: Arc::clone(&waiter_data),
            armed: true,
        };
        tokio::pin!(cancel);
        let mut last_line: Option<String> = None;
        loop {
            let line = {
                let mut state = lock(&slot);
                if waiter_data.granted.load(Ordering::Acquire) {
                    waiter_guard.armed = false;
                    let previous = waiter_data.previous.get().cloned().flatten();
                    return Ok(Acquired {
                        guard: LeaseGuard { registry: self.clone(), key: key.to_string(), nested: false },
                        previous_agent: previous,
                        nested: false,
                    });
                }
                // A worker whose parent took the turn while it waited joins it
                // instead of sitting behind the parent forever.
                if let Some(nested) = self.nested(&state, branch, parent) {
                    if nested.is_ok() {
                        if let (Some(holder), Some(control)) = (state.holder.as_mut(), control) {
                            if !holder.nested.iter().any(|known| known.same(control)) {
                                holder.nested.push(control.clone());
                            }
                        }
                    }
                    drop(state);
                    waiter_guard.armed = false;
                    self.cancel_waiter(&slot, &waiter_data);
                    return match nested {
                        Ok(()) => Ok(Acquired {
                            guard: LeaseGuard { registry: self.clone(), key: key.to_string(), nested: true },
                            previous_agent: None,
                            nested: true,
                        }),
                        Err(error) => Err(error),
                    };
                }
                some_ahead(&state, &waiter_data)
            };
            if last_line.as_deref() != Some(line.as_str()) {
                on_wait(&line);
                last_line = Some(line);
            }
            let notified = notify.notified();
            {
                let _state = lock(&slot);
                if waiter_data.granted.load(Ordering::Acquire) {
                    continue;
                }
            }
            tokio::select! {
                () = notified => {}
                () = &mut cancel => {
                    waiter_guard.armed = false;
                    self.cancel_waiter(&slot, &waiter_data);
                    return Err(AcquireError::Stopped);
                }
            }
        }
    }

    fn nested(
        &self,
        state: &Slot,
        branch: &str,
        parent: Option<&RunControl>,
    ) -> Option<Result<(), AcquireError>> {
        let holder = state.holder.as_ref()?;
        let parent = parent?;
        let mut current = Some(parent.clone());
        while let Some(control) = current {
            let inside = holder.control.as_ref().is_some_and(|held| held.same(&control))
                || holder.nested.iter().any(|held| held.same(&control));
            if inside {
                if holder.branch == branch {
                    return Some(Ok(()));
                }
                return Some(Err(AcquireError::OtherBranch {
                    holder: holder.agent.clone(),
                    branch: holder.branch.clone(),
                }));
            }
            current = control.parent();
        }
        None
    }

    fn cancel_waiter(&self, slot: &Arc<Mutex<Slot>>, data: &Arc<WaiterData>) {
        let notify = {
            let mut state = lock(slot);
            data.cancelled.store(true, Ordering::Release);
            let remove = |state: &mut Slot| {
                state.waiters.retain(|waiter| !Arc::ptr_eq(&waiter.data, data));
            };
            if data.granted.load(Ordering::Acquire) {
                // It was promoted just as the cancel arrived: hand the turn on.
                if state.holder.as_ref().is_some_and(|holder| holder.agent == data.agent) {
                    state.holder = None;
                    if let Some(previous) = &state.last_finished {
                        let _ = previous;
                    }
                    promote(&mut state);
                }
            } else {
                remove(&mut state);
            }
            state.notify.clone()
        };
        notify.notify_waiters();
    }

    fn release(&self, key: &str) {
        let Some(slot) = lock(&self.slots).get(key).cloned() else { return };
        let notify = {
            let mut state = lock(&slot);
            if let Some(holder) = state.holder.take() {
                state.last_finished = Some(holder.agent);
            }
            promote(&mut state);
            state.notify.clone()
        };
        notify.notify_waiters();
    }

    /// Register a run working in a parallel worktree. Several runs may be
    /// registered at once; only an exclusive removal refuses them.
    pub fn enter_parallel(&self, key: &str, agent: &str) -> Result<ParallelGuard, LeaseUser> {
        let slot = self.slot(key);
        let mut state = lock(&slot);
        if state.exclusive.is_some() {
            return Err(LeaseUser::Removing);
        }
        let id = NEXT_PARALLEL.fetch_add(1, Ordering::Relaxed);
        state.parallel.push(ParallelUse { id, agent: agent.to_string() });
        Ok(ParallelGuard { registry: self.clone(), key: key.to_string(), id })
    }

    fn leave_parallel(&self, key: &str, id: u64) {
        let Some(slot) = lock(&self.slots).get(key).cloned() else { return };
        let mut state = lock(&slot);
        state.parallel.retain(|run| run.id != id);
    }

    /// Hold *key* exclusively: refuses while any run holds or waits for the
    /// folder.
    pub fn lock_exclusive(&self, key: &str, owner: &str) -> Result<ExclusiveGuard, LeaseUser> {
        let slot = self.slot(key);
        let mut state = lock(&slot);
        if let Some(user) = active_user(&state) {
            return Err(user);
        }
        state.exclusive = Some(owner.to_string());
        Ok(ExclusiveGuard { registry: self.clone(), key: key.to_string(), owner: owner.to_string() })
    }

    fn release_exclusive(&self, key: &str, owner: &str) {
        let Some(slot) = lock(&self.slots).get(key).cloned() else { return };
        let notify = {
            let mut state = lock(&slot);
            if state.exclusive.as_deref() == Some(owner) {
                state.exclusive = None;
            }
            promote(&mut state);
            state.notify.clone()
        };
        notify.notify_waiters();
    }

    /// The agent using or waiting for the folder, if anyone is.
    pub fn user_state(&self, key: &str) -> Option<LeaseUser> {
        let slot = lock(&self.slots).get(key).cloned()?;
        let state = lock(&slot);
        if let Some(user) = active_user(&state) {
            return Some(user);
        }
        state.exclusive.as_ref().map(|_| LeaseUser::Removing)
    }

    /// The agent using or waiting for the folder, if anyone is.
    pub fn user(&self, key: &str) -> Option<String> {
        self.user_state(key).map(|user| match user {
            LeaseUser::Working(agent) => agent,
            LeaseUser::Waiting(agent) => format!("{agent} (waiting)"),
            LeaseUser::Removing => "removal in progress".to_string(),
        })
    }

    /// Whether anyone holds or waits for the folder.
    pub fn in_use(&self, key: &str) -> bool {
        self.user(key).is_some()
    }
}

fn active_user(state: &Slot) -> Option<LeaseUser> {
    if state.exclusive.is_some() {
        return Some(LeaseUser::Removing);
    }
    if let Some(holder) = &state.holder {
        return Some(LeaseUser::Working(holder.agent.clone()));
    }
    if let Some(waiter) = state.waiters.iter().find(|waiter| !waiter.data.cancelled.load(Ordering::Acquire)) {
        return Some(LeaseUser::Waiting(waiter.data.agent.clone()));
    }
    if let Some(run) = state.parallel.first() {
        return Some(LeaseUser::Working(run.agent.clone()));
    }
    None
}

fn promote(state: &mut Slot) {
    if state.exclusive.is_some() {
        return;
    }
    while let Some(waiter) = state.waiters.pop_front() {
        if waiter.data.cancelled.load(Ordering::Acquire) {
            continue;
        }
        let previous = state.last_finished.clone();
        let _ = waiter.data.previous.set(previous);
        waiter.data.granted.store(true, Ordering::Release);
        state.holder = Some(Holder {
            agent: waiter.data.agent.clone(),
            branch: waiter.data.branch.clone(),
            control: waiter.data.control.clone(),
            nested: Vec::new(),
        });
        return;
    }
}

/// The name of whoever a waiter is behind.
fn some_ahead(state: &Slot, waiter: &Arc<WaiterData>) -> String {
    if state.exclusive.is_some() {
        return "the removal of this worktree".to_string();
    }
    let mut previous: Option<&str> = state.holder.as_ref().map(|holder| holder.agent.as_str());
    for queued in &state.waiters {
        if Arc::ptr_eq(&queued.data, waiter) {
            break;
        }
        if !queued.data.cancelled.load(Ordering::Acquire) {
            previous = Some(queued.data.agent.as_str());
        }
    }
    previous.unwrap_or("another run").to_string()
}

/// The process's registry.
pub fn registry() -> &'static LeaseRegistry {
    static REGISTRY: OnceLock<LeaseRegistry> = OnceLock::new();
    REGISTRY.get_or_init(LeaseRegistry::default)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_waiter_is_told_who_it_is_behind_and_can_stop() {
        let registry = LeaseRegistry::default();
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        runtime.block_on(async {
            let held = registry
                .acquire("f", "first", "one", None, None, |_| {}, std::future::pending())
                .await
                .unwrap();
            let seen = Arc::new(std::sync::Mutex::new(String::new()));
            let cancelled = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&cancelled);
            let waiting = {
                let registry = registry.clone();
                let seen = Arc::clone(&seen);
                async move {
                    registry
                        .acquire(
                            "f",
                            "second",
                            "two",
                            None,
                            None,
                            |line| seen.lock().unwrap_or_else(|error| error.into_inner()).push_str(line),
                            async move {
                                while !flag.load(Ordering::Acquire) {
                                    tokio::time::sleep(Duration::from_millis(2)).await;
                                }
                            },
                        )
                        .await
                }
            };
            let (result, ()) = tokio::join!(waiting, async {
                tokio::time::sleep(Duration::from_millis(20)).await;
                cancelled.store(true, Ordering::Release);
            });
            assert_eq!(result.unwrap_err(), AcquireError::Stopped);
            let seen = seen.lock().unwrap_or_else(|error| error.into_inner()).clone();
            assert!(seen.contains("first"), "{seen}");
            drop(held);
            assert!(registry.user("f").is_none());
        });
    }

    #[test]
    fn a_dropped_waiting_future_does_not_hold_the_queue() {
        let registry = LeaseRegistry::default();
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        runtime.block_on(async {
            let held = registry
                .acquire("f-dropped", "first", "one", None, None, |_| {}, std::future::pending())
                .await
                .unwrap();
            let registry_wait = registry.clone();
            let waiting = registry_wait.acquire(
                "f-dropped",
                "second",
                "two",
                None,
                None,
                |_| {},
                std::future::pending(),
            );
            assert!(
                tokio::time::timeout(Duration::from_millis(20), waiting).await.is_err(),
                "it was waiting"
            );
            assert_eq!(registry.user("f-dropped").as_deref(), Some("first"));
            drop(held);
            assert!(registry.user("f-dropped").is_none(), "the dropped waiter left no ghost");
            let next = tokio::time::timeout(
                Duration::from_millis(200),
                registry.acquire("f-dropped", "third", "three", None, None, |_| {}, std::future::pending()),
            )
            .await
            .expect("the next run takes the free turn immediately")
            .unwrap();
            assert!(!next.nested);
        });
    }

    #[test]
    fn a_turn_passes_in_order_and_a_nested_child_shares_its_parents_turn() {
        let registry = LeaseRegistry::default();
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        runtime.block_on(async {
            let parent = RunControl::new("orchestrator");
            let held = registry
                .acquire("f", "parent", "main", Some(&parent), None, |_| {}, std::future::pending())
                .await
                .unwrap();
            let nested = registry
                .acquire("f", "worker", "main", None, Some(&parent), |_| {}, std::future::pending())
                .await
                .unwrap();
            assert!(nested.nested);
            assert_eq!(registry.user("f").as_deref(), Some("parent"));
            drop(nested);
            assert_eq!(registry.user("f").as_deref(), Some("parent"), "the parent keeps its turn");
            drop(held);
            assert!(registry.user("f").is_none());
        });
    }
}
