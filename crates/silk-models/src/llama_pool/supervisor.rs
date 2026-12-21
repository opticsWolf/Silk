// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The pool actor: one task that owns every `llama-server`, and the process
//! lifecycle it drives.
//!
//! A `llama-server` is a child process with a port, a VRAM footprint and a
//! crash history, and all three are shared state: a second start must not meet
//! the first one on a fixed port (G19), an eject must let the streams in flight
//! finish before it cuts them (G16), and a crash must be counted before it is
//! restarted (G6). One task owning the map is how that stays true — and why
//! this module is the only place a pool's process is spawned, watched, killed
//! or reaped.
//!
//! The command loop is a thin dispatcher: every answer lives in its own method
//! on [`Actor`], because a single function holding the whole state machine was
//! 330 lines and a complexity score to match.
//!
//! The two halves of a pool that are *not* a process live beside this file:
//! [`super::SlotRouter`] (D47's slot bindings) and [`super::Recovery`] (G6's
//! crash budget). Both are pure, so both are tested without a server.

use super::*;

/// The next generation number, spent as it is handed out.
///
/// A free function of the counter rather than a method, so a handler that
/// already holds one pool's entry can still take the next number.
fn next_generation(next: &mut u64) -> u64 {
    let generation = *next;
    *next += 1;
    generation
}

/// One `ensure` waiting for a pool to become available.
struct WaitingEnsure {
    /// The spec to start after an eject finishes. `None` when the pool is
    /// already starting and this only waits for readiness.
    restart: Option<LlamaSpec>,
    reply: EnsureReply,
}

/// The ensures waiting on a pool that is still starting (or stopping).
type Waiting = HashMap<String, Vec<WaitingEnsure>>;

/// The state one actor owns.
///
/// The fields are borrowed rather than owned so each command's handler is a
/// method here and the loop stays four lines.
struct Actor<'a> {
    pools: &'a mut HashMap<String, Managed>,
    pending: &'a mut Waiting,
    next_generation: &'a mut u64,
    tx: &'a mpsc::Sender<Command>,
}

impl Actor<'_> {
    /// One command. `true` means the manager has shut down and the loop ends.
    fn handle(&mut self, command: Command) -> bool {
        match command {
            Command::Ensure { spec, reply } => self.ensure(*spec, reply),
            Command::Started { id, generation, pool, child, log_path, estimated_vram_mb } => {
                self.started(&id, generation, pool, *child, log_path, estimated_vram_mb)
            }
            Command::StartFailed { id, generation, error, log_path } => {
                self.start_failed(&id, generation, error, log_path)
            }
            Command::Unhealthy { id, generation } => self.unhealthy(&id, generation),
            Command::Lookup { id, reply } => {
                let found = self
                    .pools
                    .get(&id)
                    .filter(|managed| managed.state != PoolState::Stopping)
                    .map(|managed| managed.pool.clone());
                let _ = reply.send(found);
            }
            Command::Spec { id, reply } => {
                let found = self
                    .pools
                    .get(&id)
                    .filter(|managed| managed.state != PoolState::Stopping)
                    .map(|managed| managed.spec.clone());
                let _ = reply.send(found);
            }
            Command::Eject { id, reply } => self.eject(id, reply),
            Command::Ejected { id, generation, cut, reply } => self.ejected(&id, generation, cut, reply),
            Command::ChildGone { id, generation } => self.child_gone(&id, generation),
            Command::Status { reply } => self.status(reply),
            Command::Shutdown { reply } => {
                self.shutdown(reply);
                return true;
            }
        }
        false
    }

    /// A pool is asked for: hand it back, queue behind it, or start it.
    fn ensure(&mut self, spec: LlamaSpec, reply: EnsureReply) {
        if let Some(managed) = self.pools.get_mut(&spec.id) {
            match managed.state {
                PoolState::Ready => {
                    let _ = reply.send(Ok(managed.pool.clone()));
                }
                PoolState::Starting | PoolState::Restarting => {
                    self.pending
                        .entry(spec.id.clone())
                        .or_default()
                        .push(WaitingEnsure { restart: None, reply });
                }
                PoolState::Stopping => {
                    // The old process is on its way out; start this one after
                    // it has gone, so two servers never share an id (or a
                    // fixed port).
                    self.pending
                        .entry(spec.id.clone())
                        .or_default()
                        .push(WaitingEnsure { restart: Some(spec.clone()), reply });
                }
                PoolState::Failed | PoolState::Stopped => {
                    // A failed pool is not a dead end: a request for it starts
                    // a fresh attempt, with a new generation and a fresh
                    // restart budget. The old error (and the log tail in it)
                    // is kept so a second failure still says what the first
                    // one said.
                    let mut retry = spec;
                    if retry.port == 0 {
                        retry.port = managed.spec.port;
                    }
                    managed.spec = retry.clone();
                    managed.previous_error = managed.error.take();
                    managed.recovery.clear();
                    managed.state = PoolState::Starting;
                    managed.watched = Arc::new(AtomicBool::new(true));
                    managed.generation = next_generation(self.next_generation);
                    managed.start_in_flight = true;
                    managed.reaping = false;
                    self.pending
                        .entry(retry.id.clone())
                        .or_default()
                        .push(WaitingEnsure { restart: None, reply });
                    spawn_pool(retry, self.tx.clone(), managed.generation);
                }
            }
            return;
        }
        self.pending.entry(spec.id.clone()).or_default().push(WaitingEnsure { restart: None, reply });
        let generation = next_generation(self.next_generation);
        self.pools.insert(
            spec.id.clone(),
            Managed {
                pool: placeholder_pool(&spec),
                log_path: spec.log_path.clone().unwrap_or_default(),
                log_temp: spec.log_path.is_none(),
                spec: spec.clone(),
                child: None,
                recovery: Recovery::new(MAX_RESTARTS, RESTART_WINDOW),
                state: PoolState::Starting,
                error: None,
                previous_error: None,
                estimated_vram_mb: None,
                installed: None,
                watched: Arc::new(AtomicBool::new(true)),
                generation,
                start_in_flight: true,
                reaping: false,
                pending_eject: None,
            },
        );
        spawn_pool(spec, self.tx.clone(), generation);
    }

    /// A start came up: install it, or kill it if its slot moved on.
    fn started(
        &mut self,
        id: &str,
        generation: u64,
        pool: Arc<LlamaPool>,
        child: ChildHandle,
        log_path: PathBuf,
        estimated_vram_mb: Option<u64>,
    ) {
        let Some(managed) = self.pools.get_mut(id) else {
            child.kill();
            return;
        };
        if managed.generation != generation {
            // A start that finished after its slot was replaced must not
            // install itself over the newer attempt. Dropping the handle kills
            // the child.
            child.kill();
            return;
        }
        managed.start_in_flight = false;
        if managed.state == PoolState::Stopping {
            // The slot was ejected while this start was in flight. Its child
            // is the one a relaunch would meet on a fixed port, so it is
            // killed and **reaped** before the slot is freed (G19): the
            // eject's answer and the relaunch both wait for `ChildGone`.
            managed.reaping = true;
            reap(id.to_string(), generation, child, self.tx.clone());
            return;
        }
        // The port is fixed for the pool's life: record the one this server
        // came up on, so every restart reuses it instead of moving (and
        // stranding every client already handed out).
        let port = pool.port;
        managed.spec.port = port;
        managed.log_path = log_path;
        managed.log_temp = managed.spec.log_path.is_none();
        managed.child = Some(child);
        managed.estimated_vram_mb = estimated_vram_mb;
        managed.state = PoolState::Ready;
        managed.error = None;
        managed.previous_error = None;
        managed.watched.store(true, Ordering::SeqCst);
        let installed = if matches!(
            &managed.installed,
            Some(live) if live.port == port && live.spec == managed.spec
        ) {
            // The same address and the same arguments the pool's clients
            // already hold: keep the Arc (its base URL, slot bindings and
            // in-flight count) and only refresh what the new process says.
            managed.pool.revived(pool.version());
            managed.pool.clone()
        } else {
            managed.pool = pool.clone();
            managed.installed = Some(Installed { port, spec: managed.spec.clone() });
            pool
        };
        watch(id.to_string(), generation, installed.clone(), managed.watched.clone(), self.tx.clone());
        for waiter in self.pending.remove(id).unwrap_or_default() {
            let _ = waiter.reply.send(Ok(installed.clone()));
        }
    }

    /// A start did not come up: record why and answer everyone waiting.
    fn start_failed(&mut self, id: &str, generation: u64, error: String, log_path: Option<PathBuf>) {
        let Some(managed) = self.pools.get_mut(id) else { return };
        if managed.generation != generation {
            return;
        }
        managed.start_in_flight = false;
        if managed.state == PoolState::Stopping {
            // A start that lost the race with an eject owns no child: the slot
            // is free as soon as the eject has been registered, and the eject
            // (not this failure) answers anything queued behind it.
            self.finish_eject_if_ready(id);
            return;
        }
        // A retry that fails too still says what the attempt it retried said,
        // log tail included.
        let error = Recovery::merge(error, managed.previous_error.take());
        managed.state = PoolState::Failed;
        managed.error = Some(error.clone());
        managed.child = None;
        if let Some(log_path) = log_path {
            managed.log_path = log_path;
        }
        managed.log_temp = managed.spec.log_path.is_none();
        for waiter in self.pending.remove(id).unwrap_or_default() {
            let _ = waiter.reply.send(Err(error.clone()));
        }
    }

    /// `/health` gave up on a server that is supposed to be ready (G6).
    fn unhealthy(&mut self, id: &str, generation: u64) {
        let Some(managed) = self.pools.get_mut(id) else { return };
        if managed.generation != generation {
            return;
        }
        if matches!(managed.state, PoolState::Stopped | PoolState::Stopping | PoolState::Failed) {
            return;
        }
        managed.watched.store(false, Ordering::SeqCst);
        managed.pool.set_healthy(false);
        if let Some(child) = managed.child.take() {
            child.kill();
        }
        match managed.recovery.observe(Instant::now()) {
            Next::GiveUp { message } => {
                let tail = read_log_tail(&managed.log_path);
                managed.state = PoolState::Failed;
                managed.error = Some(match tail.is_empty() {
                    true => message,
                    false => format!("{message}\n{tail}"),
                });
                managed.pool.set_healthy(false);
                return;
            }
            Next::Restart => {}
        }
        managed.state = PoolState::Restarting;
        let spec = managed.spec.clone();
        managed.watched = Arc::new(AtomicBool::new(true));
        managed.generation = next_generation(self.next_generation);
        managed.start_in_flight = true;
        spawn_pool(spec, self.tx.clone(), managed.generation);
    }

    /// Stop one pool: the drain runs in its own task, so every other command
    /// is still answered while it waits (G16).
    fn eject(&mut self, id: String, reply: oneshot::Sender<Result<String, String>>) {
        let Some(managed) = self.pools.get_mut(&id) else {
            let _ = reply.send(Err(format!("no pool '{id}'")));
            return;
        };
        if managed.state == PoolState::Stopping {
            let _ = reply.send(Err(format!("no pool '{id}'")));
            return;
        }
        managed.watched.store(false, Ordering::SeqCst);
        managed.state = PoolState::Stopping;
        // G16: give the streams a chance to finish, then cut them. The answer,
        // the slot and any relaunch wait for the *server*: a start still in
        // flight is reaped first (G19).
        let pool = managed.pool.clone();
        let generation = managed.generation;
        tokio::spawn(stop_pool(id, generation, pool, reply, self.tx.clone()));
    }

    /// The drain is over: kill the server (or note that a start owns it), and
    /// free the slot only once it is really gone (G19).
    fn ejected(
        &mut self,
        id: &str,
        generation: u64,
        cut: usize,
        reply: oneshot::Sender<Result<String, String>>,
    ) {
        let stopping = self
            .pools
            .get(id)
            .map(|managed| managed.generation == generation && managed.state == PoolState::Stopping)
            .unwrap_or(false);
        if !stopping {
            let _ = reply.send(Err(format!("the pool '{id}' changed while it was stopping")));
            return;
        }
        let Some(managed) = self.pools.get_mut(id) else { return };
        managed.pending_eject = Some(PendingEject { cut, reply });
        if let Some(child) = managed.child.take() {
            managed.reaping = true;
            reap(id.to_string(), generation, child, self.tx.clone());
        }
        self.finish_eject_if_ready(id);
    }

    /// The reaper says the server is gone: the slot can be freed.
    fn child_gone(&mut self, id: &str, generation: u64) {
        let Some(managed) = self.pools.get_mut(id) else { return };
        if managed.generation != generation || !managed.reaping {
            return;
        }
        managed.reaping = false;
        self.finish_eject_if_ready(id);
    }

    /// Every pool, ready or not.
    fn status(&mut self, reply: oneshot::Sender<Vec<PoolStatus>>) {
        let mut rows: Vec<PoolStatus> = self
            .pools
            .values()
            .filter(|managed| managed.state != PoolState::Stopping)
            .map(|managed| PoolStatus {
                id: managed.spec.id.clone(),
                model: model_stem(&managed.spec.model_path),
                model_path: managed.spec.model_path.clone(),
                url: managed.pool.base_url.clone(),
                state: managed.state,
                slots: managed.spec.parallel,
                restarts: managed.recovery.attempts(),
                backend: managed.pool.backend(),
                build: managed.pool.build(),
                affinity: managed.pool.affinity(),
                in_flight: managed.pool.in_flight(),
                pid: managed.child.as_ref().and_then(|child| child.child.id()),
                gpu_layers: managed.spec.gpu_layers,
                estimated_vram_mb: managed.estimated_vram_mb,
                log_tail: if managed.state == PoolState::Failed {
                    read_log_tail(&managed.log_path)
                } else {
                    String::new()
                },
                error: managed.error.clone(),
            })
            .collect();
        rows.sort_by(|a, b| a.id.cmp(&b.id));
        let _ = reply.send(rows);
    }

    /// §4.1: every child killed, every temp log swept, every answer sent.
    fn shutdown(&mut self, reply: Option<oneshot::Sender<()>>) {
        for (_, mut managed) in self.pools.drain() {
            managed.watched.store(false, Ordering::SeqCst);
            managed.state = PoolState::Stopped;
            if let Some(child) = managed.child.take() {
                child.kill();
            }
            if let Some(PendingEject { reply, .. }) = managed.pending_eject.take() {
                let _ = reply.send(Err("the pool manager is shutting down".into()));
            }
            if managed.log_temp {
                remove_temp_log(managed.log_path.clone());
            }
        }
        if let Some(reply) = reply {
            let _ = reply.send(());
        }
    }

    /// Free a slot whose eject is answered and whose server is gone, and start
    /// the re-launch queued behind it.
    fn finish_eject_if_ready(&mut self, id: &str) {
        finish_eject_if_ready(id, self.pools, self.pending, self.tx, self.next_generation);
    }
}

pub(super) async fn actor(rx: mpsc::Receiver<Command>, tx: mpsc::Sender<Command>) {
    actor_with(rx, tx, HashMap::new()).await;
}

/// The actor loop over an initial set of pools. Production starts empty;
/// tests seed pools so an eject can be exercised without a server binary.
pub(super) async fn actor_with(
    mut rx: mpsc::Receiver<Command>,
    tx: mpsc::Sender<Command>,
    mut pools: HashMap<String, Managed>,
) {
    let mut pending: Waiting = HashMap::new();
    let mut next_generation = pools.values().map(|managed| managed.generation).max().unwrap_or(0) + 1;
    let mut actor =
        Actor { pools: &mut pools, pending: &mut pending, next_generation: &mut next_generation, tx: &tx };
    while let Some(command) = rx.recv().await {
        if actor.handle(command) {
            return;
        }
    }
}

pub(super) fn placeholder_pool(spec: &LlamaSpec) -> Arc<LlamaPool> {
    Arc::new(LlamaPool::new(spec, spec.port, LlamaVersion::default()))
}

/// Start one pool off the actor's thread and report back.
///
/// The VRAM estimate is measured here, on this task, for the same reason: it
/// reads the model file, and the actor must keep answering while a 30 GB file's
/// header is on its way in from a slow disk.
fn spawn_pool(spec: LlamaSpec, tx: mpsc::Sender<Command>, generation: u64) {
    tokio::spawn(async move {
        let id = spec.id.clone();
        let estimated_vram_mb = estimate_vram_mb(&spec);
        match start_pool(&spec).await {
            Ok((pool, child, log_path)) => {
                let _ = tx
                    .send(Command::Started {
                        id,
                        generation,
                        pool,
                        child: Box::new(child),
                        log_path,
                        estimated_vram_mb,
                    })
                    .await;
            }
            Err((error, log_path)) => {
                let _ = tx.send(Command::StartFailed { id, generation, error, log_path }).await;
            }
        }
    });
}

/// Wait out G16 off the actor loop, then report the slot free.
async fn stop_pool(
    id: String,
    generation: u64,
    pool: Arc<LlamaPool>,
    reply: oneshot::Sender<Result<String, String>>,
    tx: mpsc::Sender<Command>,
) {
    let deadline = Instant::now() + EJECT_GRACE;
    while pool.in_flight() > 0 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let cut = pool.in_flight();
    let _ = tx.send(Command::Ejected { id, generation, cut, reply }).await;
}

/// Kill a child off the actor loop and report that it is really gone.
///
/// The report is what frees its slot (G19): until then the process may still
/// hold the port a relaunch would start on.
fn reap(id: String, generation: u64, child: ChildHandle, tx: mpsc::Sender<Command>) {
    tokio::spawn(async move {
        child.kill_and_wait().await;
        let _ = tx.send(Command::ChildGone { id, generation }).await;
    });
}

/// Free a slot whose eject is answered and whose server is gone, and start
/// the re-launch queued behind it.
///
/// Nothing is removed while a start of it is in flight or a child of it is
/// still being reaped: a relaunch would meet that server on the pool's fixed
/// port, which is the one thing the actor promises never happens (G19).
fn finish_eject_if_ready(
    id: &str,
    pools: &mut HashMap<String, Managed>,
    pending: &mut Waiting,
    tx: &mpsc::Sender<Command>,
    next_generation: &mut u64,
) {
    let ready = pools.get(id).is_some_and(|managed| {
        managed.pending_eject.is_some() && !managed.start_in_flight && !managed.reaping
    });
    if !ready {
        return;
    }
    let Some(mut managed) = pools.remove(id) else { return };
    managed.watched.store(false, Ordering::SeqCst);
    managed.state = PoolState::Stopped;
    if let Some(child) = managed.child.take() {
        child.kill();
    }
    if let Some(PendingEject { cut, reply }) = managed.pending_eject.take() {
        let _ = reply.send(if cut > 0 {
            Ok(format!("ejected with {cut} stream(s) cut"))
        } else {
            Ok(String::new())
        });
    }
    // A re-launch asked for while this pool was stopping waits here: start it
    // only now that the server it replaces is gone.
    let mut relaunch: Option<(LlamaSpec, Vec<EnsureReply>)> = None;
    for waiter in pending.remove(id).unwrap_or_default() {
        match waiter.restart {
            Some(spec) => match &mut relaunch {
                Some((_, replies)) => replies.push(waiter.reply),
                None => relaunch = Some((spec, vec![waiter.reply])),
            },
            None => {
                let _ = waiter.reply.send(Err("the pool was stopped before it became ready".into()));
            }
        }
    }
    if let Some((spec, replies)) = relaunch {
        pending
            .entry(id.to_string())
            .or_default()
            .extend(replies.into_iter().map(|reply| WaitingEnsure { restart: None, reply }));
        let generation = *next_generation;
        *next_generation += 1;
        pools.insert(
            id.to_string(),
            Managed {
                pool: placeholder_pool(&spec),
                log_path: spec.log_path.clone().unwrap_or_default(),
                log_temp: spec.log_path.is_none(),
                spec: spec.clone(),
                child: None,
                recovery: Recovery::new(MAX_RESTARTS, RESTART_WINDOW),
                state: PoolState::Starting,
                error: None,
                previous_error: None,
                estimated_vram_mb: None,
                installed: None,
                watched: Arc::new(AtomicBool::new(true)),
                generation,
                start_in_flight: true,
                reaping: false,
                pending_eject: None,
            },
        );
        spawn_pool(spec, tx.clone(), generation);
    } else if managed.log_temp {
        // The pool is gone and nothing replaces it here: the temp log has
        // done its job (a Failed pool keeps it, so its tail can still be
        // read).
        remove_temp_log(managed.log_path.clone());
    }
}

async fn start_pool(
    spec: &LlamaSpec,
) -> Result<(Arc<LlamaPool>, ChildHandle, PathBuf), (String, Option<PathBuf>)> {
    let binary = match spec.binary.clone().or_else(find_llama_server) {
        Some(path) => path,
        None => {
            return Err((
                "no llama-server found. Install it with `weave-dev sidecar install llama-server` \
(into ~/.weave/silk/bin/llama-server), set SILK_LLAMA_SERVER, or add it to PATH \
(the GGUF Loader has a Get llama-server action)."
                    .into(),
                None,
            ))
        }
    };
    let log_path = spec.log_path.clone().unwrap_or_else(|| temp_log_path(spec));
    let version = probe_version(&binary).await;
    let port = if spec.port == 0 {
        find_free_port()
            .await
            .map_err(|e| (format!("could not choose a port: {e}"), Some(log_path.clone())))?
    } else {
        spec.port
    };

    let log_file = std::fs::OpenOptions::new().create(true).append(true).open(&log_path).map_err(|e| {
        (format!("could not open the server log at {}: {e}", log_path.display()), Some(log_path.clone()))
    })?;
    // A managed local sidecar: it may log and continue when this platform
    // cannot guard it (A5.4), which is why the policy is named here rather
    // than a `.ok()` on an attach.
    let child = process::spawn(
        SpawnPolicy::LogAndContinue,
        || server_command(&binary, spec, port, &log_file),
        "llama-server",
    )
    .map_err(|e| (format!("could not start {}: {e}", binary.display()), Some(log_path.clone())))?;
    let mut child = ChildHandle { child };

    let base_url = format!("http://127.0.0.1:{port}/v1");
    let client = OpenAiCompat::local(crate::endpoint::http_client(), &base_url, model_stem(&spec.model_path));
    let deadline = Instant::now() + spec.ready_timeout;
    let mut delay = Duration::from_millis(100);
    loop {
        if let Ok(Some(status)) = child.child.try_wait() {
            let tail = read_log_tail(&log_path);
            let mut message = format!("llama-server exited during startup ({}).\n{}", status, tail);
            // A server that cannot bind its port exits at once. Say why:
            // the pool cannot quietly move, because every client already
            // handed out is pinned to this one.
            if !port_is_free(port).await {
                message = format!(
                    "port {port} is in use, so llama-server could not listen on it (another process \
holds it, or the connections of the server that just died have not closed yet). The pool keeps \
the port it started on -- its clients are pinned to it -- so a restart cannot move to a new \
one.\n{message}"
                );
            }
            return Err((message, Some(log_path.clone())));
        }
        if client.health().await {
            break;
        }
        if Instant::now() >= deadline {
            let tail = read_log_tail(&log_path);
            return Err((
                format!(
                    "llama-server did not answer /health within {}s.\n{}",
                    spec.ready_timeout.as_secs(),
                    tail
                ),
                Some(log_path.clone()),
            ));
        }
        tokio::time::sleep(delay).await;
        delay = (delay * 2).min(Duration::from_secs(1));
    }

    let pool = Arc::new(LlamaPool::new(spec, port, version));
    Ok((pool, child, log_path))
}

/// The `llama-server` command for one pool, built on demand (a guarded spawn
/// may have to build it twice).
///
/// The log file is duplicated rather than moved: a second build needs its own
/// handle to the same file.
fn server_command(
    binary: &Path,
    spec: &LlamaSpec,
    port: u16,
    log_file: &std::fs::File,
) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(binary);
    command.args(spec.args(port));
    command.stdin(std::process::Stdio::null());
    command.stdout(std::process::Stdio::null());
    match log_file.try_clone() {
        Ok(log) => command.stderr(std::process::Stdio::from(log)),
        Err(_) => command.stderr(std::process::Stdio::null()),
    };
    command.kill_on_drop(true);
    // The backend loads its DLLs from its own directory (Windows).
    if let Some(parent) = binary.parent() {
        command.current_dir(parent);
    }
    process::no_console(&mut command);
    command
}

/// Where a pool's server log goes when the caller named no file. The name
/// is the pool's, so the log of an earlier attempt is appended to rather
/// than lost on a restart.
fn temp_log_path(spec: &LlamaSpec) -> PathBuf {
    std::env::temp_dir().join(format!("silk-llama-{}.log", sanitize(&spec.id)))
}

/// Delete a temp log this code created. A just-killed child can still hold
/// its stderr for a moment (Windows refuses to delete an open file), so the
/// first attempt is made here and the rest in the background: the actor must
/// not stall, and a file the OS will sweep up anyway is never worth an error.
fn remove_temp_log(path: PathBuf) {
    match std::fs::remove_file(&path) {
        Ok(()) => return,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        // A shutdown cannot outlive the runtime by much, so the common case
        // must not depend on a task that is about to be dropped.
        Err(_) => {}
    }
    tokio::spawn(async move {
        for _ in 0..20 {
            match std::fs::remove_file(&path) {
                Ok(()) => return,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
                Err(_) => tokio::time::sleep(Duration::from_millis(50)).await,
            }
        }
    });
}

/// Whether this loopback port can be bound right now, which says whether a
/// server that refused to start was beaten to it by another process.
///
/// A hint for the failure message, never a gate on starting: a port with
/// lingering connections can look taken to a plain bind while a server that
/// sets `SO_REUSEADDR` (as llama.cpp does) still binds it.
async fn port_is_free(port: u16) -> bool {
    tokio::net::TcpListener::bind(("127.0.0.1", port)).await.is_ok()
}

/// Poll `/health` and report a death to the manager (G6).
fn watch(
    id: String,
    generation: u64,
    pool: Arc<LlamaPool>,
    watched: Arc<AtomicBool>,
    tx: mpsc::Sender<Command>,
) {
    tokio::spawn(async move {
        let mut failures = 0;
        loop {
            tokio::time::sleep(Duration::from_secs(2)).await;
            if !watched.load(Ordering::SeqCst) {
                return;
            }
            if pool.http_client().health().await {
                failures = 0;
                pool.set_healthy(true);
                continue;
            }
            failures += 1;
            // One missed poll is a busy server, not a corpse.
            if failures >= 2 {
                pool.set_healthy(false);
                let _ = tx.send(Command::Unhealthy { id, generation }).await;
                return;
            }
        }
    });
}

pub(super) fn read_log_tail(path: &Path) -> String {
    let Ok(text) = std::fs::read_to_string(path) else { return String::new() };
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(LOG_TAIL_LINES)..].join("\n").trim().to_string()
}

pub(super) fn sanitize(id: &str) -> String {
    id.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '-' }).collect()
}
