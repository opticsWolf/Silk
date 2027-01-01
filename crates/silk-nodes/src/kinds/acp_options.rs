// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Option lists an external agent can report before its node has run.
//!
//! Asking starts the preset in a new empty folder, opens one session, sends no
//! prompt, and closes the process. Answers are cached per agent for ten minutes;
//! callers that arrive while one launch is in flight share that launch.

use std::collections::HashMap;
use std::future::Future;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use silk_acp::client::{AcpClient, AgentSpec};
use tokio::runtime::Handle;

use super::acp_presets::{launch, Approval, Preset};
use super::acp_run::explained;
use super::acp_session::sync_options;
use super::talk::{AgentOption, Talk};

/// How long one ask, including a wait for another caller's launch, may take.
const ASK_WAIT: Duration = Duration::from_secs(60);
/// How long a successful answer stays fresh.
const CACHE_FOR: Duration = Duration::from_secs(600);

type Answer = Result<Vec<AgentOption>, String>;

#[derive(Default)]
struct Entry {
    loading: bool,
    generation: u64,
    fresh: Option<(Instant, Vec<AgentOption>)>,
    /// The last completed answer, for callers that waited for this flight.
    last: Option<Answer>,
}

#[derive(Default)]
struct Cache {
    entries: HashMap<String, Entry>,
}

fn cache() -> &'static (Mutex<Cache>, Condvar) {
    static CACHE: OnceLock<(Mutex<Cache>, Condvar)> = OnceLock::new();
    CACHE.get_or_init(|| (Mutex::new(Cache::default()), Condvar::new()))
}

/// Ask *agent* for its options from a worker thread. An empty name is the
/// declaration's default, Claude Code. Custom and unknown names are refused
/// before a process or a cache flight starts.
pub fn ask(agent: &str, handle: &Handle) -> Answer {
    let preset = preset(agent)?;
    let spec = launch(preset, Approval::AgentDecides, "", "", "")?;
    ask_cached(preset, handle, spec)
}

/// The same ask with a replaced program, for the integration test's fake agent.
/// Production callers use [`ask`], which builds the spec from the preset.
#[doc(hidden)]
pub fn ask_with_spec(agent: &str, handle: &Handle, spec: AgentSpec) -> Answer {
    let preset = preset(agent)?;
    ask_cached(preset, handle, spec)
}

fn preset(agent: &str) -> Result<Preset, String> {
    let agent = agent.trim();
    let agent = if agent.is_empty() { "claude-code" } else { agent };
    if agent.eq_ignore_ascii_case("custom") {
        return Err("a custom agent cannot be started by this plugin".to_string());
    }
    Preset::parse(agent)
        .filter(|preset| *preset != Preset::Custom)
        .ok_or_else(|| format!("no agent {agent:?}; choose claude-code, opencode, or silk"))
}

fn ask_cached(preset: Preset, handle: &Handle, spec: AgentSpec) -> Answer {
    let key = preset.id().to_string();
    let deadline = Instant::now() + ASK_WAIT;
    let (mutex, changed) = cache();
    let mut held = super::acp_run::lock(mutex);
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err(format!("{} did not answer within {} s", preset.label(), ASK_WAIT.as_secs()));
        }
        let entry = held.entries.entry(key.clone()).or_default();
        if let Some((at, options)) = &entry.fresh {
            if now.saturating_duration_since(*at) < CACHE_FOR {
                return Ok(options.clone());
            }
        }
        if entry.loading {
            let generation = entry.generation;
            let remaining = deadline.saturating_duration_since(now);
            let waited = match changed.wait_timeout(held, remaining) {
                Ok(waited) => waited,
                Err(poisoned) => poisoned.into_inner(),
            };
            held = waited.0;
            let (answered, last) = match held.entries.get(&key) {
                Some(entry) => (entry.generation, entry.last.clone()),
                None => (0, None),
            };
            if answered != generation {
                return last.unwrap_or_else(|| Err(format!("{} stopped before answering", preset.label())));
            }
            if waited.1.timed_out() {
                return Err(format!("{} did not answer within {} s", preset.label(), ASK_WAIT.as_secs()));
            }
            continue;
        }
        entry.loading = true;
        entry.generation = entry.generation.wrapping_add(1);
        break;
    }
    drop(held);

    let work = async move {
        match tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), ask_program(preset, spec))
            .await
        {
            Ok(answer) => answer,
            Err(_) => Err(format!("{} did not answer within {} s", preset.label(), ASK_WAIT.as_secs())),
        }
    };
    let result = wait_answer(handle, work).map_err(|message| explained(preset, &message));
    let mut held = super::acp_run::lock(mutex);
    let entry = held.entries.entry(key).or_default();
    entry.loading = false;
    entry.generation = entry.generation.wrapping_add(1);
    if let Ok(options) = &result {
        entry.fresh = Some((Instant::now(), options.clone()));
    }
    entry.last = Some(result.clone());
    changed.notify_all();
    result
}

/// Drive the ask on *handle* without blocking a current-thread runtime. The
/// panel calls this on a blocking worker; a multi-thread runtime may use
/// `block_in_place`, as Silk's other synchronous waits do.
fn wait_answer(handle: &Handle, work: impl Future<Output = Answer>) -> Answer {
    match Handle::try_current() {
        Ok(current) if current.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(|| handle.block_on(work))
        }
        Ok(_) => {
            Err("agent options must be asked on a worker thread, not a current-thread runtime".to_string())
        }
        Err(_) => handle.block_on(work),
    }
}

/// Start *spec*, take one session's lists without a prompt, and close it on
/// every ordinary return. Dropping the future on timeout drops the client too.
async fn ask_program(preset: Preset, spec: AgentSpec) -> Answer {
    let folder = TempFolder::new()?;
    let client = AcpClient::connect(spec).await.map_err(|error| error.message)?;
    let answer = match client.open_session(folder.path()).await {
        Ok(opened) => {
            let mut talk = Talk::new("options");
            sync_options(&mut talk, preset.id(), &opened.choices);
            Ok(talk.options)
        }
        Err(error) => Err(error.message),
    };
    let closed = client.shutdown().await;
    match (answer, closed) {
        (Err(message), _) => Err(message),
        (Ok(_), Err(error)) => Err(error.message),
        (Ok(options), Ok(())) => Ok(options),
    }
}

/// An empty temporary folder made without adding a runtime dependency.
struct TempFolder(PathBuf);

impl TempFolder {
    fn new() -> Result<Self, String> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir();
        for _ in 0..100 {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = root.join(format!("silk-acp-options-{}-{id}", std::process::id()));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(TempFolder(path)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(format!("cannot make an empty folder for the agent: {error}")),
            }
        }
        Err("cannot make a new empty folder for the agent".to_string())
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempFolder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
