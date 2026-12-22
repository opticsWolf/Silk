// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Silk's client of the `craie.*` RPC (OKFGRAPH plan §8.2, §10.2–§10.3).
//!
//! CodeRadar lives in the `opticswolf/craie` plugin, never in Silk: no
//! tree-sitter, gix, ONNX Runtime or `coderadar` crate is linked here. Silk's
//! `code` toolbox ([`crate::code`]) makes one typed `craie.*` call per tool,
//! through one trait with two implementations:
//!
//! * [`ControlTransport`] — **inside Weave**: the request is a weave-control
//!   request on Silk's control client ([`WeaveControlClient`]), and the host
//!   forwards every `craie.*` method to the Craie service child (§7.3, §7.4).
//!   That is the same process that computes Weave's Craie nodes.
//! * [`StdioTransport`] — **standalone** (ACP, CLI): Silk resolves the `craie`
//!   binary (`SILK_CRAIE`, the installed plugin under
//!   `~/.weave/plugins/opticswolf/craie/`, then `PATH`), starts
//!   `craie serve --root <repo>` on first use, and speaks the same methods as
//!   JSON-RPC 2.0, one object a line, over its stdio. A call whose future is
//!   dropped (a tool timeout, a cancelled run) sends `$/cancelRequest`;
//!   stderr is drained on its own task so a chatty child can never block on a
//!   full pipe; and [`CraieClient::shutdown`] closes stdin, waits, and kills
//!   the tree only when it does not go.
//!
//! [`CraieClient`] is the cheap-to-clone handle the runtime holds and the
//! tools call.

use std::collections::HashMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{json, Value as J};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, oneshot};

use silk_sandbox::process::{self, SpawnPolicy};

use crate::weave::{ControlError, WeaveControlClient};

/// The RPC namespace Craie claims (`[plugin] rpc = "craie"`).
pub const NAMESPACE: &str = "craie";

/// Names an explicit `craie` binary, ahead of the installed plugin and `PATH`.
pub const ENV: &str = "SILK_CRAIE";

/// The binary's file stem.
pub const BINARY: &str = "craie";

/// The stdio transport's cancel notification (`craie serve`).
pub const CANCEL_METHOD: &str = "$/cancelRequest";

/// The error code a cancelled call answers with (`craie-rpc-1` `errors`).
pub const CANCELLED: i64 = -32800;

/// How long [`StdioTransport::shutdown`] waits for `craie serve` to exit on
/// its own after stdin closes, before it kills the tree.
pub const SHUTDOWN_GRACE: Duration = Duration::from_secs(3);

/// How much of a child's stderr is kept, for the error a dead child reports.
const STDERR_TAIL: usize = 8192;

/// A refusal from Craie (`code` set: the JSON-RPC error it answered) or a
/// transport that could not carry the call (`code` None).
#[derive(Clone, Debug, PartialEq)]
pub struct CraieError {
    pub code: Option<i64>,
    pub message: String,
    /// JSON-RPC error `data`; CodeRadar's errors name their kind in
    /// `data.kind` (`InvalidRequest`, `EngineError`, `MissingDependency`, …).
    pub data: Option<J>,
}

impl CraieError {
    pub fn transport(message: impl Into<String>) -> Self {
        CraieError { code: None, message: message.into(), data: None }
    }

    /// Craie answered, and the answer was no.
    pub fn refused(&self) -> bool {
        self.code.is_some()
    }

    /// The call was cancelled (`-32800`).
    pub fn cancelled(&self) -> bool {
        self.code == Some(CANCELLED)
    }

    /// CodeRadar's error kind, when it sent one.
    pub fn kind(&self) -> Option<&str> {
        self.data.as_ref()?.get("kind")?.as_str()
    }

    fn from_reply(error: &J) -> Self {
        CraieError {
            code: Some(error["code"].as_i64().unwrap_or(-32000)),
            message: error["message"].as_str().unwrap_or("refused").to_string(),
            data: error.get("data").cloned().filter(|value| !value.is_null()),
        }
    }
}

impl std::fmt::Display for CraieError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (self.code, self.kind()) {
            (Some(code), Some(kind)) => write!(f, "Craie refused ({code}, {kind}): {}", self.message),
            (Some(code), None) => write!(f, "Craie refused ({code}): {}", self.message),
            (None, _) => write!(f, "Craie could not be reached: {}", self.message),
        }
    }
}

impl std::error::Error for CraieError {}

impl From<ControlError> for CraieError {
    fn from(error: ControlError) -> Self {
        CraieError { code: error.code, message: error.message, data: error.data }
    }
}

/// One way of reaching the `craie.*` methods.
#[async_trait]
pub trait CraieTransport: Send + Sync {
    /// What this is, for status lines and errors (`weave-control`, `stdio`).
    fn kind(&self) -> &'static str;

    /// One `craie.*` call. Dropping the future cancels it where the transport
    /// can say so.
    async fn call(&self, method: &str, params: J) -> Result<J, CraieError>;

    /// Stop whatever this transport started. `true` when a process was
    /// stopped; a transport that owns nothing answers `false`.
    async fn shutdown(&self) -> bool {
        false
    }
}

/// The handle the runtime holds and the `code` tools call. Cheap to clone.
#[derive(Clone)]
pub struct CraieClient {
    transport: Arc<dyn CraieTransport>,
}

impl std::fmt::Debug for CraieClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CraieClient").field("transport", &self.transport.kind()).finish()
    }
}

impl CraieClient {
    pub fn new(transport: impl CraieTransport + 'static) -> Self {
        CraieClient { transport: Arc::new(transport) }
    }

    pub fn from_arc(transport: Arc<dyn CraieTransport>) -> Self {
        CraieClient { transport }
    }

    /// Inside Weave: over Silk's control client.
    pub fn over_weave(client: WeaveControlClient) -> Self {
        CraieClient::new(ControlTransport::new(client))
    }

    /// Standalone: `craie serve`, started on first use.
    pub fn standalone(config: CraieConfig) -> Self {
        CraieClient::new(StdioTransport::new(config))
    }

    pub fn transport_kind(&self) -> &'static str {
        self.transport.kind()
    }

    /// One call. A method outside the `craie.` namespace is refused here,
    /// before anything is sent: the control channel would forward it to
    /// whichever namespace it names.
    pub async fn call(&self, method: &str, params: J) -> Result<J, CraieError> {
        if !is_craie_method(method) {
            return Err(CraieError {
                code: Some(-32601),
                message: format!("'{method}' is not a craie.* method"),
                data: None,
            });
        }
        self.transport.call(method, params).await
    }

    pub async fn shutdown(&self) -> bool {
        self.transport.shutdown().await
    }
}

/// Whether *method* is in Craie's namespace (`craie.<name>`).
pub fn is_craie_method(method: &str) -> bool {
    method
        .strip_prefix(NAMESPACE)
        .and_then(|rest| rest.strip_prefix('.'))
        .is_some_and(|name| !name.is_empty())
}

// -- inside Weave -----------------------------------------------------------

/// `craie.*` over Weave's control API: the host forwards the namespace to the
/// Craie service child (§7.3, §7.4).
#[derive(Clone)]
pub struct ControlTransport {
    client: WeaveControlClient,
}

impl ControlTransport {
    pub fn new(client: WeaveControlClient) -> Self {
        ControlTransport { client }
    }
}

#[async_trait]
impl CraieTransport for ControlTransport {
    fn kind(&self) -> &'static str {
        "weave-control"
    }

    async fn call(&self, method: &str, params: J) -> Result<J, CraieError> {
        self.client.call(method, params).await.map_err(CraieError::from)
    }
}

// -- standalone -------------------------------------------------------------

/// How the standalone transport finds and starts `craie serve`.
#[derive(Clone, Debug, Default)]
pub struct CraieConfig {
    /// An explicit binary; ahead of `SILK_CRAIE`.
    pub exe: Option<PathBuf>,
    /// Overrides `~/.weave/plugins` (a test's installed plugin root).
    pub plugin_root: Option<PathBuf>,
    /// `--root` for `craie serve`. `None` takes the `root` of the first call,
    /// which every `code` tool sends.
    pub root: Option<PathBuf>,
    /// Arguments placed before `serve` (a wrapper, or a test harness that
    /// plays the child).
    pub leading_args: Vec<String>,
}

impl CraieConfig {
    pub fn with_exe(mut self, exe: impl Into<PathBuf>) -> Self {
        self.exe = Some(exe.into());
        self
    }

    pub fn with_plugin_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.plugin_root = Some(root.into());
        self
    }

    pub fn with_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.root = Some(root.into());
        self
    }

    pub fn with_leading_args(mut self, args: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.leading_args = args.into_iter().map(Into::into).collect();
        self
    }
}

fn binary_name() -> String {
    if cfg!(windows) {
        format!("{BINARY}.exe")
    } else {
        BINARY.to_string()
    }
}

/// The installed Weave plugin layout: `<home>/.weave/plugins/opticswolf/craie/bin/craie`.
pub fn installed_binary_path(home: &Path) -> PathBuf {
    home.join(".weave").join("plugins").join("opticswolf").join("craie").join("bin").join(binary_name())
}

/// Find the `craie` binary: an explicit path, `SILK_CRAIE`, the installed
/// Weave plugin directory, then `PATH`.
pub fn find_binary(config: &CraieConfig) -> Result<PathBuf, CraieError> {
    find_binary_with(config, |name| std::env::var_os(name))
}

/// [`find_binary`] over an environment handed in, so a test never `set_var`s.
pub fn find_binary_with(
    config: &CraieConfig,
    env: impl Fn(&str) -> Option<OsString>,
) -> Result<PathBuf, CraieError> {
    let missing = |looked: Vec<PathBuf>| {
        let looked: Vec<String> = looked.iter().map(|path| path.display().to_string()).collect();
        CraieError::transport(format!(
            "no craie binary (looked in: {}). Install the opticswolf/craie plugin set, or name the \
             binary with {ENV}.",
            looked.join(", ")
        ))
    };
    if let Some(exe) = &config.exe {
        return if exe.is_file() { Ok(exe.clone()) } else { Err(missing(vec![exe.clone()])) };
    }
    if let Some(raw) = env(ENV).filter(|value| !value.to_string_lossy().trim().is_empty()) {
        let path = PathBuf::from(raw);
        return if path.is_file() { Ok(path) } else { Err(missing(vec![path])) };
    }
    let name = binary_name();
    let mut looked = Vec::new();
    let home = || {
        let (primary, secondary) =
            if cfg!(windows) { ("USERPROFILE", "HOME") } else { ("HOME", "USERPROFILE") };
        env(primary).filter(|v| !v.is_empty()).or_else(|| env(secondary).filter(|v| !v.is_empty()))
    };
    let root = config
        .plugin_root
        .clone()
        .or_else(|| home().map(|h| PathBuf::from(h).join(".weave").join("plugins")));
    if let Some(root) = root {
        let dir = root.join("opticswolf").join(BINARY);
        for candidate in [dir.join("bin").join(&name), dir.join(&name)] {
            looked.push(candidate.clone());
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    if let Some(path) = env("PATH") {
        for dir in std::env::split_paths(&path) {
            let candidate = dir.join(&name);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    looked.push(PathBuf::from("<every directory on PATH>"));
    Err(missing(looked))
}

type Pending = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<J, CraieError>>>>>;

/// One running `craie serve`.
struct Serve {
    /// Lines for the writer task; dropping the last sender closes stdin.
    lines: mpsc::UnboundedSender<String>,
    pending: Pending,
    alive: Arc<AtomicBool>,
    stderr: Arc<Mutex<String>>,
    child: tokio::sync::Mutex<Option<process::Child>>,
    root: PathBuf,
}

impl Serve {
    fn send(&self, message: &J) -> bool {
        self.lines.send(message.to_string()).is_ok()
    }
}

/// `craie serve --root <repo>` over stdio, started lazily.
pub struct StdioTransport {
    config: CraieConfig,
    next: AtomicU64,
    serve: tokio::sync::Mutex<Option<Arc<Serve>>>,
    closed: AtomicBool,
}

impl StdioTransport {
    pub fn new(config: CraieConfig) -> Self {
        StdioTransport {
            config,
            next: AtomicU64::new(1),
            serve: tokio::sync::Mutex::new(None),
            closed: AtomicBool::new(false),
        }
    }

    pub fn config(&self) -> &CraieConfig {
        &self.config
    }

    /// Whether a `craie serve` is running now.
    pub async fn running(&self) -> bool {
        self.serve.lock().await.as_ref().is_some_and(|serve| serve.alive.load(Ordering::SeqCst))
    }

    /// The running child's `--root`, once one has started.
    pub async fn serving_root(&self) -> Option<PathBuf> {
        self.serve.lock().await.as_ref().map(|serve| serve.root.clone())
    }

    /// The running `craie serve`, starting one (or a replacement for one that
    /// died) when there is none.
    async fn serve_for(&self, params: &J) -> Result<Arc<Serve>, CraieError> {
        let mut slot = self.serve.lock().await;
        // Re-check `closed` under `self.serve` so a concurrent `shutdown()`
        // cannot finish and then have us respawn a fresh `craie serve`.
        if self.closed.load(Ordering::SeqCst) {
            return Err(CraieError::transport("the craie transport is shut down"));
        }
        if let Some(serve) = slot.as_ref().filter(|serve| serve.alive.load(Ordering::SeqCst)) {
            return Ok(serve.clone());
        }
        let root = self
            .config
            .root
            .clone()
            .or_else(|| params.get("root").and_then(J::as_str).map(PathBuf::from))
            .ok_or_else(|| {
                CraieError::transport("craie serve needs a --root: no root was configured or sent")
            })?;
        let exe = find_binary(&self.config)?;
        let serve = Arc::new(spawn_serve(&exe, &self.config.leading_args, &root)?);
        *slot = Some(serve.clone());
        Ok(serve)
    }

    /// Close stdin, wait [`SHUTDOWN_GRACE`] for the child to go, kill the tree
    /// if it does not. Every call still waiting is answered with an error.
    pub async fn shutdown(&self) -> bool {
        let serve = {
            let mut slot = self.serve.lock().await;
            self.closed.store(true, Ordering::SeqCst);
            slot.take()
        };
        let Some(serve) = serve else { return false };
        stop_serve(serve).await
    }
}

async fn stop_serve(serve: Arc<Serve>) -> bool {
    let Some(mut child) = serve.child.lock().await.take() else { return false };
    // The empty line tells the writer task to stop: it drops stdin, and
    // `craie serve` reads EOF and exits. A call still in flight holds a sender
    // too, so dropping ours alone would not close the pipe.
    serve.alive.store(false, Ordering::SeqCst);
    let _ = serve.lines.send(String::new());
    fail_all(&serve.pending, "craie serve was shut down");
    if tokio::time::timeout(SHUTDOWN_GRACE, child.wait()).await.is_err() {
        child.kill_and_wait().await;
    }
    true
}

fn fail_all(pending: &Pending, why: &str) {
    let waiting: Vec<_> = pending.lock().unwrap_or_else(|e| e.into_inner()).drain().collect();
    for (_, tx) in waiting {
        let _ = tx.send(Err(CraieError::transport(why.to_string())));
    }
}

fn tail(stderr: &Arc<Mutex<String>>) -> String {
    stderr.lock().map(|held| held.trim().to_string()).unwrap_or_default()
}

fn spawn_serve(exe: &Path, leading: &[String], root: &Path) -> Result<Serve, CraieError> {
    let launch = exe.to_path_buf();
    let mut args: Vec<String> = leading.to_vec();
    args.extend(["serve".to_string(), "--root".to_string(), root.to_string_lossy().into_owned()]);
    let cwd = root.to_path_buf();
    let build = move || {
        let mut command = tokio::process::Command::new(&launch);
        command.args(&args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        if cwd.is_dir() {
            command.current_dir(&cwd);
        }
        process::no_console(&mut command);
        command
    };
    let mut child = process::spawn_program(SpawnPolicy::LogAndContinue, exe, build, "craie serve")
        .map_err(|e| CraieError::transport(format!("craie serve ({}) did not start: {e}", exe.display())))?;
    let stdin = child.take_stdin().ok_or_else(|| CraieError::transport("craie serve has no stdin pipe"))?;
    let stdout =
        child.take_stdout().ok_or_else(|| CraieError::transport("craie serve has no stdout pipe"))?;
    let stderr = Arc::new(Mutex::new(String::new()));
    let pending: Pending = Arc::new(Mutex::new(HashMap::new()));
    let alive = Arc::new(AtomicBool::new(true));

    // stderr: drained on its own task, keeping only a tail, so a child that
    // logs a lot never blocks on a full pipe while a call waits on stdout.
    if let Some(err) = child.take_stderr() {
        let sink = stderr.clone();
        tokio::spawn(async move {
            let mut reader = BufReader::new(err);
            let mut line = Vec::new();
            while reader.read_until(b'\n', &mut line).await.unwrap_or(0) > 0 {
                if let Ok(mut held) = sink.lock() {
                    held.push_str(&String::from_utf8_lossy(&line));
                    if held.len() > STDERR_TAIL {
                        let mut cut = held.len() - STDERR_TAIL;
                        while !held.is_char_boundary(cut) {
                            cut += 1;
                        }
                        held.drain(..cut);
                    }
                }
                line.clear();
            }
        });
    }

    // stdin: one writer, so concurrent calls never interleave half lines. An
    // empty line is the stop signal from a shutdown that could not drop every
    // sender.
    let (lines, mut rx) = mpsc::unbounded_channel::<String>();
    tokio::spawn(async move {
        let mut stdin = stdin;
        while let Some(line) = rx.recv().await {
            if line.is_empty() {
                break;
            }
            let ok = stdin.write_all(line.as_bytes()).await.is_ok()
                && stdin.write_all(b"\n").await.is_ok()
                && stdin.flush().await.is_ok();
            if !ok {
                break;
            }
        }
        drop(stdin);
    });

    // stdout: replies matched by id, in any order; notifications
    // (`craie.progress`) and anything that is not JSON are skipped.
    {
        let (pending, alive, stderr) = (pending.clone(), alive.clone(), stderr.clone());
        tokio::spawn(async move {
            let mut reader = BufReader::new(stdout);
            let mut line = Vec::new();
            loop {
                line.clear();
                match reader.read_until(b'\n', &mut line).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
                let Ok(reply) = serde_json::from_slice::<J>(&line) else { continue };
                let Some(id) = reply.get("id").and_then(J::as_u64) else { continue };
                if reply.get("method").is_some() {
                    continue;
                }
                let Some(tx) = pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&id) else {
                    continue;
                };
                let answer = match reply.get("error").filter(|error| !error.is_null()) {
                    Some(error) => Err(CraieError::from_reply(error)),
                    None => Ok(reply.get("result").cloned().unwrap_or(J::Null)),
                };
                let _ = tx.send(answer);
            }
            alive.store(false, Ordering::SeqCst);
            // Give the stderr task a moment to catch the child's last words.
            tokio::time::sleep(Duration::from_millis(50)).await;
            let last = tail(&stderr);
            let why = if last.is_empty() {
                "craie serve exited".to_string()
            } else {
                format!("craie serve exited: {last}")
            };
            fail_all(&pending, &why);
        });
    }

    Ok(Serve {
        lines,
        pending,
        alive,
        stderr,
        child: tokio::sync::Mutex::new(Some(child)),
        root: root.to_path_buf(),
    })
}

/// Sends `$/cancelRequest` for a call whose future is dropped before its
/// answer arrived.
struct CancelOnDrop {
    serve: Arc<Serve>,
    id: u64,
    armed: bool,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let waiting = self.serve.pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.id).is_some();
        if waiting && self.serve.alive.load(Ordering::SeqCst) {
            self.serve.send(&json!({"jsonrpc": "2.0", "method": CANCEL_METHOD, "params": {"id": self.id}}));
        }
    }
}

#[async_trait]
impl CraieTransport for StdioTransport {
    fn kind(&self) -> &'static str {
        "stdio"
    }

    async fn call(&self, method: &str, params: J) -> Result<J, CraieError> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(CraieError::transport("the craie transport is shut down"));
        }
        let serve = self.serve_for(&params).await?;
        let id = self.next.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        serve.pending.lock().unwrap_or_else(|e| e.into_inner()).insert(id, tx);
        let mut guard = CancelOnDrop { serve: serve.clone(), id, armed: true };
        let message = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        if !serve.send(&message) {
            guard.armed = false;
            serve.pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
            return Err(CraieError::transport("craie serve's stdin is closed"));
        }
        let answer = rx.await;
        guard.armed = false;
        match answer {
            Ok(answer) => answer,
            Err(_) => {
                let last = tail(&serve.stderr);
                Err(CraieError::transport(if last.is_empty() {
                    "craie serve went away".to_string()
                } else {
                    format!("craie serve went away: {last}")
                }))
            }
        }
    }

    async fn shutdown(&self) -> bool {
        StdioTransport::shutdown(self).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_craie_methods_are_craie_methods() {
        assert!(is_craie_method("craie.search"));
        assert!(!is_craie_method("craie."));
        assert!(!is_craie_method("craie"));
        assert!(!is_craie_method("craiex.search"));
        assert!(!is_craie_method("silk.run"));
        assert!(!is_craie_method("graph.place"));
    }

    #[test]
    fn the_binary_is_found_explicit_then_env_then_plugin_then_path() {
        let dir = tempfile::tempdir().unwrap();
        let name = binary_name();
        let plugins = dir.path().join("plugins");
        let installed = plugins.join("opticswolf").join("craie").join("bin").join(&name);
        std::fs::create_dir_all(installed.parent().unwrap()).unwrap();
        std::fs::write(&installed, b"").unwrap();
        let on_path_dir = dir.path().join("pathdir");
        std::fs::create_dir_all(&on_path_dir).unwrap();
        std::fs::write(on_path_dir.join(&name), b"").unwrap();
        let named = dir.path().join("named-craie");
        std::fs::write(&named, b"").unwrap();

        let path = std::env::join_paths([&on_path_dir]).unwrap();
        let config = CraieConfig::default().with_plugin_root(&plugins);
        // The plugin install comes before PATH.
        let env_path = |n: &str| (n == "PATH").then(|| path.clone());
        assert_eq!(find_binary_with(&config, env_path).unwrap(), installed);
        // SILK_CRAIE comes before the plugin install.
        let named_env = named.clone().into_os_string();
        let env_named = |n: &str| match n {
            ENV => Some(named_env.clone()),
            "PATH" => Some(path.clone()),
            _ => None,
        };
        assert_eq!(find_binary_with(&config, env_named).unwrap(), named);
        // An explicit exe comes before everything, and a missing one is an
        // error naming it, never a fallback.
        let explicit = config.clone().with_exe(dir.path().join("absent"));
        let error = find_binary_with(&explicit, env_named).unwrap_err();
        assert!(error.message.contains("absent"), "{error}");
        // With no install, PATH answers.
        let bare = CraieConfig::default().with_plugin_root(dir.path().join("nothing"));
        assert_eq!(find_binary_with(&bare, env_path).unwrap(), on_path_dir.join(&name));
        // And nothing at all names the plugin set to install.
        let error = find_binary_with(&bare, |_| None).unwrap_err();
        assert!(error.message.contains("opticswolf/craie"), "{error}");
        assert!(!error.refused());
    }

    #[test]
    fn the_installed_layout_is_the_weave_plugin_path() {
        let home = Path::new("/home/someone");
        let path = installed_binary_path(home);
        assert!(path.starts_with(home.join(".weave").join("plugins").join("opticswolf").join("craie")));
    }

    #[test]
    fn control_errors_keep_their_code_and_kind() {
        let error: CraieError = ControlError {
            code: Some(-32000),
            message: "no index".into(),
            data: Some(json!({"kind": "EngineError"})),
        }
        .into();
        assert!(error.refused());
        assert_eq!(error.kind(), Some("EngineError"));
        assert!(error.to_string().contains("EngineError"));
        let cancelled = CraieError::from_reply(&json!({"code": CANCELLED, "message": "cancelled"}));
        assert!(cancelled.cancelled());
    }
}
