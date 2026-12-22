// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The Brocart client (D12, §10.8): find or start `opticswolf/brocart` and
//! call its `brocart.*` JSON-RPC methods.
//!
//! Brocart owns the knowledge-graph servers now. Silk keeps only this client
//! half: it joins a running Brocart through plugin-common's discovery record
//! (`<state_dir>/brocart.json`, checking the pid and `/health`), or starts the
//! installed binary (`~/.weave/plugins/opticswolf/brocart/bin/brocart`, then
//! `PATH`; `SILK_BROCART` names an explicit one). Before a graph operation it
//! calls `POST /graphs/ensure` so Brocart has the graph open, then posts the
//! JSON-RPC 2.0 call to `/rpc`.
//!
//! The client keeps no graph store and no graph settings: the graph lives in
//! Brocart's per-graph `okf serve`-equivalent server, and every call goes over
//! loopback HTTP.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use silk_sandbox::process::{self, Child, SpawnPolicy};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::Mutex as AsyncMutex;

use crate::error::{Error, Result};
use crate::pid_alive;

/// The plugin's full Weave id.
pub const PLUGIN_ID: &str = "opticswolf/brocart";

/// The Cargo package a source build names.
pub const PACKAGE: &str = "brocart-plugin";

/// The binary the plugin installs.
pub const BINARY: &str = "brocart";

/// Discovery record stem (`<state_dir>/brocart.json`).
pub const SERVICE_NAME: &str = "brocart";

/// Environment variable naming an explicit Brocart binary.
pub const ENV: &str = "SILK_BROCART";

/// How long `/health` may take when joining a running Brocart.
pub const HEALTH_TIMEOUT: Duration = Duration::from_millis(750);

/// How long a spawned Brocart gets to announce itself and answer `/health`.
pub const START_TIMEOUT: Duration = Duration::from_secs(60);

/// How long one RPC or `/graphs/ensure` call may take (re-embedding and
/// imports are long, as on the graph server itself).
pub const RPC_TIMEOUT: Duration = Duration::from_secs(600);

/// Per-graph idle exit passed to a spawned Brocart.
pub const DEFAULT_IDLE_EXIT: Duration = Duration::from_secs(600);

/// How the Brocart client finds and starts its plugin.
#[derive(Clone, Debug)]
pub struct BrocartConfig {
    /// An exact binary (a test's), beating the environment and install paths.
    pub exe: Option<PathBuf>,
    /// Overrides `~/.weave/plugins` (a test's installed plugin root).
    pub plugin_root: Option<PathBuf>,
    /// Overrides the discovery directory (and isolates a spawned plugin's
    /// `WEAVE_PLUGINS_STATE_DIR` under this folder).
    pub discovery_dir: Option<PathBuf>,
    /// `/health` probe bound.
    pub health_timeout: Duration,
    /// Spawn announcement and health bound.
    pub start_timeout: Duration,
    /// RPC bound.
    pub rpc_timeout: Duration,
    /// `--idle-exit` for a spawned Brocart.
    pub idle_exit: Duration,
}

impl Default for BrocartConfig {
    fn default() -> Self {
        BrocartConfig {
            exe: None,
            plugin_root: None,
            discovery_dir: None,
            health_timeout: HEALTH_TIMEOUT,
            start_timeout: START_TIMEOUT,
            rpc_timeout: RPC_TIMEOUT,
            idle_exit: DEFAULT_IDLE_EXIT,
        }
    }
}

impl BrocartConfig {
    pub fn with_exe(mut self, exe: impl Into<PathBuf>) -> Self {
        self.exe = Some(exe.into());
        self
    }

    pub fn with_plugin_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.plugin_root = Some(root.into());
        self
    }

    pub fn with_discovery_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.discovery_dir = Some(dir.into());
        self
    }

    pub fn with_idle_exit(mut self, idle: Duration) -> Self {
        self.idle_exit = idle;
        self
    }
}

/// One graph's controls, as `/graphs/ensure` and every `brocart.*` call take
/// them at the top level.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphOptions {
    pub db_path: String,
    pub bundle_root: Option<String>,
    pub model_id: Option<String>,
    pub embedding_dim: Option<i64>,
}

impl GraphOptions {
    pub fn new(db_path: impl Into<String>) -> Self {
        GraphOptions { db_path: db_path.into(), ..GraphOptions::default() }
    }

    pub fn bundle_root(mut self, root: impl Into<String>) -> Self {
        let root = root.into();
        if !root.trim().is_empty() {
            self.bundle_root = Some(root);
        }
        self
    }

    pub fn model_id(mut self, model: impl Into<String>) -> Self {
        let model = model.into();
        if !model.trim().is_empty() {
            self.model_id = Some(model);
        }
        self
    }

    pub fn embedding_dim(mut self, dim: i64) -> Self {
        self.embedding_dim = Some(dim);
        self
    }

    /// The graph controls as JSON keys, only the ones that were set.
    pub fn controls(&self) -> Map<String, Value> {
        let mut map = Map::new();
        map.insert("db_path".into(), json!(self.db_path));
        if let Some(root) = &self.bundle_root {
            map.insert("bundle_root".into(), json!(root));
        }
        if let Some(model) = &self.model_id {
            map.insert("model_id".into(), json!(model));
        }
        if let Some(dim) = self.embedding_dim {
            map.insert("embedding_dim".into(), json!(dim));
        }
        map
    }
}

/// One discovery record as plugin-common writes it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceRecord {
    pub url: String,
    pub pid: u32,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub engine_version: Option<String>,
}

fn rpc_error_object(method: &str, value: &Value) -> Option<Error> {
    let error = value.get("error")?.as_object()?;
    let code = error.get("code")?.as_i64()?;
    let message = error.get("message").and_then(Value::as_str).unwrap_or("Brocart RPC error").to_string();
    let data = error.get("data").cloned().filter(|data| !data.is_null()).map(Box::new);
    Some(Error::BrocartRpc { method: method.to_string(), code, message, data })
}

fn ensure_key(url: &str, controls: &Map<String, Value>) -> (String, String) {
    (url.to_string(), serde_json::to_string(&Value::Object(controls.clone())).unwrap_or_default())
}

fn is_stale_graph_error(err: &Error) -> bool {
    match err {
        Error::BrocartUnavailable { .. } => true,
        Error::BrocartRpc { code, .. } => !matches!(*code, -32700 | -32600 | -32601 | -32602),
        _ => false,
    }
}

#[derive(Clone, Debug)]
struct Endpoint {
    url: String,
    /// Whether this process started the Brocart behind `url`.
    owned: bool,
}

struct OwnedChild {
    child: Child,
    _pid: Option<u32>,
}

/// The future a [`BrocartRoute`] answers with.
pub type RouteFuture<'a> = std::pin::Pin<Box<dyn std::future::Future<Output = Result<Value>> + Send + 'a>>;

/// Another way to reach `brocart.*` (OKFGRAPH plan §7.3): Silk's Weave plugin
/// sends every call over its control channel, and Weave forwards it to the
/// Brocart set's service child, so no loopback HTTP and no second Brocart.
///
/// A routed call carries the graph's controls at the top level, as the HTTP
/// `/rpc` call does, and Brocart's own service ensures the graph for it; a
/// separate `ensure` is `brocart.ensure`.
pub trait BrocartRoute: Send + Sync {
    /// One `brocart.*` JSON-RPC call: its `result`, or a typed refusal.
    fn call<'a>(&'a self, method: &'a str, params: Value) -> RouteFuture<'a>;
}

struct Inner {
    /// Set when every call goes through a [`BrocartRoute`] instead of HTTP.
    route: Option<Arc<dyn BrocartRoute>>,
    config: BrocartConfig,
    http: reqwest::Client,
    endpoint: AsyncMutex<Option<Endpoint>>,
    owned: AsyncMutex<Option<OwnedChild>>,
    /// Graphs already ensured in a particular Brocart endpoint, keyed by
    /// `(endpoint URL, graph controls)`. `/graphs/ensure` is called once for a
    /// graph on an endpoint and then skipped for every later RPC on it.
    ensured: AsyncMutex<HashMap<(String, String), Value>>,
}

/// Silk's Brocart client. Cheap to clone; every clone shares the joined or
/// spawned plugin and its child.
#[derive(Clone)]
pub struct Brocart {
    inner: Arc<Inner>,
}

impl Default for Brocart {
    fn default() -> Self {
        Brocart::new()
    }
}

impl Brocart {
    pub fn new() -> Brocart {
        Brocart::with_config(BrocartConfig::default())
    }

    pub fn with_config(config: BrocartConfig) -> Brocart {
        let http =
            reqwest::Client::builder().connect_timeout(Duration::from_secs(5)).build().unwrap_or_default();
        Brocart {
            inner: Arc::new(Inner {
                route: None,
                config,
                http,
                endpoint: AsyncMutex::new(None),
                owned: AsyncMutex::new(None),
                ensured: AsyncMutex::new(HashMap::new()),
            }),
        }
    }

    /// A client whose every call goes through *route* (OKFGRAPH plan §7.3):
    /// it never spawns, joins or health-checks a Brocart of its own.
    pub fn routed(route: Arc<dyn BrocartRoute>) -> Brocart {
        let mut client = Brocart::new();
        if let Some(inner) = Arc::get_mut(&mut client.inner) {
            inner.route = Some(route);
        }
        client
    }

    /// Whether calls go through a [`BrocartRoute`].
    pub fn is_routed(&self) -> bool {
        self.inner.route.is_some()
    }

    pub fn config(&self) -> &BrocartConfig {
        &self.inner.config
    }

    /// The healthy Brocart endpoint: cached, found through discovery, or
    /// started from the installed binary.
    pub async fn endpoint(&self) -> Result<String> {
        let mut slot = self.inner.endpoint.lock().await;
        if let Some(ep) = slot.clone() {
            if health_ok(&self.inner.http, &ep.url, self.inner.config.health_timeout).await {
                return Ok(ep.url);
            }
            *slot = None;
            self.forget_ensured(&ep.url).await;
            if ep.owned {
                if let Some(mut owned) = self.inner.owned.lock().await.take() {
                    owned.child.kill_and_wait().await;
                }
            }
        }
        if let Some(record) = find_running(&self.inner.config, &self.inner.http).await {
            let url = record.url.trim_end_matches('/').to_string();
            *slot = Some(Endpoint { url: url.clone(), owned: false });
            return Ok(url);
        }
        let exe = find_binary(&self.inner.config)?;
        let ep = self.spawn(&exe).await?;
        let url = ep.url.clone();
        *slot = Some(ep);
        Ok(url)
    }

    async fn forget_ensured(&self, url: &str) {
        self.inner.ensured.lock().await.retain(|(endpoint, _), _| endpoint != url);
    }

    /// One JSON-RPC 2.0 call to `/rpc` on an already-resolved endpoint.
    async fn rpc_at(&self, url: &str, method: &str, params: Value) -> Result<Value> {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params});
        let response = self
            .inner
            .http
            .post(format!("{url}/rpc"))
            .json(&body)
            .timeout(self.inner.config.rpc_timeout)
            .send()
            .await
            .map_err(|err| Error::BrocartUnavailable {
                detail: format!("POST {url}/rpc ({method}): {err}"),
            })?;
        let status = response.status();
        let value: Value = response.json().await.map_err(|err| Error::BrocartUnavailable {
            detail: format!("{method}: Brocart answered HTTP {} without JSON: {err}", status.as_u16()),
        })?;
        if !status.is_success() {
            if let Some(err) = rpc_error_object(method, &value) {
                return Err(err);
            }
            let detail = value
                .get("error")
                .and_then(|error| error.get("message").and_then(Value::as_str).or_else(|| error.as_str()))
                .unwrap_or("no error detail")
                .to_string();
            return Err(Error::BrocartUnavailable {
                detail: format!("{method}: Brocart answered HTTP {}: {detail}", status.as_u16()),
            });
        }
        if let Some(error) = value.get("error").filter(|error| !error.is_null()) {
            let code = error.get("code").and_then(Value::as_i64).unwrap_or(-32000);
            let message =
                error.get("message").and_then(Value::as_str).unwrap_or("Brocart RPC error").to_string();
            let data = error.get("data").cloned().filter(|data| !data.is_null()).map(Box::new);
            return Err(Error::BrocartRpc { method: method.to_string(), code, message, data });
        }
        Ok(value.get("result").cloned().unwrap_or(Value::Null))
    }

    /// One JSON-RPC 2.0 call to `/rpc`, returning its `result` or a typed
    /// refusal.
    pub async fn rpc(&self, method: &str, params: Value) -> Result<Value> {
        if let Some(route) = &self.inner.route {
            return route.call(method, params).await;
        }
        let url = self.endpoint().await?;
        self.rpc_at(&url, method, params).await
    }

    /// `POST /graphs/ensure`: open or create one graph in Brocart. The answer
    /// is cached per endpoint and graph controls, so repeated RPCs to the
    /// same graph do not re-ensure it.
    pub async fn ensure_graph(&self, options: &GraphOptions) -> Result<Value> {
        if let Some(route) = &self.inner.route {
            return route.call("brocart.ensure", Value::Object(options.controls())).await;
        }
        let url = self.endpoint().await?;
        self.ensure_graph_at(&url, options).await
    }

    async fn ensure_graph_at(&self, url: &str, options: &GraphOptions) -> Result<Value> {
        let controls = options.controls();
        let key = ensure_key(url, &controls);
        if let Some(value) = self.inner.ensured.lock().await.get(&key) {
            return Ok(value.clone());
        }
        let body = Value::Object(controls);
        let response = self
            .inner
            .http
            .post(format!("{url}/graphs/ensure"))
            .json(&body)
            .timeout(self.inner.config.rpc_timeout)
            .send()
            .await
            .map_err(|err| Error::BrocartUnavailable {
                detail: format!("POST {url}/graphs/ensure: {err}"),
            })?;
        let status = response.status();
        let value: Value = response.json().await.map_err(|err| Error::BrocartUnavailable {
            detail: format!("/graphs/ensure: Brocart answered HTTP {} without JSON: {err}", status.as_u16()),
        })?;
        if !status.is_success() {
            let detail = value
                .get("error")
                .and_then(|error| error.get("message").and_then(Value::as_str).or_else(|| error.as_str()))
                .unwrap_or("no error detail")
                .to_string();
            return Err(Error::BrocartUnavailable {
                detail: format!("/graphs/ensure answered HTTP {}: {detail}", status.as_u16()),
            });
        }
        self.inner.ensured.lock().await.insert(key, value.clone());
        Ok(value)
    }

    /// Ensure `options`' graph and call one `brocart.*` method on it.
    ///
    /// If a cached graph's RPC fails with a transport/server error (e.g. a
    /// per-graph server exited on idle or Brocart restarted on the same port),
    /// that entry is evicted from `ensured`, `/graphs/ensure` is re-run, and
    /// the RPC is retried once.
    pub async fn call_graph(&self, method: &str, options: &GraphOptions, params: Value) -> Result<Value> {
        let controls = options.controls();
        let mut map = match params {
            Value::Object(map) => map,
            Value::Null => Map::new(),
            other => {
                return Err(Error::BrocartUnavailable {
                    detail: format!("{method}: params must be an object, got {other}"),
                })
            }
        };
        for (key, value) in &controls {
            map.insert(key.clone(), value.clone());
        }
        let body = Value::Object(map);
        if let Some(route) = &self.inner.route {
            // Brocart's service ensures the graph a call names itself.
            return route.call(method, body).await;
        }

        let url = self.endpoint().await?;
        let key = ensure_key(&url, &controls);
        let was_cached = self.inner.ensured.lock().await.contains_key(&key);
        self.ensure_graph_at(&url, options).await?;
        match self.rpc_at(&url, method, body.clone()).await {
            Ok(result) => Ok(result),
            Err(err) if is_stale_graph_error(&err) => {
                self.inner.ensured.lock().await.remove(&key);
                if !was_cached {
                    return Err(err);
                }
                let retry_url = self.endpoint().await?;
                let retry_key = ensure_key(&retry_url, &controls);
                self.ensure_graph_at(&retry_url, options).await?;
                let result = self.rpc_at(&retry_url, method, body).await;
                if let Err(ref retry_err) = result {
                    if is_stale_graph_error(retry_err) {
                        self.inner.ensured.lock().await.remove(&retry_key);
                    }
                }
                result
            }
            Err(err) => Err(err),
        }
    }

    /// `brocart.search` (ensures the graph first).
    pub async fn search(&self, options: &GraphOptions, params: Value) -> Result<Value> {
        self.call_graph("brocart.search", options, params).await
    }

    /// `brocart.read` (ensures the graph first).
    pub async fn read(&self, options: &GraphOptions, params: Value) -> Result<Value> {
        self.call_graph("brocart.read", options, params).await
    }

    /// `brocart.ingest` (ensures the graph first).
    pub async fn ingest(&self, options: &GraphOptions, params: Value) -> Result<Value> {
        self.call_graph("brocart.ingest", options, params).await
    }

    /// `brocart.import` (ensures the graph first).
    pub async fn import(&self, options: &GraphOptions, params: Value) -> Result<Value> {
        self.call_graph("brocart.import", options, params).await
    }

    /// `brocart.traverse` (ensures the graph first).
    pub async fn traverse(&self, options: &GraphOptions, params: Value) -> Result<Value> {
        self.call_graph("brocart.traverse", options, params).await
    }

    /// `brocart.reembed` (ensures the graph first).
    pub async fn reembed(&self, options: &GraphOptions, params: Value) -> Result<Value> {
        self.call_graph("brocart.reembed", options, params).await
    }

    /// `brocart.pin_info` (ensures the graph first).
    pub async fn pin_info(&self, options: &GraphOptions, params: Value) -> Result<Value> {
        self.call_graph("brocart.pin_info", options, params).await
    }

    /// `brocart.op` with an arbitrary OKFgraph op name (ensures the graph first).
    pub async fn op(&self, options: &GraphOptions, op: &str, params: Value) -> Result<Value> {
        let params = match params {
            Value::Object(map) => Value::Object(map),
            Value::Null => json!({}),
            other => {
                return Err(Error::BrocartUnavailable {
                    detail: format!("brocart.op: params must be an object, got {other}"),
                })
            }
        };
        self.call_graph("brocart.op", options, json!({"op": op, "params": params})).await
    }

    /// `brocart.ping`: whether Brocart answers.
    pub async fn ping(&self) -> Result<Value> {
        self.rpc("brocart.ping", json!({})).await
    }

    /// `brocart.graphs`: graphs this Brocart process currently serves.
    pub async fn graphs(&self) -> Result<Value> {
        self.rpc("brocart.graphs", json!({})).await
    }

    /// Stop a Brocart this client started; a joined one is left alone. Returns
    /// whether an owned Brocart was stopped.
    pub async fn shutdown(&self) -> bool {
        if self.inner.route.is_some() {
            // A routed client owns no Brocart: the host's set does.
            return false;
        }
        let ep = self.inner.endpoint.lock().await.take();
        let Some(ep) = ep else { return false };
        self.forget_ensured(&ep.url).await;
        if !ep.owned {
            return false;
        }
        let _ = self
            .inner
            .http
            .post(format!("{}/admin/shutdown", ep.url))
            .json(&json!({}))
            .timeout(Duration::from_secs(2))
            .send()
            .await;
        if let Some(mut owned) = self.inner.owned.lock().await.take() {
            let _ = tokio::time::timeout(Duration::from_secs(2), owned.child.wait()).await;
            owned.child.kill_and_wait().await;
        }
        true
    }

    async fn spawn(&self, exe: &Path) -> Result<Endpoint> {
        let config = self.inner.config.clone();
        let launch = exe.to_path_buf();
        let build = move || {
            let mut command = tokio::process::Command::new(&launch);
            command.arg("--listen").arg("127.0.0.1:0");
            command.arg("--idle-exit").arg(config.idle_exit.as_secs().max(1).to_string());
            if let Some(dir) = &config.discovery_dir {
                command.env("WEAVE_PLUGINS_STATE_DIR", dir);
            }
            command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
            if let Some(parent) = launch.parent() {
                command.current_dir(parent);
            }
            process::no_console(&mut command);
            command
        };
        let mut child = process::spawn(SpawnPolicy::LogAndContinue, build, "brocart")
            .map_err(|err| Error::BrocartStart { exe: exe.display().to_string(), detail: err })?;
        let child_pid = child.id();
        let stdout = child.take_stdout().ok_or_else(|| Error::BrocartStart {
            exe: exe.display().to_string(),
            detail: "the spawned process has no stdout pipe".to_string(),
        })?;
        let tail = Arc::new(Mutex::new(String::new()));
        if let Some(stderr) = child.take_stderr() {
            let sink = tail.clone();
            tokio::spawn(async move {
                let mut reader = BufReader::new(stderr);
                let mut line = String::new();
                while reader.read_line(&mut line).await.unwrap_or(0) > 0 {
                    if let Ok(mut held) = sink.lock() {
                        held.push_str(&line);
                        if held.len() > 8192 {
                            let cut = held.len() - 8192;
                            let mut at = cut;
                            while !held.is_char_boundary(at) && at < held.len() {
                                at += 1;
                            }
                            *held = held[at..].to_string();
                        }
                    }
                    line.clear();
                }
            });
        }
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let announced = tokio::time::timeout(config.start_timeout, reader.read_line(&mut line)).await;
        let line = match announced {
            Ok(Ok(0)) => {
                return Err(Error::BrocartStart {
                    exe: exe.display().to_string(),
                    detail: format!("it exited before announcing its URL: {}", tail_text(&tail)),
                })
            }
            Ok(Ok(_)) => line.trim().to_string(),
            Ok(Err(err)) => {
                return Err(Error::BrocartStart {
                    exe: exe.display().to_string(),
                    detail: format!("cannot read its announcement: {err}"),
                })
            }
            Err(_) => {
                child.kill_and_wait().await;
                return Err(Error::BrocartStart {
                    exe: exe.display().to_string(),
                    detail: format!(
                        "it announced no URL within {} ms: {}",
                        config.start_timeout.as_millis(),
                        tail_text(&tail)
                    ),
                });
            }
        };
        // The host has announced itself; keep its stdout drained for the rest of
        // its life so a chatty host never blocks on a full pipe.
        tokio::spawn(async move {
            let mut reader = reader;
            let mut line = String::new();
            while reader.read_line(&mut line).await.unwrap_or(0) > 0 {
                line.clear();
            }
        });
        let announcement: Value = serde_json::from_str(&line).map_err(|err| Error::BrocartStart {
            exe: exe.display().to_string(),
            detail: format!("its announcement is not JSON ({err}): {line}"),
        })?;
        let Some(url) = announcement.get("url").and_then(Value::as_str) else {
            child.kill_and_wait().await;
            return Err(Error::BrocartStart {
                exe: exe.display().to_string(),
                detail: format!("it announced no url: {announcement}"),
            });
        };
        let url = url.trim_end_matches('/').to_string();
        let announced_pid = announcement.get("pid").and_then(Value::as_u64).map(|pid| pid as u32);
        let deadline = Instant::now() + config.start_timeout;
        loop {
            if health_ok(&self.inner.http, &url, config.health_timeout).await {
                break;
            }
            if Instant::now() >= deadline {
                child.kill_and_wait().await;
                return Err(Error::BrocartStart {
                    exe: exe.display().to_string(),
                    detail: format!(
                        "it announced {url} but /health did not answer within {} ms: {}",
                        config.start_timeout.as_millis(),
                        tail_text(&tail)
                    ),
                });
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        // A second start on port 0 prints the running host's line and exits 0.
        // That host is not ours to stop, so keep a child only when it is still
        // running and is the process it announced.
        let exited = child.try_wait().ok().flatten().is_some();
        let ours = !exited
            && match (announced_pid, child_pid) {
                (Some(announced), Some(spawned)) => announced == spawned,
                _ => true,
            };
        if ours {
            *self.inner.owned.lock().await = Some(OwnedChild { child, _pid: announced_pid.or(child_pid) });
            Ok(Endpoint { url, owned: true })
        } else {
            // Let the second-start process finish exiting before its handle is
            // dropped, so its exit is reaped rather than raced.
            let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
            Ok(Endpoint { url, owned: false })
        }
    }
}

fn tail_text(tail: &Arc<Mutex<String>>) -> String {
    tail.lock()
        .ok()
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
        .unwrap_or_else(|| "<no stderr>".to_string())
}

async fn health_ok(http: &reqwest::Client, url: &str, timeout: Duration) -> bool {
    let Ok(response) =
        http.get(format!("{}/health", url.trim_end_matches('/'))).timeout(timeout).send().await
    else {
        return false;
    };
    if !response.status().is_success() {
        return false;
    }
    match response.json::<Value>().await {
        Ok(value) => value.get("engine").and_then(Value::as_str) == Some("brocart"),
        Err(_) => false,
    }
}

/// Find a healthy running Brocart through plugin-common's discovery records.
pub async fn find_running(config: &BrocartConfig, http: &reqwest::Client) -> Option<ServiceRecord> {
    for path in record_paths(config) {
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(record) = serde_json::from_slice::<ServiceRecord>(&bytes) else { continue };
        if record.pid == 0 || record.url.trim().is_empty() {
            let _ = std::fs::remove_file(&path);
            continue;
        }
        if !pid_alive(record.pid) {
            let _ = std::fs::remove_file(&path);
            continue;
        }
        let url = record.url.trim_end_matches('/').to_string();
        if health_ok(http, &url, config.health_timeout).await {
            return Some(ServiceRecord { url, ..record });
        }
    }
    None
}

/// Where Brocart's discovery record may live, in lookup order.
fn record_paths(config: &BrocartConfig) -> Vec<PathBuf> {
    crate::paths::plugin_record_paths(SERVICE_NAME, config.discovery_dir.as_deref())
}

/// Find the Brocart binary: an explicit path, `SILK_BROCART`, the installed
/// Weave plugin directory, then `PATH`.
pub fn find_binary(config: &BrocartConfig) -> Result<PathBuf> {
    let name = binary_name();
    if let Some(exe) = &config.exe {
        if exe.is_file() {
            return Ok(exe.clone());
        }
        return Err(Error::BrocartMissing { looked: vec![exe.clone()] });
    }
    if let Some(raw) = std::env::var_os(ENV).filter(|value| !value.is_empty()) {
        let path = PathBuf::from(raw);
        if path.is_file() {
            return Ok(path);
        }
        return Err(Error::BrocartMissing { looked: vec![path] });
    }
    let mut looked = Vec::new();
    let root = config
        .plugin_root
        .clone()
        .or_else(|| crate::paths::home_dir().map(|home| home.join(".weave").join("plugins")));
    if let Some(root) = root {
        let dir = root.join("opticswolf").join("brocart");
        for candidate in [dir.join("bin").join(&name), dir.join(&name)] {
            looked.push(candidate.clone());
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            let candidate = dir.join(&name);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    looked.push(PathBuf::from("<every directory on PATH>"));
    Err(Error::BrocartMissing { looked })
}

fn binary_name() -> String {
    if cfg!(windows) {
        format!("{BINARY}.exe")
    } else {
        BINARY.to_string()
    }
}

/// The installed Weave plugin layout, exposed for tests and documentation.
pub fn installed_binary_path(home: &Path) -> PathBuf {
    home.join(".weave").join("plugins").join("opticswolf").join("brocart").join("bin").join(binary_name())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_controls_carry_only_what_was_set() {
        let options = GraphOptions::new("g.db").model_id("google/embeddinggemma-2").embedding_dim(256);
        let controls = options.controls();
        assert_eq!(controls.get("db_path"), Some(&json!("g.db")));
        assert_eq!(controls.get("model_id"), Some(&json!("google/embeddinggemma-2")));
        assert_eq!(controls.get("embedding_dim"), Some(&json!(256)));
        assert!(!controls.contains_key("bundle_root"));
    }

    #[test]
    fn the_installed_plugin_layout_names_the_brocart_binary() {
        let home = Path::new("/home/someone");
        assert_eq!(
            installed_binary_path(home),
            home.join(".weave")
                .join("plugins")
                .join("opticswolf")
                .join("brocart")
                .join("bin")
                .join(binary_name())
        );
    }

    #[test]
    fn discovery_paths_start_with_an_explicit_directory() {
        let dir = tempfile::tempdir().unwrap();
        let config = BrocartConfig::default().with_discovery_dir(dir.path());
        let paths = record_paths(&config);
        assert_eq!(paths[0], dir.path().join("brocart.json"));
        assert_eq!(paths[1], dir.path().join("weave-plugins").join("brocart.json"));
    }

    #[test]
    fn an_explicit_missing_binary_names_the_plugin() {
        let dir = tempfile::tempdir().unwrap();
        let config = BrocartConfig::default().with_exe(dir.path().join("missing-brocart"));
        let err = find_binary(&config).unwrap_err();
        assert!(matches!(err, Error::BrocartMissing { .. }), "{err:?}");
        let text = err.to_string();
        assert!(text.contains(PLUGIN_ID), "{text}");
        assert!(err.fix().contains(ENV), "{}", err.fix());
    }

    #[test]
    fn the_installed_plugin_layout_is_searched_before_path() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("plugins");
        let binary = root.join("opticswolf").join("brocart").join("bin").join(binary_name());
        std::fs::create_dir_all(binary.parent().unwrap()).unwrap();
        std::fs::write(&binary, b"stub").unwrap();
        let config = BrocartConfig::default().with_plugin_root(&root);
        assert_eq!(find_binary(&config).unwrap(), binary);
    }

    #[test]
    fn a_stale_discovery_record_is_removed_and_not_returned() {
        let dir = tempfile::tempdir().unwrap();
        let config = BrocartConfig::default().with_discovery_dir(dir.path());
        let path = dir.path().join("brocart.json");
        std::fs::write(&path, json!({"url": "http://127.0.0.1:1", "pid": 0, "version": "0.1.0"}).to_string())
            .unwrap();
        let http = reqwest::Client::new();
        let found = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(find_running(&config, &http));
        assert!(found.is_none());
        assert!(!path.exists(), "a pid-0 record is stale and removed");
    }

    #[tokio::test]
    async fn a_missing_explicit_binary_fails_with_the_plugin_name() {
        let dir = tempfile::tempdir().unwrap();
        let brocart = Brocart::with_config(
            BrocartConfig::default().with_exe(dir.path().join("no-brocart")).with_discovery_dir(dir.path()),
        );
        let err = brocart.ping().await.unwrap_err();
        assert!(matches!(err, Error::BrocartMissing { .. }), "{err:?}");
        assert!(err.to_string().contains(PLUGIN_ID), "{err}");
    }

    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[derive(Default)]
    struct Counters {
        health: AtomicUsize,
        ensure: AtomicUsize,
        rpc: AtomicUsize,
    }

    struct FakeServer {
        url: String,
        counters: Arc<Counters>,
        last_rpc: Arc<Mutex<Option<Value>>>,
    }

    /// A loopback Brocart-shaped HTTP server: `/health`, `/graphs/ensure`,
    /// `/rpc` and `/admin/shutdown`.
    async fn fake_server(engine: &'static str, rpc_error: Option<Value>) -> FakeServer {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.expect("a loopback port");
        let address = listener.local_addr().expect("the address");
        let counters = Arc::new(Counters::default());
        let last_rpc = Arc::new(Mutex::new(None));
        let c = counters.clone();
        let l = last_rpc.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else { break };
                let c = c.clone();
                let l = l.clone();
                let rpc_error = rpc_error.clone();
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut chunk = [0u8; 4096];
                    loop {
                        let n = match socket.read(&mut chunk).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => n,
                        };
                        raw.extend_from_slice(&chunk[..n]);
                        let text = String::from_utf8_lossy(&raw);
                        let Some(head_end) = text.find("\r\n\r\n") else { continue };
                        let len = text[..head_end]
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse::<usize>().ok())?
                            })
                            .unwrap_or(0);
                        if raw.len() >= head_end + 4 + len {
                            break;
                        }
                    }
                    let text = String::from_utf8_lossy(&raw).to_string();
                    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
                    let mut parts = head.lines().next().unwrap_or("").split_whitespace();
                    let method = parts.next().unwrap_or("");
                    let path = parts.next().unwrap_or("");
                    let (status, answer) = match (method, path) {
                        ("GET", "/health") => {
                            c.health.fetch_add(1, AtomicOrdering::SeqCst);
                            ("200 OK", json!({"engine": engine}))
                        }
                        ("POST", "/graphs/ensure") => {
                            c.ensure.fetch_add(1, AtomicOrdering::SeqCst);
                            ("200 OK", json!({"ok": true}))
                        }
                        ("POST", "/rpc") => {
                            c.rpc.fetch_add(1, AtomicOrdering::SeqCst);
                            let request: Value = serde_json::from_str(body).unwrap_or(Value::Null);
                            *l.lock().unwrap() = Some(request.clone());
                            if request["method"] == "brocart.fail" {
                                let error = rpc_error.clone().unwrap_or_else(|| {
                                    json!({"code": -32602, "message": "bad query",
                                           "data": {"field": "query"}})
                                });
                                ("200 OK", json!({"jsonrpc": "2.0", "id": 1, "error": error}))
                            } else {
                                ("200 OK", json!({"jsonrpc": "2.0", "id": 1, "result": {"pong": true}}))
                            }
                        }
                        ("POST", "/admin/shutdown") => ("200 OK", json!({})),
                        _ => ("404 Not Found", json!({"error": {"message": "no route"}})),
                    };
                    let body = answer.to_string();
                    let response = format!(
                        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                });
            }
        });
        FakeServer { url: format!("http://{address}"), counters, last_rpc }
    }

    #[tokio::test]
    async fn health_ok_requires_the_brocart_engine_and_discovery_skips_other_engines() {
        let right = fake_server("brocart", None).await;
        let wrong = fake_server("okf", None).await;
        let http = reqwest::Client::new();
        assert!(health_ok(&http, &right.url, HEALTH_TIMEOUT).await);
        assert!(!health_ok(&http, &wrong.url, HEALTH_TIMEOUT).await, "another engine is not Brocart");

        let dir = tempfile::tempdir().unwrap();
        let config = BrocartConfig::default().with_discovery_dir(dir.path());
        let record = |url: &str| {
            std::fs::write(
                dir.path().join("brocart.json"),
                json!({"url": url, "pid": std::process::id(), "version": "0.1.0"}).to_string(),
            )
            .unwrap();
        };
        record(&wrong.url);
        assert!(find_running(&config, &http).await.is_none(), "wrong engine is not joined");
        record(&right.url);
        let found = find_running(&config, &http).await.expect("right engine is joined");
        assert_eq!(found.url, right.url);
    }

    #[tokio::test]
    async fn graphs_are_ensured_once_per_endpoint_and_controls() {
        let one = fake_server("brocart", None).await;
        let two = fake_server("brocart", None).await;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("brocart.json"),
            json!({"url": one.url, "pid": std::process::id(), "version": "0.1.0"}).to_string(),
        )
        .unwrap();
        let brocart = Brocart::with_config(BrocartConfig::default().with_discovery_dir(dir.path()));
        let graph = GraphOptions::new("a.db");
        let wider = GraphOptions::new("a.db").embedding_dim(256);

        brocart.ensure_graph_at(&one.url, &graph).await.expect("ensured");
        brocart.ensure_graph_at(&one.url, &graph).await.expect("cached");
        assert_eq!(one.counters.ensure.load(AtomicOrdering::SeqCst), 1, "same endpoint + controls");

        brocart.ensure_graph_at(&one.url, &wider).await.expect("a different graph control");
        assert_eq!(one.counters.ensure.load(AtomicOrdering::SeqCst), 2);

        brocart.ensure_graph_at(&two.url, &graph).await.expect("a different endpoint");
        assert_eq!(two.counters.ensure.load(AtomicOrdering::SeqCst), 1);

        let result = brocart
            .call_graph("brocart.search", &graph, json!({"query": "hello"}))
            .await
            .expect("the rpc answers");
        assert_eq!(result["pong"], true);
        let sent = one.last_rpc.lock().unwrap().clone().expect("an rpc was sent");
        assert_eq!(sent["params"]["query"], "hello");
        assert_eq!(sent["params"]["db_path"], "a.db");
        assert_eq!(
            one.counters.ensure.load(AtomicOrdering::SeqCst),
            2,
            "call_graph reuses the cached ensure"
        );
    }

    #[tokio::test]
    async fn an_rpc_refusal_keeps_its_data() {
        let server = fake_server(
            "brocart",
            Some(json!({"code": -32602, "message": "bad query", "data": {"field": "query"}})),
        )
        .await;
        let brocart = Brocart::new();
        let err = brocart.rpc_at(&server.url, "brocart.fail", json!({})).await.unwrap_err();
        match err {
            Error::BrocartRpc { method, code, message, data } => {
                assert_eq!(method, "brocart.fail");
                assert_eq!(code, -32602);
                assert_eq!(message, "bad query");
                assert_eq!(data, Some(Box::new(json!({"field": "query"}))));
            }
            other => panic!("an RPC refusal, not {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_spawned_brocart_has_its_stdout_drained_after_the_announcement() {
        let dir = tempfile::tempdir().unwrap();
        let server = fake_server("brocart", None).await;
        let marker = dir.path().join("drained");
        let stop = dir.path().join("stop");
        let script = fake_brocart_script(dir.path(), &server.url, &marker, &stop);
        let mut config =
            BrocartConfig::default().with_exe(script).with_discovery_dir(dir.path().join("state"));
        config.start_timeout = Duration::from_secs(20);
        let brocart = Brocart::with_config(config);
        assert_eq!(brocart.endpoint().await.expect("spawned and healthy"), server.url);
        let deadline = Instant::now() + Duration::from_secs(20);
        while !marker.exists() {
            assert!(Instant::now() < deadline, "stdout filled its pipe and blocked the host");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        std::fs::write(&stop, b"stop").unwrap();
        assert!(brocart.shutdown().await, "an owned Brocart reports that it stopped");
        assert!(!brocart.shutdown().await, "nothing is left to stop");
    }

    #[tokio::test]
    async fn a_joined_brocart_is_called_with_its_discovery_record_and_not_stopped() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path()).unwrap();
        let server = fake_server("brocart", None).await;
        std::fs::write(
            dir.path().join("brocart.json"),
            json!({"url": server.url, "pid": std::process::id(), "version": "0.1.0"}).to_string(),
        )
        .unwrap();
        let brocart = Brocart::with_config(BrocartConfig::default().with_discovery_dir(dir.path()));
        let answer = brocart.ping().await.expect("joined and called");
        assert_eq!(answer["pong"], true);
        assert!(!brocart.shutdown().await, "a joined Brocart is not Silk's to stop");
        assert!(health_ok(&reqwest::Client::new(), &server.url, HEALTH_TIMEOUT).await);
    }

    #[tokio::test]
    async fn call_graph_invalidates_ensured_and_retries_once_on_stale_rpc_failure() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let ensure_count = Arc::new(AtomicUsize::new(0));
        let rpc_count = Arc::new(AtomicUsize::new(0));
        let ec = ensure_count.clone();
        let rc = rpc_count.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else { break };
                let ec = ec.clone();
                let rc = rc.clone();
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut chunk = [0u8; 4096];
                    loop {
                        let Ok(n) = socket.read(&mut chunk).await else { return };
                        if n == 0 {
                            break;
                        }
                        raw.extend_from_slice(&chunk[..n]);
                        let Some(head_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
                            continue;
                        };
                        let head = String::from_utf8_lossy(&raw[..head_end]);
                        let len: usize = head
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse::<usize>().ok())?
                            })
                            .unwrap_or(0);
                        if raw.len() >= head_end + 4 + len {
                            break;
                        }
                    }
                    let text = String::from_utf8_lossy(&raw).to_string();
                    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
                    let mut parts = head.lines().next().unwrap_or("").split_whitespace();
                    let method = parts.next().unwrap_or("");
                    let path = parts.next().unwrap_or("");
                    let (status, answer) = match (method, path) {
                        ("GET", "/health") => ("200 OK", json!({"engine": "brocart"})),
                        ("POST", "/graphs/ensure") => {
                            ec.fetch_add(1, AtomicOrdering::SeqCst);
                            ("200 OK", json!({"ok": true}))
                        }
                        ("POST", "/rpc") => {
                            let request: Value = serde_json::from_str(body).unwrap_or(Value::Null);
                            let n = rc.fetch_add(1, AtomicOrdering::SeqCst);
                            if request["method"] == "brocart.bad_params" {
                                (
                                    "200 OK",
                                    json!({"jsonrpc": "2.0", "id": 1,
                                           "error": {"code": -32602, "message": "bad query"}}),
                                )
                            } else if n == 1 {
                                (
                                    "200 OK",
                                    json!({"jsonrpc": "2.0", "id": 1,
                                           "error": {"code": -32000, "message": "graph exited"}}),
                                )
                            } else {
                                ("200 OK", json!({"jsonrpc": "2.0", "id": 1, "result": {"attempt": n}}))
                            }
                        }
                        _ => ("404 Not Found", json!({"error": {"message": "no route"}})),
                    };
                    let body = answer.to_string();
                    let response = format!(
                        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                });
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let url = format!("http://{address}");
        std::fs::write(
            dir.path().join("brocart.json"),
            json!({"url": url, "pid": std::process::id(), "version": "0.1.0"}).to_string(),
        )
        .unwrap();
        let brocart = Brocart::with_config(BrocartConfig::default().with_discovery_dir(dir.path()));
        let graph = GraphOptions::new("a.db");

        // First call populates the cache (ensure #1, rpc #0).
        let first = brocart.call_graph("brocart.search", &graph, json!({})).await.unwrap();
        assert_eq!(first["attempt"], 0);
        assert_eq!(ensure_count.load(AtomicOrdering::SeqCst), 1);

        // Second call hits cached ensure, fails with server error -32000 (rpc #1),
        // evicts cache, re-runs /graphs/ensure (ensure #2), and retries once (rpc #2).
        let second = brocart.call_graph("brocart.search", &graph, json!({})).await.unwrap();
        assert_eq!(second["attempt"], 2);
        assert_eq!(ensure_count.load(AtomicOrdering::SeqCst), 2, "stale entry was re-ensured");
        assert_eq!(rpc_count.load(AtomicOrdering::SeqCst), 3, "failed RPC was retried once");

        // Deterministic -32602 invalid params error does NOT invalidate or retry.
        let err = brocart.call_graph("brocart.bad_params", &graph, json!({})).await.unwrap_err();
        assert!(matches!(err, Error::BrocartRpc { code: -32602, .. }), "{err:?}");
        assert_eq!(ensure_count.load(AtomicOrdering::SeqCst), 2, "bad params kept ensured cache");
        assert_eq!(rpc_count.load(AtomicOrdering::SeqCst), 4, "bad params was not retried");
    }

    #[tokio::test]
    async fn non_2xx_structured_jsonrpc_error_returns_brocart_rpc_while_plain_error_is_unavailable() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else { break };
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut chunk = [0u8; 4096];
                    loop {
                        let Ok(n) = socket.read(&mut chunk).await else { return };
                        if n == 0 {
                            break;
                        }
                        raw.extend_from_slice(&chunk[..n]);
                        let Some(head_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
                            continue;
                        };
                        let head = String::from_utf8_lossy(&raw[..head_end]);
                        let len: usize = head
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse::<usize>().ok())?
                            })
                            .unwrap_or(0);
                        if raw.len() >= head_end + 4 + len {
                            break;
                        }
                    }
                    let text = String::from_utf8_lossy(&raw).to_string();
                    let (_, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
                    let request: Value = serde_json::from_str(body).unwrap_or(Value::Null);
                    let (status, answer) = if request["method"] == "brocart.bad_request" {
                        (
                            "400 Bad Request",
                            json!({"jsonrpc": "2.0", "id": 1,
                                   "error": {"code": -32602, "message": "bad field",
                                             "data": {"field": "limit"}}}),
                        )
                    } else {
                        ("503 Service Unavailable", json!({"error": "gateway down"}))
                    };
                    let body = answer.to_string();
                    let response = format!(
                        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                });
            }
        });

        let url = format!("http://{address}");
        let brocart = Brocart::new();
        let structured = brocart.rpc_at(&url, "brocart.bad_request", json!({})).await.unwrap_err();
        match structured {
            Error::BrocartRpc { method, code, message, data } => {
                assert_eq!(method, "brocart.bad_request");
                assert_eq!(code, -32602);
                assert_eq!(message, "bad field");
                assert_eq!(data, Some(Box::new(json!({"field": "limit"}))));
            }
            other => panic!("expected BrocartRpc for structured HTTP 400 body, got {other:?}"),
        }

        let plain = brocart.rpc_at(&url, "brocart.down", json!({})).await.unwrap_err();
        assert!(
            matches!(plain, Error::BrocartUnavailable { .. }),
            "expected BrocartUnavailable for plain HTTP 503 error, got {plain:?}"
        );
    }

    fn fake_brocart_script(dir: &Path, url: &str, marker: &Path, stop: &Path) -> PathBuf {
        let filler = "filler-filler-filler-filler-filler-filler-filler-filler";
        let (path, text) = if cfg!(windows) {
            let text = format!(
                "@echo off\r\necho {{\"url\":\"{url}\"}}\r\n\
                 for /L %%i in (1,1,2000) do @echo {filler}\r\n\
                 >\"{}\" echo done\r\n\
                 :wait\r\n\
                 if exist \"{}\" exit /b 0\r\n\
                 ping -n 1 127.0.0.1 >NUL\r\n\
                 goto wait\r\n",
                marker.display(),
                stop.display()
            );
            (dir.join("fake-brocart.cmd"), text)
        } else {
            let text = format!(
                "#!/bin/sh\n\
                 echo '{{\"url\":\"{url}\"}}'\n\
                 i=0\n\
                 while [ \"$i\" -lt 2000 ]; do echo {filler}; i=$((i + 1)); done\n\
                 echo done > '{}'\n\
                 while [ ! -f '{}' ]; do sleep 0.05; done\n",
                marker.display(),
                stop.display()
            );
            (dir.join("fake-brocart"), text)
        };
        std::fs::write(&path, text).expect("the fake brocart script");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("executable");
        }
        path
    }
}
