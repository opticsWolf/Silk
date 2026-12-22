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

struct Inner {
    config: BrocartConfig,
    http: reqwest::Client,
    endpoint: AsyncMutex<Option<Endpoint>>,
    owned: AsyncMutex<Option<OwnedChild>>,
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
                config,
                http,
                endpoint: AsyncMutex::new(None),
                owned: AsyncMutex::new(None),
            }),
        }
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

    /// One JSON-RPC 2.0 call to `/rpc`, returning its `result` or a typed
    /// refusal.
    pub async fn rpc(&self, method: &str, params: Value) -> Result<Value> {
        let url = self.endpoint().await?;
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
            return Err(Error::BrocartRpc { method: method.to_string(), code, message });
        }
        Ok(value.get("result").cloned().unwrap_or(Value::Null))
    }

    /// `POST /graphs/ensure`: open or create one graph in Brocart.
    pub async fn ensure_graph(&self, options: &GraphOptions) -> Result<Value> {
        let url = self.endpoint().await?;
        let body = Value::Object(options.controls());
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
        Ok(value)
    }

    /// Ensure `options`' graph and call one `brocart.*` method on it.
    pub async fn call_graph(&self, method: &str, options: &GraphOptions, params: Value) -> Result<Value> {
        self.ensure_graph(options).await?;
        let mut map = match params {
            Value::Object(map) => map,
            Value::Null => Map::new(),
            other => {
                return Err(Error::BrocartUnavailable {
                    detail: format!("{method}: params must be an object, got {other}"),
                })
            }
        };
        for (key, value) in options.controls() {
            map.insert(key, value);
        }
        self.rpc(method, Value::Object(map)).await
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

    /// Stop a Brocart this client started; a joined one is left alone.
    pub async fn shutdown(&self) {
        let ep = self.inner.endpoint.lock().await.take();
        let Some(ep) = ep else { return };
        if !ep.owned {
            return;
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
        Ok(value) => {
            value.get("ok").and_then(Value::as_bool) == Some(true)
                || value.get("engine").and_then(Value::as_str) == Some("brocart")
        }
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
    let file = format!("{SERVICE_NAME}.json");
    let mut out = Vec::new();
    let mut push = |path: PathBuf| {
        if !out.iter().any(|existing| existing == &path) {
            out.push(path);
        }
    };
    if let Some(dir) = &config.discovery_dir {
        push(dir.join(&file));
        push(dir.join("weave-plugins").join(&file));
        return out;
    }
    let env_dir = |key: &str| std::env::var_os(key).filter(|value| !value.is_empty()).map(PathBuf::from);
    if let Some(dir) = env_dir("WEAVE_PLUGINS_STATE_DIR") {
        push(dir.join(&file));
        push(dir.join("weave-plugins").join(&file));
    }
    if let Some(dir) = env_dir("WEAVE_STATE_DIR") {
        push(dir.join("weave-plugins").join(&file));
    }
    if let Some(home) = home_dir() {
        push(home.join(".weave").join("weave-plugins").join(&file));
    }
    if cfg!(windows) {
        if let Some(local) = env_dir("LOCALAPPDATA") {
            push(local.join("weave-plugins").join(&file));
        } else if let Some(home) = home_dir() {
            push(home.join("AppData").join("Local").join("weave-plugins").join(&file));
        }
    } else if cfg!(target_os = "macos") {
        if let Some(home) = home_dir() {
            push(home.join("Library").join("Application Support").join("weave-plugins").join(&file));
        }
    } else if let Some(state) = env_dir("XDG_STATE_HOME").filter(|dir| dir.is_absolute()) {
        push(state.join("weave-plugins").join(&file));
    } else if let Some(home) = home_dir() {
        push(home.join(".local").join("state").join("weave-plugins").join(&file));
    }
    out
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
    let root =
        config.plugin_root.clone().or_else(|| home_dir().map(|home| home.join(".weave").join("plugins")));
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

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .or_else(|| std::env::var_os("USERPROFILE").filter(|home| !home.is_empty()))
        .map(PathBuf::from)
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
}
