// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk-onnx-serve` sidecars: one process per **resolved** device, refcounted
//! (SILK_RUST_PLAN §4.1 `OnnxSidecarManager`, §4.2, §11.2).
//!
//! `silk-onnx-serve` is the only process in the stack that links ONNX Runtime,
//! so this manager owns its lifetime the way `LlamaPoolManager` owns a
//! `llama-server`'s: nothing else spawns one, and a sidecar never outlives the
//! Silk that started it: the child is created suspended, put in a Job Object on
//! Windows or its own process group elsewhere and only then resumed
//! (`silk_sandbox::process`, A5.4), so nothing it forks can escape the tree.
//!
//! ```text
//! ensure_model(req)  ─┬─► the sidecar for req.device (started when none is up)
//!                     │       POST /admin/load  {model_id, …, dim, max_length,
//!                     │                          partner_max_length}
//!                     └─► OnnxModelLease { endpoint, handle_id, space, … }
//! ensure_converter(d) ────► OnnxConverterLease { base_url, convert_url }
//! release()          ─┬─► POST /admin/unload { handle_id }
//!                     └─► the last lease arms the manager's idle timer
//! ```
//!
//! A vision slot's `partner_max_length` is the one field that is *not* its own:
//! its image vectors are published in its text partner's space, and that space
//! is only the right one when it is the ceiling the text lease actually serves.
//! So this manager keeps the pins each host holds (`Pin`) and fills the field
//! in from the text lease it already pinned when the caller names none —
//! `/admin/load`'s own auto-alignment then answers a space text and images
//! share, which is exactly what `ExternalVision` compares against.
//!
//! Four rules decide the shape, each from a way it goes wrong:
//!
//! 1. **A sidecar is keyed by the device it really landed on.** `--device auto`
//!    is a *request*, not an identity: the first `auto` starts a host, reads
//!    `"device"` from `GET /health` (`cuda`, `dml` or `cpu`), remembers it in a
//!    [`OnceLock`] and files the process under that device. Every later `auto`
//!    request — and every explicit `cuda`/`dml`/`cpu` one — shares that process.
//!    The cold `auto` is serialized, so the resolution happens once however
//!    many requests race for it, and a host is always filed under the device
//!    *it* landed on: at most one sidecar per resolved device, and never a
//!    `cpu` host answering the `cuda` requests.
//!
//!    A slot is `Empty`, `Starting`, `Ready` or `Draining`, and a start holds
//!    the slot in `Starting` — *not* its lock — so a status snapshot and the
//!    teardown's own drain answer while a host is still coming up. A start in
//!    flight belongs to the caller that claimed it; every other caller waits
//!    on that slot's change signal, and a claimed start whose task went away
//!    is taken over rather than waited on for ever.
//! 2. **The executable is pinned by what it says, not by where it is.** A
//!    discovered binary runs `--version` first and must report
//!    `embroider 0.16.1` ([`EXPECTED_EMBROIDER_VERSION`]); after the start its
//!    `/health` must agree. A host built against another embroider serves
//!    other vectors, and every `space` a graph pinned would be a lie.
//! 3. **The manager owns the idle timer, and the host owns nothing.** Hosts
//!    are started with `--idle 0`, so `silk-onnx-serve` never unloads a view or
//!    exits behind the manager's back. The count that matters is the lease
//!    count here: the last release arms `onnx_idle`, and the next `ensure_*`
//!    cancels it.
//! 4. **A stop is announced, then enforced — inside one budget.** `Ready ->
//!    Draining` under the slot lock (a caller arriving now waits, then starts
//!    fresh), then `POST /admin/shutdown` for about a second, then `child.wait()`
//!    for the rest of [`SIDECARS_SHUTDOWN`], and then the kill and the reap.
//!    The reserve is what keeps the kill inside §4.1's bound; a bound that runs
//!    out anyway is cleared by a force kill, so no `Draining` slot keeps a
//!    process alive. A lease dropped without `release()` still gives its pin
//!    back: the [`Drop`] fallback runs the same release on the manager's runtime.
//!
//! 5. **A shutdown closes the door behind it.** The first `shutdown()` sets the
//!    closing flag, and from then on every new lease fails with
//!    [`OnnxError::ShuttingDown`] and every start in flight is cancelled and
//!    killed: a host started after step 4 of the teardown would be one nothing
//!    ever stops.

use std::collections::BTreeMap;
use std::hash::{BuildHasher, Hasher};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use silk_sandbox::process::{self, Child, SpawnPolicy};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
use tokio::runtime::Handle;
use tokio::sync::{watch, Mutex};

/// The embroider build a host must be, or its vectors (and so every `space` a
/// graph pinned) belong to another engine. Kept beside the `=0.16.1` pin in
/// the workspace `Cargo.toml` and `silk-onnx-serve`'s own `ENGINE_VERSION`.
pub const EXPECTED_EMBROIDER_VERSION: &str = "0.16.1";

/// The executable, without the platform's suffix.
pub const BINARY_NAME: &str = "silk-onnx-serve";

/// How long a spawned host gets to announce its URL and answer `/health`.
/// `--version` links ONNX Runtime and a start initialises it: neither is
/// instant, and a bound that is too short turns a start into a flake.
pub const START_TIMEOUT: Duration = Duration::from_secs(60);
/// How long the `--version` probe gets.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(30);
/// How long `/admin/load` gets: opening a model can download weights.
pub const LOAD_TIMEOUT: Duration = Duration::from_secs(600);
/// How long `/health` gets on a snapshot (§17.3 must not wait on a host).
pub const HEALTH_TIMEOUT: Duration = Duration::from_secs(2);
/// How long one `/v1/convert` gets: converting a scanned book is minutes, and a
/// bound that is too short turns a conversion into a failure.
pub const CONVERT_TIMEOUT: Duration = Duration::from_secs(1800);

/// The time a sidecar teardown step gets (§4.1). The number lives here, beside
/// the manager that spends it; `silk-runtime`'s `Limits` re-exports it so the
/// workspace still has one bound and not two.
pub const SIDECARS_SHUTDOWN: Duration = Duration::from_secs(5);

/// How long a host may sit with no lease before the manager stops it. The
/// manager owns the idle timer — a host started with `--idle 0` never unloads
/// on its own — so this is the only place the number is read.
pub const ONNX_IDLE: Duration = Duration::from_secs(600);

/// How often a start looks for `/health` before its bound runs out.
const POLL: Duration = Duration::from_millis(20);

/// How much of a stop's budget `/admin/shutdown` may use. The announcement is
/// a courtesy — a host that answers it is gone in milliseconds — and the kill
/// is the promise, so the courtesy is the part that is bounded tightly.
const ADMIN_SHUTDOWN: Duration = Duration::from_secs(1);

/// Held back from a stop's budget so the kill and the reap always run inside
/// it. `SIDECARS_SHUTDOWN` is the *whole* stop (§4.1), not one step of it.
const KILL_RESERVE: Duration = Duration::from_millis(250);

/// How many stderr lines are kept for a failure report.
const TAIL_LINES: usize = 40;

/// Which device a sidecar serves (§11.2). `Auto` is *not* one of them: it is a
/// policy, resolved from the first host's `/health` and never used as a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnnxDevice {
    Cpu,
    Cuda,
    Dml,
}

impl OnnxDevice {
    /// The word `/health` and a status row carry.
    pub fn as_str(self) -> &'static str {
        match self {
            OnnxDevice::Cpu => "cpu",
            OnnxDevice::Cuda => "cuda",
            OnnxDevice::Dml => "dml",
        }
    }

    /// The device a word names, as `/health` spells it. `gpu` is accepted as
    /// CUDA because half the ecosystem says it.
    pub fn parse(raw: &str) -> Option<OnnxDevice> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cpu" => Some(OnnxDevice::Cpu),
            "cuda" | "gpu" => Some(OnnxDevice::Cuda),
            "dml" | "directml" => Some(OnnxDevice::Dml),
            _ => None,
        }
    }
}

impl std::fmt::Display for OnnxDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What a caller asks for: a device to *resolve*, or one to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnnxDevicePolicy {
    /// Whatever the host lands on. Resolved once, from `/health`.
    Auto,
    Cpu,
    Cuda,
    Dml,
}

impl OnnxDevicePolicy {
    /// The `--device` word.
    pub fn as_str(self) -> &'static str {
        match self {
            OnnxDevicePolicy::Auto => "auto",
            OnnxDevicePolicy::Cpu => "cpu",
            OnnxDevicePolicy::Cuda => "cuda",
            OnnxDevicePolicy::Dml => "dml",
        }
    }

    pub fn parse(raw: &str) -> Option<OnnxDevicePolicy> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(OnnxDevicePolicy::Auto),
            "cpu" => Some(OnnxDevicePolicy::Cpu),
            "cuda" | "gpu" => Some(OnnxDevicePolicy::Cuda),
            "dml" | "directml" => Some(OnnxDevicePolicy::Dml),
            _ => None,
        }
    }

    /// The device this policy names without asking a host; `None` for `Auto`.
    pub fn fixed(self) -> Option<OnnxDevice> {
        match self {
            OnnxDevicePolicy::Auto => None,
            OnnxDevicePolicy::Cpu => Some(OnnxDevice::Cpu),
            OnnxDevicePolicy::Cuda => Some(OnnxDevice::Cuda),
            OnnxDevicePolicy::Dml => Some(OnnxDevice::Dml),
        }
    }
}

impl std::fmt::Display for OnnxDevicePolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<OnnxDevice> for OnnxDevicePolicy {
    fn from(device: OnnxDevice) -> Self {
        match device {
            OnnxDevice::Cpu => OnnxDevicePolicy::Cpu,
            OnnxDevice::Cuda => OnnxDevicePolicy::Cuda,
            OnnxDevice::Dml => OnnxDevicePolicy::Dml,
        }
    }
}

/// How a manager finds, starts and stops its hosts.
#[derive(Clone, Debug)]
pub struct OnnxConfig {
    /// An exact binary. Beats `SILK_ONNX_SERVE` and every discovery step: a
    /// test names one, and nothing else may.
    pub exe: Option<PathBuf>,
    /// Silk's state root: `<root>/bin/silk-onnx-serve[.exe]` is step 3 of the
    /// search, and a test points it at its own temporary directory.
    pub root: PathBuf,
    /// `--cache-dir`: the Hugging Face hub cache the host reads.
    pub cache_dir: Option<PathBuf>,
    /// Overrides the runtime's `onnx_idle`. A test says 100 ms.
    pub idle: Option<Duration>,
    /// A start's bound: the announcement line plus `/health`.
    pub start_timeout: Duration,
    /// The `--version` probe's bound.
    pub probe_timeout: Duration,
    /// `/admin/load`'s bound.
    pub load_timeout: Duration,
    /// How long a stop waits for the process to exit before the kill.
    pub shutdown_timeout: Duration,
}

impl Default for OnnxConfig {
    fn default() -> Self {
        OnnxConfig {
            exe: None,
            root: silk_sandbox::pins::default_dir().unwrap_or_else(std::env::temp_dir),
            cache_dir: None,
            idle: None,
            start_timeout: START_TIMEOUT,
            probe_timeout: PROBE_TIMEOUT,
            load_timeout: LOAD_TIMEOUT,
            shutdown_timeout: SIDECARS_SHUTDOWN,
        }
    }
}

impl OnnxConfig {
    /// The state root (the runtime's own): where `<root>/bin` is looked in.
    pub fn with_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.root = root.into();
        self
    }

    /// An exact binary to run (a test's).
    pub fn exe(mut self, exe: impl Into<PathBuf>) -> Self {
        self.exe = Some(exe.into());
        self
    }

    /// How long a host with no lease stays warm.
    pub fn idle(mut self, idle: Duration) -> Self {
        self.idle = Some(idle);
        self
    }

    /// The hub cache the host reads.
    pub fn cache_dir(mut self, cache: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(cache.into());
        self
    }
}

/// What [`OnnxSidecarManager::ensure_model`] is asked for.
#[derive(Clone, Debug)]
pub struct OnnxModelRequest {
    pub device: OnnxDevicePolicy,
    pub model_id: String,
    pub revision: Option<String>,
    pub precision: Option<String>,
    pub dim: Option<usize>,
    pub max_length: Option<usize>,
    /// A vision slot's **text partner** ceiling: the `max_length` of the text
    /// lease whose vectors the image vectors are compared with.
    ///
    /// `/admin/load` publishes it as the vision row's `text_partner_space`, so a
    /// pin that does not match the text lease names a space no text vector is
    /// in. Left `None`, the manager aligns it to the text lease it already holds
    /// on that host, and the host falls back to the partner's registry row.
    pub partner_max_length: Option<usize>,
}

impl OnnxModelRequest {
    /// A model on whichever device the host lands on.
    pub fn new(model_id: impl Into<String>) -> Self {
        OnnxModelRequest {
            device: OnnxDevicePolicy::Auto,
            model_id: model_id.into(),
            revision: None,
            precision: None,
            dim: None,
            max_length: None,
            partner_max_length: None,
        }
    }

    pub fn device(mut self, device: OnnxDevicePolicy) -> Self {
        self.device = device;
        self
    }

    pub fn revision(mut self, revision: impl Into<String>) -> Self {
        self.revision = Some(revision.into());
        self
    }

    pub fn precision(mut self, precision: impl Into<String>) -> Self {
        self.precision = Some(precision.into());
        self
    }

    pub fn dim(mut self, dim: usize) -> Self {
        self.dim = Some(dim);
        self
    }

    pub fn max_length(mut self, max_length: usize) -> Self {
        self.max_length = Some(max_length);
        self
    }

    /// A vision slot's text-partner ceiling: the `max_length` of the text lease
    /// its image vectors are compared with.
    pub fn partner_max_length(mut self, partner_max_length: usize) -> Self {
        self.partner_max_length = Some(partner_max_length);
        self
    }
}

/// One host, as `silk.runtime.status` reports it (SILK_RUST_PLAN §17.3).
#[derive(Clone, Debug, Serialize)]
pub struct OnnxSidecarStatus {
    /// The **resolved** device: `cpu`, `cuda` or `dml`, never `auto`.
    pub device: String,
    /// The word this host was started with (`auto` for the first one).
    pub requested: String,
    /// `http://127.0.0.1:<port>`.
    pub url: String,
    pub pid: Option<u32>,
    /// `ready` or `draining`.
    pub state: String,
    /// How many leases this manager holds on it (models and converters).
    pub leases: usize,
    pub engine_version: String,
    /// How many views the host's own two-tier pool has open.
    pub views: usize,
}

/// What can go wrong finding, starting or calling a host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OnnxError {
    /// No `silk-onnx-serve` to run: every place Silk looked is named.
    NotFound { detail: String, tried: Vec<String> },
    /// The binary is not the pinned build.
    VersionMismatch { exe: String, expected: String, found: String },
    /// It started but never announced or died on the way up (the stderr tail).
    Start { exe: String, detail: String },
    /// An admin, health or converter call answered with a failure.
    Admin { call: String, status: Option<u16>, detail: String },
    /// The manager is shutting down and takes nothing new.
    ShuttingDown,
}

impl std::fmt::Display for OnnxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OnnxError::NotFound { detail, tried } => {
                write!(f, "{detail} (looked in: {})", tried.join(", "))
            }
            OnnxError::VersionMismatch { exe, expected, found } => write!(
                f,
                "'{exe}' is not the silk-onnx-serve this Silk pins: it reports '{found}', and every \
                 graph's space needs embroider {expected}. Install a build of embroider {expected} \
                 (cargo build -p silk-onnx-serve), or point SILK_ONNX_SERVE at one."
            ),
            OnnxError::Start { exe, detail } => write!(f, "'{exe}' did not come up: {detail}"),
            OnnxError::Admin { call, status, detail } => match status {
                Some(status) => write!(f, "{call} answered {status}: {detail}"),
                None => write!(f, "{call} failed: {detail}"),
            },
            OnnxError::ShuttingDown => f.write_str("Silk is shutting down and starts no sidecar"),
        }
    }
}

impl std::error::Error for OnnxError {}

/// A model pinned on one host: everything a caller needs to call it, and the
/// pin it gives back.
///
/// `endpoint` is `http://127.0.0.1:<port>/views/<handle_id>/v1`, which is
/// exactly what okfgraph's lane B takes as `endpoint_url`: a graph pins the
/// vectors this host serves, not a second runtime.
///
/// Dropping it without [`release`](Self::release) still gives the pin back —
/// the release runs on the manager's runtime — so a caller that forgets, or a
/// prompt future that is dropped mid-call, cannot leak a view.
pub struct OnnxModelLease {
    /// `http://127.0.0.1:<port>`: the host, for the unscoped routes.
    pub base_url: String,
    /// `{base_url}/views/{handle_id}/v1`: the scoped routes, ready for lane B.
    pub endpoint: String,
    pub handle_id: String,
    pub model_id: String,
    pub kind: String,
    pub dim: usize,
    pub max_length: usize,
    pub precision: String,
    pub revision: String,
    /// The device the vectors land on: `cpu`, `cuda` or `dml`.
    pub device: String,
    /// The vector-space pin (`embroider/<model>@<rev>:<precision>:…:v1`).
    /// Empty for a kind that has no space (a reranker, a classifier).
    pub space: String,
    release: Option<Release>,
}

/// A converter lease: bobine's `/v1/convert` needs no `/admin/load`, so this
/// holds a host warm and nothing else.
///
/// The lease carries the HTTP client as well as the routes, because a caller
/// holding it is the caller that converts: [`convert`](Self::convert) and
/// [`list_models`](Self::list_models) are the two calls bobine's wire answers,
/// and neither needs a model loaded first.
pub struct OnnxConverterLease {
    /// `http://127.0.0.1:<port>`.
    pub base_url: String,
    /// `{base_url}/v1/convert`.
    pub convert_url: String,
    client: reqwest::Client,
    release: Option<Release>,
}

/// What `POST /v1/convert` is asked for.
///
/// The host's body, verbatim: `path` and `output_dir` are read and written on
/// the host's machine, and `settings` is bobine's `ConverterConfig` overrides —
/// it drops every key it does not serve, so a caller may pass the node's whole
/// settings map.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvertRequest {
    pub path: PathBuf,
    pub output_dir: PathBuf,
    /// bobine's settings, as the node's rows spell them.
    pub settings: Value,
}

impl ConvertRequest {
    /// One file into `output_dir`, with bobine's defaults.
    pub fn new(path: impl Into<PathBuf>, output_dir: impl Into<PathBuf>) -> Self {
        ConvertRequest { path: path.into(), output_dir: output_dir.into(), settings: json!({}) }
    }

    /// The settings over bobine's defaults.
    #[must_use]
    pub fn settings(mut self, settings: Value) -> Self {
        self.settings = settings;
        self
    }
}

/// What one conversion answered: the last NDJSON line, as the host writes it.
///
/// `md_path` is where the Markdown landed, `data_files` are the siblings bobine
/// writes for a workbook (one `.csv` per non-empty sheet, plus the workbook
/// dump), and `describe` is the host's own account of the device and precision
/// each pass landed on.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct ConvertResponse {
    #[serde(default)]
    pub md_path: PathBuf,
    #[serde(default)]
    pub image_dir: PathBuf,
    #[serde(default)]
    pub page_count: usize,
    #[serde(default)]
    pub image_count: usize,
    #[serde(default)]
    pub data_files: Vec<PathBuf>,
    #[serde(default)]
    pub describe: Value,
}

impl std::fmt::Debug for OnnxModelLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxModelLease")
            .field("model_id", &self.model_id)
            .field("handle_id", &self.handle_id)
            .field("device", &self.device)
            .field("endpoint", &self.endpoint)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for OnnxConverterLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxConverterLease")
            .field("base_url", &self.base_url)
            .field("convert_url", &self.convert_url)
            .finish_non_exhaustive()
    }
}

impl OnnxModelLease {
    /// Give the pin back: `POST /admin/unload`, then one lease less. The last
    /// lease arms the manager's idle timer.
    pub async fn release(mut self) {
        if let Some(release) = self.release.take() {
            release.unload().await;
        }
    }
}

impl OnnxConverterLease {
    /// One lease less; the last one arms the idle timer.
    pub async fn release(mut self) {
        if let Some(release) = self.release.take() {
            release.unload().await;
        }
    }

    /// Convert one document: `POST {convert_url}`, and the final NDJSON line.
    ///
    /// The answer is a stream — one `{page, total}` line per page as bobine
    /// works, then the result or an `{error, path}` — so it is read whole and
    /// its lines are told apart here. A progress line is not a result, an
    /// `error` line is the host's refusal in its own words, and the last line
    /// that is neither is the document.
    pub async fn convert(&self, req: &ConvertRequest) -> Result<ConvertResponse, OnnxError> {
        let call = format!("POST {}", self.convert_url);
        let answer =
            self.client.post(&self.convert_url).json(req).timeout(CONVERT_TIMEOUT).send().await.map_err(
                |err| OnnxError::Admin { call: call.clone(), status: None, detail: err.to_string() },
            )?;
        let status = answer.status();
        let body = answer.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(OnnxError::Admin {
                call,
                status: Some(status.as_u16()),
                detail: first_answer_line(&body),
            });
        }
        let mut converted: Option<ConvertResponse> = None;
        for line in body.lines().map(str::trim).filter(|line| !line.is_empty()) {
            let Ok(value) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            if let Some(error) = value.get("error").and_then(Value::as_str) {
                return Err(OnnxError::Admin {
                    call,
                    status: Some(status.as_u16()),
                    detail: error.to_string(),
                });
            }
            // `{page, total}` is progress, not an answer.
            if value.get("page").is_some() {
                continue;
            }
            match serde_json::from_value::<ConvertResponse>(value) {
                Ok(parsed) => converted = Some(parsed),
                Err(err) => {
                    return Err(OnnxError::Admin {
                        call,
                        status: Some(status.as_u16()),
                        detail: format!("the answer is not a conversion: {err}"),
                    })
                }
            }
        }
        converted.ok_or_else(|| OnnxError::Admin {
            call,
            status: Some(status.as_u16()),
            detail: format!("the answer carried no document: {}", first_answer_line(&body)),
        })
    }

    /// The models this host can serve: `GET {base_url}/v1/models`.
    ///
    /// What a *Check* button reports: `silk-onnx-serve` lists what it was
    /// started with and what a request has opened since, so an empty list means
    /// no model is cached or loaded — the answer a converter's Check needs,
    /// without asking the host to open one.
    pub async fn list_models(&self) -> Result<Vec<Value>, OnnxError> {
        let call = format!("GET {}/v1/models", self.base_url);
        let answer = self
            .client
            .get(format!("{}/v1/models", self.base_url))
            .timeout(HEALTH_TIMEOUT)
            .send()
            .await
            .map_err(|err| OnnxError::Admin { call: call.clone(), status: None, detail: err.to_string() })?;
        let status = answer.status();
        let body: Value = answer.json().await.unwrap_or(Value::Null);
        if !status.is_success() {
            return Err(OnnxError::Admin {
                call,
                status: Some(status.as_u16()),
                detail: error_detail(&body),
            });
        }
        Ok(body.get("data").and_then(Value::as_array).cloned().unwrap_or_default())
    }
}

impl Drop for OnnxModelLease {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            release.detached();
        }
    }
}

impl Drop for OnnxConverterLease {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            release.detached();
        }
    }
}

/// What a lease's end has to do. One per lease; taken by `release()` or, when
/// a lease is dropped instead, handed to a task.
struct Release {
    manager: OnnxSidecarManager,
    sidecar: Arc<Sidecar>,
    /// The pin to give back, `None` for a converter (it pinned nothing).
    handle_id: Option<String>,
}

impl Release {
    /// The work itself: unload the pin (if any), then count the lease away.
    async fn unload(self) {
        if let Some(handle_id) = self.handle_id.as_deref() {
            let _ = self
                .manager
                .admin(
                    &self.sidecar,
                    "/admin/unload",
                    json!({ "handle_id": handle_id }),
                    self.manager.inner.config.shutdown_timeout,
                )
                .await;
            // The host no longer serves it, so it can no longer be the lease a
            // vision slot aligns to.
            self.sidecar.pins.remove(handle_id);
        }
        self.manager.release_lease(&self.sidecar).await;
    }

    /// The [`Drop`] path: the caller went away, so the release does too — on
    /// the manager's runtime, where a leak would otherwise become a view that
    /// never unloads and a host that never idles out.
    fn detached(self) {
        if let Some(handle) = self.manager.handle() {
            handle.spawn(async move { self.unload().await });
        }
    }
}

/// The manager: cheap to clone, one per Silk process.
#[derive(Clone)]
pub struct OnnxSidecarManager {
    inner: Arc<Inner>,
}

struct Inner {
    /// How long a host with no lease stays up (`onnx_idle`).
    idle: Duration,
    config: OnnxConfig,
    client: reqwest::Client,
    /// The device the first `auto` host landed on. Set once, from `/health`.
    resolved_auto: OnceLock<OnnxDevice>,
    /// Serializes the cold `auto` resolution: one start decides the device for
    /// the life of the process, so two requests racing for it cannot both
    /// spawn a host — or file one under the device the other landed on.
    cold_auto: Mutex<()>,
    /// One slot per **resolved** device. Never `Auto`.
    slots: Mutex<BTreeMap<OnnxDevice, Arc<Slot>>>,
    /// The teardown's own flag, set once by [`OnnxSidecarManager::shutdown`].
    /// A `watch` and not an `AtomicBool` alone, because a caller waiting for a
    /// start has to be woken by it.
    closing: watch::Sender<bool>,
    /// The probed executable: discovery and `--version` happen once.
    exe: Mutex<Option<PathBuf>>,
    /// Where releases and idle timers run when nobody is inside this manager.
    handle: OnceLock<Handle>,
    /// Distinguishes the tokens of two hosts (see [`OnnxSidecarManager::token`]).
    tokens: AtomicU64,
}

impl std::fmt::Debug for OnnxSidecarManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxSidecarManager")
            .field("idle", &self.inner.idle)
            .field("resolved_auto", &self.inner.resolved_auto.get())
            .field("exe", &self.inner.config.exe)
            .finish_non_exhaustive()
    }
}

/// One device's sidecar slot: the process, whether a start or a stop is in
/// flight, and the counter that cancels a stale idle timer.
struct Slot {
    /// `Empty`, `Starting`, `Ready(sidecar)` or `Draining(sidecar)`. This lock
    /// is what makes a lease and a stop impossible to interleave wrongly — and
    /// it is never held across a start or a stop, which is what keeps a
    /// snapshot and the teardown from queueing behind one.
    state: Mutex<SlotState>,
    /// Bumped whenever the state a waiter is watching changes: a start that
    /// finished, a start that was given up, a drain that finished. Waiting on
    /// this instead of the lock is what makes a slot a queue and not a hotspot.
    changed: watch::Sender<u64>,
    /// Distinguishes two starts of one device, so a start that comes back
    /// after its slot was taken over does not adopt its own host into it.
    starts: AtomicU64,
    /// Bumped on every lease (acquire and release): an idle timer armed with
    /// an older generation is a no-op.
    generation: AtomicU64,
}

impl Slot {
    fn new() -> Slot {
        Slot {
            state: Mutex::new(SlotState::Empty),
            changed: watch::Sender::new(0),
            starts: AtomicU64::new(0),
            generation: AtomicU64::new(0),
        }
    }
}

enum SlotState {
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

/// One live `silk-onnx-serve`.
struct Sidecar {
    /// `http://127.0.0.1:<port>`, no trailing slash.
    base_url: String,
    pid: Option<u32>,
    /// The bearer token the admin routes require. Never logged, never in a
    /// status row.
    token: String,
    /// The device this sidecar is filed under (resolved, never `auto`).
    device: OnnxDevice,
    /// The `--device` word it was started with.
    requested: &'static str,
    engine_version: String,
    /// Leases this manager holds: one per model pin, one per converter.
    leases: AtomicUsize,
    /// The model pins this host serves, for the partner alignment a vision
    /// lease needs (`/admin/load`'s `partner_max_length`).
    pins: Pins,
    /// The host's own view count, refreshed from `/health`.
    views: AtomicUsize,
    /// The process, taken once by the stop sequence.
    process: Mutex<Option<Process>>,
}

impl Sidecar {
    fn status(&self, draining: bool) -> OnnxSidecarStatus {
        OnnxSidecarStatus {
            device: self.device.as_str().to_string(),
            requested: self.requested.to_string(),
            url: self.base_url.clone(),
            pid: self.pid,
            state: if draining { "draining" } else { "ready" }.to_string(),
            leases: self.leases.load(Ordering::SeqCst),
            engine_version: self.engine_version.clone(),
            views: self.views.load(Ordering::SeqCst),
        }
    }
}

/// What one `/admin/load` pinned on a host: enough for a later vision lease to
/// find the text lease its image vectors will be compared with.
#[derive(Clone, Debug)]
struct Pin {
    handle_id: String,
    model_id: String,
    /// The ceiling the caller named (`req.max_length`), `None` for the model's
    /// own — the distinction that keeps an unpinned host publishing exactly
    /// what it published before `partner_max_length` existed.
    pinned: Option<usize>,
    /// The ceiling the host resolved and reported (`OnnxModelLease::max_length`).
    max_length: usize,
}

/// The pins one host serves, in load order.
///
/// It hangs off the `Sidecar` and not the manager because it describes *that
/// host*: a lease on a CUDA host is no ceiling for a vision slot on a CPU one,
/// and when the process goes the pins go with it.
#[derive(Default)]
struct Pins(std::sync::Mutex<Vec<Pin>>);

impl Pins {
    /// Record *pin*, replacing any pin of the same handle: one host serves one
    /// view per handle.
    fn insert(&self, pin: Pin) {
        let mut pins = self.lock();
        pins.retain(|held| held.handle_id != pin.handle_id);
        pins.push(pin);
    }

    /// Give *handle_id* back.
    fn remove(&self, handle_id: &str) {
        self.lock().retain(|held| held.handle_id != handle_id);
    }

    /// The ceiling this host serves *model_id*'s fused text partner at, when it
    /// holds a lease on that partner with an explicit `max_length`.
    ///
    /// `None` for everything that is not a fused image model, and for a partner
    /// held at its registry ceiling: silence there is the answer the host
    /// itself gives (the partner's own space), so an unchanged identity stays
    /// unchanged.
    fn partner_max_length(&self, model_id: &str) -> Option<usize> {
        let partner = text_partner(model_id)?;
        // Load order decides when one host serves two ceilings of one partner:
        // the oldest pinned lease, and the same one on every call.
        self.lock()
            .iter()
            .find(|pin| pin.pinned.is_some() && pin.model_id == partner)
            .map(|pin| pin.max_length)
    }

    /// The pins themselves, for tests that assert what a host holds.
    #[cfg(test)]
    fn held(&self) -> Vec<Pin> {
        self.lock().clone()
    }

    /// A poisoned lock is still consistent: every mutation here is one step, so
    /// the list is kept rather than taken down with the process.
    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Pin>> {
        self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// The text model a fused image model's vectors land in, from okfgraph's
/// registry (OKF-2) — the same table the ONNX Loader and the Knowledge Graph
/// read, so the manager and the node agree on what a partner is.
fn text_partner(model_id: &str) -> Option<&'static str> {
    let model_id = model_id.trim();
    silk_okf::models::vision_models()
        .into_iter()
        .find(|model| model.id == model_id)
        .map(|model| model.text_partner)
        .filter(|partner| !partner.is_empty())
}

/// *req*, with a vision slot's partner ceiling filled in from the text lease
/// *sidecar* already pins.
///
/// A caller that names the ceiling keeps it: `/admin/load`'s field is the
/// caller's word about the space its graph pins. Everyone else gets the ceiling
/// of the text lease on the same host, so the image lane publishes exactly the
/// space its text vectors are in — the mismatch this alignment exists to end.
fn aligned_to_partner(sidecar: &Sidecar, mut req: OnnxModelRequest) -> OnnxModelRequest {
    if req.partner_max_length.is_none() {
        req.partner_max_length = sidecar.pins.partner_max_length(&req.model_id);
    }
    req
}

/// A spawned child and the guarantee that it cannot outlive Silk.
///
/// The guarantee is `silk_sandbox::process`'s (A5.4): the host is created
/// suspended, put in its job or process group, and only then resumed, so it
/// cannot fork its way out between the spawn and the assignment. Dropping the
/// handle kills the tree.
struct Process {
    child: Child,
    /// The child's stdin: the token line goes here, and the pipe then stays
    /// open for the child's whole life.
    ///
    /// Closing it is EOF, and EOF is how a host learns its parent is gone —
    /// the one answer that works the same on Windows, Linux and macOS.
    /// `PR_SET_PDEATHSIG` could not stand in: on Linux the signal fires when
    /// the OS *thread* that spawned the child exits, and tokio retires a
    /// worker or a blocking thread whenever it likes, which would have sent a
    /// healthy sidecar SIGTERM.
    stdin: Option<tokio::process::ChildStdin>,
}

/// The last [`TAIL_LINES`] of what a host printed, so a start that dies says
/// why.
#[derive(Clone, Default)]
struct Tail(Arc<std::sync::Mutex<Vec<String>>>);

impl Tail {
    /// Drain `stream` in the background: a piped stream nobody reads fills up
    /// and blocks the child, and a parent that closed it instead leaves the
    /// child writing into a broken pipe (SIGPIPE on Unix, `ERROR_BROKEN_PIPE`
    /// on Windows).
    fn drain<S>(stream: Option<S>) -> Tail
    where
        S: tokio::io::AsyncRead + Unpin + Send + 'static,
    {
        let tail = Tail::default();
        let Some(stream) = stream else { return tail };
        let sink = tail.clone();
        tokio::spawn(async move {
            let mut lines = tokio::io::BufReader::new(stream).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let mut kept = sink.0.lock().unwrap_or_else(|e| e.into_inner());
                kept.push(line);
                if kept.len() > TAIL_LINES {
                    kept.remove(0);
                }
            }
        });
        tail
    }

    fn text(&self) -> String {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).join("\n")
    }
}

/// How a slot's `Empty` state is filled.
enum Incoming {
    /// Start a host with this policy's `--device` word.
    Policy(OnnxDevicePolicy),
    /// A host already started (the first `auto`), to adopt when the slot is
    /// still free and to stop when somebody else got there first.
    Fresh(Arc<Sidecar>),
}

impl Incoming {
    /// The device this lease is for — and therefore the slot it goes in.
    ///
    /// A policy names one (`Auto` has been resolved by then); a host that just
    /// started *is* one. It is deliberately not a parameter of
    /// [`OnnxSidecarManager::lease_on`]: the device another request resolved
    /// is not the device a host landed on, and filing the second under the
    /// first is how a CPU host ended up in the CUDA slot.
    fn device(&self) -> Option<OnnxDevice> {
        match self {
            Incoming::Policy(policy) => policy.fixed(),
            Incoming::Fresh(sidecar) => Some(sidecar.device),
        }
    }
}

impl Default for OnnxSidecarManager {
    fn default() -> Self {
        OnnxSidecarManager::new(ONNX_IDLE)
    }
}

impl OnnxSidecarManager {
    /// A manager with `idle` and Silk's own discovery (§11.2).
    pub fn new(idle: Duration) -> OnnxSidecarManager {
        OnnxSidecarManager::with_config(idle, OnnxConfig::default())
    }

    /// A manager with the caller's own knobs (a test's exact binary).
    pub fn with_config(idle: Duration, config: OnnxConfig) -> OnnxSidecarManager {
        OnnxSidecarManager {
            inner: Arc::new(Inner {
                idle: config.idle.unwrap_or(idle),
                client: reqwest::Client::builder()
                    .connect_timeout(Duration::from_secs(5))
                    .build()
                    .unwrap_or_default(),
                resolved_auto: OnceLock::new(),
                cold_auto: Mutex::new(()),
                slots: Mutex::new(BTreeMap::new()),
                closing: watch::Sender::new(false),
                exe: Mutex::new(None),
                handle: OnceLock::new(),
                tokens: AtomicU64::new(0),
                config,
            }),
        }
    }

    /// The runtime releases (and idle timers) run on: the runtime's own, so a
    /// lease dropped outside async code still counts away.
    pub fn with_handle(self, handle: Handle) -> Self {
        let _ = self.inner.handle.set(handle);
        self
    }

    pub fn config(&self) -> &OnnxConfig {
        &self.inner.config
    }

    /// How long a host with no lease stays warm.
    pub fn idle(&self) -> Duration {
        self.inner.idle
    }

    /// The device the first `auto` host landed on, once one has started.
    pub fn resolved_auto(&self) -> Option<OnnxDevice> {
        self.inner.resolved_auto.get().copied()
    }

    /// Whether [`shutdown`](Self::shutdown) has begun. From then on this
    /// manager starts no host: a lease it is asked for is
    /// [`OnnxError::ShuttingDown`], and a start already in flight is cancelled
    /// and killed.
    pub fn is_closing(&self) -> bool {
        *self.inner.closing.borrow()
    }

    fn handle(&self) -> Option<Handle> {
        self.inner.handle.get().cloned().or_else(|| Handle::try_current().ok())
    }

    /// A model on the host for `req.device`: the pin and everything a caller
    /// needs to call it.
    pub async fn ensure_model(&self, req: OnnxModelRequest) -> Result<OnnxModelLease, OnnxError> {
        let sidecar = self.lease_sidecar(req.device).await?;
        let req = aligned_to_partner(&sidecar, req);
        match self.load(&sidecar, &req).await {
            Ok(answer) => {
                let handle_id = text(&answer, "handle_id");
                Ok(OnnxModelLease {
                    endpoint: format!("{}/views/{handle_id}/v1", sidecar.base_url),
                    base_url: sidecar.base_url.clone(),
                    handle_id: handle_id.clone(),
                    model_id: text(&answer, "model_id"),
                    kind: text(&answer, "kind"),
                    dim: number(&answer, "dim"),
                    max_length: number(&answer, "max_length"),
                    precision: text(&answer, "precision"),
                    revision: text(&answer, "revision"),
                    device: text(&answer, "device"),
                    space: text(&answer, "space"),
                    release: Some(Release { manager: self.clone(), sidecar, handle_id: Some(handle_id) }),
                })
            }
            Err(err) => {
                // This call holds a lease it will not use.
                self.release_lease(&sidecar).await;
                Err(err)
            }
        }
    }

    /// A host warm for bobine's `/v1/convert`. No `/admin/load`: the converter
    /// pool is the host's own.
    pub async fn ensure_converter(&self, device: OnnxDevicePolicy) -> Result<OnnxConverterLease, OnnxError> {
        let sidecar = self.lease_sidecar(device).await?;
        Ok(OnnxConverterLease {
            convert_url: format!("{}/v1/convert", sidecar.base_url),
            base_url: sidecar.base_url.clone(),
            client: self.inner.client.clone(),
            release: Some(Release { manager: self.clone(), sidecar, handle_id: None }),
        })
    }

    /// One row per live host, for `silk.runtime.status` (§17.3).
    pub async fn status(&self) -> Vec<OnnxSidecarStatus> {
        let slots: Vec<Arc<Slot>> = self.inner.slots.lock().await.values().cloned().collect();
        let mut out = Vec::new();
        for slot in slots {
            let (sidecar, draining) = {
                let state = slot.state.lock().await;
                match &*state {
                    // A host that has not announced itself yet has no row: a
                    // snapshot reports what is up, not what is coming up.
                    SlotState::Empty | SlotState::Starting(_) => continue,
                    SlotState::Ready(sidecar) => (sidecar.clone(), false),
                    SlotState::Draining(sidecar) => (sidecar.clone(), true),
                }
            };
            // A snapshot refreshes the host's own numbers; a host that does not
            // answer keeps its last ones, and never holds the caller longer
            // than `HEALTH_TIMEOUT`.
            if !draining {
                if let Ok(health) = self.health(&sidecar.base_url).await {
                    if let Some(views) = health.get("views").and_then(Value::as_array) {
                        sidecar.views.store(views.len(), Ordering::SeqCst);
                    }
                }
            }
            out.push(sidecar.status(draining));
        }
        out.sort_by(|left, right| left.device.cmp(&right.device));
        out
    }

    /// Every host stopped, bounded by `bound`: the number that went.
    ///
    /// The closing flag goes up first, so a lease asked for during or after
    /// this call starts nothing (§4.1 step 4 is the last word on sidecars).
    /// One wedged host does not hold another's stop: the drains run together,
    /// each bounded by its own stop budget, and the whole by `bound`. What the
    /// bound cut anyway is killed outright — a process left in a `Draining`
    /// slot would outlive the Silk that owns it.
    pub async fn shutdown(&self, bound: Duration) -> usize {
        self.inner.closing.send_replace(true);
        let devices: Vec<OnnxDevice> = self.inner.slots.lock().await.keys().copied().collect();
        if devices.is_empty() {
            return 0;
        }
        let drains = async {
            let mut set = tokio::task::JoinSet::new();
            for device in devices {
                let manager = self.clone();
                set.spawn(async move { manager.drain(device, None).await });
            }
            let mut stopped = 0;
            while let Some(joined) = set.join_next().await {
                if joined.unwrap_or(false) {
                    stopped += 1;
                }
            }
            stopped
        };
        let stopped = tokio::time::timeout(bound, drains).await.unwrap_or(0);
        stopped + self.kill_all().await
    }

    /// The fallback §4.1's bound owes the machine: kill every process still in
    /// a slot, and clear the slot it sat in.
    ///
    /// A drain cut by the bound leaves its process behind in `Draining`, and a
    /// `Starting` slot whose task was dropped leaves one in flight; neither
    /// can be reached by the polite path any more, so this one does not
    /// announce and does not wait.
    async fn kill_all(&self) -> usize {
        let slots: Vec<Arc<Slot>> = self.inner.slots.lock().await.values().cloned().collect();
        let mut killed = 0;
        for slot in slots {
            let sidecar = {
                let mut state = slot.state.lock().await;
                let sidecar = match &*state {
                    SlotState::Empty => continue,
                    // Nothing to kill yet: the start's own task owns the child,
                    // and `closing` is what stops it.
                    SlotState::Starting(_) => None,
                    SlotState::Ready(current) | SlotState::Draining(current) => Some(current.clone()),
                };
                *state = SlotState::Empty;
                sidecar
            };
            slot.changed.send_modify(|generation| *generation += 1);
            let Some(sidecar) = sidecar else { continue };
            let Some(mut process) = sidecar.process.lock().await.take() else { continue };
            process.child.kill_and_wait().await;
            killed += 1;
        }
        killed
    }

    // -- the slot protocol -------------------------------------------------

    async fn slot(&self, device: OnnxDevice) -> Arc<Slot> {
        let mut slots = self.inner.slots.lock().await;
        slots.entry(device).or_insert_with(|| Arc::new(Slot::new())).clone()
    }

    async fn find_slot(&self, device: OnnxDevice) -> Option<Arc<Slot>> {
        self.inner.slots.lock().await.get(&device).cloned()
    }

    /// The host `incoming` names, with one more lease on it: started when none
    /// is up, waited for when a start or a stop is in flight.
    ///
    /// `incoming` is a policy to start, or what a caller already started (the
    /// first `auto`): the second is adopted when the slot is free and stopped
    /// when somebody else got there first, so at most one sidecar per resolved
    /// device stays up. The slot is [`Incoming::device`]'s, never a device the
    /// caller names separately.
    ///
    /// The start is *claimed* under the slot lock and runs outside it: one
    /// process per device stays true (a second caller finds `Starting` and
    /// waits) without a caller's start blocking a status snapshot, a stop, or
    /// the teardown's own drain for as long as a host takes to come up.
    async fn lease_on(&self, incoming: Incoming) -> Result<Arc<Sidecar>, OnnxError> {
        let mut incoming = Some(incoming);
        if self.is_closing() {
            return Err(self.closing(incoming.take()).await);
        }
        let Some(device) = incoming.as_ref().and_then(Incoming::device) else {
            // `auto` is resolved by a start, and a start resolves it before it
            // leases: reaching here would mean a lease with no device at all.
            return Err(OnnxError::Start {
                exe: "<none>".to_string(),
                detail: "`--device auto` is resolved by a start, not by a lease".to_string(),
            });
        };
        let slot = self.slot(device).await;
        loop {
            let mut changed = slot.changed.subscribe();
            let mut state = slot.state.lock().await;
            match &*state {
                SlotState::Ready(sidecar) => {
                    let sidecar = sidecar.clone();
                    // `Ready` is a claim about a process, and the process can
                    // have died: a crashed host is replaced here, not handed
                    // out again until its idle timer fires.
                    if self.has_exited(&sidecar).await {
                        *state = SlotState::Empty;
                        slot.generation.fetch_add(1, Ordering::SeqCst);
                        drop(state);
                        slot.changed.send_modify(|generation| *generation += 1);
                        continue;
                    }
                    sidecar.leases.fetch_add(1, Ordering::SeqCst);
                    // Any armed idle timer is stale from here on.
                    slot.generation.fetch_add(1, Ordering::SeqCst);
                    drop(state);
                    if let Some(Incoming::Fresh(duplicate)) = incoming.take() {
                        self.stop(&duplicate).await;
                    }
                    return Ok(sidecar);
                }
                SlotState::Starting(ticket) => {
                    let ticket = *ticket;
                    drop(state);
                    // A start is at most two bounds (its announcement, then
                    // `/health`), so a waiter that outlives both is looking at
                    // one whose caller is gone: it takes the slot over rather
                    // than waiting for ever.
                    let bound = self.inner.config.start_timeout * 2 + KILL_RESERVE;
                    match tokio::time::timeout(bound, self.changed_or_closing(&mut changed)).await {
                        Ok(Ok(())) => {}
                        Ok(Err(err)) => return Err(err),
                        Err(_) => self.settle(&slot, ticket).await,
                    }
                }
                SlotState::Draining(draining) => {
                    let draining = draining.clone();
                    drop(state);
                    // The drain bumps `changed` after it clears the slot, and a
                    // `watch` keeps the change, so this cannot miss it. Every
                    // drain is bounded by the stop budget, so a waiter that
                    // outlives twice that is looking at a drain whose task was
                    // cut (an aborted shutdown step) — and a slot that stayed
                    // `Draining` forever would hang every later request, so
                    // this caller takes it over.
                    let bound = self.inner.config.shutdown_timeout * 2;
                    match tokio::time::timeout(bound, self.changed_or_closing(&mut changed)).await {
                        Ok(Ok(())) => {}
                        Ok(Err(err)) => return Err(err),
                        Err(_) => self.abandon(&slot, &draining).await,
                    }
                }
                SlotState::Empty => {
                    if self.is_closing() {
                        drop(state);
                        return Err(self.closing(incoming.take()).await);
                    }
                    let ticket = slot.starts.fetch_add(1, Ordering::SeqCst) + 1;
                    *state = SlotState::Starting(ticket);
                    drop(state);
                    let started = match incoming.take() {
                        Some(Incoming::Policy(policy)) => self.start(policy).await,
                        Some(Incoming::Fresh(sidecar)) => Ok(sidecar),
                        // A lease takes its start once, in a branch that
                        // returns, so this cannot happen — but guessing
                        // `auto` here could file a second host under the
                        // wrong device, which is worse than an error.
                        None => Err(OnnxError::Start {
                            exe: "<none>".to_string(),
                            detail: "no host and no policy to start one".to_string(),
                        }),
                    };
                    let sidecar = match started {
                        Ok(sidecar) if !self.is_closing() => sidecar,
                        // The teardown began while this host was coming up.
                        Ok(sidecar) => {
                            self.stop(&sidecar).await;
                            self.settle(&slot, ticket).await;
                            return Err(OnnxError::ShuttingDown);
                        }
                        Err(err) => {
                            self.settle(&slot, ticket).await;
                            return Err(err);
                        }
                    };
                    let mut state = slot.state.lock().await;
                    if !matches!(&*state, SlotState::Starting(current) if *current == ticket) {
                        // The slot was taken over while this start ran (a
                        // waiter gave up on it, or the teardown cleared it):
                        // the host belongs to nobody now, so it goes.
                        drop(state);
                        self.stop(&sidecar).await;
                        continue;
                    }
                    sidecar.leases.store(1, Ordering::SeqCst);
                    slot.generation.fetch_add(1, Ordering::SeqCst);
                    *state = SlotState::Ready(sidecar.clone());
                    drop(state);
                    slot.changed.send_modify(|generation| *generation += 1);
                    return Ok(sidecar);
                }
            }
        }
    }

    /// Wait for a slot's next change, and give up when the manager starts
    /// closing: a lease that arrived during a start must not sit out the
    /// teardown it was asked in.
    async fn changed_or_closing(&self, changed: &mut watch::Receiver<u64>) -> Result<(), OnnxError> {
        tokio::select! {
            _ = self.closing_signal() => Err(OnnxError::ShuttingDown),
            _ = changed.changed() => Ok(()),
        }
    }

    /// The future a wait selects on: it completes once the teardown has begun.
    /// `()` and not the flag, so a waiter never holds the watch's lock across
    /// a wait of its own.
    async fn closing_signal(&self) {
        let mut closing = self.inner.closing.subscribe();
        let _ = closing.wait_for(|down| *down).await;
    }

    /// A refusal for a closing manager: a host the caller already started is
    /// stopped rather than left running behind a lease nobody will get.
    async fn closing(&self, incoming: Option<Incoming>) -> OnnxError {
        if let Some(Incoming::Fresh(sidecar)) = incoming {
            self.stop(&sidecar).await;
        }
        OnnxError::ShuttingDown
    }

    /// Clear a `Starting` slot whose start never came back, so the next request
    /// starts a host instead of waiting on a task that no longer exists.
    async fn settle(&self, slot: &Arc<Slot>, ticket: u64) {
        let mut state = slot.state.lock().await;
        let still = matches!(&*state, SlotState::Starting(current) if *current == ticket);
        if still {
            *state = SlotState::Empty;
        }
        drop(state);
        if still {
            slot.changed.send_modify(|generation| *generation += 1);
        }
    }

    /// Whether the process behind a `Ready` host is gone. `try_wait` reaps it,
    /// so a crash leaves no zombie behind, and a host a stop already took the
    /// process out of counts as gone too.
    async fn has_exited(&self, sidecar: &Sidecar) -> bool {
        let mut process = sidecar.process.lock().await;
        match process.as_mut() {
            Some(process) => matches!(process.child.try_wait(), Ok(Some(_))),
            None => true,
        }
    }

    /// One lease on the host `policy` resolves to.
    async fn lease_sidecar(&self, policy: OnnxDevicePolicy) -> Result<Arc<Sidecar>, OnnxError> {
        if self.is_closing() {
            return Err(OnnxError::ShuttingDown);
        }
        // A device already known needs no host to tell us again.
        if let Some(device) = policy.fixed().or_else(|| self.resolved_auto()) {
            return self.lease_on(Incoming::Policy(device.into())).await;
        }
        // The first `auto` of this process: the host decides, `/health` says
        // which device it landed on, and that device is the key from now on.
        // The lock is what makes it the *first* `auto` and not two of them: a
        // second request waits here and then shares the device the first one
        // resolved, instead of starting a host of its own — and, if the two
        // had resolved differently, filing one under the other's device.
        let _cold = self.inner.cold_auto.lock().await;
        if let Some(device) = self.resolved_auto() {
            return self.lease_on(Incoming::Policy(device.into())).await;
        }
        let fresh = self.start(OnnxDevicePolicy::Auto).await?;
        let _ = self.inner.resolved_auto.set(fresh.device);
        // Filed under the device it landed on, which the lock just made the
        // manager's own answer: the two cannot disagree any more.
        self.lease_on(Incoming::Fresh(fresh)).await
    }

    /// Count one lease away; the last one arms the idle timer.
    async fn release_lease(&self, sidecar: &Arc<Sidecar>) {
        let previous = sidecar.leases.fetch_sub(1, Ordering::SeqCst);
        if previous > 1 {
            return;
        }
        let Some(slot) = self.find_slot(sidecar.device).await else { return };
        self.arm_idle(sidecar.device, &slot);
    }

    /// Arm the idle timer for `device`: when it fires, with no lease and
    /// nobody having asked since it was armed, the host goes.
    fn arm_idle(&self, device: OnnxDevice, slot: &Arc<Slot>) {
        if self.inner.idle.is_zero() {
            // `onnx_idle = 0` keeps a warm host warm until the shutdown: an
            // idle timer is a choice, and this is the one that says "never".
            return;
        }
        let generation = slot.generation.fetch_add(1, Ordering::SeqCst) + 1;
        let Some(handle) = self.handle() else { return };
        let manager = self.clone();
        let slot = slot.clone();
        let idle = self.inner.idle;
        handle.spawn(async move {
            tokio::time::sleep(idle).await;
            if slot.generation.load(Ordering::SeqCst) != generation {
                return;
            }
            manager.drain(device, Some(generation)).await;
        });
    }

    /// `Ready -> Draining -> stop -> Empty` for `device`.
    ///
    /// `only_if` is the idle timer's generation: with it, the host goes only
    /// when nobody has asked since the timer was armed *and* no lease is held,
    /// both read under the same lock the lease path counts under.
    async fn drain(&self, device: OnnxDevice, only_if: Option<u64>) -> bool {
        let Some(slot) = self.find_slot(device).await else { return false };
        let sidecar = {
            let mut state = slot.state.lock().await;
            match &*state {
                SlotState::Ready(sidecar) => {
                    if let Some(generation) = only_if {
                        if sidecar.leases.load(Ordering::SeqCst) > 0
                            || slot.generation.load(Ordering::SeqCst) != generation
                        {
                            return false;
                        }
                    }
                    let sidecar = sidecar.clone();
                    *state = SlotState::Draining(sidecar.clone());
                    Some(sidecar)
                }
                _ => None,
            }
        };
        let Some(sidecar) = sidecar else { return false };
        self.stop(&sidecar).await;
        // Only this drain's own entry is cleared: a waiter that outlived the
        // bound may have taken the slot over and started a fresh host, and
        // wiping that would kill a lease's host from behind.
        let mut state = slot.state.lock().await;
        let still = matches!(&*state, SlotState::Draining(current) if Arc::ptr_eq(current, &sidecar));
        if still {
            *state = SlotState::Empty;
        }
        drop(state);
        if still {
            // Everyone who found `Draining` starts fresh from here.
            slot.changed.send_modify(|generation| *generation += 1);
        }
        true
    }

    /// Clear a `Draining` slot whose drain never came back, so the next
    /// request starts a fresh host instead of waiting on a task that no longer
    /// exists. The process is dropped with the entry, and `kill_on_drop` is
    /// what a stop that was interrupted owes the machine.
    async fn abandon(&self, slot: &Arc<Slot>, draining: &Arc<Sidecar>) {
        let mut state = slot.state.lock().await;
        let still = matches!(&*state, SlotState::Draining(current) if Arc::ptr_eq(current, draining));
        if still {
            *state = SlotState::Empty;
        }
        drop(state);
        if still {
            slot.changed.send_modify(|generation| *generation += 1);
        }
    }

    /// The teardown sequence: announce, wait, then enforce — inside one budget
    /// (§4.1's sidecar step).
    ///
    /// The budget is `shutdown_timeout` **in total**, not per step: the
    /// courtesy call gets about a second of it, and [`KILL_RESERVE`] is held
    /// back so the kill and the reap always happen inside the bound. A host
    /// that ignores `/admin/shutdown` is therefore killed, not abandoned
    /// half-stopped with its process still in a `Draining` slot.
    async fn stop(&self, sidecar: &Arc<Sidecar>) {
        // The process is taken first, so two stops cannot both wait on one
        // child and a second one finds nothing to do.
        let Some(mut process) = sidecar.process.lock().await.take() else { return };
        let budget = self.inner.config.shutdown_timeout;
        let deadline = Instant::now() + budget.saturating_sub(KILL_RESERVE);
        let courtesy = ADMIN_SHUTDOWN.min(budget / 2);
        let _ = self.admin(sidecar, "/admin/shutdown", json!({}), courtesy).await;
        // Closing the child's stdin is EOF, which every host reads as "the
        // parent is gone": the portable half of the stop, and the one that
        // reaches a host the courtesy route no longer answers from.
        drop(process.stdin.take());
        let left = deadline.saturating_duration_since(Instant::now());
        let waited = tokio::time::timeout(left, process.child.wait()).await;
        let exited = matches!(waited, Ok(Ok(_)));
        if !exited {
            // The host did not go on its own: the job (or the process group)
            // takes it, and the child is reaped so no zombie is left.
            process.child.kill_and_wait().await;
        }
    }

    // -- starting a host ---------------------------------------------------

    /// Start a host with `policy`'s `--device` word, and wait for it to
    /// announce itself and answer `/health`.
    async fn start(&self, policy: OnnxDevicePolicy) -> Result<Arc<Sidecar>, OnnxError> {
        let exe = self.executable().await?;
        let token = self.token();
        let cache = self.inner.config.cache_dir.clone();
        let launch = exe.clone();
        let build = move || {
            let mut command = tokio::process::Command::new(&launch);
            command.arg("--listen").arg("127.0.0.1:0");
            // The manager owns the idle timer: a host that unloaded a view or
            // exited on its own would take a lease's pin with it.
            command.arg("--idle").arg("0");
            command.arg("--device").arg(policy.as_str());
            if let Some(cache) = &cache {
                command.arg("--cache-dir").arg(cache);
            }
            // The token arrives on stdin, never on a command line every
            // process can read.
            command.arg("--token-stdin");
            command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
            if let Some(parent) = launch.parent() {
                command.current_dir(parent);
            }
            command.kill_on_drop(true);
            process::no_console(&mut command);
            command
        };
        let exe_name = exe.display().to_string();
        // A managed local sidecar: if this platform cannot guard it, say so
        // once and keep serving vectors (`SpawnPolicy::LogAndContinue`) rather
        // than refuse to start the model (A5.4).
        let mut child =
            process::spawn(SpawnPolicy::LogAndContinue, build, "silk-onnx-serve").map_err(|err| {
                OnnxError::Start { exe: exe_name.clone(), detail: format!("cannot run it: {err}") }
            })?;
        let pid = child.id();
        let tail = Tail::drain(child.take_stderr());
        // The token first, and the pipe *stays open*: the host reads one line
        // and then watches the rest of stdin, where EOF is this process
        // closing — or dying (H2).
        let mut stdin = child.take_stdin();
        if let Some(stdin) = stdin.as_mut() {
            let _ = stdin.write_all(format!("{token}\n").as_bytes()).await;
            let _ = stdin.flush().await;
        }
        let mut process = Process { child, stdin };
        let bound = self.inner.config.start_timeout;
        let announcement = tokio::select! {
            biased;
            // A start the teardown interrupted is not a start: the host it
            // spawned goes with the answer, so no sidecar is born after §4.1
            // step 4 has finished.
            _ = self.closing_signal() => {
                return Err(self.failed_as(OnnxError::ShuttingDown, process).await)
            }
            announcement = tokio::time::timeout(bound, read_announcement(process.child.take_stdout())) => {
                match announcement {
                    Ok(Ok((line, _printed))) => line,
                    Ok(Err(err)) => {
                        let detail = format!("{err}; stderr: {}", tail.text());
                        return Err(self.failed(exe_name, detail, process).await);
                    }
                    Err(_) => {
                        let detail = format!(
                            "it printed no {{url, pid}} line within {} ms; stderr: {}",
                            bound.as_millis(),
                            tail.text()
                        );
                        return Err(self.failed(exe_name, detail, process).await);
                    }
                }
            }
        };
        let announcement: Value = match serde_json::from_str(announcement.trim()) {
            Ok(value) => value,
            Err(err) => {
                let detail =
                    format!("its first stdout line is not the {{url, pid}} object ({err}): {announcement}");
                return Err(self.failed(exe_name, detail, process).await);
            }
        };
        let Some(base_url) =
            announcement.get("url").and_then(Value::as_str).map(|url| url.trim_end_matches('/').to_string())
        else {
            let detail = format!("it announced no url: {announcement}");
            return Err(self.failed(exe_name, detail, process).await);
        };
        let health = match self.wait_health(&mut process.child, &base_url).await {
            Ok(health) => health,
            Err(detail) => {
                let detail = format!("{detail}; stderr: {}", tail.text());
                return Err(if self.is_closing() {
                    self.failed_as(OnnxError::ShuttingDown, process).await
                } else {
                    self.failed(exe_name, detail, process).await
                });
            }
        };
        // The post-spawn half of the pin: the process must be the embroider the
        // binary claimed at `--version`.
        let engine_version = health.get("engine_version").and_then(Value::as_str).unwrap_or_default();
        if engine_version != EXPECTED_EMBROIDER_VERSION {
            let detail = format!(
                "its /health reports engine_version '{}', and every graph's space needs \
                 embroider {EXPECTED_EMBROIDER_VERSION}",
                if engine_version.is_empty() { "<missing>" } else { engine_version }
            );
            return Err(self.failed(exe_name, detail, process).await);
        }
        let health_device = health.get("device").and_then(Value::as_str).unwrap_or_default();
        // A `/health` whose `device` is not a word this manager knows is not a
        // CPU host: guessing `cpu` would file a host whose device nothing
        // checked under a key every graph then trusts.
        let Some(resolved) = OnnxDevice::parse(health_device) else {
            let detail = format!(
                "its /health resolves the unknown device '{}' (one of cpu, cuda, dml)",
                if health_device.is_empty() { "<missing>" } else { health_device }
            );
            return Err(self.failed(exe_name, detail, process).await);
        };
        if policy.fixed().is_some_and(|asked| asked != resolved) {
            // An explicit request asked for a device the host did not land on
            // (no CUDA on this machine, no DirectML provider): a host that
            // answers `cpu` for `cuda` would file its vectors under the wrong
            // key, so it is refused with the reason.
            let detail = format!(
                "it was asked for --device {} and /health resolved '{}'",
                policy.as_str(),
                if health_device.is_empty() { "<missing>" } else { health_device }
            );
            return Err(self.failed(exe_name, detail, process).await);
        }
        let views = health.get("views").and_then(Value::as_array).map_or(0, Vec::len);
        Ok(Arc::new(Sidecar {
            base_url,
            pid: announcement.get("pid").and_then(Value::as_u64).map(|pid| pid as u32).or(pid),
            token,
            device: policy.fixed().unwrap_or(resolved),
            requested: policy.as_str(),
            engine_version: engine_version.to_string(),
            leases: AtomicUsize::new(0),
            pins: Pins::default(),
            views: AtomicUsize::new(views),
            process: Mutex::new(Some(process)),
        }))
    }

    /// Report a start that failed, and make sure the process is gone: a
    /// half-started host holds a port and a session nobody can reach.
    async fn failed(&self, exe: String, detail: String, process: Process) -> OnnxError {
        self.failed_as(OnnxError::Start { exe, detail }, process).await
    }

    /// [`failed`](Self::failed) for an answer that is not a start failure — a
    /// shutdown that cancelled the start still owes the machine its process
    /// back.
    async fn failed_as(&self, err: OnnxError, process: Process) -> OnnxError {
        let Process { mut child, .. } = process;
        child.kill_and_wait().await;
        err
    }

    /// The host's `/health`, retried until `start_timeout`: the announcement
    /// line is printed after the bind, so the router answers a moment later.
    ///
    /// It gives up early on the two things that are not a slow host: a process
    /// that is already gone (a crash deserves a reason now, not the whole
    /// `START_TIMEOUT` later) and a manager that is closing.
    async fn wait_health(&self, child: &mut Child, base_url: &str) -> Result<Value, String> {
        let deadline = Instant::now() + self.inner.config.start_timeout;
        let mut closing = self.inner.closing.subscribe();
        loop {
            // A host that died on its way up never answers `/health`, so
            // waiting for the bound would turn a crash into a minute of
            // silence. `try_wait` reaps it too.
            if let Ok(Some(status)) = child.try_wait() {
                return Err(format!("it exited ({status}) before answering /health"));
            }
            let stopping = *closing.borrow_and_update();
            if stopping {
                return Err("the manager began shutting down".to_string());
            }
            match self.health(base_url).await {
                Ok(health) => return Ok(health),
                Err(err) => {
                    if Instant::now() >= deadline {
                        return Err(err.to_string());
                    }
                    tokio::time::sleep(POLL).await;
                }
            }
        }
    }

    /// One `/health` call, bounded: it never opens a model, so it answers at
    /// once or not at all.
    async fn health(&self, base_url: &str) -> Result<Value, OnnxError> {
        let answer = self
            .inner
            .client
            .get(format!("{base_url}/health"))
            .timeout(HEALTH_TIMEOUT)
            .send()
            .await
            .map_err(|err| OnnxError::Admin {
                call: format!("GET {base_url}/health"),
                status: None,
                detail: err.to_string(),
            })?;
        let status = answer.status();
        let body: Value = answer.json().await.unwrap_or(Value::Null);
        if !status.is_success() {
            return Err(OnnxError::Admin {
                call: format!("GET {base_url}/health"),
                status: Some(status.as_u16()),
                detail: error_detail(&body),
            });
        }
        Ok(body)
    }

    /// One admin call: `POST {base_url}{route}` with the host's token.
    async fn admin(
        &self,
        sidecar: &Sidecar,
        route: &str,
        body: Value,
        timeout: Duration,
    ) -> Result<Value, OnnxError> {
        let call = format!("POST {}{route}", sidecar.base_url);
        let answer = self
            .inner
            .client
            .post(format!("{}{route}", sidecar.base_url))
            .bearer_auth(&sidecar.token)
            .json(&body)
            .timeout(timeout)
            .send()
            .await
            .map_err(|err| OnnxError::Admin { call: call.clone(), status: None, detail: err.to_string() })?;
        let status = answer.status();
        let value: Value = answer.json().await.unwrap_or(Value::Null);
        if !status.is_success() {
            return Err(OnnxError::Admin {
                call,
                status: Some(status.as_u16()),
                detail: error_detail(&value),
            });
        }
        Ok(value)
    }

    /// `POST /admin/load`: pin one model (or one width) on the host and answer
    /// its handle.
    ///
    /// The pin is recorded with what it asked for, because the next vision
    /// lease on this host may have to align to it (`Pin`).
    async fn load(&self, sidecar: &Sidecar, req: &OnnxModelRequest) -> Result<Value, OnnxError> {
        let mut body = json!({ "model_id": req.model_id });
        let fields = [
            ("revision", req.revision.as_ref().map(|value| json!(value))),
            ("precision", req.precision.as_ref().map(|value| json!(value))),
            ("dim", req.dim.map(|value| json!(value))),
            ("max_length", req.max_length.map(|value| json!(value))),
            // A vision slot's text-partner ceiling: the `max_length` of the text
            // lease its image vectors are compared with, which the host
            // publishes as `text_partner_space`. Absent for a caller that names
            // none, which leaves the body exactly as it was.
            ("partner_max_length", req.partner_max_length.map(|value| json!(value))),
        ];
        for (key, value) in fields {
            if let Some(value) = value {
                body[key] = value;
            }
        }
        let answer = self.admin(sidecar, "/admin/load", body, self.inner.config.load_timeout).await?;
        let handle_id = text(&answer, "handle_id");
        if handle_id.is_empty() {
            return Err(OnnxError::Admin {
                call: format!("POST {}/admin/load", sidecar.base_url),
                status: None,
                detail: format!("the answer carries no handle_id: {answer}"),
            });
        }
        sidecar.pins.insert(Pin {
            handle_id,
            model_id: req.model_id.clone(),
            pinned: req.max_length,
            max_length: number(&answer, "max_length"),
        });
        Ok(answer)
    }

    // -- the executable ----------------------------------------------------

    /// The pinned executable: discovered once, and probed once.
    async fn executable(&self) -> Result<PathBuf, OnnxError> {
        let mut cached = self.inner.exe.lock().await;
        if let Some(exe) = cached.as_ref() {
            return Ok(exe.clone());
        }
        let exe = self.discover()?;
        self.probe(&exe).await?;
        *cached = Some(exe.clone());
        Ok(exe)
    }

    /// Where `silk-onnx-serve[.exe]` is, in §11.2's order.
    ///
    /// 1. the configured binary (a test's), else `SILK_ONNX_SERVE` — a
    ///    variable that points at nothing is an error, never a silent
    ///    fall-through;
    /// 2. beside this executable: `<exe_dir>/`, `<exe_dir>/sidecars/`, and
    ///    for `cargo test` (`<exe_dir>` is `deps`) `<exe_dir>/../`;
    /// 3. `<root>/bin/` (`~/.weave/silk/bin/`);
    /// 4. `PATH`.
    pub fn discover(&self) -> Result<PathBuf, OnnxError> {
        let name = if cfg!(windows) { format!("{BINARY_NAME}.exe") } else { BINARY_NAME.to_string() };
        let name = name.as_str();
        let mut tried: Vec<PathBuf> = Vec::new();
        if let Some(exe) = &self.inner.config.exe {
            if exe.is_file() {
                return Ok(exe.clone());
            }
            return Err(OnnxError::NotFound {
                detail: format!("the configured silk-onnx-serve '{}' does not exist", exe.display()),
                tried: vec![exe.display().to_string()],
            });
        }
        if let Some(raw) = std::env::var_os("SILK_ONNX_SERVE") {
            let raw = PathBuf::from(raw);
            if !raw.as_os_str().is_empty() {
                if raw.is_file() {
                    return Ok(raw);
                }
                return Err(OnnxError::NotFound {
                    detail: format!("SILK_ONNX_SERVE points at '{}', which is not a file", raw.display()),
                    tried: vec![raw.display().to_string()],
                });
            }
        }
        if let Ok(current) = std::env::current_exe() {
            if let Some(dir) = current.parent() {
                let mut siblings = vec![dir.join(name), dir.join("sidecars").join(name)];
                if dir.file_name().is_some_and(|last| last == "deps") {
                    if let Some(build) = dir.parent() {
                        siblings.push(build.join(name));
                    }
                }
                for candidate in siblings {
                    if candidate.is_file() {
                        return Ok(candidate);
                    }
                    tried.push(candidate);
                }
            }
        }
        let installed = self.inner.config.root.join("bin").join(name);
        if installed.is_file() {
            return Ok(installed);
        }
        tried.push(installed);
        if let Some(path) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&path) {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
        tried.push(PathBuf::from("<every directory on PATH>"));
        Err(OnnxError::NotFound {
            detail: format!(
                "Silk cannot find {name}. Build it (cargo build -p silk-onnx-serve), copy it \
                 beside silk, or set SILK_ONNX_SERVE"
            ),
            tried: tried.iter().map(|path| path.display().to_string()).collect(),
        })
    }

    /// `<bin> --version` must name the embroider this Silk pins: a host built
    /// against another one serves other vectors.
    async fn probe(&self, exe: &Path) -> Result<(), OnnxError> {
        let build = || {
            let mut command = tokio::process::Command::new(exe);
            command.arg("--version");
            command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
            command.kill_on_drop(true);
            process::no_console(&mut command);
            command
        };
        let child = process::spawn(SpawnPolicy::LogAndContinue, build, "silk-onnx-serve").map_err(|err| {
            OnnxError::Start {
                exe: exe.display().to_string(),
                detail: format!("cannot run it (--version): {err}"),
            }
        })?;
        let probed = tokio::time::timeout(
            self.inner.config.probe_timeout,
            child.wait_with_output(process::OUTPUT_CAP),
        )
        .await;
        let output = match probed {
            Ok(Ok(output)) => output,
            Ok(Err(err)) => {
                return Err(OnnxError::Start {
                    exe: exe.display().to_string(),
                    detail: format!("cannot read its --version answer: {err}"),
                })
            }
            Err(_) => {
                return Err(OnnxError::Start {
                    exe: exe.display().to_string(),
                    detail: format!(
                        "--version did not answer within {} ms",
                        self.inner.config.probe_timeout.as_millis()
                    ),
                })
            }
        };
        let text = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        // A `--version` that failed did not answer: a binary that prints the
        // right build and then exits non-zero is not a binary to run.
        if !output.status.success() {
            return Err(OnnxError::Start {
                exe: exe.display().to_string(),
                detail: format!("`--version` failed ({}): {}", output.status, first_line(&text)),
            });
        }
        match embroider_version(&text) {
            Some(found) if found == EXPECTED_EMBROIDER_VERSION => Ok(()),
            found => Err(OnnxError::VersionMismatch {
                exe: exe.display().to_string(),
                expected: EXPECTED_EMBROIDER_VERSION.to_string(),
                found: found.map_or_else(|| first_line(&text), str::to_string),
            }),
        }
    }

    /// A fresh 64-hex-character bearer token for one host. Never logged and
    /// never in a status row: it guards `/admin/*`, the only way to make a
    /// sidecar load, unload or stop.
    fn token(&self) -> String {
        let counter = self.inner.tokens.fetch_add(1, Ordering::SeqCst);
        // `RandomState` is seeded from the OS once per process, so its answer
        // is not guessable from the pid and the clock the way a plain
        // `SystemTime` hash would be.
        let mut random = std::collections::hash_map::RandomState::new().build_hasher();
        random.write_u64(counter);
        random.write_u32(std::process::id());
        random.write_u128(SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |since| since.as_nanos()));
        let mut hasher = Sha256::new();
        hasher.update(random.finish().to_be_bytes());
        hasher.update(counter.to_be_bytes());
        hasher.update(self.inner.idle.as_nanos().to_be_bytes());
        let digest = hasher.finalize();
        let mut token = String::with_capacity(digest.len() * 2);
        for byte in digest {
            token.push_str(&format!("{byte:02x}"));
        }
        token
    }
}

/// The `embroider <version>` token of a `--version` answer.
///
/// The token is compared whole: `contains("embroider 0.16.1")` would accept
/// `0.16.10` as well, and that is a different engine.
fn embroider_version(text: &str) -> Option<&str> {
    let marker = "embroider ";
    let start = text.find(marker)? + marker.len();
    let rest = &text[start..];
    let end = rest.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(rest.len());
    let version = &rest[..end];
    (!version.is_empty()).then_some(version)
}

/// The first non-empty line, for an error message about a binary that said
/// nothing useful.
fn first_line(text: &str) -> String {
    text.lines().map(str::trim).find(|line| !line.is_empty()).unwrap_or("<no output>").to_string()
}

/// A JSON string field, or the empty string.
fn text(body: &Value, field: &str) -> String {
    body.get(field).and_then(Value::as_str).unwrap_or_default().to_string()
}

/// A JSON integer field, or zero.
fn number(body: &Value, field: &str) -> usize {
    body.get(field).and_then(Value::as_u64).unwrap_or(0) as usize
}

/// The first meaningful line of a raw answer, for an error message.
///
/// A conversion answers NDJSON, so a failed one may carry progress lines before
/// the refusal; the first non-empty line is what a person can read.
fn first_answer_line(body: &str) -> String {
    body.lines().map(str::trim).find(|line| !line.is_empty()).unwrap_or("<empty answer>").to_string()
}

/// The reason an answer carries, for an error message.
fn error_detail(body: &Value) -> String {
    match body.get("error").and_then(Value::as_str) {
        Some(error) => error.to_string(),
        None => body.to_string(),
    }
}

/// One line of a child's stdout, and a drainer for everything after it.
///
/// The second half is not an option: a host that logs is writing into this
/// pipe, and a parent that stopped reading at the first line would break it
/// under the child (SIGPIPE on Unix, `ERROR_BROKEN_PIPE` on Windows) and could
/// take a healthy sidecar down with it.
async fn read_announcement(stream: Option<tokio::process::ChildStdout>) -> Result<(String, Tail), String> {
    let stream = stream.ok_or_else(|| "its stdout is not piped".to_string())?;
    let mut reader = tokio::io::BufReader::new(stream);
    let mut line = String::new();
    let read = reader
        .read_line(&mut line)
        .await
        .map_err(|err| format!("cannot read its announcement line: {err}"))?;
    if read == 0 {
        return Err("it exited before announcing a url".to_string());
    }
    Ok((line, Tail::drain(Some(reader))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_version_is_compared_whole_not_as_a_prefix() {
        assert_eq!(embroider_version("silk-onnx-serve 0.2.0-dev (embroider 0.16.1)\n"), Some("0.16.1"));
        assert_eq!(embroider_version("silk-onnx-serve 0.2.0-dev (embroider 0.16.10)"), Some("0.16.10"));
        assert_eq!(embroider_version("nothing here"), None);
        assert_ne!(embroider_version("embroider 0.16.10"), Some(EXPECTED_EMBROIDER_VERSION));
    }

    #[test]
    fn a_token_is_sixty_four_hex_characters_and_never_repeats() {
        let manager = OnnxSidecarManager::new(Duration::from_secs(600));
        let first = manager.token();
        let second = manager.token();
        assert_eq!(first.len(), 64, "{first}");
        assert!(first.chars().all(|c| c.is_ascii_hexdigit()), "{first}");
        assert_ne!(first, second, "no two hosts may share an admin token");
    }

    #[test]
    fn the_device_words_round_trip_and_auto_is_never_a_device() {
        for device in [OnnxDevice::Cpu, OnnxDevice::Cuda, OnnxDevice::Dml] {
            assert_eq!(OnnxDevice::parse(device.as_str()), Some(device));
            assert_ne!(device.as_str(), "auto");
        }
        assert_eq!(OnnxDevice::parse("auto"), None, "auto is a policy, not a device");
        assert_eq!(OnnxDevicePolicy::parse("auto").and_then(OnnxDevicePolicy::fixed), None);
        assert_eq!(OnnxDevicePolicy::Auto.fixed(), None);
        assert_eq!(OnnxDevicePolicy::from(OnnxDevice::Cuda).fixed(), Some(OnnxDevice::Cuda));
    }

    /// A host with no process behind it: the slot protocol is what these tests
    /// are about, and `Process` is only ever touched by a stop.
    fn host(device: OnnxDevice, base_url: &str) -> Arc<Sidecar> {
        Arc::new(Sidecar {
            base_url: base_url.to_string(),
            pid: None,
            token: "0123456789abcdef".to_string(),
            device,
            requested: "auto",
            engine_version: EXPECTED_EMBROIDER_VERSION.to_string(),
            leases: AtomicUsize::new(0),
            pins: Pins::default(),
            views: AtomicUsize::new(0),
            process: Mutex::new(None),
        })
    }

    /// M1: a host that just started is filed under **its own** device, not
    /// under the one another request resolved. The loser of a cold `auto` race
    /// is a CPU host; putting it in the CUDA slot would answer every later
    /// CUDA request with CPU vectors, and the graph's `space` with them.
    #[tokio::test]
    async fn a_host_is_filed_under_the_device_it_landed_on() {
        let manager = OnnxSidecarManager::new(Duration::from_secs(600));
        // The shape of the race: `resolved_auto` already says `cuda` — some
        // other request got there first — and the host that just came up is a
        // CPU host.
        let _ = manager.inner.resolved_auto.set(OnnxDevice::Cuda);
        let lease = manager
            .lease_on(Incoming::Fresh(host(OnnxDevice::Cpu, "http://127.0.0.1:9")))
            .await
            .expect("the host is adopted");

        assert_eq!(
            lease.device,
            OnnxDevice::Cpu,
            "the lease is the host it got, not the slot it was asked for"
        );
        assert!(
            manager.find_slot(OnnxDevice::Cuda).await.is_none(),
            "a CPU host must not fill the CUDA slot"
        );
        let cpu = manager.find_slot(OnnxDevice::Cpu).await.expect("the sidecar is filed under `cpu`");
        assert!(
            matches!(&*cpu.state.lock().await, SlotState::Ready(current) if current.device == OnnxDevice::Cpu),
            "the `cpu` slot holds the host that landed there"
        );
    }

    /// A stand-in host that announces and then prints one more line before it
    /// exits: what a real sidecar does when it logs, and what a parent that
    /// stopped reading at the first line turns into a broken pipe.
    #[cfg(windows)]
    fn chatty_script(dir: &Path) -> PathBuf {
        let path = dir.join("chatty.cmd");
        std::fs::write(
            &path,
            "@echo off\r\necho {\"url\":\"http://127.0.0.1:9\"}\r\nping -n 2 127.0.0.1 >NUL\r\n\
             echo late\r\n",
        )
        .expect("the fake host script");
        path
    }

    #[cfg(unix)]
    fn chatty_script(dir: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join("chatty");
        std::fs::write(&path, "#!/bin/sh\necho '{\"url\":\"http://127.0.0.1:9\"}'\nsleep 1\necho late\n")
            .expect("the fake host script");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("executable");
        path
    }

    /// M2: the parent keeps reading a host's stdout after the announcement. A
    /// host that prints a second line is writing into that pipe, and a parent
    /// that dropped it would break the pipe (SIGPIPE on Unix, a broken-pipe
    /// error on Windows) and could take a healthy sidecar down with it.
    #[tokio::test]
    async fn the_hosts_stdout_is_drained_after_the_announcement() {
        let tmp = tempfile::tempdir().unwrap();
        let mut command = tokio::process::Command::new(chatty_script(tmp.path()));
        command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
        let mut child = command.spawn().expect("the fake host runs");
        let (line, tail) = read_announcement(child.stdout.take()).await.expect("its first line");
        assert!(line.contains("url"), "{line}");

        // The second line comes a moment later: only a parent that kept
        // reading ever sees it.
        tokio::time::sleep(Duration::from_millis(2500)).await;
        assert!(
            tail.text().contains("late"),
            "the rest of stdout is read, not left to fill: {:?}",
            tail.text()
        );
        let _ = child.start_kill();
        let _ = child.wait().await;
    }

    // -- the converter wire, against a local host --------------------------

    /// A loopback host that answers every request with one body and records
    /// what it was asked: enough to prove `convert` and `list_models` speak the
    /// routes `silk-onnx-serve` serves, with no weights and no ONNX Runtime.
    struct FakeHost {
        base: String,
        asked: Arc<std::sync::Mutex<Vec<String>>>,
        task: tokio::task::JoinHandle<()>,
    }

    impl Drop for FakeHost {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    impl FakeHost {
        async fn start(body: &'static str) -> FakeHost {
            let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
            let port = listener.local_addr().expect("the bound address").port();
            let asked = Arc::new(std::sync::Mutex::new(Vec::new()));
            let recorded = Arc::clone(&asked);
            let task = tokio::spawn(async move {
                loop {
                    let Ok((mut stream, _)) = listener.accept().await else { return };
                    let recorded = Arc::clone(&recorded);
                    tokio::spawn(async move {
                        use tokio::io::{AsyncReadExt, AsyncWriteExt};
                        let mut raw = Vec::new();
                        let mut chunk = [0u8; 4096];
                        let head_end = loop {
                            let Ok(read) = stream.read(&mut chunk).await else { return };
                            if read == 0 {
                                return;
                            }
                            raw.extend_from_slice(&chunk[..read]);
                            if let Some(at) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                break at;
                            }
                        };
                        let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
                        // Read the rest of the body the request declared.
                        let length: usize = head
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse().ok())?
                            })
                            .unwrap_or(0);
                        while raw.len() < head_end + 4 + length {
                            let Ok(read) = stream.read(&mut chunk).await else { return };
                            if read == 0 {
                                break;
                            }
                            raw.extend_from_slice(&chunk[..read]);
                        }
                        let body_text = String::from_utf8_lossy(&raw[head_end + 4..]).into_owned();
                        recorded
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(format!("{head}\n\n{body_text}"));
                        let answer = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\n\
                             Connection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(answer.as_bytes()).await;
                        let _ = stream.shutdown().await;
                    });
                }
            });
            FakeHost { base: format!("http://127.0.0.1:{port}"), asked, task }
        }

        fn lease(&self) -> OnnxConverterLease {
            OnnxConverterLease {
                convert_url: format!("{}/v1/convert", self.base),
                base_url: self.base.clone(),
                client: reqwest::Client::new(),
                release: None,
            }
        }

        fn asked(&self, index: usize) -> String {
            self.asked.lock().unwrap_or_else(|e| e.into_inner()).get(index).cloned().unwrap_or_default()
        }
    }

    /// What `POST /v1/convert` answers for one page: a progress line, then the
    /// result line `silk-onnx-serve` writes (`convert::result_line`).
    const CONVERTED: &str = "{\"page\":1,\"total\":2}\n{\"page\":2,\"total\":2}\n\
         {\"md_path\":\"/out/paper.md\",\"image_dir\":\"/out/_assets\",\"page_count\":2,\
         \"image_count\":3,\"data_files\":[\"/out/paper.json\"],\"document\":true,\
         \"describe\":{\"device_requested\":\"auto\"}}\n";

    #[tokio::test]
    async fn a_conversion_is_the_document_the_last_line_names() {
        let host = FakeHost::start(CONVERTED).await;
        let lease = host.lease();
        let request = ConvertRequest::new("/in/paper.pdf", "/out")
            .settings(serde_json::json!({ "routing_mode": "never", "render_dpi": 150 }));
        let converted = lease.convert(&request).await.expect("a converted document");

        assert_eq!(converted.md_path, PathBuf::from("/out/paper.md"));
        assert_eq!(converted.image_dir, PathBuf::from("/out/_assets"));
        assert_eq!(converted.page_count, 2);
        assert_eq!(converted.image_count, 3);
        assert_eq!(converted.data_files, vec![PathBuf::from("/out/paper.json")]);
        assert_eq!(converted.describe["device_requested"], "auto");

        let asked = host.asked(0);
        assert!(asked.starts_with("POST /v1/convert HTTP/1.1"), "{asked}");
        assert!(asked.contains("\"path\":\"/in/paper.pdf\""), "{asked}");
        assert!(asked.contains("\"output_dir\":\"/out\""), "{asked}");
        assert!(asked.contains("\"routing_mode\":\"never\""), "the settings travel: {asked}");
    }

    #[tokio::test]
    async fn a_conversion_the_host_refuses_is_the_hosts_sentence() {
        let host = FakeHost::start(
            "{\"page\":1,\"total\":1}\n\
             {\"error\":\"bad settings: routing_mode\",\"path\":\"/in/paper.pdf\"}\n",
        )
        .await;
        let error = host.lease().convert(&ConvertRequest::new("/in/paper.pdf", "/out")).await.unwrap_err();
        match error {
            OnnxError::Admin { call, detail, .. } => {
                assert!(call.ends_with("/v1/convert"), "{call}");
                assert!(call.starts_with("POST http://127.0.0.1:"), "the route it called: {call}");
                assert_eq!(detail, "bad settings: routing_mode", "the host's words, not ours");
            }
            other => panic!("expected the host's refusal, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_conversion_with_no_document_says_what_came_back() {
        let host = FakeHost::start("{\"page\":1,\"total\":4}\n").await;
        let error = host.lease().convert(&ConvertRequest::new("/in/paper.pdf", "/out")).await.unwrap_err();
        let OnnxError::Admin { detail, .. } = error else { panic!("expected an admin error") };
        assert!(detail.contains("carried no document"), "{detail}");
        assert!(detail.contains("\"page\":1"), "the answer is quoted for the reader: {detail}");
    }

    #[tokio::test]
    async fn a_model_list_is_what_the_host_can_serve() {
        let host = FakeHost::start(
            "{\"object\":\"list\",\"data\":[{\"id\":\"google/embeddinggemma-2\",\"kind\":\"embed\"}]}",
        )
        .await;
        let models = host.lease().list_models().await.expect("a model list");
        assert_eq!(models.len(), 1);
        assert_eq!(models[0]["id"], "google/embeddinggemma-2");
        assert!(host.asked(0).starts_with("GET /v1/models HTTP/1.1"), "{}", host.asked(0));
        // A host that answers no `data` is an empty list, not a failure.
        let empty = FakeHost::start("{}").await;
        assert!(empty.lease().list_models().await.expect("an empty list").is_empty());
    }

    // -- the vision partner ceiling ---------------------------------------

    const TEXT: &str = "google/embeddinggemma-2";
    const VISION: &str = "google/embeddinggemma-2-vision";
    /// Jina's image slot: a partner it does not fuse onto, so no alignment.
    const JINA: &str = "jina-v5-omni-nano-retrieval-vision";

    /// What `silk-onnx-serve`'s `/admin/load` answers for a text pin.
    const LOADED_TEXT: &str = "{\"ok\":true,\"handle_id\":\"view-1\",\
         \"model_id\":\"google/embeddinggemma-2\",\"kind\":\"embed\",\"dim\":768,\
         \"max_length\":4096,\"precision\":\"fp32\",\"revision\":\"abc\",\"device\":\"cpu\",\
         \"space\":\"embroider/google/embeddinggemma-2@abc:fp32:768:4096:text_embed:v1\"}";

    /// What it answers for a vision pin: a vision slot's own ceiling is the
    /// prompt budget, not a token count.
    const LOADED_VISION: &str = "{\"ok\":true,\"handle_id\":\"view-2\",\
         \"model_id\":\"google/embeddinggemma-2-vision\",\"kind\":\"vision\",\"dim\":768,\
         \"max_length\":0,\"precision\":\"fp32\",\"revision\":\"abc\",\"device\":\"cpu\",\
         \"space\":\"embroider/google/embeddinggemma-2-vision@abc:fp32:768:0:vision:v1\"}";

    /// A pin as one `/admin/load` records it.
    fn pin(handle_id: &str, model_id: &str, pinned: Option<usize>, max_length: usize) -> Pin {
        Pin { handle_id: handle_id.to_string(), model_id: model_id.to_string(), pinned, max_length }
    }

    /// `/admin/load`'s `partner_max_length` is forwarded, and the pin it leaves
    /// behind is what a later vision lease aligns to.
    #[tokio::test]
    async fn a_pinned_partner_ceiling_travels_in_the_load_body() {
        let host = FakeHost::start(LOADED_VISION).await;
        let manager = OnnxSidecarManager::new(Duration::from_secs(600));
        let sidecar = self::host(OnnxDevice::Cpu, &host.base);

        let request = OnnxModelRequest::new(VISION).partner_max_length(4096);
        let answer = manager.load(&sidecar, &request).await.expect("the host pins the slot");
        assert_eq!(text(&answer, "handle_id"), "view-2");
        let asked = host.asked(0);
        assert!(asked.starts_with("POST /admin/load HTTP/1.1"), "{asked}");
        assert!(asked.contains("\"partner_max_length\":4096"), "the ceiling did not travel: {asked}");
        let held = sidecar.pins.held();
        assert_eq!(held.len(), 1, "one pin per handle");
        assert_eq!(
            (held[0].handle_id.as_str(), held[0].model_id.as_str(), held[0].pinned, held[0].max_length),
            ("view-2", VISION, None, 0),
            "the pin records the vision view the host opened"
        );
    }

    /// A caller that names no partner ceiling sends the body it always sent.
    #[tokio::test]
    async fn a_load_without_a_partner_ceiling_sends_the_body_it_always_sent() {
        let host = FakeHost::start(LOADED_TEXT).await;
        let manager = OnnxSidecarManager::new(Duration::from_secs(600));
        let sidecar = self::host(OnnxDevice::Cpu, &host.base);

        let request = OnnxModelRequest::new(TEXT).max_length(4096);
        manager.load(&sidecar, &request).await.expect("the host pins the text lease");
        let asked = host.asked(0);
        assert!(asked.contains("\"max_length\":4096"), "{asked}");
        assert!(!asked.contains("partner_max_length"), "an unnamed ceiling must not travel: {asked}");
        let held = sidecar.pins.held();
        assert_eq!(held.len(), 1);
        assert_eq!(
            (held[0].handle_id.as_str(), held[0].model_id.as_str(), held[0].pinned, held[0].max_length),
            ("view-1", TEXT, Some(4096), 4096)
        );
    }

    /// The alignment itself: a vision request that names no partner ceiling
    /// takes the one the text lease on the same host already serves, so the
    /// image lane publishes exactly the space its text vectors are in.
    #[test]
    fn a_vision_request_aligns_to_the_text_lease_the_host_already_pins() {
        let sidecar = host(OnnxDevice::Cpu, "http://127.0.0.1:9");
        // The image lane pinned the text lease it compares against at 4096.
        sidecar.pins.insert(pin("view-1", TEXT, Some(4096), 4096));
        assert_eq!(
            aligned_to_partner(&sidecar, OnnxModelRequest::new(VISION)).partner_max_length,
            Some(4096),
            "the image lane must align to the text lease it will be compared with"
        );

        // A caller that names the ceiling keeps it: `/admin/load`'s field is
        // that caller's word about the space its graph pins.
        assert_eq!(
            aligned_to_partner(&sidecar, OnnxModelRequest::new(VISION).partner_max_length(2048))
                .partner_max_length,
            Some(2048)
        );
    }

    /// The lookup is the image model's *own* registry partner, and it only
    /// follows a lease that pinned a ceiling: a text lease at its registry
    /// ceiling, or a pin on another family's text model, aligns nothing.
    #[test]
    fn a_text_lease_at_its_own_ceiling_aligns_nothing() {
        let sidecar = host(OnnxDevice::Cpu, "http://127.0.0.1:9");
        sidecar.pins.insert(pin("view-1", TEXT, None, 8192));
        assert_eq!(aligned_to_partner(&sidecar, OnnxModelRequest::new(VISION)).partner_max_length, None);

        // A host with no pins at all: nothing to align.
        let bare = host(OnnxDevice::Cpu, "http://127.0.0.1:10");
        assert_eq!(aligned_to_partner(&bare, OnnxModelRequest::new(VISION)).partner_max_length, None);
        assert_eq!(text_partner(TEXT), None, "a text model has no partner");

        // Jina's image slot fuses onto its own nano text tower, so
        // EmbeddingGemma's pinned lease is not its ceiling — its own is. (The
        // host publishes no `text_partner_space` for it: only the fused Gemma
        // slot does.)
        assert_eq!(text_partner(JINA), Some("jinaai/jina-embeddings-v5-text-nano-retrieval"));
        assert_eq!(aligned_to_partner(&sidecar, OnnxModelRequest::new(JINA)).partner_max_length, None);
        sidecar.pins.insert(pin("view-2", "jinaai/jina-embeddings-v5-text-nano-retrieval", Some(4096), 4096));
        assert_eq!(aligned_to_partner(&sidecar, OnnxModelRequest::new(JINA)).partner_max_length, Some(4096));
    }

    /// A pin a host no longer serves is no ceiling: the release path drops it,
    /// so a vision lease opened after the text lease ended aligns to nothing.
    #[test]
    fn a_released_pin_is_no_longer_a_ceiling() {
        let sidecar = host(OnnxDevice::Cpu, "http://127.0.0.1:9");
        sidecar.pins.insert(pin("view-1", TEXT, Some(4096), 4096));
        assert_eq!(sidecar.pins.partner_max_length(VISION), Some(4096));
        sidecar.pins.remove("view-1");
        assert!(sidecar.pins.held().is_empty(), "the released pin is gone");
        assert_eq!(sidecar.pins.partner_max_length(VISION), None);
    }
}
