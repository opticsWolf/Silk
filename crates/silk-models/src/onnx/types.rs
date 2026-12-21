// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The public vocabulary of [`super::OnnxSidecarManager`]: devices, policies,
//! the manager's knobs, its errors, and the request/response DTOs.

use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{
    EXPECTED_BOBINE_VERSION, EXPECTED_EMBROIDER_VERSION, LOAD_TIMEOUT, PROBE_TIMEOUT, SIDECARS_SHUTDOWN,
    START_TIMEOUT,
};

/// Which Weave plugin a manager is for: the model host (`embroider`) or the
/// document converter host (`bobine-plugin`). The two are separate processes
/// and discovery records now (plan §10.6, §10.7).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginKind {
    /// The shared inference host: models, embeddings, rerank, decisions.
    #[default]
    Embroider,
    /// The document converter host, whose binary is `bobine-plugin`.
    Bobine,
}

impl PluginKind {
    /// The plugin's short id, which is also its discovery record stem.
    pub const fn id(self) -> &'static str {
        match self {
            PluginKind::Embroider => "embroider",
            PluginKind::Bobine => "bobine",
        }
    }

    /// The plugin's full Weave id (`publisher/id`).
    pub const fn plugin_id(self) -> &'static str {
        match self {
            PluginKind::Embroider => "opticswolf/embroider",
            PluginKind::Bobine => "opticswolf/bobine",
        }
    }

    /// The binary this plugin installs.
    pub const fn binary(self) -> &'static str {
        match self {
            PluginKind::Embroider => "embroider",
            PluginKind::Bobine => "bobine-plugin",
        }
    }

    /// The Cargo package a source build names.
    pub const fn package(self) -> &'static str {
        match self {
            PluginKind::Embroider => "embroider-plugin",
            PluginKind::Bobine => "bobine-plugin",
        }
    }

    /// The environment variable that points Silk at an explicit binary.
    pub const fn env_var(self) -> &'static str {
        match self {
            PluginKind::Embroider => "SILK_EMBROIDER",
            PluginKind::Bobine => "SILK_BOBINE",
        }
    }

    /// The `embroider` engine version this host must carry: both plugins link
    /// embroider and pin the same vector contract.
    pub const fn expected_embroider_version(self) -> &'static str {
        EXPECTED_EMBROIDER_VERSION
    }

    /// The crate version this host must carry: for `embroider` that is the
    /// embroider engine itself; for `bobine-plugin` its linked bobine crate.
    pub const fn expected_linked_version(self) -> &'static str {
        match self {
            PluginKind::Embroider => EXPECTED_EMBROIDER_VERSION,
            PluginKind::Bobine => EXPECTED_BOBINE_VERSION,
        }
    }
}

impl std::fmt::Display for PluginKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.id())
    }
}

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
    /// Which plugin this manager runs (`embroider` by default).
    pub plugin: PluginKind,
    /// An exact binary. Beats the plugin's environment variable and every
    /// discovery step: a test names one, and nothing else may.
    pub exe: Option<PathBuf>,
    /// Silk's state root (the runtime's own). Kept for callers that configure
    /// the runtime; plugin binaries no longer live under it.
    pub root: PathBuf,
    /// Overrides `~/.weave/plugins`: where the installed Weave plugin layout
    /// (`opticswolf/<id>/bin/<binary>`) is looked for.
    pub plugin_root: Option<PathBuf>,
    /// Overrides where plugin discovery records are read, and isolates a
    /// spawned plugin's own record (`WEAVE_PLUGINS_STATE_DIR` /
    /// `WEAVE_STATE_DIR`) under this root. A test sets a temporary directory.
    pub discovery_dir: Option<PathBuf>,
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
            plugin: PluginKind::Embroider,
            exe: None,
            root: silk_sandbox::pins::default_dir().unwrap_or_else(std::env::temp_dir),
            plugin_root: None,
            discovery_dir: None,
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
    /// The plugin this manager serves.
    pub fn plugin(mut self, plugin: PluginKind) -> Self {
        self.plugin = plugin;
        self
    }

    /// The same, named for a builder that fixes both managers' plugins.
    pub fn for_plugin(self, plugin: PluginKind) -> Self {
        self.plugin(plugin)
    }

    /// The state root (the runtime's own).
    pub fn with_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.root = root.into();
        self
    }

    /// An exact binary to run (a test's).
    pub fn exe(mut self, exe: impl Into<PathBuf>) -> Self {
        self.exe = Some(exe.into());
        self
    }

    /// Where installed Weave plugins live (usually `~/.weave/plugins`).
    pub fn plugin_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.plugin_root = Some(root.into());
        self
    }

    /// The directory plugin discovery records are read from and a spawned
    /// plugin writes to.
    pub fn discovery_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.discovery_dir = Some(dir.into());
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
    /// Which plugin serves the host: `embroider` or `bobine`.
    pub plugin: String,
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
    /// No plugin binary to run: every place Silk looked is named.
    NotFound { detail: String, tried: Vec<String> },
    /// The binary is not the pinned build.
    VersionMismatch { plugin: String, exe: String, expected: String, found: String },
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
            OnnxError::VersionMismatch { plugin, exe, expected, found } => {
                let kind = if plugin == "bobine" { PluginKind::Bobine } else { PluginKind::Embroider };
                write!(
                    f,
                    "'{exe}' is not the {} plugin this Silk pins: it reports '{found}', and every \
                     graph's space needs embroider {expected}. Install the Weave plugin {} \
                     (cargo build -p {} in weave-plugins), or point {} at one.",
                    kind.plugin_id(),
                    kind.plugin_id(),
                    kind.package(),
                    kind.env_var()
                )
            }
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
