// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `LlamaPoolManager`: the `llama-server` sidecars (SILK_RUST_PLAN §10.3,
//! §11.1, D47, G6, G16, Python `model_pool.py`'s process half).
//!
//! We do not build llama.cpp; we start it, watch it and stop it. One process
//! per model, on `127.0.0.1` and a port picked here, joined to a Job Object
//! (Windows) or a process group (Unix) so it cannot outlive Silk.
//!
//! The manager is an actor (§4.2): a task owns the children and the ports, a
//! cheap clone-able [`LlamaPoolManager`] sends it commands. Two things this
//! buys, both of which Python needed:
//!
//! * **G6** — a dead server is *noticed*. A watcher polls `/health`; on a
//!   failure the pool restarts with the same arguments, three times in five
//!   minutes, and then reports `Failed` with the last log lines rather than
//!   sitting there looking ready. In-flight requests fail through the
//!   *client*, which classifies them transient, so D87 asks again.
//! * **G16** — an eject waits for in-flight streams, then cuts them. The cut
//!   is a real transport failure, so it arrives as a `Transient` error and
//!   never as a silent half-answer.
//!
//! The port is chosen before the spawn (bind a socket to `:0`, read the
//! port, drop it) rather than asking llama.cpp for port 0, because not every
//! build honours that. The chosen port is written back into the pool's spec,
//! so the port is fixed for the pool's life: a restart (or a retry) comes up
//! on the same address and *revives* the `Arc<LlamaPool>` the clients were
//! handed, which is what keeps them working. A restart that cannot bind that
//! port is reported `Failed` rather than moved somewhere nobody is listening.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value as J;
use tokio::sync::{mpsc, oneshot};

use silk_sandbox::process::{self, Child, SpawnPolicy};

mod recovery;
mod router;
mod supervisor;

use self::recovery::{Next, Recovery};
use self::router::SlotRouter;
use self::supervisor::actor;
#[cfg(test)]
use self::supervisor::{actor_with, placeholder_pool, read_log_tail, sanitize};

use crate::affinity::{AffinityReport, DEFAULT_AFFINITY_HOLD};
use crate::client::{Capabilities, ChatClient, ChatRequest};
use crate::endpoint::EndpointSpec;
use crate::openai::{llama_capabilities, OpenAiCompat};

/// How long a cold server may take to answer `/health`. Generous: a 30 GB
/// model off a slow disk is minutes, and a timeout that is too short turns a
/// load into a failure.
pub const DEFAULT_READY_TIMEOUT: Duration = Duration::from_secs(180);

/// The first llama.cpp build that serves `/v1/systemone` and the rerank
/// routes this crate uses. An older server is reported, not refused: a chat
/// model still works on it.
pub const MIN_BUILD: u32 = 11361;

/// Restarts allowed inside one window before the pool is `Failed` (G6).
pub const MAX_RESTARTS: usize = 3;
pub const RESTART_WINDOW: Duration = Duration::from_secs(300);

/// How long an eject waits for in-flight streams before cutting them (G16).
pub const EJECT_GRACE: Duration = Duration::from_secs(10);

/// How long a quiet conversation keeps its slot (D47/D91).
pub const DEFAULT_HOLD: Duration = DEFAULT_AFFINITY_HOLD;

/// Tail of the server log kept for a failure report.
pub const LOG_TAIL_LINES: usize = 50;

/// Where a pool is in its life.
///
/// The serialized form is `as_str()`'s word, byte for byte: a `pool_info` wire
/// a node published before this type was `Serialize` must read the same, so the
/// rename is not a second vocabulary, it is the one `as_str` already had. Both
/// now come from the same derive (D10) — the variant name in snake case, once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, strum::IntoStaticStr)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case", const_into_str)]
pub enum PoolState {
    Starting,
    Ready,
    Restarting,
    Failed,
    /// An eject is in progress: the slot is closed to new requests while
    /// its in-flight streams drain and its child exits.
    Stopping,
    Stopped,
}

impl PoolState {
    pub const fn as_str(self) -> &'static str {
        self.into_str()
    }
}

/// What one pool is doing, for the Pool Monitor node (§5.1 `pool_info`).
///
/// `Serialize` is the `pool_info` wire itself: `silk-nodes` publishes this as
/// JSON, so the key names, the state's word and the affinity map's shape are
/// decided here once instead of being spelled a second time by a node (the two
/// spellings had already drifted: `session_affinity` on the wire, `affinity`
/// here).
///
/// Two decisions worth knowing when reading a wire:
///
/// * the affinity report goes out under `session_affinity`, the name it has had
///   on every published `pool_info`;
/// * an empty `log_tail` is `null`, never `""` — nothing to report is not an
///   empty log, and a consumer that reads `log_tail` must see the difference.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PoolStatus {
    pub id: String,
    pub model: String,
    pub model_path: PathBuf,
    pub url: String,
    pub state: PoolState,
    pub slots: u32,
    pub restarts: usize,
    /// The backend llama.cpp was built for (`CUDA`, `Vulkan`, `CPU`), when
    /// the binary said.
    pub backend: String,
    pub build: Option<u32>,
    #[serde(rename = "session_affinity")]
    pub affinity: AffinityReport,
    pub in_flight: usize,
    /// The llama-server process serving this pool, when one is up. Read from
    /// the live child, so a row for a pool whose server has gone says `None`.
    pub pid: Option<u32>,
    /// The `--n-gpu-layers` the server was started with; `None` is llama.cpp's
    /// own default (offload what fits). `Some(0)` is a pool that has been
    /// demoted to the CPU (M8's `VramPolicy::DemoteCpu`).
    pub gpu_layers: Option<i32>,
    /// What this model is estimated to need — weights plus the KV cache for
    /// every slot — in MiB, from the file's header and its size
    /// (`VramEstimate`). An estimate, never a measurement: `None` until the
    /// file could be read, which is why a row says `None` rather than `0`.
    pub estimated_vram_mb: Option<u64>,
    /// The last log lines, when the pool failed.
    #[serde(serialize_with = "serialize_tail")]
    pub log_tail: String,
    pub error: Option<String>,
}

/// A log tail that is `null` when there is nothing to report.
fn serialize_tail<S>(tail: &str, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match tail.is_empty() {
        true => serializer.serialize_none(),
        false => serializer.serialize_str(tail),
    }
}

impl PoolStatus {
    /// Where this pool's weights live: `cpu`, or the accelerator its build
    /// names (`cuda`, `vulkan`, `metal`, `dml`), or `unknown` when the binary
    /// has said nothing yet.
    ///
    /// Two facts decide it, and both are the pool's own: a server started with
    /// no offloaded layer is on the CPU whatever its build can do
    /// (`--n-gpu-layers 0`), and otherwise the backend llama.cpp reported is
    /// what the file's bytes are in. Nothing here guesses from the model name.
    pub fn device(&self) -> &'static str {
        if self.gpu_layers == Some(0) {
            return "cpu";
        }
        let backend = self.backend.to_ascii_lowercase();
        for (needle, device) in [
            ("cuda", "cuda"),
            ("vulkan", "vulkan"),
            ("metal", "metal"),
            ("dml", "dml"),
            ("directml", "dml"),
            ("rocm", "rocm"),
            ("hip", "rocm"),
            ("sycl", "sycl"),
        ] {
            if backend.contains(needle) {
                return device;
            }
        }
        if backend.is_empty() {
            "unknown"
        } else {
            // Every build that is not one of the above is the CPU build.
            "cpu"
        }
    }

    /// One line for a status field.
    pub fn describe(&self) -> String {
        let mut text = format!(
            "{}: {} ({}, {} slot(s), {} in flight)",
            self.id,
            self.model,
            self.state.as_str(),
            self.slots,
            self.in_flight
        );
        if !self.backend.is_empty() {
            text.push_str(&format!(" on {}", self.backend));
        }
        if let Some(build) = self.build {
            text.push_str(&format!(" b{build}"));
        }
        if self.restarts > 0 {
            text.push_str(&format!(", {} restart(s)", self.restarts));
        }
        if let Some(error) = &self.error {
            text.push_str(&format!(" -- {error}"));
        }
        text
    }
}

/// What to start. Everything llama.cpp is told is here, so a restart passes
/// exactly the same arguments (G6).
#[derive(Clone, Debug, PartialEq)]
pub struct LlamaSpec {
    /// The pool's key in the registry (`gguf:<stem>` by default).
    pub id: String,
    pub model_path: PathBuf,
    /// The window to start with. `None` lets the GGUF's own context apply,
    /// which is what a first load should do.
    pub context_length: Option<u64>,
    /// Slots: `--parallel`. 1 unless the user said otherwise.
    pub parallel: u32,
    /// GPU layers to offload; `None` leaves llama.cpp's default.
    pub gpu_layers: Option<i32>,
    /// The KV-cache type (`f16`, `q8_0`, ...).
    pub cache_type: String,
    /// Serve `/v1/embeddings` (an embedding model, not a chat one).
    pub embedding: bool,
    /// A vision projector, when the loader found one.
    pub mmproj: Option<PathBuf>,
    /// Extra arguments passed through verbatim, in order.
    pub extra_args: Vec<String>,
    /// The port to use, or 0 to pick a free one. The manager records the
    /// port a pool came up on here, so every restart and retry reuses it:
    /// the clients already handed out are pinned to it.
    pub port: u16,
    /// The binary, or `None` to search (D3 order: env, then our bin dir,
    /// then `PATH`).
    pub binary: Option<PathBuf>,
    pub ready_timeout: Duration,
    /// Where the server's own log goes. `None` means a temp file that is
    /// removed when the pool stops.
    pub log_path: Option<PathBuf>,
    /// How long a quiet conversation keeps its slot.
    pub hold: Duration,
}

impl LlamaSpec {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        let model_path = model_path.into();
        let id = format!("gguf:{}", model_stem(&model_path));
        LlamaSpec {
            id,
            model_path,
            context_length: None,
            parallel: 1,
            gpu_layers: None,
            cache_type: "f16".into(),
            embedding: false,
            mmproj: None,
            extra_args: Vec::new(),
            port: 0,
            binary: None,
            ready_timeout: DEFAULT_READY_TIMEOUT,
            log_path: None,
            hold: DEFAULT_HOLD,
        }
    }

    pub fn with_slots(mut self, parallel: u32) -> Self {
        self.parallel = parallel.max(1);
        self
    }

    pub fn with_context(mut self, context_length: u64) -> Self {
        self.context_length = Some(context_length);
        self
    }

    pub fn with_binary(mut self, binary: impl Into<PathBuf>) -> Self {
        self.binary = Some(binary.into());
        self
    }

    pub fn embedding(mut self, yes: bool) -> Self {
        self.embedding = yes;
        self
    }

    /// The arguments after the binary, in llama-server's order.
    pub fn args(&self, port: u16) -> Vec<String> {
        let mut args = vec![
            "--model".into(),
            self.model_path.to_string_lossy().to_string(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            port.to_string(),
            "--alias".into(),
            model_stem(&self.model_path),
        ];
        if let Some(context) = self.context_length {
            args.push("--ctx-size".into());
            args.push(context.to_string());
        }
        if self.parallel > 1 {
            args.push("--parallel".into());
            args.push(self.parallel.to_string());
        }
        if let Some(layers) = self.gpu_layers {
            args.push("--n-gpu-layers".into());
            args.push(layers.to_string());
        }
        if !self.cache_type.is_empty() {
            args.push("--cache-type-k".into());
            args.push(self.cache_type.clone());
            args.push("--cache-type-v".into());
            args.push(self.cache_type.clone());
        }
        if self.embedding {
            args.push("--embeddings".into());
        }
        if let Some(mmproj) = &self.mmproj {
            args.push("--mmproj".into());
            args.push(mmproj.to_string_lossy().to_string());
        }
        args.extend(self.extra_args.iter().cloned());
        args
    }
}

/// What *spec*'s model is estimated to need, in MiB: the file's weight bytes
/// plus the KV cache every slot holds (M8, `SILK_RUST_PLAN` §20).
///
/// `gguf::VramEstimate` is the arithmetic; what this adds is where its two
/// numbers come from — the file's own length for the weights, and the file's
/// header for the per-slot cache at the window the spec asked for (or the
/// file's own when the spec asked for none). A file that cannot be read is
/// `None`, never `0`: an estimate nobody measured is not a free model, and a
/// budget that counted it as one would be wrong in the direction that hurts.
pub fn estimate_vram_mb(spec: &LlamaSpec) -> Option<u64> {
    let weights_bytes = std::fs::metadata(&spec.model_path).map(|file| file.len()).ok()?;
    if weights_bytes == 0 {
        return None;
    }
    let meta = crate::gguf::read_gguf_meta(&spec.model_path).ok();
    let window = spec.context_length.or_else(|| meta.as_ref().and_then(|meta| meta.context_length));
    let kv_bytes_per_slot = match (meta.as_ref(), window) {
        (Some(meta), Some(window)) => crate::gguf::kv_bytes_per_slot(meta, window, &spec.cache_type),
        _ => 0,
    };
    let estimate =
        crate::gguf::VramEstimate { weights_bytes, kv_bytes_per_slot, slots: spec.parallel.max(1) };
    Some(estimate.total_mib())
}

/// `--n-gpu-layers` as a person reads it: a number, or `default` for "let
/// llama.cpp decide what fits".
fn layers_word(gpu_layers: Option<i32>) -> String {
    match gpu_layers {
        Some(layers) => layers.to_string(),
        None => "default".to_string(),
    }
}

/// The file name without its extension, Silk's rule rather than the platform's.
///
/// Both separators are split, so a Windows path in a saved config reads the
/// same on every platform (`Path::file_stem` keeps `C:\models\x.gguf` whole on
/// Unix) and a pool id that changes with the platform — which would be a pool
/// that starts twice — cannot happen. A path with no name at all is `model`.
///
/// One implementation for the whole workspace (W6.6): `silk-nodes`'
/// `kinds::file_path::stem` and this crate's pool ids are the same rule, and
/// they were written out twice before.
pub fn model_stem(path: &Path) -> String {
    let text = path.to_string_lossy();
    let name = text.rsplit(['/', '\\']).next().unwrap_or("");
    let stem = match name.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem,
        _ => name,
    };
    if stem.is_empty() {
        "model".to_string()
    } else {
        stem.to_string()
    }
}

/// What `llama-server --version` said.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LlamaVersion {
    /// The build number (`b4692` -> 4692), when one was printed.
    pub build: Option<u32>,
    /// `CUDA`, `Vulkan`, `Metal`, `CPU`: whatever the build names.
    pub backend: String,
    /// The line as printed, for a status tooltip.
    pub line: String,
}

impl LlamaVersion {
    /// Whether this build has the routes §10.3 needs.
    pub fn has_systemone(&self) -> bool {
        self.build.map(|b| b >= MIN_BUILD).unwrap_or(false)
    }
}

/// Parse `llama-server --version` output. llama.cpp prints
/// `version: 4692 (d2b4d1c)` and a `built with ... CUDA ...` line; some
/// builds print `b4692` instead. Both are read.
pub fn parse_version(text: &str) -> LlamaVersion {
    let mut version = LlamaVersion::default();
    for line in text.lines() {
        let trimmed = line.trim();
        if version.line.is_empty() && (trimmed.starts_with("version:") || trimmed.starts_with("llama-server"))
        {
            version.line = trimmed.to_string();
        }
        // Since the semver switch llama.cpp prints
        // `version: 1.1.0-dev (build 12870, commit c2d2fc6a1)`: the build
        // number is in the parentheses, the leading number is not a build.
        if let Some(rest) = trimmed.split_once("(build ") {
            if let Some(build) = first_number(rest.1) {
                version.build = Some(build);
            }
        }
        if version.build.is_none() {
            if let Some(rest) = trimmed.split_once("version:") {
                version.build = first_number(rest.1);
            } else if let Some(rest) = trimmed.split_once('b') {
                if rest.1.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
                    version.build = first_number(rest.1);
                }
            }
        }
        if version.backend.is_empty() {
            for backend in ["CUDA", "Vulkan", "Metal", "HIP", "OpenCL"] {
                if trimmed.contains(backend) {
                    version.backend = backend.to_string();
                    break;
                }
            }
        }
    }
    if version.backend.is_empty() {
        version.backend = "CPU".into();
    }
    if version.line.is_empty() {
        version.line = text.lines().next().unwrap_or("").trim().to_string();
    }
    version
}

fn first_number(text: &str) -> Option<u32> {
    let digits: String = text.trim_start().chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// Which `llama-server` to run, in the plan's D3 order: `SILK_LLAMA_SERVER`,
/// then the sidecar folder, then `PATH`.
///
/// In the sidecar folder, Weave's installer layout comes first:
/// `weave-dev sidecar install llama-server` puts the binary with the libraries
/// it loads in `~/.weave/silk/bin/llama-server/llama-server[.exe]`. A binary
/// dropped straight into `~/.weave/silk/bin/` is found after it.
pub fn find_llama_server() -> Option<PathBuf> {
    let explicit = std::env::var_os("SILK_LLAMA_SERVER").map(PathBuf::from);
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from);
    resolve_llama_server(explicit.as_deref(), home.as_deref(), std::env::var_os("PATH").as_deref())
}

/// [`find_llama_server`]'s order, without touching the process environment.
fn resolve_llama_server(
    explicit: Option<&Path>,
    home: Option<&Path>,
    path_var: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Some(path.to_path_buf());
        }
    }
    if let Some(home) = home {
        let name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
        let bin = home.join(".weave").join("silk").join("bin");
        for candidate in [bin.join("llama-server").join(name), bin.join(name)] {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let names: &[&str] =
        if cfg!(windows) { &["llama-server.exe", "llama-server"] } else { &["llama-server"] };
    for dir in std::env::split_paths(path_var?) {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Run `--version` and read it. A binary that will not answer is reported
/// with no build, which the caller shows as "version unknown" rather than
/// refusing to start.
pub async fn probe_version(binary: &Path) -> LlamaVersion {
    // A managed local sidecar: if this platform cannot put it in its own tree,
    // say so once and keep going (`SpawnPolicy::LogAndContinue`) rather than
    // refuse to report a version.
    let Ok(child) = process::spawn(SpawnPolicy::LogAndContinue, || version_command(binary), "llama-server")
    else {
        return LlamaVersion::default();
    };
    let output =
        tokio::time::timeout(Duration::from_secs(15), child.wait_with_output(process::OUTPUT_CAP)).await;
    // Dropped either way: the handle kills the tree, so a `--version` that
    // hung cannot leave a child of its own behind.
    match output {
        Ok(Ok(output)) => {
            let mut text = String::from_utf8_lossy(&output.stdout).to_string();
            text.push('\n');
            text.push_str(&String::from_utf8_lossy(&output.stderr));
            let mut version = parse_version(&text);
            // Current builds name no backend in `--version`; the backend
            // library beside the binary does (`ggml-cuda.dll`).
            if version.backend == "CPU" {
                if let Some(backend) = backend_library_beside(binary) {
                    version.backend = backend;
                }
            }
            // Some builds (LM Studio's repackaged server) print nothing for
            // `--version`; others print a bare `version: 1`, which is not a
            // llama.cpp build. Their manifests beside the binary still say
            // which upstream release they wrap.
            let silent = version.build.map(|build| build < 100).unwrap_or(true);
            if silent {
                return prefer_manifest(version, sibling_version(binary));
            }
            version
        }
        _ => LlamaVersion::default(),
    }
}

/// The `llama-server --version` command, built on demand: a guarded spawn
/// may build it twice (see [`silk_sandbox::process::spawn`]).
fn version_command(binary: &Path) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(binary);
    command.arg("--version");
    command.stdin(std::process::Stdio::null());
    command.stdout(std::process::Stdio::piped());
    command.stderr(std::process::Stdio::piped());
    // From its own directory: the Windows loader looks for the sibling
    // DLLs beside the executable, not beside the caller's working tree.
    if let Some(parent) = binary.parent() {
        command.current_dir(parent);
    }
    process::no_console(&mut command);
    command
}

/// The GPU backend whose ggml library sits beside the binary
/// (`ggml-cuda.dll`, `libggml-vulkan.so`), if any.
fn backend_library_beside(binary: &Path) -> Option<String> {
    let dir = binary.parent()?;
    for (stem, backend) in
        [("cuda", "CUDA"), ("vulkan", "Vulkan"), ("metal", "Metal"), ("hip", "HIP"), ("opencl", "OpenCL")]
    {
        for name in
            [format!("ggml-{stem}.dll"), format!("libggml-{stem}.so"), format!("libggml-{stem}.dylib")]
        {
            if dir.join(&name).is_file() {
                return Some(backend.to_string());
            }
        }
    }
    None
}

/// Take the manifest's build when the binary's own line did not name one
/// (or named something implausible). The binary always wins on the backend,
/// since it is the thing that was built.
fn prefer_manifest(version: LlamaVersion, sibling: Option<LlamaVersion>) -> LlamaVersion {
    let Some(sibling) = sibling else { return version };
    LlamaVersion {
        build: sibling.build.or(version.build),
        backend: if version.backend.is_empty() || version.backend == "CPU" {
            sibling.backend.clone()
        } else {
            version.backend
        },
        line: if sibling.line.is_empty() { version.line } else { sibling.line },
    }
}

/// The build and backend as the engine's own manifests state them, for a
/// binary that will not print a version.
///
/// LM Studio ships `display-data.json` (whose release notes name the
/// upstream release, `llama.cpp release b12270`) and `backend-manifest.json`
/// (whose `gpu.framework` names the backend) next to `llama-server.exe`.
/// Reading them turns "version unknown" into a real gate result.
pub fn sibling_version(binary: &Path) -> Option<LlamaVersion> {
    let dir = binary.parent()?;
    let mut version = LlamaVersion::default();
    for name in ["display-data.json", "backend-manifest.json"] {
        let Some(text) = read_capped(&dir.join(name)) else { continue };
        if version.build.is_none() {
            if let Some(rest) = text.split_once("llama.cpp release b") {
                version.build = first_number(rest.1);
                if version.line.is_empty() {
                    version.line = format!("llama.cpp b{}", version.build.unwrap_or(0));
                }
            }
        }
        if version.backend.is_empty() {
            for backend in ["CUDA", "Vulkan", "Metal", "HIP", "OpenCL"] {
                if text.contains(&format!("\"framework\": \"{backend}\"")) {
                    version.backend = backend.to_string();
                    break;
                }
            }
        }
    }
    if version.build.is_none() && version.backend.is_empty() {
        return None;
    }
    if version.backend.is_empty() {
        version.backend = "CPU".into();
    }
    Some(version)
}

/// Read a small file, or nothing: a manifest is a hint, never a failure.
fn read_capped(path: &Path) -> Option<String> {
    const CAP: u64 = 4 * 1024 * 1024;
    let metadata = std::fs::metadata(path).ok()?;
    if metadata.len() > CAP {
        return None;
    }
    std::fs::read_to_string(path).ok()
}

/// Pick a free loopback port: bind `:0`, read it, drop the listener.
pub async fn find_free_port() -> std::io::Result<u16> {
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?;
    let port = listener.local_addr()?.port();
    drop(listener);
    Ok(port)
}

/// One running pool: the client, the slot bindings and the in-flight count.
///
/// One `Arc<LlamaPool>` outlives the process it was built for: a restart
/// revives it in place (see [`LlamaPool::revived`]) rather than replacing
/// it, because every `SlotClient` handed out holds this Arc. The port, the
/// base URL, the slot bindings and the in-flight count therefore describe
/// the pool and not one particular server; only the health flag and the
/// version the binary printed are rewritten, which is why they sit behind
/// a lock or an atomic.
pub struct LlamaPool {
    pub id: String,
    pub model_path: PathBuf,
    pub base_url: String,
    pub port: u16,
    pub slots: u32,
    version: Mutex<LlamaVersion>,
    client: OpenAiCompat,
    /// D47's slot bindings and G16's in-flight count: the part of a pool that
    /// is not a process ([`SlotRouter`]).
    router: SlotRouter,
    healthy: AtomicBool,
}

impl LlamaPool {
    pub(super) fn new(spec: &LlamaSpec, port: u16, version: LlamaVersion) -> Self {
        let base_url = format!("http://127.0.0.1:{port}/v1");
        let mut endpoint = EndpointSpec::openai(&base_url);
        endpoint.provider = "llamacpp".into();
        let client =
            OpenAiCompat::local(crate::endpoint::http_client(), &base_url, model_stem(&spec.model_path))
                .with_capabilities(llama_capabilities(spec.context_length));
        LlamaPool {
            id: spec.id.clone(),
            model_path: spec.model_path.clone(),
            base_url,
            port,
            slots: spec.parallel,
            version: Mutex::new(version),
            client,
            router: SlotRouter::new(spec.parallel, spec.hold),
            healthy: AtomicBool::new(true),
        }
    }

    /// The build the server serving this pool printed, when it printed one.
    pub fn build(&self) -> Option<u32> {
        self.version.lock().unwrap_or_else(|e| e.into_inner()).build
    }

    /// The backend that server was built for (`CUDA`, `Vulkan`, `CPU`).
    pub fn backend(&self) -> String {
        self.version.lock().unwrap_or_else(|e| e.into_inner()).backend.clone()
    }

    fn version(&self) -> LlamaVersion {
        self.version.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Take over the process a restart just brought up: the port, the base
    /// URL, the client, the slot bindings and the in-flight count stay, so a
    /// `SlotClient` handed out before the restart keeps working; only the
    /// health flag and the version the new binary printed change.
    fn revived(&self, version: LlamaVersion) {
        *self.version.lock().unwrap_or_else(|e| e.into_inner()) = version;
        self.set_healthy(true);
    }

    /// The client to send requests through. It injects `id_slot` and
    /// `cache_prompt` per conversation (D47), so an engine that knows its
    /// session gets the affinity without knowing about pools.
    pub fn client(self: &Arc<Self>) -> Arc<dyn ChatClient> {
        Arc::new(SlotClient { pool: self.clone(), inner: self.client.clone() })
    }

    pub fn http_client(&self) -> &OpenAiCompat {
        &self.client
    }

    pub fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::SeqCst)
    }

    fn set_healthy(&self, healthy: bool) {
        self.healthy.store(healthy, Ordering::SeqCst);
    }

    /// Begin a request: the count is what G16 waits on.
    pub fn begin_request(&self) -> InFlight<'_> {
        self.router.begin();
        InFlight { pool: self }
    }

    pub fn in_flight(&self) -> usize {
        self.router.in_flight()
    }

    /// Release a conversation's slot: *Clear context* (G17), or a run that
    /// ended for good.
    pub fn release_conversation(&self, conversation: &str) -> bool {
        self.router.release(conversation)
    }

    pub fn affinity(&self) -> AffinityReport {
        self.router.report()
    }

    /// The `id_slot` a conversation should ask for, and whether the slot is
    /// its own (`cache_prompt` is always on: a server that cannot reuse a
    /// prefix ignores it, one that can saves the prefill).
    pub fn slot_for(&self, conversation: &str) -> Option<u32> {
        self.router.slot_for(conversation)
    }

    /// The extra body fields a request to this pool carries.
    pub fn request_fields(&self, conversation: &str) -> BTreeMap<String, J> {
        self.router.request_fields(conversation)
    }
}

/// Keeps the in-flight count honest even when the stream is dropped.
pub struct InFlight<'a> {
    pool: &'a LlamaPool,
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.pool.router.end();
    }
}

/// The client the engine sees: the pool's OpenAI client plus the affinity
/// fields for the request's session.
struct SlotClient {
    pool: Arc<LlamaPool>,
    inner: OpenAiCompat,
}

#[async_trait::async_trait]
impl ChatClient for SlotClient {
    fn label(&self) -> String {
        format!("gguf:{}", model_stem(&self.pool.model_path))
    }

    fn base_url(&self) -> &str {
        self.inner.base_url()
    }

    fn capabilities(&self) -> &Capabilities {
        self.inner.capabilities()
    }

    fn headers(&self) -> BTreeMap<String, String> {
        self.inner.headers()
    }

    fn stream(
        &self,
        mut req: ChatRequest,
        cancel: silk_core::engine::CancelToken,
    ) -> futures::stream::BoxStream<'static, Result<crate::client::ModelDelta, silk_core::engine::ModelError>>
    {
        let conversation = req.session_id.clone().unwrap_or_else(|| "default".into());
        for (key, value) in self.pool.request_fields(&conversation) {
            req.gen.insert(key, value);
        }
        let guard = self.pool.begin_request_shared();
        let inner = self.inner.stream(req, cancel);
        inner
            .map(move |item| {
                // The guard lives as long as the stream: G16 waits on this.
                let _ = &guard;
                item
            })
            .boxed()
    }

    async fn tokenize(&self, text: &str) -> Result<u32, silk_core::engine::ModelError> {
        self.inner.tokenize(text).await
    }
}

impl LlamaPool {
    /// An owned in-flight guard, for a stream that outlives a borrow of the
    /// pool.
    fn begin_request_shared(self: &Arc<Self>) -> OwnedInFlight {
        self.router.begin();
        OwnedInFlight { pool: self.clone() }
    }
}

pub struct OwnedInFlight {
    pool: Arc<LlamaPool>,
}

impl Drop for OwnedInFlight {
    fn drop(&mut self) {
        self.pool.router.end();
    }
}

/// The child process, with the tree guard that dies with it.
///
/// The guard is `silk_sandbox::process`'s (A5.4): the child is created
/// suspended, put in its job or process group, and only then resumed, so there
/// is no window in which a grandchild escapes it — and no pid is ever
/// re-opened. Dropping the handle kills the tree.
struct ChildHandle {
    child: Child,
}

impl ChildHandle {
    fn kill(mut self) {
        let _ = self.child.start_kill();
    }

    /// Kill it and wait for it to be gone.
    ///
    /// The kill is a request; the wait is what makes the port safe to reuse.
    /// A relaunch that started on the kill alone could find the old server
    /// still bound to the pool's fixed port (G19).
    async fn kill_and_wait(mut self) {
        self.child.kill_and_wait().await;
    }
}

struct Managed {
    pool: Arc<LlamaPool>,
    spec: LlamaSpec,
    log_path: PathBuf,
    /// Whether `log_path` is a temp file this code chose (rather than one
    /// the caller named), and so may be deleted when the pool goes.
    log_temp: bool,
    child: Option<ChildHandle>,
    /// G6: how many crashes inside the window, and what to do about the next
    /// one.
    recovery: Recovery,
    state: PoolState,
    error: Option<String>,
    /// The error of the attempt this one retried. Kept so a second failure
    /// still says what the first one said (and with it its log tail).
    previous_error: Option<String>,
    /// What the model is estimated to need, measured once off the actor when
    /// the start reported in (`estimate_vram_mb`). `None` until then, and for
    /// a model file that could not be read: nothing was measured, so nothing
    /// is claimed.
    estimated_vram_mb: Option<u64>,
    /// The port the installed `pool` listens on, once a server has come up
    /// on it, and the spec that `Arc` was built from. A restart that lands on
    /// the same port with the same arguments revives that very Arc; anything
    /// else (a caller pinned a new port, or changed the arguments) installs a
    /// fresh one.
    installed: Option<Installed>,
    /// Set false when the pool is ejected, so its watcher stops.
    watched: Arc<AtomicBool>,
    /// Which start this entry describes. A start that finishes after the
    /// slot was ejected or relaunched carries an older number and is not
    /// allowed to install itself over the newer attempt.
    generation: u64,
    /// Whether a `spawn_pool` for this generation has not reported yet. A
    /// slot whose start is in flight cannot be freed: that start owns a
    /// child no other handle names, and a relaunch on a fixed port would
    /// meet it (G19).
    start_in_flight: bool,
    /// Whether a child of this slot is being killed and reaped right now,
    /// for the same reason.
    reaping: bool,
    /// The eject waiting for both of those before the slot may go.
    pending_eject: Option<PendingEject>,
}

/// An eject whose answer waits until the server it stopped is really gone.
struct PendingEject {
    /// Streams still in flight when the G16 grace ended.
    cut: usize,
    reply: oneshot::Sender<Result<String, String>>,
}

/// What one `LlamaPool` was built for, kept so a restart can tell whether the
/// pool it would revive still matches the server it is starting.
struct Installed {
    port: u16,
    spec: LlamaSpec,
}

/// The answer to one `ensure`.
type EnsureReply = oneshot::Sender<Result<Arc<LlamaPool>, String>>;

enum Command {
    Ensure {
        spec: Box<LlamaSpec>,
        reply: EnsureReply,
    },
    Started {
        id: String,
        generation: u64,
        pool: Arc<LlamaPool>,
        child: Box<ChildHandle>,
        log_path: PathBuf,
        /// `estimate_vram_mb` of the spec the child was started for, measured
        /// on the task that spawned it rather than on the actor.
        estimated_vram_mb: Option<u64>,
    },
    StartFailed {
        id: String,
        generation: u64,
        error: String,
        log_path: Option<PathBuf>,
    },
    Unhealthy {
        id: String,
        generation: u64,
    },
    Lookup {
        id: String,
        reply: oneshot::Sender<Option<Arc<LlamaPool>>>,
    },
    /// The spec the pool under *id* is running with — what a relaunch with a
    /// different placement (`--n-gpu-layers`) has to start from. Read-only:
    /// nothing is started, restarted or stopped by asking.
    Spec {
        id: String,
        reply: oneshot::Sender<Option<LlamaSpec>>,
    },
    Eject {
        id: String,
        reply: oneshot::Sender<Result<String, String>>,
    },
    /// The off-loop eject wait is over and the slot may be freed -- once
    /// nothing it started is still running.
    Ejected {
        id: String,
        generation: u64,
        /// Streams still in flight when the grace ended.
        cut: usize,
        reply: oneshot::Sender<Result<String, String>>,
    },
    /// The child of a slot that was ejected while starting is gone: the slot
    /// is free now.
    ChildGone {
        id: String,
        generation: u64,
    },
    Status {
        reply: oneshot::Sender<Vec<PoolStatus>>,
    },
    Shutdown {
        reply: Option<oneshot::Sender<()>>,
    },
}

/// The command handle. Cheap to clone; dropping it leaves the actor running
/// until [`shutdown`](Self::shutdown), which is what a runtime teardown
/// calls.
#[derive(Clone)]
pub struct LlamaPoolManager {
    tx: mpsc::Sender<Command>,
}

impl Default for LlamaPoolManager {
    fn default() -> Self {
        LlamaPoolManager::new()
    }
}

impl LlamaPoolManager {
    /// Start the actor.
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel(64);
        tokio::spawn(actor(rx, tx.clone()));
        LlamaPoolManager { tx }
    }

    /// A manager whose task is already failing: for tests and for a runtime
    /// that cannot spawn (the same shape, no children).
    pub fn detached() -> Self {
        let (tx, mut rx) = mpsc::channel(1);
        tokio::spawn(async move {
            while let Some(command) = rx.recv().await {
                match command {
                    Command::Ensure { reply, .. } => {
                        let _ = reply.send(Err("the pool manager is not running".into()));
                    }
                    Command::Eject { reply, .. } => {
                        let _ = reply.send(Err("the pool manager is not running".into()));
                    }
                    Command::Status { reply } => {
                        let _ = reply.send(Vec::new());
                    }
                    Command::Lookup { reply, .. } => {
                        let _ = reply.send(None);
                    }
                    Command::Shutdown { reply } => {
                        if let Some(reply) = reply {
                            let _ = reply.send(());
                        }
                        return;
                    }
                    _ => {}
                }
            }
        });
        LlamaPoolManager { tx }
    }

    /// Start (or hand back) the pool for this model. Readiness is waited
    /// for here, with a timeout; the actor keeps serving other commands
    /// while a slow model loads.
    pub async fn ensure(&self, spec: LlamaSpec) -> Result<Arc<LlamaPool>, String> {
        let (reply, answer) = oneshot::channel();
        let timeout = spec.ready_timeout + Duration::from_secs(30);
        self.tx
            .send(Command::Ensure { spec: Box::new(spec), reply })
            .await
            .map_err(|_| "the pool manager is not running".to_string())?;
        match tokio::time::timeout(timeout, answer).await {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => Err("the pool manager dropped the request".into()),
            Err(_) => Err("the model did not become ready in time".into()),
        }
    }

    /// Every pool, ready or not.
    pub async fn status(&self) -> Vec<PoolStatus> {
        let (reply, answer) = oneshot::channel();
        if self.tx.send(Command::Status { reply }).await.is_err() {
            return Vec::new();
        }
        answer.await.unwrap_or_default()
    }

    /// The pool already running under `id`, without starting anything: a
    /// `model_handle` names a pool, it does not describe how to start one.
    pub async fn get(&self, id: &str) -> Option<Arc<LlamaPool>> {
        let (reply, answer) = oneshot::channel();
        self.tx.send(Command::Lookup { id: id.to_string(), reply }).await.ok()?;
        answer.await.ok().flatten()
    }

    /// The `/v1` base URL of the pool running under `id`, without starting one.
    ///
    /// A caller that must *attach* to a server somebody else started — the
    /// Knowledge Graph's lane C hands okfgraph a `llama-server`'s address — asks
    /// this, not [`ensure`](Self::ensure): a handle names a pool, and starting a
    /// second copy on a guess is what §5.1 forbids. `None` is "nothing is
    /// running under that id yet".
    pub async fn url(&self, id: &str) -> Option<String> {
        self.get(id).await.map(|pool| pool.base_url.clone())
    }

    /// Stop one pool: wait for in-flight streams, then cut them (G16).
    /// The `Ok` string notes the streams that had to be cut.
    pub async fn eject(&self, id: &str) -> Result<String, String> {
        let (reply, answer) = oneshot::channel();
        self.tx
            .send(Command::Eject { id: id.to_string(), reply })
            .await
            .map_err(|_| "the pool manager is not running".to_string())?;
        answer.await.unwrap_or_else(|_| Err("the pool manager dropped the request".into()))
    }

    /// The arguments the pool under *id* is running with, without starting,
    /// stopping or restarting anything.
    pub async fn spec(&self, id: &str) -> Option<LlamaSpec> {
        let (reply, answer) = oneshot::channel();
        self.tx.send(Command::Spec { id: id.to_string(), reply }).await.ok()?;
        answer.await.ok().flatten()
    }

    /// Move one pool on or off the GPU: stop the server and start it again on
    /// the port it had, with `--n-gpu-layers *gpu_layers*` (`None` is
    /// llama.cpp's own default, `Some(0)` is the CPU).
    ///
    /// This is M8's `VramPolicy::{PinGpu, DemoteCpu}` made real, and it is the
    /// only way a placement changes: nothing here happens on a load that did
    /// not ask for it, and a pool with no policy set is never touched. The stop
    /// is the actor's own eject — in-flight streams get their G16 grace, the
    /// child is reaped before the slot is freed (G19) — so the port is free
    /// when the replacement starts. The `Ok` string is the sentence a status
    /// line shows.
    pub async fn relaunch_with_gpu_layers(
        &self,
        id: &str,
        gpu_layers: Option<i32>,
    ) -> Result<String, String> {
        let Some(mut spec) = self.spec(id).await else {
            return Err(format!("no llama-server pool is running under '{id}'"));
        };
        if spec.gpu_layers == gpu_layers {
            return Ok(format!("{id}: already started with {} GPU layer(s)", layers_word(gpu_layers)));
        }
        self.eject(id).await?;
        spec.gpu_layers = gpu_layers;
        // The port the old server was on: every client already handed out is
        // pinned to it, so the replacement has to come up on the same address.
        self.ensure(spec).await?;
        Ok(format!("{id}: restarted with {} GPU layer(s)", layers_word(gpu_layers)))
    }

    /// Stop everything (runtime teardown, §4.1: five seconds).
    pub async fn shutdown(&self) {
        let (reply, answer) = oneshot::channel();
        if self.tx.send(Command::Shutdown { reply: Some(reply) }).await.is_err() {
            return;
        }
        let _ = tokio::time::timeout(Duration::from_secs(5), answer).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn llama_server_lookup_finds_weaves_installer_layout_first() {
        // Two homes: on Unix the installer's folder `bin/llama-server/` and a
        // flat binary `bin/llama-server` are the same path and cannot coexist.
        let dir = tempfile::TempDir::new().unwrap();
        let name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
        let installed_home = dir.path().join("installed");
        let installed =
            installed_home.join(".weave").join("silk").join("bin").join("llama-server").join(name);
        let flat_home = dir.path().join("flat");
        let flat = flat_home.join(".weave").join("silk").join("bin").join(name);
        let on_path_dir = dir.path().join("pathdir");
        let on_path = on_path_dir.join(name);
        for file in [&installed, &flat, &on_path] {
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, b"").unwrap();
        }
        let path_var = std::env::join_paths([&on_path_dir]).unwrap();
        let explicit = dir.path().join("chosen-llama-server");
        std::fs::write(&explicit, b"").unwrap();

        assert_eq!(
            resolve_llama_server(Some(&explicit), Some(&installed_home), Some(&path_var)),
            Some(explicit.clone())
        );
        let missing = dir.path().join("no-such-llama-server");
        assert_eq!(
            resolve_llama_server(Some(&missing), Some(&installed_home), Some(&path_var)),
            Some(installed.clone())
        );
        assert_eq!(resolve_llama_server(None, Some(&flat_home), Some(&path_var)), Some(flat.clone()));
        let empty_home = dir.path().join("empty");
        assert_eq!(resolve_llama_server(None, Some(&empty_home), Some(&path_var)), Some(on_path));
        assert_eq!(resolve_llama_server(None, Some(&empty_home), None), None);
    }

    /// A GGUF file whose header says what it holds, plus *weights* bytes of
    /// tensor data: what `estimate_vram_mb` reads.
    fn gguf_file(dir: &Path, weights: usize) -> PathBuf {
        let path = dir.join("qwen3-8b.gguf");
        let mut file = std::fs::File::create(&path).unwrap();
        let kvs = [
            crate::gguf::pack_kv_int("qwen3.context_length", 8192),
            crate::gguf::pack_kv_int("qwen3.block_count", 32),
            crate::gguf::pack_kv_int("qwen3.embedding_length", 4096),
            crate::gguf::pack_kv_int("qwen3.attention.head_count", 32),
            crate::gguf::pack_kv_int("qwen3.attention.head_count_kv", 8),
        ];
        file.write_all(&crate::gguf::pack_header(0, kvs.len() as u64, 3)).unwrap();
        for kv in kvs {
            file.write_all(&kv).unwrap();
        }
        file.write_all(&vec![0u8; weights]).unwrap();
        file.flush().unwrap();
        path
    }

    /// Silk's stem rule, not the platform's: a Windows path read on Unix keeps
    /// its stem, so the pool id is the same on every platform.
    #[test]
    fn the_model_stem_splits_both_separators_and_keeps_the_name() {
        assert_eq!(model_stem(Path::new("/models/qwen3-8b.gguf")), "qwen3-8b");
        assert_eq!(model_stem(Path::new(r"C:\models\bge-m3.gguf")), "bge-m3");
        assert_eq!(model_stem(Path::new("/models/.hidden")), ".hidden");
        assert_eq!(model_stem(Path::new("")), "model");
    }

    /// The estimate is the file's own numbers: its length for the weights and
    /// its header for the KV cache, at the spec's window and slot count. An
    /// unreadable file is `None` — never a zero a budget would read as free.
    #[test]
    fn a_models_estimate_comes_from_its_file_and_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = gguf_file(dir.path(), 1_048_576);
        let mut spec = LlamaSpec::new(&path).with_slots(2);
        spec.context_length = Some(8192);
        let meta = crate::gguf::read_gguf_meta(&path).expect("the fixture is a GGUF header");
        let expected = crate::gguf::VramEstimate {
            weights_bytes: std::fs::metadata(&path).unwrap().len(),
            kv_bytes_per_slot: crate::gguf::kv_bytes_per_slot(&meta, 8192, "f16"),
            slots: 2,
        };
        assert_eq!(estimate_vram_mb(&spec), Some(expected.total_mib()));
        assert!(estimate_vram_mb(&spec).unwrap() >= 1, "at least the weights are counted");

        // No context in the spec: the file's own window is used, not a guess.
        spec.context_length = None;
        assert_eq!(estimate_vram_mb(&spec), Some(expected.total_mib()));

        // A file that is not there has no estimate at all.
        assert_eq!(estimate_vram_mb(&LlamaSpec::new(dir.path().join("missing.gguf"))), None);
        // An empty one is not a model either.
        let empty = dir.path().join("empty.gguf");
        std::fs::write(&empty, b"").unwrap();
        assert_eq!(estimate_vram_mb(&LlamaSpec::new(&empty)), None);
    }

    /// Where a pool is, said from its own facts: a server with no offloaded
    /// layer is on the CPU whatever its build can do, and otherwise the backend
    /// llama.cpp printed decides. Nothing is inferred from the model's name.
    #[test]
    fn a_pools_device_is_its_backend_and_its_offload() {
        assert_eq!(ready_status().device(), "cuda");
        assert_eq!(PoolStatus { backend: "Vulkan".into(), ..ready_status() }.device(), "vulkan");
        assert_eq!(PoolStatus { backend: "Metal".into(), ..ready_status() }.device(), "metal");
        assert_eq!(PoolStatus { backend: "DML".into(), ..ready_status() }.device(), "dml");
        assert_eq!(PoolStatus { backend: "DirectML".into(), ..ready_status() }.device(), "dml");
        assert_eq!(PoolStatus { backend: "CPU".into(), ..ready_status() }.device(), "cpu");
        assert_eq!(
            PoolStatus { backend: String::new(), ..ready_status() }.device(),
            "unknown",
            "a binary that has said nothing is not a CPU build, it is unanswered"
        );
        // Demoted: the backend still says CUDA, the arguments say otherwise.
        assert_eq!(PoolStatus { gpu_layers: Some(0), ..ready_status() }.device(), "cpu");
    }

    /// The placement control the VRAM manager drives: nothing is restarted for
    /// a pool that is not running, and a manager with no such pool is an error
    /// with a sentence rather than a silent success.
    #[tokio::test]
    async fn a_relaunch_that_names_no_pool_is_refused() {
        let manager = LlamaPoolManager::detached();
        assert_eq!(manager.spec("gguf:none").await, None);
        let error = manager.relaunch_with_gpu_layers("gguf:none", Some(0)).await.unwrap_err();
        assert_eq!(error, "no llama-server pool is running under 'gguf:none'");
        manager.shutdown().await;
    }

    /// The spec a pool is running with is readable without touching it: what a
    /// relaunch starts from is the arguments the server already has.
    #[tokio::test]
    async fn the_spec_a_pool_runs_with_can_be_read() {
        let spec = LlamaSpec::new("C:\\models\\qwen3-8b.gguf").with_slots(3);
        let mut pools = HashMap::new();
        pools.insert(spec.id.clone(), seeded(&spec, PoolState::Ready, 1, Some(sleeper_child())));
        let id = spec.id.clone();
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(actor_with(rx, tx.clone(), pools));

        let (reply, answer) = oneshot::channel();
        tx.send(Command::Spec { id: id.clone(), reply }).await.unwrap();
        let read = tokio::time::timeout(Duration::from_millis(500), answer)
            .await
            .expect("the actor answers a spec lookup")
            .expect("a spec reply");
        assert_eq!(read, Some(spec));

        // A pool that is on its way out has no spec to hand out: the relaunch
        // that would start from it has to wait for the eject.
        let (reply, answer) = oneshot::channel();
        tx.send(Command::Spec { id: "gguf:absent".to_string(), reply }).await.unwrap();
        assert_eq!(answer.await.unwrap(), None);
        let _ = tx.send(Command::Shutdown { reply: None }).await;
    }

    #[test]
    fn the_arguments_are_the_ones_llama_cpp_documents() {
        let mut spec = LlamaSpec::new("C:\\models\\qwen3-8b.gguf");
        spec = spec.with_slots(4).with_context(32768);
        spec.gpu_layers = Some(-1);
        spec.mmproj = Some(PathBuf::from("mmproj.gguf"));
        spec.extra_args = vec!["--flash-attn".into(), "on".into()];
        let args = spec.args(51234);
        assert_eq!(args[0], "--model");
        assert_eq!(args[1], "C:\\models\\qwen3-8b.gguf");
        assert!(args.windows(2).any(|w| w == ["--host", "127.0.0.1"]));
        assert!(args.windows(2).any(|w| w == ["--port", "51234"]));
        assert!(args.windows(2).any(|w| w == ["--ctx-size", "32768"]));
        assert!(args.windows(2).any(|w| w == ["--parallel", "4"]));
        assert!(args.windows(2).any(|w| w == ["--n-gpu-layers", "-1"]));
        assert!(args.windows(2).any(|w| w == ["--cache-type-k", "f16"]));
        assert!(args.windows(2).any(|w| w == ["--mmproj", "mmproj.gguf"]));
        assert!(args.ends_with(&["--flash-attn".to_string(), "on".to_string()]));
        assert!(args.windows(2).any(|w| w == ["--alias", "qwen3-8b"]));
    }

    #[test]
    fn one_slot_sends_no_parallel_flag() {
        let spec = LlamaSpec::new("m.gguf");
        assert!(!spec.args(1).contains(&"--parallel".to_string()));
        assert!(!spec.args(1).contains(&"--embeddings".to_string()));
        assert!(LlamaSpec::new("m.gguf").embedding(true).args(1).contains(&"--embeddings".to_string()));
    }

    #[test]
    fn a_pool_id_is_readable() {
        assert_eq!(LlamaSpec::new("C:\\models\\qwen3-8b.gguf").id, "gguf:qwen3-8b");
        assert_eq!(LlamaSpec::new("/models/nomic.gguf").id, "gguf:nomic");
    }

    #[test]
    fn the_version_line_is_read() {
        let version =
            parse_version("version: 4692 (d2b4d1c)\nbuilt with Clang for x86_64-windows\nCUDA 12.4");
        assert_eq!(version.build, Some(4692));
        assert_eq!(version.backend, "CUDA");
        assert!(version.line.starts_with("version:"));
        assert!(!version.has_systemone());
        assert!(parse_version("version: 11361 (abc)").has_systemone());
        // The semver line: the build is in the parentheses.
        let semver = parse_version(
            "version: 1.1.0-dev (build 12870, commit c2d2fc6a1)\nbuilt with Clang 22.1.8 for Windows x86_64",
        );
        assert_eq!(semver.build, Some(12870));
        assert!(semver.has_systemone());
    }

    #[test]
    fn the_backend_library_beside_the_binary_names_the_backend() {
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("llama-server.exe");
        std::fs::write(&binary, b"").unwrap();
        assert_eq!(backend_library_beside(&binary), None);
        std::fs::write(dir.path().join("ggml-cuda.dll"), b"").unwrap();
        assert_eq!(backend_library_beside(&binary).as_deref(), Some("CUDA"));
    }

    #[test]
    fn a_build_number_with_a_b_and_a_plain_cpu_build_are_read() {
        let version = parse_version("llama-server b4692\n");
        assert_eq!(version.build, Some(4692));
        assert_eq!(version.backend, "CPU");
        assert_eq!(parse_version("nothing useful").build, None);
    }

    #[test]
    fn a_silent_binary_is_read_from_the_engine_manifest_beside_it() {
        // LM Studio's server prints nothing for `--version`; its manifests
        // do not, and the gate needs the build to decide on D3 routes.
        let dir = tempfile::tempdir().unwrap();
        let binary = dir.path().join("llama-server.exe");
        std::fs::write(&binary, b"").unwrap();
        assert_eq!(sibling_version(&binary), None);
        std::fs::write(
            dir.path().join("display-data.json"),
            r#"[["en",{"releaseNotes":[{"version":"2.73.0","releaseNotes":"- llama.cpp release b12270 (commit 494d0f47b)\n"}]}]]"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("backend-manifest.json"),
            r#"{"version": "2.73.0", "engine": "llama.cpp", "gpu": {"make": "Nvidia", "framework": "CUDA"}}"#,
        )
        .unwrap();
        let version = sibling_version(&binary).expect("the manifests name the build");
        assert_eq!(version.build, Some(12270));
        assert_eq!(version.backend, "CUDA");
        assert!(version.has_systemone(), "b12270 has the D3 routes");

        // A binary that prints `version: 1` still gets the real build from
        // the manifest beside it.
        let printed = parse_version("version: 1 (cb295bf)\nbuilt with MSVC 19.44.35228.0 for x64");
        assert_eq!(printed.build, Some(1));
        let merged = prefer_manifest(printed, sibling_version(&binary));
        assert_eq!(merged.build, Some(12270));
        assert_eq!(merged.backend, "CUDA");
        // With no manifest, the printed line stands.
        let alone = prefer_manifest(parse_version("version: 4692 (abc)"), None);
        assert_eq!(alone.build, Some(4692));
        assert_eq!(alone.backend, "CPU");
    }

    #[test]
    fn the_log_tail_is_the_last_lines() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("llama.log");
        let text: String = (0..80).map(|i| format!("line {i}\n")).collect();
        std::fs::write(&path, text).unwrap();
        let tail = read_log_tail(&path);
        assert_eq!(tail.lines().count(), LOG_TAIL_LINES);
        assert!(tail.ends_with("line 79"));
        assert!(read_log_tail(&dir.path().join("missing.log")).is_empty());
    }

    #[test]
    fn a_status_line_says_the_important_facts() {
        let status = ready_status();
        let line = status.describe();
        assert!(line.contains("ready"));
        assert!(line.contains("2 slot(s)"));
        assert!(line.contains("CUDA"));
        assert!(line.contains("b4692"));
        assert!(line.contains("1 restart(s)"));
    }

    /// One ready pool's row, which is what a `pool_info` publishes.
    fn ready_status() -> PoolStatus {
        PoolStatus {
            id: "gguf:qwen3-8b".into(),
            model: "qwen3-8b".into(),
            model_path: PathBuf::from("qwen3-8b.gguf"),
            url: "http://127.0.0.1:1/v1".into(),
            state: PoolState::Ready,
            slots: 2,
            restarts: 1,
            backend: "CUDA".into(),
            build: Some(4692),
            affinity: AffinityReport { slots: 2, ..Default::default() },
            in_flight: 1,
            pid: Some(4242),
            gpu_layers: Some(33),
            estimated_vram_mb: Some(6144),
            log_tail: String::new(),
            error: None,
        }
    }

    /// The serialized state is `as_str()`'s word: a `pool_info` published
    /// before this type was `Serialize` reads the same, and a person reading the
    /// wire sees one vocabulary rather than two.
    #[test]
    fn a_pool_state_serializes_as_the_word_it_reports() {
        for state in [
            PoolState::Starting,
            PoolState::Ready,
            PoolState::Restarting,
            PoolState::Failed,
            PoolState::Stopping,
            PoolState::Stopped,
        ] {
            let json = serde_json::to_value(state).expect("a state is a string");
            assert_eq!(json, J::String(state.as_str().to_string()), "{state:?}");
            let read: PoolState = serde_json::from_value(json).expect("and it reads back");
            assert_eq!(read, state);
        }
    }

    /// The whole `pool_info` map, as `silk-nodes` publishes it: the affinity
    /// report under the name the wire has always used, and an empty tail as
    /// `null` rather than an empty string.
    #[test]
    fn a_pool_status_is_the_pool_info_wire() {
        let json = serde_json::to_value(ready_status()).expect("a pool status is serializable");
        assert_eq!(json["id"], "gguf:qwen3-8b");
        assert_eq!(json["state"], "ready");
        assert_eq!(json["build"], J::from(4692));
        assert_eq!(json["session_affinity"]["slots"], J::from(2));
        assert_eq!(json["session_affinity"]["grouping_rate"], J::Null, "unmeasured is null");
        assert_eq!(json["log_tail"], J::Null, "an empty tail is nothing to report");
        assert_eq!(json["error"], J::Null);
        assert!(json.get("affinity").is_none(), "the wire has one name for it");
        let failed = serde_json::to_value(PoolStatus {
            log_tail: "port 8080 busy".into(),
            error: Some("the server exited".into()),
            ..ready_status()
        })
        .expect("serializable");
        assert_eq!(failed["log_tail"], "port 8080 busy");
        assert_eq!(failed["error"], "the server exited");
    }

    /// A pool that is not running has no address: `url` answers `None` rather
    /// than starting one.
    #[tokio::test]
    async fn an_address_is_only_reported_for_a_pool_that_is_running() {
        let manager = LlamaPoolManager::detached();
        assert_eq!(manager.url("gguf:qwen3-8b").await, None);
        assert!(manager.get("gguf:qwen3-8b").await.is_none());
    }

    #[test]
    fn a_pool_hands_a_conversation_its_slot_and_cache_prompt() {
        let spec = LlamaSpec::new("m.gguf").with_slots(2);
        let pool = LlamaPool::new(&spec, 1234, LlamaVersion::default());
        let fields = pool.request_fields("conv-a");
        assert_eq!(fields.get("cache_prompt"), Some(&J::Bool(true)));
        let slot = fields.get("id_slot").unwrap().as_u64();
        assert!(slot.is_some());
        // The same conversation keeps it, and can be released.
        assert_eq!(pool.request_fields("conv-a").get("id_slot").cloned(), fields.get("id_slot").cloned());
        assert!(pool.release_conversation("conv-a"));
        assert_eq!(pool.affinity().bound, 0);
    }

    #[test]
    fn the_in_flight_count_goes_up_and_down() {
        let spec = LlamaSpec::new("m.gguf");
        let pool = LlamaPool::new(&spec, 1234, LlamaVersion::default());
        {
            let _guard = pool.begin_request();
            assert_eq!(pool.in_flight(), 1);
        }
        assert_eq!(pool.in_flight(), 0);
    }

    #[tokio::test]
    async fn a_detached_manager_answers_with_the_error_it_has() {
        let manager = LlamaPoolManager::detached();
        assert!(manager.status().await.is_empty());
        let error = match manager.ensure(LlamaSpec::new("m.gguf")).await {
            Ok(_) => panic!("a detached manager cannot start a pool"),
            Err(error) => error,
        };
        assert!(error.contains("not running"), "{error}");
        assert!(manager.eject("gguf:m").await.is_err());
        manager.shutdown().await;
    }

    // -- the actor's eject, without a server --------------------------------

    /// A real child for a seeded pool, so the eject's kill path runs against
    /// a process rather than a stub.
    fn sleeper_child() -> ChildHandle {
        let child =
            process::spawn(SpawnPolicy::FailClosed, sleeper, "the test sleeper").expect("a sleeper child");
        ChildHandle { child }
    }

    /// A child that lives longer than the test that made it.
    fn sleeper() -> tokio::process::Command {
        #[cfg(windows)]
        {
            let mut command = tokio::process::Command::new("cmd");
            command.args(["/c", "ping -n 30 127.0.0.1 > NUL"]);
            command
        }
        #[cfg(not(windows))]
        {
            let mut command = tokio::process::Command::new("sleep");
            command.arg("30");
            command
        }
    }

    fn seeded(spec: &LlamaSpec, state: PoolState, generation: u64, child: Option<ChildHandle>) -> Managed {
        Managed {
            pool: placeholder_pool(spec),
            spec: spec.clone(),
            log_path: PathBuf::new(),
            log_temp: false,
            child,
            recovery: Recovery::new(MAX_RESTARTS, RESTART_WINDOW),
            state,
            error: None,
            previous_error: None,
            // A seeded pool was never spawned here, so nothing measured it.
            estimated_vram_mb: None,
            installed: if spec.port == 0 {
                None
            } else {
                Some(Installed { port: spec.port, spec: spec.clone() })
            },
            watched: Arc::new(AtomicBool::new(true)),
            generation,
            // A seeded `Starting` pool is what the actor holds between
            // `spawn_pool` and `Started`: its start has not reported yet.
            start_in_flight: matches!(state, PoolState::Starting | PoolState::Restarting),
            reaping: false,
            pending_eject: None,
        }
    }

    #[tokio::test]
    async fn an_eject_wait_does_not_stall_other_pool_requests() {
        let spec_a = LlamaSpec::new("C:\\models\\a.gguf");
        let spec_b = LlamaSpec::new("C:\\models\\b.gguf");
        let mut pools = HashMap::new();
        pools.insert(spec_a.id.clone(), seeded(&spec_a, PoolState::Ready, 1, Some(sleeper_child())));
        pools.insert(spec_b.id.clone(), seeded(&spec_b, PoolState::Ready, 2, None));
        let pool_a = pools.get(&spec_a.id).unwrap().pool.clone();
        let stream = pool_a.begin_request_shared();
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(actor_with(rx, tx.clone(), pools));

        let (eject_reply, eject_answer) = oneshot::channel();
        tx.send(Command::Eject { id: spec_a.id.clone(), reply: eject_reply }).await.unwrap();

        // The eject is now in its G16 grace (a stream is held). The actor
        // must still answer the *other* pool while that wait runs.
        let (status_reply, status_answer) = oneshot::channel();
        tx.send(Command::Status { reply: status_reply }).await.unwrap();
        let statuses = tokio::time::timeout(Duration::from_millis(500), status_answer)
            .await
            .expect("the actor must answer while an eject waits")
            .expect("a status reply");
        assert_eq!(statuses.len(), 1, "the stopping pool is not reported");
        assert_eq!(statuses[0].id, spec_b.id);
        assert_eq!(statuses[0].state, PoolState::Ready);

        // The closed slot is not handed out either.
        let (lookup_reply, lookup_answer) = oneshot::channel();
        tx.send(Command::Lookup { id: spec_a.id.clone(), reply: lookup_reply }).await.unwrap();
        let found = tokio::time::timeout(Duration::from_millis(500), lookup_answer)
            .await
            .expect("the actor must answer a lookup while an eject waits")
            .expect("a lookup reply");
        assert!(found.is_none(), "a stopping pool is no longer routable");

        drop(stream);
        let note = tokio::time::timeout(Duration::from_secs(2), eject_answer)
            .await
            .expect("the eject finishes once the stream ends")
            .expect("an eject reply");
        assert!(note.is_ok(), "{note:?}");

        let _ = tx.send(Command::Shutdown { reply: None }).await;
    }

    #[tokio::test]
    async fn an_eject_of_a_starting_pool_holds_the_slot_until_its_start_reports() {
        // G19: an eject of a pool that was still `Starting` removed the slot
        // and relaunched the ensure queued behind it at once, while the first
        // `spawn_pool` still owned its child -- which is only killed when its
        // stale `Started` arrives. With a fixed port the relaunch met the old
        // server on it, contradicting "two servers never share an id (or a
        // fixed port)".
        let dir = tempfile::tempdir().unwrap();
        let args_file = dir.path().join("args.txt");
        let binary = fake_llama_server(dir.path(), &args_file);
        let _health = FakeHealth::start(args_file.clone());
        // A fixed port, as a pool that has already handed clients an address
        // has: the port is read off a socket this test then closes, because
        // searching for a free one and binding it again leaves a window for a
        // parallel test to take it.
        let port = {
            let probe = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("a free port");
            probe.local_addr().expect("the address").port()
        };
        let mut spec = LlamaSpec::new(dir.path().join("ejecting.gguf")).with_binary(&binary);
        spec.port = port;
        spec.ready_timeout = Duration::from_secs(20);
        spec.log_path = Some(dir.path().join("llama.log"));

        // What the actor holds between `spawn_pool` and `Started`: a slot that
        // is starting, with no child yet.
        let mut pools = HashMap::new();
        pools.insert(spec.id.clone(), seeded(&spec, PoolState::Starting, 1, None));
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(actor_with(rx, tx.clone(), pools));

        let (eject_reply, eject_answer) = oneshot::channel();
        tx.send(Command::Eject { id: spec.id.clone(), reply: eject_reply }).await.unwrap();
        let (ensure_reply, mut ensure_answer) = oneshot::channel();
        tx.send(Command::Ensure { spec: Box::new(spec.clone()), reply: ensure_reply }).await.unwrap();

        // Nothing may be relaunched while the old start still owns its child.
        let mut eject_answer = eject_answer;
        assert!(
            tokio::time::timeout(Duration::from_millis(300), &mut ensure_answer).await.is_err(),
            "the re-request must wait for the in-flight start"
        );
        assert!(
            announced_ports(&args_file).is_empty(),
            "a second server was spawned while the first was still starting: {:?}",
            announced_ports(&args_file)
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(1), &mut eject_answer).await.is_err(),
            "the eject cannot be over while the server it started is still running"
        );

        // The in-flight start reports late. Its child is killed and reaped,
        // and only then is the slot freed for the relaunch -- so the relaunch
        // is the only server that ever holds the fixed port.
        let started = Arc::new(LlamaPool::new(&spec, port, LlamaVersion::default()));
        tx.send(Command::Started {
            id: spec.id.clone(),
            generation: 1,
            pool: started,
            child: Box::new(sleeper_child()),
            log_path: spec.log_path.clone().unwrap(),
            estimated_vram_mb: None,
        })
        .await
        .unwrap();

        let replied = tokio::time::timeout(Duration::from_secs(10), &mut ensure_answer)
            .await
            .expect("the relaunch starts once the old start is gone")
            .expect("an ensure reply");
        let pool = replied.expect("the relaunch must come up on the fixed port");
        assert_eq!(pool.port, port, "the relaunch keeps the pool's port");
        let note = tokio::time::timeout(Duration::from_secs(5), &mut eject_answer)
            .await
            .expect("the eject is answered once its server is gone")
            .expect("an eject reply");
        assert!(note.is_ok(), "{note:?}");
        assert_eq!(announced_ports(&args_file), vec![port], "one child, on the pool's port");
        let _ = tx.send(Command::Shutdown { reply: None }).await;
    }

    #[tokio::test]
    async fn a_relaunch_waits_for_the_pool_it_replaces() {
        let missing = std::env::temp_dir().join("silk-no-such-llama-server");
        let spec = LlamaSpec::new("slow.gguf").with_binary(missing);
        let mut pools = HashMap::new();
        pools.insert(spec.id.clone(), seeded(&spec, PoolState::Ready, 1, Some(sleeper_child())));
        let pool = pools.get(&spec.id).unwrap().pool.clone();
        let stream = pool.begin_request_shared();
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(actor_with(rx, tx.clone(), pools));

        let (eject_reply, eject_answer) = oneshot::channel();
        tx.send(Command::Eject { id: spec.id.clone(), reply: eject_reply }).await.unwrap();
        let (ensure_reply, mut ensure_answer) = oneshot::channel();
        tx.send(Command::Ensure { spec: Box::new(spec.clone()), reply: ensure_reply }).await.unwrap();

        // While the old process is still stopping, the relaunch is queued
        // rather than started alongside it.
        assert!(
            tokio::time::timeout(Duration::from_millis(100), &mut ensure_answer).await.is_err(),
            "the relaunch must wait for the eject to finish"
        );

        drop(stream);
        let result = tokio::time::timeout(Duration::from_secs(5), ensure_answer)
            .await
            .expect("the relaunch is answered after the eject")
            .expect("an ensure reply");
        match result {
            Ok(_) => panic!("the missing llama-server cannot start"),
            Err(error) => assert!(error.contains("could not start"), "{error}"),
        }
        let note = eject_answer.await.expect("an eject reply");
        assert!(note.is_ok(), "{note:?}");

        // Waited for, so the actor is really gone (and has swept the temp
        // log the failed relaunch wrote) before the test ends.
        let (shutdown_reply, shutdown_answer) = oneshot::channel();
        let _ = tx.send(Command::Shutdown { reply: Some(shutdown_reply) }).await;
        let _ = shutdown_answer.await;
    }

    // -- the port, the retry, the temp log: a fake server and its /health --

    /// A stand-in for `llama-server`: it answers `--version` and then stays
    /// alive, appending the arguments it was given to `args_file`. Appending
    /// is the point: on a restart the second `--port` sits below the first,
    /// so a test can see whether the pool moved. `/health` is served by the
    /// test ([`FakeHealth`]), only on the port the fake announced.
    fn fake_llama_server(dir: &Path, args_file: &Path) -> PathBuf {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let path = dir.join("fake-llama-server");
            let body = format!(
                "#!/bin/sh\n\
                 if [ \"$1\" = \"--version\" ]; then echo 'version: 12870'; exit 0; fi\n\
                 printf '%s\\n' \"$@\" >> '{args}'\n\
                 exec sleep 30\n",
                args = args_file.display()
            );
            std::fs::write(&path, body).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
            path
        }
        #[cfg(windows)]
        {
            let path = dir.join("fake-llama-server.bat");
            let body = format!(
                "@echo off\r\n\
                 if \"%~1\"==\"--version\" (\r\n\
                 echo version: 12870\r\n\
                 exit /b 0\r\n\
                 )\r\n\
                 echo %* >> \"{args}\"\r\n\
                 ping -n 30 127.0.0.1 > NUL\r\n",
                args = args_file.display()
            );
            std::fs::write(&path, body).unwrap();
            path
        }
    }

    /// A binary that only exits, the way a server that cannot bind its port
    /// does.
    fn failing_llama_server(dir: &Path) -> PathBuf {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let path = dir.join("failing-llama-server");
            std::fs::write(&path, "#!/bin/sh\nexit 1\n").unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
            path
        }
        #[cfg(windows)]
        {
            let path = dir.join("failing-llama-server.bat");
            std::fs::write(&path, "@exit /b 1\r\n").unwrap();
            path
        }
    }

    /// Every `--port N` a fake server recorded, in the order it started.
    fn announced_ports(args_file: &Path) -> Vec<u16> {
        let Ok(text) = std::fs::read_to_string(args_file) else { return Vec::new() };
        text.split_whitespace()
            .collect::<Vec<_>>()
            .windows(2)
            .filter(|pair| pair[0] == "--port")
            .filter_map(|pair| pair[1].parse::<u16>().ok())
            .collect()
    }

    async fn wait_for_ports(args_file: &Path, count: usize, within: Duration) -> Vec<u16> {
        let deadline = Instant::now() + within;
        loop {
            let ports = announced_ports(args_file);
            if ports.len() >= count || Instant::now() >= deadline {
                return ports;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// A `/health` endpoint for whatever port the fake server announced.
    /// Owned by the test and aborted on drop.
    struct FakeHealth {
        task: tokio::task::JoinHandle<()>,
    }

    impl Drop for FakeHealth {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    impl FakeHealth {
        fn start(args_file: PathBuf) -> FakeHealth {
            let task = tokio::spawn(async move {
                let mut bound: Option<u16> = None;
                loop {
                    if let Some(port) = announced_ports(&args_file).last().copied() {
                        if bound != Some(port) {
                            if let Ok(listener) = tokio::net::TcpListener::bind(("127.0.0.1", port)).await {
                                bound = Some(port);
                                tokio::spawn(async move {
                                    let body = "{\"status\":\"ok\"}";
                                    loop {
                                        let Ok((mut stream, _)) = listener.accept().await else { return };
                                        let response = format!(
                                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                                             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                            body.len()
                                        );
                                        use tokio::io::AsyncWriteExt;
                                        let _ = stream.write_all(response.as_bytes()).await;
                                        let _ = stream.shutdown().await;
                                    }
                                });
                            }
                        }
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            });
            FakeHealth { task }
        }
    }

    /// The temp log `start_pool` picks when the caller named none.
    fn temp_log_of(spec: &LlamaSpec) -> PathBuf {
        std::env::temp_dir().join(format!("silk-llama-{}.log", sanitize(&spec.id)))
    }

    async fn ensure(tx: &mpsc::Sender<Command>, spec: &LlamaSpec) -> Result<Arc<LlamaPool>, String> {
        let (reply, answer) = oneshot::channel();
        tx.send(Command::Ensure { spec: Box::new(spec.clone()), reply }).await.expect("a live actor");
        answer.await.expect("an ensure reply")
    }

    async fn statuses(tx: &mpsc::Sender<Command>) -> Vec<PoolStatus> {
        let (reply, answer) = oneshot::channel();
        tx.send(Command::Status { reply }).await.expect("a live actor");
        answer.await.expect("a status reply")
    }

    async fn wait_for_state(
        tx: &mpsc::Sender<Command>,
        id: &str,
        state: PoolState,
        within: Duration,
    ) -> Option<PoolStatus> {
        let deadline = Instant::now() + within;
        loop {
            let found = statuses(tx).await.into_iter().find(|row| row.id == id && row.state == state);
            if found.is_some() || Instant::now() >= deadline {
                return found;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    async fn lookup(tx: &mpsc::Sender<Command>, id: &str) -> Option<Arc<LlamaPool>> {
        let (reply, answer) = oneshot::channel();
        tx.send(Command::Lookup { id: id.to_string(), reply }).await.expect("a live actor");
        answer.await.expect("a lookup reply")
    }

    #[tokio::test]
    async fn a_restart_reuses_the_port_the_pool_started_on() {
        // Bug: the pool's spec kept `port: 0`, so a restart picked a fresh
        // free port and every client already handed out pointed at a dead
        // one forever.
        let dir = tempfile::tempdir().unwrap();
        let args_file = dir.path().join("args.txt");
        let binary = fake_llama_server(dir.path(), &args_file);
        let _health = FakeHealth::start(args_file.clone());
        let mut spec = LlamaSpec::new(dir.path().join("port-kept.gguf")).with_binary(&binary);
        spec.ready_timeout = Duration::from_secs(20);
        spec.log_path = Some(dir.path().join("llama.log"));

        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(actor_with(rx, tx.clone(), HashMap::new()));
        let pool = ensure(&tx, &spec).await.expect("the fake server must come up");
        let port = pool.port;
        assert_ne!(port, 0, "a pool records the port it was given");
        assert_eq!(pool.base_url, format!("http://127.0.0.1:{port}/v1"));

        // The first start of a fresh actor is generation 1. Its death starts
        // generation 2 from the spec the pool kept.
        tx.send(Command::Unhealthy { id: spec.id.clone(), generation: 1 }).await.unwrap();
        let ports = wait_for_ports(&args_file, 2, Duration::from_secs(10)).await;
        assert_eq!(ports, vec![port, port], "a restart must reuse the pool's port, not move");
        let ready = wait_for_state(&tx, &spec.id, PoolState::Ready, Duration::from_secs(10)).await;
        assert!(ready.is_some(), "the restarted pool must be ready again on the same port");
        let _ = tx.send(Command::Shutdown { reply: None }).await;
    }

    #[tokio::test]
    async fn a_restart_keeps_the_client_the_pool_already_handed_out() {
        // Bug: the restart installed a new `Arc<LlamaPool>`, so a `SlotClient`
        // taken before it held the old base URL (and the old health flag) and
        // failed for good.
        let dir = tempfile::tempdir().unwrap();
        let args_file = dir.path().join("args.txt");
        let binary = fake_llama_server(dir.path(), &args_file);
        let _health = FakeHealth::start(args_file.clone());
        let mut spec = LlamaSpec::new(dir.path().join("client-kept.gguf")).with_binary(&binary);
        spec.ready_timeout = Duration::from_secs(20);
        spec.log_path = Some(dir.path().join("llama.log"));

        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(actor_with(rx, tx.clone(), HashMap::new()));
        let pool = ensure(&tx, &spec).await.expect("the fake server must come up");
        let handed_out = pool.client();
        let url = handed_out.base_url().to_string();

        tx.send(Command::Unhealthy { id: spec.id.clone(), generation: 1 }).await.unwrap();
        let ready = wait_for_state(&tx, &spec.id, PoolState::Ready, Duration::from_secs(10)).await;
        assert!(ready.is_some(), "the restarted pool must be ready again");
        let again = lookup(&tx, &spec.id).await.expect("the pool is still registered");
        assert!(
            Arc::ptr_eq(&pool, &again),
            "a restart must revive the pool its clients hold, not replace it"
        );
        assert!(pool.is_healthy(), "the revived pool is healthy again");
        assert_eq!(handed_out.base_url(), url, "the client still points where the server listens");
        let _ = tx.send(Command::Shutdown { reply: None }).await;
    }

    #[tokio::test]
    async fn a_port_grabbed_during_a_restart_is_reported_not_moved() {
        let dir = tempfile::tempdir().unwrap();
        let binary = failing_llama_server(dir.path());
        // Another process (this test) is on the pool's port. The port is read
        // off the socket that occupies it: finding a free port and binding it
        // again leaves a window for a parallel test to take it, and then this
        // bind is the one that fails with AddrInUse (Linux CI, 2026-12-01).
        let occupier = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.expect("a free port");
        let port = occupier.local_addr().expect("the address the occupier holds").port();
        tokio::spawn(async move {
            while let Ok((stream, _)) = occupier.accept().await {
                drop(stream);
            }
        });
        let mut spec = LlamaSpec::new(dir.path().join("port-taken.gguf")).with_binary(&binary);
        spec.port = port;
        spec.ready_timeout = Duration::from_secs(10);
        spec.log_path = Some(dir.path().join("llama.log"));
        let mut pools = HashMap::new();
        pools.insert(spec.id.clone(), seeded(&spec, PoolState::Ready, 1, None));
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(actor_with(rx, tx.clone(), pools));

        tx.send(Command::Unhealthy { id: spec.id.clone(), generation: 1 }).await.unwrap();
        let failed = wait_for_state(&tx, &spec.id, PoolState::Failed, Duration::from_secs(10)).await;
        let failed = failed.expect("the pool must report Failed, not move to a new port");
        let error = failed.error.unwrap_or_default();
        assert!(error.contains(&port.to_string()), "the failure names the port: {error}");
        assert!(error.contains("in use"), "the failure says the port was taken: {error}");
        assert_eq!(failed.url, format!("http://127.0.0.1:{port}/v1"), "the address did not move");
        let _ = tx.send(Command::Shutdown { reply: None }).await;
    }

    #[tokio::test]
    async fn a_failed_pool_is_retried_by_ensure() {
        // Bug: `ensure` returned the stored error of a Failed pool forever;
        // the only way out was an eject.
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("llama.log");
        std::fs::write(&log_path, "the first failure: it could not load the weights\n").unwrap();
        let missing = dir.path().join("no-such-llama-server");
        let mut spec = LlamaSpec::new(dir.path().join("retried.gguf")).with_binary(&missing);
        spec.log_path = Some(log_path.clone());
        let mut failed = seeded(&spec, PoolState::Failed, 1, None);
        failed.log_path = log_path.clone();
        // A pool that has already spent its crash budget: each crash inside
        // the window costs one restart.
        failed.recovery = Recovery::new(MAX_RESTARTS, RESTART_WINDOW);
        for _ in 0..MAX_RESTARTS {
            let _ = failed.recovery.observe(Instant::now());
        }
        failed.error = Some(
            "llama-server exited 3 times in 5 minutes; it was not restarted again\n\
             the first failure: it could not load the weights"
                .into(),
        );
        let mut pools = HashMap::new();
        pools.insert(spec.id.clone(), failed);
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(actor_with(rx, tx.clone(), pools));

        let error = match ensure(&tx, &spec).await {
            Ok(_) => panic!("the retry has no binary to start"),
            Err(error) => error,
        };
        assert!(error.contains("could not start"), "ensure must try again, got: {error}");
        assert!(
            error.contains("the first failure: it could not load the weights"),
            "the attempt it retried is still reported: {error}"
        );
        let rows = statuses(&tx).await;
        assert_eq!(rows[0].state, PoolState::Failed);
        assert_eq!(rows[0].restarts, 0, "a retry starts with a fresh restart budget");
        let _ = tx.send(Command::Shutdown { reply: None }).await;
    }

    #[tokio::test]
    async fn the_temp_log_of_an_ejected_pool_is_removed() {
        // Bug: `silk-llama-<id>.log` in the temp directory was never removed,
        // though the LlamaSpec doc promises it goes when the pool stops.
        let dir = tempfile::tempdir().unwrap();
        let args_file = dir.path().join("args.txt");
        let binary = fake_llama_server(dir.path(), &args_file);
        let _health = FakeHealth::start(args_file.clone());
        let mut spec = LlamaSpec::new(dir.path().join("temp-log.gguf")).with_binary(&binary);
        spec.ready_timeout = Duration::from_secs(20);
        let temp_log = temp_log_of(&spec);
        let _ = std::fs::remove_file(&temp_log);
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(actor_with(rx, tx.clone(), HashMap::new()));
        ensure(&tx, &spec).await.expect("the fake server must come up");
        assert!(temp_log.is_file(), "the pool wrote its log to {}", temp_log.display());

        let (reply, answer) = oneshot::channel();
        tx.send(Command::Eject { id: spec.id.clone(), reply }).await.unwrap();
        answer.await.expect("an eject reply").expect("the eject is reported");
        let deadline = Instant::now() + Duration::from_secs(3);
        while temp_log.exists() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(!temp_log.exists(), "the temp log must go with its pool: {}", temp_log.display());
        let _ = tx.send(Command::Shutdown { reply: None }).await;
    }

    #[tokio::test]
    async fn a_log_the_caller_named_is_never_removed() {
        let dir = tempfile::tempdir().unwrap();
        let args_file = dir.path().join("args.txt");
        let binary = fake_llama_server(dir.path(), &args_file);
        let _health = FakeHealth::start(args_file.clone());
        let mut spec = LlamaSpec::new(dir.path().join("given-log.gguf")).with_binary(&binary);
        spec.ready_timeout = Duration::from_secs(20);
        let mine = dir.path().join("my-server.log");
        spec.log_path = Some(mine.clone());
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(actor_with(rx, tx.clone(), HashMap::new()));
        ensure(&tx, &spec).await.expect("the fake server must come up");
        assert!(mine.is_file());

        let (reply, answer) = oneshot::channel();
        tx.send(Command::Eject { id: spec.id.clone(), reply }).await.unwrap();
        answer.await.expect("an eject reply").expect("the eject is reported");
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(mine.is_file(), "a log the caller named is not ours to delete");
        let _ = tx.send(Command::Shutdown { reply: None }).await;
    }

    #[tokio::test]
    async fn a_shutdown_removes_the_temp_logs() {
        let dir = tempfile::tempdir().unwrap();
        let args_file = dir.path().join("args.txt");
        let binary = fake_llama_server(dir.path(), &args_file);
        let _health = FakeHealth::start(args_file.clone());
        let mut spec = LlamaSpec::new(dir.path().join("shutdown-log.gguf")).with_binary(&binary);
        spec.ready_timeout = Duration::from_secs(20);
        let temp_log = temp_log_of(&spec);
        let _ = std::fs::remove_file(&temp_log);
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(actor_with(rx, tx.clone(), HashMap::new()));
        ensure(&tx, &spec).await.expect("the fake server must come up");
        assert!(temp_log.is_file(), "the pool wrote its log to {}", temp_log.display());

        let (reply, answer) = oneshot::channel();
        tx.send(Command::Shutdown { reply: Some(reply) }).await.unwrap();
        answer.await.expect("a shutdown reply");
        let deadline = Instant::now() + Duration::from_secs(3);
        while temp_log.exists() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(!temp_log.exists(), "a shutdown sweeps the temp logs: {}", temp_log.display());
    }
}
