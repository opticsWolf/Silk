// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The three lanes, as a typed settings file (SILK_RUST_PLAN §12.3, OKF-8).
//!
//! A Knowledge Graph node does not pass fifty flags. It says which *lane* it
//! runs on, and that becomes one `okf serve --settings <file.json>` — the
//! document `okf settings --schema` describes, whose names are okfgraph's own:
//!
//! | Lane | When | Settings | Space pin |
//! |---|---|---|---|
//! | **A — unwired** | no embedder wired | none (embroider in-process) | okfgraph's own table |
//! | **B — shared ONNX** | an `onnx_embedder` is wired | `backend=external`, `endpoint_url=<embroider>/v1`, `embed_identity=auto` | read from the host's `GET /v1/models` |
//! | **C — GGUF** | an Embedder Loader (GGUF) is wired | `backend=external`, `endpoint_url=<llama-server>/v1`, `embed_counter=server-tokenize` | `gguf/<stem>+p<6hex>:<dim>`, from `GET /v1/models` |
//!
//! Rerankers follow the same lanes (`rerank_*`), and so do images
//! (`image_*`): a wired ONNX vision host is lane B's image half.
//!
//! Two rules make this module worth its weight:
//!
//! * **Validation is okfgraph's, not Silk's.** [`LaneConfig::validate`] builds
//!   `okfgraph::settings::Settings` from the map, which is the crate's single
//!   choke point: an unknown key, a value outside a setting's `enum`, a
//!   missing `endpoint_url` or an `embed_family` that is not a short declared
//!   name all fail there, in okf's words. Silk carries no table of its own, so
//!   a setting okfgraph adds appears here without a Silk release (OKF-2's
//!   point).
//! * **A lane change is refused loudly, with okf's fix.** Changing what makes
//!   the vectors on a graph that has vectors is a `space_mismatch`: db pin,
//!   engine pin and the sentence a person acts on ("switch back to … or
//!   re-embed into … with okf reembed"). [`Refusal`] is that sentence as a
//!   type, so the node can offer *Re-embed* instead of showing a red field.

use std::path::{Path, PathBuf};

use okfgraph::error::OkfError;
use okfgraph::meta::contract::{Health, LanePin, PinReport};

use crate::error::{Error, Result};

/// Which of §12.3's three lanes a node runs on.
#[derive(Clone, Debug, PartialEq)]
pub enum Lane {
    /// **A — unwired.** No embedder on the node: OKFgraph's own embroider
    /// model, in the daemon, with optional vision.
    Unwired,
    /// **B — shared ONNX.** the `embroider` plugin already serves the model, so the
    /// graph asks it instead of loading a second copy. Identity is read from
    /// the host (`embed_identity = auto`): the host names its family, width,
    /// precision and space, so a lane B graph pins exactly what lane A pins and
    /// `abs = 0` holds (OKF-8).
    SharedOnnx(External),
    /// **C — GGUF.** An Embedder Loader's `llama-server` serves the vectors,
    /// counted by its own `POST /tokenize` (`embed_counter = server-tokenize`),
    /// because a GGUF's vocabulary is the server's, not okfgraph's.
    Gguf(External),
}

impl Lane {
    /// `A`, `B` or `C`: the letter a node's lane row shows.
    pub fn letter(&self) -> &'static str {
        match self {
            Lane::Unwired => "A",
            Lane::SharedOnnx(_) => "B",
            Lane::Gguf(_) => "C",
        }
    }

    /// The lane in a sentence.
    pub fn describe(&self) -> String {
        match self {
            Lane::Unwired => "lane A (okfgraph's own model, in the daemon)".to_string(),
            Lane::SharedOnnx(host) => format!("lane B (shared ONNX host at {})", host.endpoint_url),
            Lane::Gguf(host) => format!("lane C (GGUF host at {})", host.endpoint_url),
        }
    }
}

/// How an external host is identified (§12.3's space-pin column).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Identity {
    /// `embed_identity = auto`: ask the host (`GET /v1/models`). Lane B.
    Auto,
    /// `embed_identity = declared`: trust this config alone. Lane C, where a
    /// GGUF host answers any model name with the one it has loaded.
    Declared,
}

impl Identity {
    fn setting(self) -> &'static str {
        match self {
            Identity::Auto => "auto",
            Identity::Declared => "declared",
        }
    }
}

/// Where an external host's token budgets come from (`embed_counter`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Counter {
    /// Emit nothing: the host's identity decides (an embroider host counts
    /// exactly; anything else keeps okf's default).
    Host,
    /// `server-tokenize`: the host's own `POST /tokenize`, exact. Lane C.
    ServerTokenize,
    /// `gguf-meta`: a chars/token prior read from the GGUF header.
    GgufMeta,
    /// `declared`: `embed_chars_per_token`.
    Declared,
    /// `heuristic`: `len / 4`, approximate, warns once.
    Heuristic,
}

impl Counter {
    fn setting(self) -> Option<&'static str> {
        match self {
            Counter::Host => None,
            Counter::ServerTokenize => Some("server-tokenize"),
            Counter::GgufMeta => Some("gguf-meta"),
            Counter::Declared => Some("declared"),
            Counter::Heuristic => Some("heuristic"),
        }
    }
}

/// One external host, as a node's wiring describes it.
#[derive(Clone, Debug, PartialEq)]
pub struct External {
    /// `http://127.0.0.1:8931/v1`, or the bare host: okf joins the routes.
    pub endpoint_url: String,
    /// The model the host must serve. For lane C it is the pin label
    /// (`gguf/<stem>`), because llama-server answers any name with the model it
    /// loaded.
    pub model_id: Option<String>,
    /// The env var holding the host's bearer key, if it wants one.
    pub api_key_env: Option<String>,
    /// The short declared family label okf records for provenance.
    pub family: Option<String>,
    /// `mean`, `last` or `cls`, when it is not the host's own.
    pub pooling: Option<String>,
    /// `none`, a family name, or `Query=…|Document=…` pairs.
    pub prefixes: Option<String>,
    /// The host's true input ceiling, in tokens.
    pub max_tokens: Option<u32>,
    pub counter: Counter,
    /// The GGUF the host serves, for `embed_counter = gguf-meta`.
    pub gguf: Option<PathBuf>,
    pub identity: Identity,
}

impl External {
    /// A host at `endpoint_url`, identified by asking it, counting as it says.
    pub fn at(endpoint_url: impl Into<String>) -> External {
        External {
            endpoint_url: endpoint_url.into(),
            model_id: None,
            api_key_env: None,
            family: None,
            pooling: None,
            prefixes: None,
            max_tokens: None,
            counter: Counter::Host,
            gguf: None,
            identity: Identity::Auto,
        }
    }

    pub fn model(mut self, model_id: impl Into<String>) -> Self {
        self.model_id = Some(model_id.into());
        self
    }

    pub fn family(mut self, family: impl Into<String>) -> Self {
        self.family = Some(family.into());
        self
    }

    pub fn pooling(mut self, pooling: impl Into<String>) -> Self {
        self.pooling = Some(pooling.into());
        self
    }

    pub fn prefixes(mut self, prefixes: impl Into<String>) -> Self {
        self.prefixes = Some(prefixes.into());
        self
    }

    pub fn max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    pub fn api_key_env(mut self, name: impl Into<String>) -> Self {
        self.api_key_env = Some(name.into());
        self
    }

    pub fn count(mut self, counter: Counter) -> Self {
        self.counter = counter;
        self
    }

    pub fn gguf(mut self, path: impl Into<PathBuf>) -> Self {
        self.gguf = Some(path.into());
        self
    }

    fn identity(mut self, identity: Identity) -> Self {
        self.identity = identity;
        self
    }
}

/// Everything a node's wiring says about how its graph is served.
#[derive(Clone, Debug, PartialEq)]
pub struct LaneConfig {
    pub lane: Lane,
    /// The rerank half. `None`: okfgraph's own cross-encoder (lane A's default).
    pub rerank: Option<External>,
    /// The image half. `None`: okf's own vision pairing, or no image search.
    pub image: Option<External>,
    /// Where the markdown bundle lives; `None` lets okf default it.
    pub bundle_root: Option<PathBuf>,
    /// The graph's vector width (a Matryoshka step).
    pub embedding_dim: Option<u32>,
    /// Lane A's text model; ignored on lanes B and C, whose host owns it.
    pub model_id: Option<String>,
    /// `auto`, `cpu` or `cuda`.
    pub device: Option<String>,
    /// `auto`, `fp32`, `fp16`, `q8` or `int8`.
    pub precision: Option<String>,
}

impl Default for LaneConfig {
    fn default() -> Self {
        LaneConfig::unwired()
    }
}

impl LaneConfig {
    /// Lane A: nothing wired, okfgraph's own model in the daemon.
    pub fn unwired() -> LaneConfig {
        LaneConfig {
            lane: Lane::Unwired,
            rerank: None,
            image: None,
            bundle_root: None,
            embedding_dim: None,
            model_id: None,
            device: None,
            precision: None,
        }
    }

    /// Lane B: an `onnx_embedder` is wired, and the `embroider` plugin serves it.
    pub fn shared_onnx(endpoint_url: impl Into<String>) -> LaneConfig {
        let host = External::at(endpoint_url).identity(Identity::Auto);
        LaneConfig { lane: Lane::SharedOnnx(host), ..LaneConfig::unwired() }
    }

    /// Lane C: an Embedder Loader's GGUF is served by `llama-server`.
    ///
    /// The declared family and the model label both come from the file's stem,
    /// which is what the graph's space pin then shows
    /// (`gguf/<stem>+p<6hex>:<dim>`, computed by okf from the host's
    /// `/v1/models` answer, not from the file: OKF-8).
    pub fn gguf(endpoint_url: impl Into<String>, gguf: impl AsRef<Path>) -> LaneConfig {
        let gguf = gguf.as_ref().to_path_buf();
        let stem = gguf.file_stem().map(|stem| stem.to_string_lossy().into_owned()).unwrap_or_default();
        let host = External::at(endpoint_url)
            .identity(Identity::Declared)
            .family(stem.clone())
            .model(format!("gguf/{stem}"))
            .count(Counter::ServerTokenize)
            .gguf(gguf);
        LaneConfig { lane: Lane::Gguf(host), ..LaneConfig::unwired() }
    }

    /// The same lane with a reranker host wired.
    pub fn with_rerank(mut self, rerank: External) -> Self {
        self.rerank = Some(rerank);
        self
    }

    /// The same lane with an image (vision) host wired.
    pub fn with_image(mut self, image: External) -> Self {
        self.image = Some(image);
        self
    }

    pub fn with_bundle_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.bundle_root = Some(root.into());
        self
    }

    pub fn with_embedding_dim(mut self, dim: u32) -> Self {
        self.embedding_dim = Some(dim);
        self
    }

    pub fn with_device(mut self, device: impl Into<String>) -> Self {
        self.device = Some(device.into());
        self
    }

    pub fn with_precision(mut self, precision: impl Into<String>) -> Self {
        self.precision = Some(precision.into());
        self
    }

    /// Lane A's text model, when the graph was embedded with something other
    /// than okf's default.
    pub fn with_model(mut self, model_id: impl Into<String>) -> Self {
        self.model_id = Some(model_id.into());
        self
    }

    /// The lane as the `okf serve --settings` document (OKF-8).
    ///
    /// Only what the lane decides is written: an omitted key keeps okfgraph's
    /// default, which is how a new setting reaches Silk without a release.
    pub fn settings(&self) -> serde_json::Map<String, serde_json::Value> {
        use serde_json::Value;
        let mut map = serde_json::Map::new();
        if let Some(dim) = self.embedding_dim {
            map.insert("embedding_dim".into(), Value::from(dim));
        }
        if let Some(root) = &self.bundle_root {
            map.insert("bundle_root".into(), Value::String(root.to_string_lossy().into_owned()));
        }
        if let Some(device) = &self.device {
            map.insert("device".into(), Value::String(device.clone()));
        }
        if let Some(precision) = &self.precision {
            map.insert("precision".into(), Value::String(precision.clone()));
        }
        match &self.lane {
            Lane::Unwired => {
                if let Some(model) = &self.model_id {
                    map.insert("model_id".into(), Value::String(model.clone()));
                }
            }
            Lane::SharedOnnx(host) => self.external(&mut map, host),
            Lane::Gguf(host) => self.external(&mut map, host),
        }
        if let Some(rerank) = &self.rerank {
            self.rerank_settings(&mut map, rerank);
        }
        if let Some(image) = &self.image {
            self.image_settings(&mut map, image);
        }
        map
    }

    fn external(&self, map: &mut serde_json::Map<String, serde_json::Value>, host: &External) {
        use serde_json::Value;
        map.insert("backend".into(), Value::String("external".into()));
        map.insert("endpoint_url".into(), Value::String(host.endpoint_url.clone()));
        map.insert("embed_identity".into(), Value::String(host.identity.setting().into()));
        if let Some(model) = &host.model_id {
            map.insert("model_id".into(), Value::String(model.clone()));
        }
        if let Some(env) = &host.api_key_env {
            map.insert("api_key_env".into(), Value::String(env.clone()));
        }
        if let Some(family) = &host.family {
            map.insert("embed_family".into(), Value::String(family.clone()));
        }
        if let Some(pooling) = &host.pooling {
            map.insert("embed_pooling".into(), Value::String(pooling.clone()));
        }
        if let Some(prefixes) = &host.prefixes {
            map.insert("embed_prefixes".into(), Value::String(prefixes.clone()));
        }
        if let Some(max) = host.max_tokens {
            map.insert("embed_max_tokens".into(), Value::from(max));
        }
        if let Some(counter) = host.counter.setting() {
            map.insert("embed_counter".into(), Value::String(counter.into()));
        }
        // The file is useful even when the counter is the server's own: a
        // later switch to `gguf-meta` then has it already, and okf keeps it as
        // provenance either way.
        if let Some(gguf) = &host.gguf {
            map.insert("embed_counter_gguf".into(), Value::String(gguf.to_string_lossy().into_owned()));
        }
    }

    fn rerank_settings(&self, map: &mut serde_json::Map<String, serde_json::Value>, host: &External) {
        use serde_json::Value;
        map.insert("rerank_backend".into(), Value::String("external".into()));
        map.insert("rerank_endpoint_url".into(), Value::String(host.endpoint_url.clone()));
        map.insert("rerank_identity".into(), Value::String(host.identity.setting().into()));
        if let Some(family) = &host.family {
            map.insert("rerank_family".into(), Value::String(family.clone()));
        }
        if let Some(env) = &host.api_key_env {
            map.insert("rerank_api_key_env".into(), Value::String(env.clone()));
        }
        if let Some(max) = host.max_tokens {
            map.insert("rerank_max_tokens".into(), Value::from(max));
        }
        if let Some(counter) = host.counter.setting() {
            // The reranker's only two counters are `heuristic` and
            // `server-tokenize`; emit the one this lane means.
            let counter = if counter == "server-tokenize" { "server-tokenize" } else { "heuristic" };
            map.insert("rerank_count".into(), Value::String(counter.into()));
        }
    }

    fn image_settings(&self, map: &mut serde_json::Map<String, serde_json::Value>, host: &External) {
        use serde_json::Value;
        map.insert("image_backend".into(), Value::String("external".into()));
        map.insert("image_endpoint_url".into(), Value::String(host.endpoint_url.clone()));
        if let Some(model) = &host.model_id {
            map.insert("image_model_id".into(), Value::String(model.clone()));
        }
        if let Some(precision) = &self.precision {
            map.insert("image_precision".into(), Value::String(precision.clone()));
        }
    }

    /// The settings as the JSON text `okf --settings` reads.
    pub fn settings_json(&self) -> String {
        serde_json::to_string_pretty(&serde_json::Value::Object(self.settings()))
            .expect("a lane's settings are a JSON object")
    }

    /// Refuse the lane before a daemon is started: okfgraph's own validation,
    /// over the map [`Self::settings`] would write.
    ///
    /// It is exactly what `okf serve --settings <file>` runs — `from_map` for
    /// the names, their types and the router-level rules, then `checks()` for
    /// the `enum`s and the "`backend = external` needs an endpoint" family — so
    /// silent `Ok(())` means the daemon will accept this file. A refusal is
    /// okf's own wording (`CONFIG_INVALID`, listing every fault), with a fix
    /// that points at the schema.
    pub fn validate(&self) -> Result<()> {
        let settings = okfgraph::settings::Settings::from_map(&self.settings())?;
        let (errors, _warnings) = settings.checks();
        if !errors.is_empty() {
            return Err(OkfError::new(
                "CONFIG_INVALID",
                format!("this lane is not one okf serve accepts:
  - {}", errors.join("
  - ")),
            )
            .remedy("fix the lane in the Knowledge Graph node; `okf settings --schema` lists every setting, its type and its allowed values")
            .into());
        }
        Ok(())
    }

    /// Write the settings file a spawned daemon is given.
    pub fn write_settings(&self, path: &Path) -> Result<()> {
        self.validate()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|err| Error::io(format!("creating {}", parent.display()), err))?;
        }
        std::fs::write(path, self.settings_json())
            .map_err(|err| Error::io(format!("writing {}", path.display()), err))
    }

    /// The `okf` arguments that start this lane's daemon (§12.2, OKF-6).
    ///
    /// Global flags (`--db-path`, `--settings`, `--log-file`) come before the
    /// verb; `serve` takes `--port 0` so the owner picks a free port and
    /// publishes it, and `--idle-exit` so Silk never has to kill anything.
    pub fn serve_args(
        &self,
        db: &Path,
        settings: Option<&Path>,
        idle_exit: std::time::Duration,
        log: Option<&Path>,
    ) -> Vec<String> {
        let mut args = vec!["--db-path".to_string(), db.to_string_lossy().into_owned()];
        if let Some(settings) = settings {
            args.push("--settings".into());
            args.push(settings.to_string_lossy().into_owned());
        }
        if let Some(log) = log {
            args.push("--log-file".into());
            args.push(log.to_string_lossy().into_owned());
        }
        args.push("serve".into());
        args.push("--port".into());
        args.push("0".into());
        args.push("--idle-exit".into());
        // Seconds, rounded up: a fractional idle exit would be a surprise in a
        // status line, and rounding down could exit under a live lease.
        args.push(idle_exit.as_secs().max(1).to_string());
        args
    }

    /// Refuse a lane whose pins disagree with the graph's, from `/health`'s own
    /// report (OKF-8's `pins`).
    ///
    /// `/health.pins` shows the pin the database holds beside the pin the
    /// engine would produce, so a lane change is visible **before** an op is
    /// refused. `engine_pin` is `None` until an engine has loaded, which is not
    /// a mismatch: nothing has been made yet with the new lane.
    pub fn check_pins(&self, health: &Health) -> Result<()> {
        let Some(pins) = &health.pins else { return Ok(()) };
        for (lane, pin) in [("embed", &pins.embed), ("image", &pins.image)] {
            if let Some(refusal) = Refusal::from_pin(lane, pin) {
                return Err(Error::SpaceRefused(Box::new(refusal)));
            }
        }
        Ok(())
    }

    /// The lane as one line for a status field.
    pub fn describe(&self) -> String {
        let mut text = self.lane.describe();
        if let Some(rerank) = &self.rerank {
            text.push_str(&format!(", rerank at {}", rerank.endpoint_url));
        }
        if let Some(image) = &self.image {
            text.push_str(&format!(", images at {}", image.endpoint_url));
        }
        text
    }
}

/// A lane change refused because the graph holds another vector space (§12.3).
///
/// `fix` is the sentence a person acts on — okfgraph's own `remedy` when the
/// refusal came from an op, and the same wording when it came from
/// `/health.pins`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// okf's code: `SPACE_PIN_MISMATCH`, `DIM_MISMATCH`, `MODEL_PIN_MISMATCH`,
    /// `PRECISION_PIN_MISMATCH`, `IMAGE_PIN_MISMATCH`.
    pub code: String,
    /// okf's lane name: `embed`, `image` or `rerank`.
    pub lane: String,
    /// The space the database holds.
    pub db_pin: Option<String>,
    /// The space the configured engine would produce.
    pub engine_pin: Option<String>,
    /// okf's remedy, verbatim: "switch back to … or re-embed into … with okf
    /// reembed".
    pub fix: String,
}

impl Refusal {
    /// The refusal an op's error carries, when it is a pin refusal.
    ///
    /// `space_mismatch` is okfgraph's category for every pin refusal, and its
    /// `fields` carry the two pins (OKF-8).
    pub fn from_error(err: &OkfError) -> Option<Refusal> {
        if err.category() != okfgraph::error::ErrorCategory::SpaceMismatch {
            return None;
        }
        Some(Refusal {
            code: err.code.clone(),
            lane: string_field(err, "lane").unwrap_or_else(|| "embed".into()),
            db_pin: string_field(err, "db_pin"),
            engine_pin: string_field(err, "engine_pin"),
            fix: err.remedy.clone().unwrap_or_else(|| {
                "switch back to the model the graph holds, or re-embed the graph with okf reembed".into()
            }),
        })
    }

    /// The refusal `/health.pins` shows for one lane, in okf's words.
    pub fn from_pin(lane: &str, pin: &LanePin) -> Option<Refusal> {
        if pin.matches != Some(false) {
            return None;
        }
        let db_pin = pin.db_pin.clone();
        let engine_pin = pin.engine_pin.clone();
        let fix = match (&db_pin, &engine_pin) {
            (Some(db), Some(engine)) => {
                format!("switch back to {db} or re-embed into {engine} with okf reembed")
            }
            (Some(db), None) => {
                format!("switch back to {db}; nothing has been embedded with the new lane yet")
            }
            (None, Some(engine)) => format!("re-embed into {engine} with okf reembed"),
            (None, None) => {
                "the graph and the engine disagree on their vector space; re-embed it".to_string()
            }
        };
        Some(Refusal { code: "SPACE_PIN_MISMATCH".into(), lane: lane.to_string(), db_pin, engine_pin, fix })
    }

    /// One line for a node field.
    pub fn describe(&self) -> String {
        match (&self.db_pin, &self.engine_pin) {
            (Some(db), Some(engine)) => format!("{}: {db} is not {engine}", self.code),
            _ => format!("{}: {}", self.code, self.fix),
        }
    }
}

impl From<Refusal> for Error {
    fn from(refusal: Refusal) -> Error {
        Error::SpaceRefused(Box::new(refusal))
    }
}

fn string_field(err: &OkfError, key: &str) -> Option<String> {
    err.fields.get(key).and_then(|value| value.as_str()).map(str::to_string)
}

/// The pins `/health` reports, as one line per lane, for a status field.
///
/// `None` from a 0.16 owner, which has no `pins` at all.
pub fn describe_pins(pins: Option<&PinReport>) -> String {
    let Some(pins) = pins else { return "no pin report (an older okf serve)".to_string() };
    let lane = |name: &str, pin: &LanePin| {
        let db = pin.db_pin.as_deref().unwrap_or("unpinned");
        let engine = pin.engine_pin.as_deref().unwrap_or("not loaded");
        let verdict = match pin.matches {
            Some(true) => "match",
            Some(false) => "MISMATCH",
            None => "unknown",
        };
        format!("{name}: {db} / {engine} ({verdict})")
    };
    let mut lines = vec![lane("embed", &pins.embed)];
    if pins.image.db_pin.is_some() || pins.image.engine_pin.is_some() {
        lines.push(lane("image", &pins.image));
    }
    lines.join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn temp_root() -> tempfile::TempDir {
        tempfile::TempDir::new().unwrap()
    }

    #[test]
    fn lane_a_writes_nothing_it_does_not_need() {
        let lane = LaneConfig::unwired();
        assert_eq!(lane.settings(), serde_json::Map::new());
        assert_eq!(lane.lane.letter(), "A");
        lane.validate().unwrap();
        assert!(lane.describe().contains("lane A"));
    }

    #[test]
    fn lane_a_can_name_the_graph_model_and_its_width() {
        let lane = LaneConfig::unwired().with_model("google/embeddinggemma-2").with_embedding_dim(768);
        let settings = lane.settings();
        assert_eq!(settings["model_id"], json!("google/embeddinggemma-2"));
        assert_eq!(settings["embedding_dim"], json!(768));
        lane.validate().unwrap();
    }

    #[test]
    fn lane_b_asks_the_onnx_host_who_it_is() {
        let lane = LaneConfig::shared_onnx("http://127.0.0.1:8931/v1");
        let settings = lane.settings();
        assert_eq!(settings["backend"], json!("external"));
        assert_eq!(settings["endpoint_url"], json!("http://127.0.0.1:8931/v1"));
        assert_eq!(settings["embed_identity"], json!("auto"));
        // Nothing declared: lane B's whole point is that the host answers, so
        // the space pin is the host's and `abs = 0` holds against lane A.
        assert!(settings.get("embed_family").is_none());
        assert!(settings.get("embed_counter").is_none());
        assert_eq!(lane.lane.letter(), "B");
        lane.validate().unwrap();
    }

    #[test]
    fn lane_c_pins_the_gguf_file_and_counts_on_the_server() {
        let lane = LaneConfig::gguf("http://127.0.0.1:8080/v1", "/models/jina-v5-text-nano-f16.gguf");
        let settings = lane.settings();
        assert_eq!(settings["backend"], json!("external"));
        assert_eq!(settings["embed_identity"], json!("declared"));
        assert_eq!(settings["embed_family"], json!("jina-v5-text-nano-f16"));
        assert_eq!(settings["model_id"], json!("gguf/jina-v5-text-nano-f16"));
        assert_eq!(settings["embed_counter"], json!("server-tokenize"));
        assert_eq!(settings["embed_counter_gguf"], json!("/models/jina-v5-text-nano-f16.gguf"));
        assert_eq!(lane.lane.letter(), "C");
        lane.validate().unwrap();
        assert!(lane.describe().contains("lane C"));
    }

    #[test]
    fn a_lane_c_without_a_family_is_refused_in_okfs_words() {
        // A declared identity with no family is what okf refuses; Silk must
        // never write such a file, and must say why if a caller builds one.
        let mut lane = LaneConfig::gguf("http://127.0.0.1:8080/v1", "/models/x.gguf");
        if let Lane::Gguf(host) = &mut lane.lane {
            host.family = None;
        }
        let err = lane.validate().unwrap_err();
        assert_eq!(err.code(), Some("CONFIG_INVALID"), "{err}");
        assert!(err.to_string().contains("embed_family"), "{err}");
    }

    #[test]
    fn a_reranker_follows_the_same_lanes() {
        let lane = LaneConfig::shared_onnx("http://127.0.0.1:8931/v1")
            .with_rerank(External::at("http://127.0.0.1:8932/v1").family("bge-v2-m3").max_tokens(512))
            .with_image(External::at("http://127.0.0.1:8932/v1").model("google/embeddinggemma-2-vision"));
        let settings = lane.settings();
        assert_eq!(settings["rerank_backend"], json!("external"));
        assert_eq!(settings["rerank_endpoint_url"], json!("http://127.0.0.1:8932/v1"));
        assert_eq!(settings["rerank_identity"], json!("auto"));
        assert_eq!(settings["rerank_family"], json!("bge-v2-m3"));
        assert_eq!(settings["rerank_max_tokens"], json!(512));
        assert_eq!(settings["image_backend"], json!("external"));
        assert_eq!(settings["image_endpoint_url"], json!("http://127.0.0.1:8932/v1"));
        assert_eq!(settings["image_model_id"], json!("google/embeddinggemma-2-vision"));
        lane.validate().unwrap();
        assert!(lane.describe().contains("rerank at"));
    }

    #[test]
    fn every_key_a_lane_writes_is_one_okfgraph_knows() {
        let lanes = [
            LaneConfig::unwired().with_model("google/embeddinggemma-2").with_embedding_dim(512),
            LaneConfig::shared_onnx("http://127.0.0.1:1/v1").with_embedding_dim(512),
            LaneConfig::gguf("http://127.0.0.1:2/v1", "/m/a.gguf")
                .with_rerank(
                    External::at("http://127.0.0.1:3/v1").family("bge").count(Counter::ServerTokenize),
                )
                .with_image(External::at("http://127.0.0.1:4/v1")),
        ];
        for lane in lanes {
            for key in lane.settings().keys() {
                assert!(okfgraph::settings::row(key).is_some(), "{key} is not an okfgraph setting");
            }
            lane.validate().unwrap();
        }
    }

    #[test]
    fn every_value_a_lane_writes_passes_okfgraphs_own_enum_checks() {
        let lanes = [
            LaneConfig::unwired().with_device("cuda").with_precision("fp16"),
            LaneConfig::shared_onnx("http://127.0.0.1:1/v1")
                .with_device("cpu")
                .with_precision("int8")
                .with_rerank(External::at("http://127.0.0.1:3/v1").family("bge")),
            LaneConfig::gguf("http://127.0.0.1:2/v1", "/m/a.gguf").with_precision("int8"),
        ];
        for lane in lanes {
            lane.validate().unwrap();
        }
        // The counterexamples, so a wrong value cannot slip through silently.
        let bad = LaneConfig::unwired().with_device("tpu");
        assert!(bad.validate().is_err());
        let bad = LaneConfig::shared_onnx("not-a-url");
        assert!(bad.validate().is_err());
        // `q8` is a rerank precision in Python Silk, not a text one.
        let bad = LaneConfig::unwired().with_precision("q8");
        assert!(bad.validate().is_err());
    }

    #[test]
    fn a_settings_file_is_written_and_read_back_by_okfgraphs_reader() {
        let dir = temp_root();
        let path = dir.path().join("graph").join("okfgraph.db.serve.settings.json");
        let lane = LaneConfig::gguf("http://127.0.0.1:8080/v1", "/m/a.gguf");
        lane.write_settings(&path).unwrap();
        let read = okfgraph::meta::settings::read_settings_file(&path.to_string_lossy()).unwrap();
        assert_eq!(read["backend"], json!("external"));
        assert_eq!(read["embed_counter"], json!("server-tokenize"));
        // Lane C says nothing about the width: the graph's own pin holds it,
        // and okf's default (512) is what an unwritten key means.
        assert!(read.get("embedding_dim").is_none());
    }

    #[test]
    fn serve_args_carry_the_database_the_lane_and_the_idle_exit() {
        let lane = LaneConfig::gguf("http://127.0.0.1:8080/v1", "/m/a.gguf");
        let args = lane.serve_args(
            Path::new("/work/.okfgraph/okfgraph.db"),
            Some(Path::new("/work/.okfgraph/okfgraph.db.serve.settings.json")),
            std::time::Duration::from_secs(600),
            None,
        );
        assert_eq!(
            args,
            vec![
                "--db-path",
                "/work/.okfgraph/okfgraph.db",
                "--settings",
                "/work/.okfgraph/okfgraph.db.serve.settings.json",
                "serve",
                "--port",
                "0",
                "--idle-exit",
                "600",
            ]
        );
        // The global flags come before the verb, where clap wants them; `serve`
        // must be an argument, not the program name.
        let verb = args.iter().position(|arg| arg == "serve").unwrap();
        assert!(verb > args.iter().position(|arg| arg == "--db-path").unwrap());
        assert!(args.contains(&"--port".to_string()));
    }

    #[test]
    fn an_idle_exit_is_never_zero_seconds() {
        let args = LaneConfig::unwired().serve_args(Path::new("g.db"), None, std::time::Duration::ZERO, None);
        let index = args.iter().position(|arg| arg == "--idle-exit").unwrap();
        assert_eq!(args[index + 1], "1");
        assert!(!args.contains(&"--settings".to_string()));
    }

    fn health_with(pins: PinReport) -> Health {
        Health { db_path: "/work/g.db".into(), pins: Some(pins), ..Health::default() }
    }

    fn pins(embed: LanePin, image: LanePin) -> PinReport {
        PinReport { embed, image, empty: Some(false), rest: serde_json::Map::new() }
    }

    fn pin(db: Option<&str>, engine: Option<&str>, matches: Option<bool>) -> LanePin {
        LanePin {
            db_pin: db.map(str::to_string),
            engine_pin: engine.map(str::to_string),
            engine_loaded: engine.is_some(),
            matches,
        }
    }

    #[test]
    fn a_matching_lane_passes() {
        let health = health_with(pins(
            pin(Some("embroider/gemma@fp32:512"), Some("embroider/gemma@fp32:512"), Some(true)),
            pin(None, None, None),
        ));
        LaneConfig::unwired().check_pins(&health).unwrap();
    }

    #[test]
    fn a_lane_change_on_a_pinned_graph_is_refused_with_okfs_fix() {
        let health = health_with(pins(
            pin(Some("embroider/gemma@fp32:512"), Some("gguf/jina+p2514fb:768"), Some(false)),
            pin(None, None, None),
        ));
        let err = LaneConfig::gguf("http://x/v1", "/m/jina.gguf").check_pins(&health).unwrap_err();
        let refusal = err.refusal().expect("a pin mismatch is a refusal");
        assert_eq!(refusal.lane, "embed");
        assert_eq!(refusal.db_pin.as_deref(), Some("embroider/gemma@fp32:512"));
        assert_eq!(refusal.engine_pin.as_deref(), Some("gguf/jina+p2514fb:768"));
        // okf's own wording: the two ways out, both named.
        assert!(refusal.fix.starts_with("switch back to embroider/gemma@fp32:512"));
        assert!(refusal.fix.ends_with("re-embed into gguf/jina+p2514fb:768 with okf reembed"));
        assert_eq!(err.category(), Some(okfgraph::error::ErrorCategory::SpaceMismatch));
        assert!(refusal.describe().contains("is not"));
    }

    #[test]
    fn an_unloaded_engine_is_not_a_mismatch() {
        let health =
            health_with(pins(pin(Some("embroider/gemma@fp32:512"), None, None), pin(None, None, None)));
        LaneConfig::shared_onnx("http://127.0.0.1:1/v1").check_pins(&health).unwrap();
    }

    #[test]
    fn a_health_without_pins_is_not_a_mismatch() {
        let health = Health { db_path: "/work/g.db".into(), ..Health::default() };
        LaneConfig::unwired().check_pins(&health).unwrap();
        assert!(describe_pins(health.pins.as_ref()).contains("older okf serve"));
    }

    #[test]
    fn the_pin_report_reads_as_one_line_per_lane() {
        let pins = pins(pin(Some("a"), Some("a"), Some(true)), pin(Some("b"), Some("c"), Some(false)));
        let line = describe_pins(Some(&pins));
        assert!(line.contains("embed: a / a (match)"));
        assert!(line.contains("image: b / c (MISMATCH)"));
    }

    #[test]
    fn a_refusal_from_an_op_keeps_okfs_remedy_verbatim() {
        let err = OkfError::new("SPACE_PIN_MISMATCH", "pinned elsewhere")
            .field("lane", json!("image"))
            .field("db_pin", json!("a"))
            .field("engine_pin", json!("b"))
            .remedy("switch back to a or re-embed into b with okf reembed");
        let refusal = Refusal::from_error(&err).unwrap();
        assert_eq!(refusal.code, "SPACE_PIN_MISMATCH");
        assert_eq!(refusal.lane, "image");
        assert_eq!(refusal.fix, "switch back to a or re-embed into b with okf reembed");
        // A busy job is not a lane refusal.
        assert!(Refusal::from_error(&OkfError::new("JOB_IN_PROGRESS", "x")).is_none());
    }
}
