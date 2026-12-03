//! Identity rows: what `GET /v1/models` publishes.
//!
//! Port of embroider's Python `Model.describe()` (`python/embroider/_models.py`),
//! which is the row okfgraph pins a graph against (`docs/external-api.md`,
//! "Identity: `GET /v1/models`"). The `space` string is the whole point: equal
//! `space`, identical vectors. It is computed here from the same inputs the
//! Rust `open()` paths resolve — the landed precision tier, the opened width,
//! the token ceiling and the model's tuning — so a host's identity matches an
//! in-process caller's (okfgraph lane A).

use std::path::PathBuf;

use embroider::{DeviceReq, Precision};
use serde_json::{json, Map, Value};

/// Version of the host wire and the `describe()` schema (Python `CONTRACT`).
pub const CONTRACT: &str = "0.15";

/// Version of the vector contract (prompts, pooling, truncation order). It
/// changes only when the same model and settings would give different vectors,
/// so a release that leaves vectors alone keeps every graph's `space` valid.
pub const VECTOR_CONTRACT: &str = "v1";

/// The linked embroider release, as Python reads `embroider.__version__`.
/// Kept beside the `=0.16.1` pin in the workspace `Cargo.toml`.
pub const ENGINE_VERSION: &str = "0.16.1";

/// The kinds this host serves, in the order `/v1/models` lists them.
pub const KINDS: [&str; 6] = ["embed", "vision", "rerank", "decide", "decide-laya", "decide-2b"];

/// One registry row: everything `describe()` needs that is not a session fact.
#[derive(Clone, Debug, Default)]
pub struct RegistryRow {
    pub kind: String,
    pub native_dim: usize,
    pub max_tokens: usize,
    pub ladder: Vec<usize>,
    pub text_partner: Option<String>,
    /// Tiers the registry ships weights for; an unshipped tier loads fp32.
    pub fp16: bool,
    pub int8: bool,
    pub q8: bool,
}

/// The registry row for *model_id*, or `None` when embroider does not list it.
pub fn registry_row(model_id: &str) -> Option<RegistryRow> {
    if let Some(spec) = embroider::resolve_model(model_id) {
        return Some(RegistryRow {
            // 0.15: an image slot (it has a text partner) lists as `vision`,
            // so text-embedder pickers can filter on `embed`.
            kind: if spec.text_partner.is_some() { "vision" } else { "embed" }.to_string(),
            native_dim: spec.native_dim,
            max_tokens: spec.max_tokens,
            ladder: spec.ladder,
            text_partner: spec.text_partner,
            fp16: spec.fp16.is_some(),
            int8: spec.int8.is_some(),
            q8: false,
        });
    }
    let task = embroider::resolve_task(model_id)?;
    Some(RegistryRow {
        kind: task.kind.as_str().to_string(),
        native_dim: 0,
        max_tokens: task.max_tokens,
        ladder: Vec::new(),
        text_partner: None,
        fp16: task.fp16.is_some(),
        int8: task.int8.is_some(),
        q8: task.q8.is_some(),
    })
}

/// Session tuning per kind, part of `space` (`SessionPolicy`).
fn tuning(kind: &str) -> Option<&'static str> {
    match kind {
        "embed" => Some("text_embed"),
        "vision" => Some("vision"),
        _ => None,
    }
}

/// Host-wide settings the identity depends on.
#[derive(Clone, Debug)]
pub struct Host {
    pub device: DeviceReq,
    pub precision: Precision,
    pub cache_dir: Option<PathBuf>,
    pub revision: Option<String>,
    /// Opened width for embed/vision models; `0` = the model's native width.
    pub dim: usize,
    /// Token ceiling; `None` = the model's own.
    pub max_length: Option<usize>,
}

/// What one request asks over the host defaults (`/admin/load`'s fields, and
/// the ad-hoc `/v1/*` path's `dimensions`).
#[derive(Clone, Debug, Default)]
pub struct Overrides {
    pub revision: Option<String>,
    pub precision: Option<Precision>,
    pub dim: Option<usize>,
    pub max_length: Option<usize>,
}

/// The session facts `describe()` reads off an opened model (`native.*` in
/// Python), so a loaded row and a not-yet-loaded one are built the same way.
#[derive(Clone, Copy, Debug)]
pub struct Facts {
    pub used_cuda: bool,
    pub precision: Precision,
    pub dim: usize,
    pub max_length: usize,
}

impl Host {
    /// This host with *overrides* applied: what one request asked for, over
    /// the process defaults. The device and the cache are always the
    /// process's — a request cannot move a session to another device.
    pub fn over(&self, overrides: &Overrides) -> Host {
        Host {
            device: self.device,
            precision: overrides.precision.unwrap_or(self.precision),
            cache_dir: self.cache_dir.clone(),
            revision: overrides.revision.clone().or_else(|| self.revision.clone()),
            dim: overrides.dim.unwrap_or(self.dim),
            max_length: overrides.max_length.or(self.max_length),
        }
    }

    /// The facts an `open()` would produce for *model_id*, without opening it
    /// (what the session reports is what this predicts, so identity is stable
    /// before the first inference request).
    pub fn facts(&self, row: &RegistryRow) -> Facts {
        let used_cuda = match self.device {
            DeviceReq::Cpu => false,
            // `open()` resolves the device before acquisition; an opportunistic
            // CUDA request that cannot land reports CPU, and the tier follows.
            DeviceReq::Auto | DeviceReq::Cuda => embroider::cuda_available(),
        };
        let requested = self.precision.resolve(used_cuda);
        let precision = landed_tier(row, requested);
        let dim = if tuning(&row.kind).is_some() {
            if self.dim == 0 {
                row.native_dim
            } else {
                self.dim
            }
        } else {
            0
        };
        let max_length = if row.kind == "vision" {
            // A vision slot's ceiling is the prompt budget, not a token count.
            0
        } else {
            self.max_length.unwrap_or(row.max_tokens)
        };
        Facts { used_cuda, precision, dim, max_length }
    }
}

/// The tier whose weights a session actually loads: an unshipped tier reads as
/// the fp32 it fell back to (the registry maps only measured artifacts).
fn landed_tier(row: &RegistryRow, requested: Precision) -> Precision {
    match requested {
        Precision::Fp16 if !row.fp16 => Precision::Fp32,
        Precision::Int8 if !row.int8 => Precision::Fp32,
        Precision::Q8 if !row.q8 => Precision::Fp32,
        Precision::Auto => Precision::Fp32,
        other => other,
    }
}

/// `describe()`: the model's identity, as a host publishes it and a graph pins
/// it.
pub fn describe(model_id: &str, row: &RegistryRow, host: &Host, facts: Facts) -> Value {
    let revision = resolved_revision(model_id, row, host, facts.precision);
    let mut identity: Map<String, Value> = Map::new();
    identity.insert("id".into(), json!(model_id));
    identity.insert("object".into(), json!("model"));
    identity.insert("kind".into(), json!(row.kind));
    identity.insert("engine".into(), json!("embroider"));
    identity.insert("engine_version".into(), json!(ENGINE_VERSION));
    identity.insert("contract".into(), json!(CONTRACT));
    identity.insert("revision".into(), json!(revision));
    identity.insert("device".into(), json!(if facts.used_cuda { "cuda" } else { "cpu" }));
    identity.insert("precision".into(), json!(facts.precision.as_str()));
    identity.insert("max_length".into(), json!(facts.max_length));
    identity.insert("family".into(), json!(model_id.rsplit('/').next().unwrap_or(model_id)));
    let Some(tuning) = tuning(&row.kind) else {
        return Value::Object(identity);
    };
    identity.insert("dim".into(), json!(facts.dim));
    identity.insert("native_dim".into(), json!(if row.native_dim > 0 { row.native_dim } else { facts.dim }));
    identity.insert("ladder".into(), json!(row.ladder));
    identity.insert("tuning".into(), json!(tuning));
    if row.kind == "vision" {
        let partner = row.text_partner.clone().unwrap_or_default();
        identity.insert("text_partner".into(), json!(partner));
        // A fused Gemma slot runs the partner text tower at the same precision.
        // The image vector's identity is therefore (vision tower, text fusion
        // space), not the tower alone. Jina's vision slot has no text tower, so
        // its fusion space stays empty rather than invented.
        if !partner.is_empty() && model_id.starts_with("google/embeddinggemma-2-vision") {
            let partner_row = registry_row(&partner).unwrap_or_default();
            let partner_rev = resolved_revision(&partner, &partner_row, host, facts.precision);
            identity.insert(
                "text_partner_space".into(),
                json!(space_id(
                    &partner,
                    &partner_rev,
                    facts.precision,
                    facts.dim,
                    partner_row.max_tokens,
                    "text_embed"
                )),
            );
        }
    }
    identity.insert(
        "space".into(),
        json!(space_id(model_id, &revision, facts.precision, facts.dim, facts.max_length, tuning)),
    );
    Value::Object(identity)
}

/// The vector-space identity: equal strings mean identical vectors.
///
/// `embroider/<model>@<revision>:<precision>:<dim>:<max_length>:<tuning>:<contract>`
/// with `?` for an unknown revision (which never equals a known one). The
/// device is not part of it: a CPU and a CUDA session at one precision serve
/// one space, as graph pins always treated them.
pub fn space_id(
    model_id: &str,
    revision: &str,
    precision: Precision,
    dim: usize,
    max_length: usize,
    tuning: &str,
) -> String {
    let revision = if revision.is_empty() { "?" } else { revision };
    format!(
        "embroider/{model_id}@{revision}:{}:{dim}:{max_length}:{tuning}:{VECTOR_CONTRACT}",
        precision.as_str()
    )
}

/// The snapshot sha the model is (or would be) opened from.
///
/// The cache snapshot name is the revision a graph was pinned at, so it wins
/// (Python reads the same directory name). Air-gapped or not-yet-downloaded
/// caches fall back to the tier's pin — the value okfgraph's in-process lane
/// uses — and only an unpinned, uncached model reads as unknown. It reads the
/// filesystem, so it belongs on a blocking thread.
pub fn resolved_revision(model_id: &str, row: &RegistryRow, host: &Host, precision: Precision) -> String {
    if let Some(revision) = host.revision.as_deref() {
        if is_sha(revision) {
            return revision.to_string();
        }
    }
    let cached = embroider::cache_info(model_id, host.revision.as_deref(), host.cache_dir.clone(), precision)
        .ok()
        .and_then(|report| report.snapshot_path)
        .and_then(|path| {
            path.file_name().map(|name| name.to_string_lossy().into_owned()).filter(|name| !name.is_empty())
        });
    if let Some(revision) = cached {
        return revision;
    }
    let artifact = if tuning(&row.kind).is_some() {
        embroider::artifact_for(model_id, precision)
    } else {
        embroider::artifact_for_task(model_id, precision)
    };
    artifact.revision.unwrap_or_default()
}

fn is_sha(text: &str) -> bool {
    text.len() == 40 && text.chars().all(|c| c.is_ascii_hexdigit())
}
