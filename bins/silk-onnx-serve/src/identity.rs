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

/// Whether *model_id* publishes a `text_partner_space`: the fused Gemma image
/// slot, whose vectors land in its text tower's space.
///
/// This is the one vision family embroider fuses; another image slot (Jina's)
/// keeps its vectors to itself, so an invented fusion space would name a space
/// no text host serves. [`Host::partner_max_length`] is about this slot and no
/// other, which is why the pool asks this before it aligns anything.
pub fn shares_text_space(model_id: &str, row: &RegistryRow) -> bool {
    model_id.starts_with("google/embeddinggemma-2-vision")
        && row.text_partner.as_deref().is_some_and(|partner| !partner.is_empty())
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
    /// The ceiling of a vision slot's fused text partner ([`shares_text_space`]).
    /// `None` = publish the partner's registry row, which is what an unpinned
    /// host always did; `Some` = the space the image vectors are compared
    /// against, so it must be the one the text lease serves.
    pub partner_max_length: Option<usize>,
}

/// What one request asks over the host defaults (`/admin/load`'s fields, and
/// the ad-hoc `/v1/*` path's `dimensions`).
#[derive(Clone, Debug, Default)]
pub struct Overrides {
    pub revision: Option<String>,
    pub precision: Option<Precision>,
    pub dim: Option<usize>,
    pub max_length: Option<usize>,
    /// `/admin/load`'s `partner_max_length`: a vision slot's text-partner
    /// ceiling, for the image lane that pins both. Omitted everywhere else.
    pub partner_max_length: Option<usize>,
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
            partner_max_length: overrides.partner_max_length.or(self.partner_max_length),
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
        if shares_text_space(model_id, row) {
            let partner_row = registry_row(&partner).unwrap_or_default();
            // The partner is another repository with its own snapshots: the
            // vision slot's revision (a request's or `--revision`'s 40-hex
            // commit) says nothing about it, so it resolves from its own cache
            // and tier pin. Stamping the vision commit on the text partner
            // named a space no text host could serve, which is exactly what
            // `ExternalVision` compares its image vectors against.
            let partner_host = Host { revision: None, ..host.clone() };
            let partner_rev = resolved_revision(&partner, &partner_row, &partner_host, facts.precision);
            // The partner's ceiling, in the order it can be pinned: the
            // vision load's own `partner_max_length` (a request's, over
            // `--max-length`), then the ceiling of the text lease this host
            // already holds for the partner (the pool folds that into `host`,
            // see `models::Pool::partner_ceiling`), and only then the
            // partner's registry row. The last step is what an unpinned host
            // published before this field existed, byte for byte — so a caller
            // that pins nothing reads exactly the identity it always read.
            let partner_max_length = host.partner_max_length.unwrap_or(partner_row.max_tokens);
            identity.insert(
                "text_partner_space".into(),
                json!(space_id(
                    &partner,
                    &partner_rev,
                    facts.precision,
                    facts.dim,
                    partner_max_length,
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

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "google/embeddinggemma-2";
    const VISION: &str = "google/embeddinggemma-2-vision";
    /// The other image slot: its vectors never enter a text space.
    const JINA: &str = "jina-v5-omni-nano-retrieval-vision";

    /// The host a vision slot is described against: CPU, fp32, 512 wide, with
    /// no revision pinned and no partner ceiling.
    fn host() -> Host {
        Host {
            device: DeviceReq::Cpu,
            precision: Precision::Fp32,
            cache_dir: None,
            revision: None,
            dim: 512,
            max_length: None,
            partner_max_length: None,
        }
    }

    /// The facts a 512-wide CPU vision view reports (a vision slot's ceiling is
    /// the prompt budget, not a token count).
    fn facts() -> Facts {
        Facts { used_cuda: false, precision: Precision::Fp32, dim: 512, max_length: 0 }
    }

    /// The space the text partner's own lease serves at `max_length`.
    fn text_space(max_length: usize, host: &Host) -> String {
        let text = registry_row(TEXT).expect("the text model is in embroider's registry");
        let own = resolved_revision(TEXT, &text, &Host { revision: None, ..host.clone() }, Precision::Fp32);
        space_id(TEXT, &own, Precision::Fp32, 512, max_length, "text_embed")
    }

    /// A vision slot's `text_partner_space` is the text model's own space.
    ///
    /// The two repositories are pinned separately, so the vision slot's
    /// revision (a request's or `--revision`'s 40-hex commit) says nothing
    /// about the text model: stamping it on the partner names a space no text
    /// host can ever serve, which is what `ExternalVision` compares its image
    /// vectors against.
    #[test]
    fn a_vision_partner_space_does_not_take_the_vision_revision() {
        let vision = registry_row(VISION).expect("the vision slot is in embroider's registry");
        assert_eq!(vision.text_partner.as_deref(), Some(TEXT));
        let host = Host {
            // A 40-hex commit: the vision repository's own snapshot.
            revision: Some("0123456789abcdef0123456789abcdef01234567".to_string()),
            ..host()
        };
        let row = describe(VISION, &vision, &host, facts());
        let partner_space = row["text_partner_space"].as_str().expect("a partner space");
        assert!(
            !partner_space.contains("0123456789abcdef0123456789abcdef01234567"),
            "the vision revision was stamped on the text partner: {partner_space}"
        );
        // It is the partner's own revision: its cache snapshot, or the tier's
        // pin when nothing is cached.
        let text = registry_row(TEXT).expect("the text model is in embroider's registry");
        let own = resolved_revision(TEXT, &text, &Host { revision: None, ..host }, Precision::Fp32);
        assert_eq!(partner_space, space_id(TEXT, &own, Precision::Fp32, 512, text.max_tokens, "text_embed"));
    }

    /// Nothing pinned: the partner space is exactly the one this host published
    /// before `/admin/load` learned `partner_max_length` — the partner row's own
    /// ceiling, byte for byte.
    #[test]
    fn an_unpinned_vision_slot_names_the_partners_registry_ceiling() {
        let vision = registry_row(VISION).expect("the vision slot is in embroider's registry");
        let text = registry_row(TEXT).expect("the text model is in embroider's registry");
        let row = describe(VISION, &vision, &host(), facts());
        let partner_space = row["text_partner_space"].as_str().expect("a partner space");
        assert_eq!(partner_space, text_space(text.max_tokens, &host()));
        assert!(
            partner_space.ends_with(&format!(":fp32:512:{}:text_embed:{VECTOR_CONTRACT}", text.max_tokens)),
            "partner space: {partner_space}"
        );
        // The image identity itself is untouched by the partner's ceiling.
        assert!(
            row["space"]
                .as_str()
                .unwrap_or_default()
                .ends_with(&format!(":fp32:512:0:vision:{VECTOR_CONTRACT}")),
            "space: {}",
            row["space"]
        );
    }

    /// A pinned partner ceiling is the ceiling the partner space embeds: the
    /// image lane pins both leases, and the two spaces have to be one string.
    #[test]
    fn a_pinned_partner_max_length_is_the_text_leases_space() {
        let vision = registry_row(VISION).expect("the vision slot is in embroider's registry");
        let text = registry_row(TEXT).expect("the text model is in embroider's registry");
        for pinned in [4096, text.max_tokens, 128] {
            let host = Host { partner_max_length: Some(pinned), ..host() };
            let row = describe(VISION, &vision, &host, facts());
            let partner_space = row["text_partner_space"].as_str().expect("a partner space");
            assert_eq!(
                partner_space,
                text_space(pinned, &host),
                "the partner space must be the text lease's space at {pinned}"
            );
            assert!(
                partner_space.ends_with(&format!(":fp32:512:{pinned}:text_embed:{VECTOR_CONTRACT}")),
                "partner space: {partner_space}"
            );
        }
    }

    /// Jina's image slot fuses no text tower, so it publishes no fusion space —
    /// a pinned partner ceiling must not invent one.
    #[test]
    fn an_image_slot_without_a_fused_tower_names_no_partner_space() {
        let jina = registry_row(JINA).expect("Jina's image slot is in embroider's registry");
        assert_eq!(jina.kind, "vision");
        assert!(!shares_text_space(JINA, &jina), "Jina's slot is not fused onto a text model");
        let host = Host { partner_max_length: Some(4096), ..host() };
        let row = describe(JINA, &jina, &host, facts());
        assert!(row.get("text_partner_space").is_none(), "{row}");
    }

    /// `over()` resolves a request's partner ceiling over the process default,
    /// and leaves it empty when neither pins one.
    #[test]
    fn a_request_pins_the_partner_ceiling_over_the_process_default() {
        let defaults = Host { partner_max_length: Some(8192), ..host() };
        let untouched = defaults.over(&Overrides::default());
        assert_eq!(untouched.partner_max_length, Some(8192));
        let pinned = defaults.over(&Overrides { partner_max_length: Some(2048), ..Overrides::default() });
        assert_eq!(pinned.partner_max_length, Some(2048));
        // Nothing pinned anywhere stays nothing: the registry row decides.
        assert_eq!(host().over(&Overrides::default()).partner_max_length, None);
        assert_eq!(
            host()
                .over(&Overrides { partner_max_length: Some(512), ..Overrides::default() })
                .partner_max_length,
            Some(512)
        );
    }
}
