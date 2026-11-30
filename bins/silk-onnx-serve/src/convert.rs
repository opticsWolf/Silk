//! `POST /v1/convert`: bobine's warm converter behind HTTP.
//!
//! Port of `python -m bobine.serve`'s pool and route (Silk's Python
//! `bobine_server.py` swaps in a settings-dict translator, which this process
//! does not need: the settings arrive as JSON here and land on
//! `ConverterConfig` the same way).
//!
//! One warm converter per settings key (canonical, sorted JSON), serialised per
//! key and released when idle. The answer is NDJSON — one `{"page", "total"}`
//! line per page, then the result or the error — because a document can take
//! minutes and Silk's converter nodes stream progress.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bobine::{ConverterConfig, HybridConverter, ProgressHooks};
use serde_json::{json, Map, Value};

/// Settings a request may pass; the rest stay at their defaults, so the
/// canonical key cannot be poisoned by typos.
const SETTINGS: [&str; 11] = [
    "routing_mode",
    "extract_images",
    "device",
    "precision",
    "model_precision",
    "model_quantization",
    "table_backend",
    "use_onnx",
    "image_mode",
    "render_dpi",
    "formula_dpi",
];

/// One converter and when it was last used.
pub struct Warm {
    settings: Value,
    converter: Mutex<HybridConverter>,
    last_used: AtomicU64,
    documents: AtomicU64,
}

/// The warm pool: one converter per settings key, released when idle.
pub struct ConverterPool {
    cache_dir: PathBuf,
    idle: Duration,
    warm: Mutex<HashMap<String, Arc<Warm>>>,
}

impl ConverterPool {
    pub fn new(cache_dir: Option<PathBuf>, idle: Duration) -> Self {
        ConverterPool {
            cache_dir: cache_dir.unwrap_or_else(hub_cache_root),
            idle,
            warm: Mutex::new(HashMap::new()),
        }
    }

    /// The converter for *settings*, opening one if this key is new.
    pub fn acquire(&self, settings: &Value) -> Result<Arc<Warm>, String> {
        let key = canonical_key(settings);
        let mut warm = self.warm.lock().map_err(|_| "converter pool lock poisoned".to_string())?;
        if let Some(existing) = warm.get(&key) {
            existing.last_used.store(now_secs(), Ordering::Relaxed);
            return Ok(existing.clone());
        }
        let config = config_from(settings)?;
        let converter = HybridConverter::new(config, &self.cache_dir);
        let entry = Arc::new(Warm {
            settings: settings.clone(),
            converter: Mutex::new(converter),
            last_used: AtomicU64::new(now_secs()),
            documents: AtomicU64::new(0),
        });
        warm.insert(key, entry.clone());
        Ok(entry)
    }

    /// Close converters idle for at least the configured timeout.
    pub fn release_idle(&self) {
        if self.idle.is_zero() {
            return;
        }
        let Ok(mut warm) = self.warm.lock() else {
            return;
        };
        let now = now_secs();
        warm.retain(|_, entry| {
            if now.saturating_sub(entry.last_used.load(Ordering::Relaxed)) < self.idle.as_secs() {
                return true;
            }
            // A busy converter is skipped: its request owns it.
            match entry.converter.try_lock() {
                Ok(mut converter) => {
                    converter.close();
                    false
                }
                Err(_) => true,
            }
        });
    }

    /// `/v1/models`' warm section: settings, last use, documents converted.
    pub fn report(&self) -> Vec<Value> {
        let Ok(warm) = self.warm.lock() else {
            return Vec::new();
        };
        warm.values()
            .map(|entry| {
                let describe =
                    entry.converter.lock().map(|converter| describe(&converter)).unwrap_or(Value::Null);
                json!({
                    "settings": entry.settings,
                    "last_used": entry.last_used.load(Ordering::Relaxed),
                    "documents": entry.documents.load(Ordering::Relaxed),
                    "describe": describe,
                })
            })
            .collect()
    }
}

/// The pool's canonical key: sorted JSON of the known settings, `null` dropped.
pub fn canonical_key(settings: &Value) -> String {
    let Some(map) = settings.as_object() else {
        return "{}".to_string();
    };
    let mut chosen: Vec<(&String, &Value)> =
        map.iter().filter(|(key, value)| SETTINGS.contains(&key.as_str()) && !value.is_null()).collect();
    chosen.sort_by(|a, b| a.0.cmp(b.0));
    let picked: Map<String, Value> =
        chosen.into_iter().map(|(key, value)| (key.clone(), value.clone())).collect();
    serde_json::to_string(&picked).unwrap_or_else(|_| "{}".to_string())
}

/// Settings words over the converter's defaults (Python's
/// `ConverterConfig(**settings)`).
fn config_from(settings: &Value) -> Result<ConverterConfig, String> {
    let mut merged = serde_json::to_value(ConverterConfig::default())
        .map_err(|err| format!("converter defaults: {err}"))?;
    if let (Some(target), Some(given)) = (merged.as_object_mut(), settings.as_object()) {
        for (key, value) in given {
            if SETTINGS.contains(&key.as_str()) && !value.is_null() {
                target.insert(key.clone(), value.clone());
            }
        }
    }
    serde_json::from_value(merged).map_err(|err| format!("bad settings: {err}"))
}

/// A warm converter's `describe()`, the per-pass runtime report.
pub fn describe(converter: &HybridConverter) -> Value {
    let report = converter.runtime_report();
    let mut passes = Map::new();
    for (slot, pass) in &report.passes {
        passes.insert(
            (*slot).to_string(),
            json!({
                "providers": pass.providers,
                "policy": pass.policy,
                "precision": pass.precision,
                "landed": pass.landed,
            }),
        );
    }
    json!({
        "device_requested": report.device_requested,
        "precision_requested": report.precision_requested,
        "passes": passes,
    })
}

/// What one conversion answered, as the last NDJSON line.
pub fn result_line(document: &bobine::ConvertedDocument, converter: &HybridConverter) -> Value {
    json!({
        "md_path": document.md_path.to_string_lossy(),
        "image_dir": document.image_dir.to_string_lossy(),
        "page_count": document.page_count,
        "image_count": document.image_count,
        "data_files": document.data_files.iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>(),
        "document": true,
        "describe": describe(converter),
    })
}

/// Convert one document, reporting each page through *on_page*.
pub fn convert(
    entry: &Warm,
    path: &Path,
    output_dir: &Path,
    on_page: impl Fn(usize, usize),
) -> Result<Value, String> {
    let mut converter = entry.converter.lock().map_err(|_| "converter lock poisoned".to_string())?;
    let hooks = ProgressHooks { should_continue: Box::new(|| true), on_page: Box::new(on_page) };
    entry.last_used.store(now_secs(), Ordering::Relaxed);
    let document =
        converter.ingest_document(path, output_dir, None, &hooks).map_err(|err| format!("{err}"))?;
    entry.documents.fetch_add(1, Ordering::Relaxed);
    Ok(result_line(&document, &converter))
}

/// The converter-model hub cache root (`None` = the env-resolved default).
fn hub_cache_root() -> PathBuf {
    for key in ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"] {
        if let Some(value) = std::env::var_os(key) {
            return PathBuf::from(value);
        }
    }
    if let Some(home) = std::env::var_os("HF_HOME") {
        return PathBuf::from(home).join("hub");
    }
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".cache").join("huggingface").join("hub")
}

fn now_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}
