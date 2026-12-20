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

    /// Close converters idle for at least the configured timeout. Returns how
    /// many it closed.
    ///
    /// Nothing is closed under the map lock: `close()` tears down ONNX sessions
    /// and can take a moment, and `/health` nor `acquire` may queue behind it.
    pub fn release_idle(&self) -> usize {
        if self.idle.is_zero() {
            return 0;
        }
        let closing: Vec<Arc<Warm>> = {
            let Ok(mut warm) = self.warm.lock() else {
                return 0;
            };
            let now = now_secs();
            let mut keys = Vec::new();
            let mut closing = Vec::new();
            for (key, entry) in warm.iter() {
                if now.saturating_sub(entry.last_used.load(Ordering::Relaxed)) < self.idle.as_secs() {
                    continue;
                }
                // A busy converter is skipped: its request owns it.
                if entry.converter.try_lock().is_err() {
                    continue;
                }
                keys.push(key.clone());
                closing.push(Arc::clone(entry));
            }
            // Taken out of the map under the same lock that found them idle, so
            // no `acquire` can hand a closing converter to a request.
            for key in keys {
                warm.remove(&key);
            }
            closing
        };
        let closed = closing.len();
        for entry in closing {
            if let Ok(mut converter) = entry.converter.lock() {
                converter.close();
            }
        }
        closed
    }

    /// `/health`/`/v1/models`' warm section: settings, last use, documents
    /// converted.
    pub fn report(&self) -> Vec<Value> {
        let entries: Vec<Arc<Warm>> = {
            let Ok(warm) = self.warm.lock() else {
                return Vec::new();
            };
            warm.values().cloned().collect()
        };
        // The map lock is released before any converter is touched: a
        // conversion holds its own lock for minutes, and /health may not wait
        // for it (nor block every other `acquire` behind that wait).
        entries
            .iter()
            .map(|entry| {
                // `try_lock`, never `lock`: a conversion holds this lock for
                // minutes, and /health answers now either way.
                let describe = entry.converter.try_lock().ok().map(|converter| describe(&converter));
                json!({
                    "settings": entry.settings,
                    "last_used": entry.last_used.load(Ordering::Relaxed),
                    "documents": entry.documents.load(Ordering::Relaxed),
                    "busy": describe.is_none(),
                    "describe": describe.unwrap_or(Value::Null),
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

/// The hooks `/v1/convert` runs bobine with: page lines while the client is
/// still reading the answer, and a stop as soon as it is not.
pub fn progress_hooks<'a>(
    tx: &tokio::sync::mpsc::Sender<String>,
    on_page: impl Fn(usize, usize) + 'a,
) -> ProgressHooks<'a> {
    let answer = tx.clone();
    // bobine asks the gate before each page: a client that hung up closes the
    // answer channel, and its conversion must stop and free the converter
    // instead of running to the end for nobody. `ProgressHooks` is
    // `#[non_exhaustive]` since bobine 0.11, so it is built, not spelled out.
    ProgressHooks::new()
        .with_should_continue(move || !answer.is_closed())
        .with_on_page(on_page)
}

/// Convert one document, reporting each page through *hooks*.
pub fn convert(
    entry: &Warm,
    path: &Path,
    output_dir: &Path,
    hooks: &ProgressHooks<'_>,
) -> Result<Value, String> {
    let mut converter = entry.converter.lock().map_err(|_| "converter lock poisoned".to_string())?;
    entry.last_used.store(now_secs(), Ordering::Relaxed);
    let document =
        converter.ingest_document(path, output_dir, None, hooks).map_err(|err| format!("{err}"))?;
    if !(hooks.should_continue)() {
        // bobine ends a stopped run with `Ok`: the pages it managed, no error.
        // Report the stop as one instead of a document nobody asked for.
        return Err("stopped: the client stopped reading the answer".to_string());
    }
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

#[cfg(test)]
impl Warm {
    /// Hold this converter's lock the way a running conversion does.
    pub(crate) fn hold_lock(&self) -> std::sync::MutexGuard<'_, HybridConverter> {
        self.converter.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Backdate the entry, for the idle-sweep test (no weights needed).
    pub(crate) fn age(&self, seconds: u64) {
        self.last_used.store(now_secs().saturating_sub(seconds), Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;
    use std::time::Instant;

    /// How long a test thread pretends a conversion is running.
    const HELD: Duration = Duration::from_millis(1500);

    /// A pool with a converter for `routing_mode: never`. No weights: bobine
    /// opens its ONNX sessions lazily, on the first page that needs one.
    fn pool() -> ConverterPool {
        ConverterPool::new(Some(std::env::temp_dir()), Duration::from_secs(600))
    }

    #[test]
    fn report_never_waits_on_a_converter_in_use() {
        let pool = pool();
        let entry = pool.acquire(&json!({"routing_mode": "never"})).expect("acquire");
        let (held_tx, held_rx) = channel::<()>();
        let (release_tx, release_rx) = channel::<()>();
        let holder = {
            let entry = Arc::clone(&entry);
            std::thread::spawn(move || {
                let guard = entry.hold_lock();
                held_tx.send(()).expect("signal");
                let _ = release_rx.recv_timeout(HELD);
                drop(guard);
            })
        };
        held_rx.recv_timeout(Duration::from_secs(10)).expect("the holder took the lock");

        let started = Instant::now();
        let report = pool.report();
        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_millis(200), "report() waited {elapsed:?} on a converter in use");
        assert_eq!(report.len(), 1, "{report:?}");
        assert_eq!(report[0]["busy"], json!(true), "a converter in use reports busy: {:?}", report[0]);
        assert!(report[0]["describe"].is_null(), "busy converters carry no describe: {:?}", report[0]);

        // Another settings key must not queue behind the held converter.
        let started = Instant::now();
        let other = pool.acquire(&json!({"routing_mode": "auto"})).expect("acquire while busy");
        assert!(started.elapsed() < Duration::from_millis(200), "acquire queued behind a busy converter");
        drop(other);

        release_tx.send(()).expect("release");
        holder.join().expect("holder");
        let report = pool.report();
        assert_eq!(report[0]["busy"], json!(false), "{report:?}");
        assert!(report[0]["describe"].is_object(), "{report:?}");
    }

    #[test]
    fn a_conversion_stops_when_the_answer_is_no_longer_read() {
        let (tx, rx) = tokio::sync::mpsc::channel::<String>(8);
        let hooks = progress_hooks(&tx, |_, _| {});
        assert!((hooks.should_continue)(), "a client that is reading keeps the conversion going");
        drop(rx);
        assert!(!(hooks.should_continue)(), "a closed answer channel stops the conversion");
    }
}
