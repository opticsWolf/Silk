//! The warm model pool: one loaded session per model id, kept warm until idle.
//!
//! Every model embroider opens is synchronous (ONNX Runtime sessions are), so
//! loading and inference both run on `spawn_blocking`. The pool owns the
//! `Arc<RwLock<HashMap<id, Model>>>` SILK_RUST_PLAN §11.2 asks for, minus the
//! explicit refcounts: Silk's `OnnxSidecarManager` does the refcounting and
//! tells this process what to drop (`/admin/load`, `/admin/unload`, `--idle`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use embroider::{
    Decider, Decider2B, DeviceReq, GemmaVision, JinaV5, JinaV5Vision, LayaDecider, Reranker, TokenizerHandle,
};

use crate::identity::{self, Facts, Host, RegistryRow};

/// One model kind behind one loaded session.
pub enum Session {
    Embed(Box<JinaV5>),
    VisionGemma(Box<GemmaVision>),
    VisionJina(Box<JinaV5Vision>),
    Rerank(Box<Reranker>),
    Decide(Box<Decider>),
    Laya(Box<LayaDecider>),
    Decider2B(Box<Decider2B>),
    /// Unit tests only: a real session needs weights on disk.
    #[cfg(test)]
    Stub,
}

/// A loaded model plus the bookkeeping the pool needs.
pub struct Model {
    pub id: String,
    pub row: RegistryRow,
    /// Serialises inference on this session (one ONNX session, one call at a
    /// time — bobine's and Python's host do the same).
    session: Mutex<Session>,
    /// `None` until asked; `Some(None)` when the tokenizer cannot open by id.
    tokenizer: Mutex<Option<Option<TokenizerHandle>>>,
    /// Unix seconds of the last use, for the idle sweep.
    last_used: AtomicU64,
    /// What the session reported about itself when it opened. Read once: these
    /// do not change after `open()`, and `/health` and `/v1/models` must never
    /// wait on the session lock an inference holds for minutes.
    facts: Facts,
}

/// What a caller wants from a model, in route vocabulary.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Need {
    /// `/v1/embeddings`
    Text,
    /// `/v1/images/embeddings`
    Image,
    /// `/v1/rerank`
    Rerank,
    /// `/v1/systemone`
    SystemOne,
    /// `/tokenize`: every kind that has a tokenizer.
    AnyText,
    /// `/admin/load`: whatever the registry says this id is.
    Any,
}

impl Need {
    pub fn accepts(self, kind: &str) -> bool {
        match self {
            Need::Text => kind == "embed",
            Need::Image => kind == "vision",
            Need::Rerank => kind == "rerank",
            Need::SystemOne => kind.starts_with("decide"),
            Need::AnyText => matches!(kind, "embed" | "rerank" | "decide" | "decide-laya" | "decide-2b"),
            Need::Any => true,
        }
    }

    /// The `GET /v1/models` kind a caller of this route wants, for the 501
    /// message (Python names the loaded kind instead).
    pub fn describe(self) -> &'static str {
        match self {
            Need::Text => "embed",
            Need::Image => "vision",
            Need::Rerank => "rerank",
            Need::SystemOne => "decide",
            Need::AnyText => "text",
            Need::Any => "any",
        }
    }
}

/// A load or an inference failure, in the shape the routes report.
#[derive(Debug)]
pub enum PoolError {
    /// The model is not served by this kind (HTTP 501).
    Unsupported(String),
    /// The request names something the host cannot serve (HTTP 400).
    BadRequest(String),
    /// The model did not open or the run failed (HTTP 500).
    Internal(String),
}

impl Model {
    pub fn new(id: String, row: RegistryRow, session: Session) -> Self {
        let facts = facts_of(&session);
        Model {
            id,
            row,
            session: Mutex::new(session),
            tokenizer: Mutex::new(None),
            last_used: AtomicU64::new(now_secs()),
            facts,
        }
    }

    pub fn touch(&self) {
        self.last_used.store(now_secs(), Ordering::Relaxed);
    }

    pub fn idle_for(&self) -> Duration {
        Duration::from_secs(now_secs().saturating_sub(self.last_used.load(Ordering::Relaxed)))
    }

    /// Take the session lock. Called inside `spawn_blocking` only: sessions are
    /// synchronous and one call at a time.
    pub fn lock(&self) -> Result<std::sync::MutexGuard<'_, Session>, String> {
        self.session.lock().map_err(|_| format!("{}: session lock poisoned", self.id))
    }

    /// Token ids for *text*, or `None` when the model's tokenizer will not open
    /// by id (Python's `[0] * count` placeholder then applies).
    pub fn tokenize(&self, text: &str, host: &Host) -> Option<Vec<u32>> {
        let mut slot = self.tokenizer.lock().ok()?;
        if slot.is_none() {
            *slot =
                Some(TokenizerHandle::open(&self.id, host.revision.as_deref(), host.cache_dir.clone()).ok());
        }
        slot.as_ref()?.as_ref()?.encode_ids(text).ok()
    }

    /// The session facts `describe()` reads, as the loaded session reported
    /// them when it opened. No lock: `/health` reads this while an inference is
    /// running.
    pub fn facts(&self) -> Facts {
        self.facts
    }
}

/// The facts an opened session reports. Called once, from `Model::new`.
fn facts_of(session: &Session) -> Facts {
    match session {
        Session::Embed(model) => Facts {
            used_cuda: model.used_cuda(),
            precision: model.precision(),
            dim: model.dim(),
            max_length: model.max_len(),
        },
        Session::VisionGemma(model) => Facts {
            used_cuda: model.used_cuda(),
            precision: model.precision(),
            dim: model.dim(),
            max_length: 0,
        },
        Session::VisionJina(model) => Facts {
            used_cuda: model.used_cuda(),
            precision: model.precision(),
            dim: model.dim(),
            max_length: 0,
        },
        Session::Rerank(model) => Facts {
            used_cuda: model.used_cuda(),
            precision: model.precision(),
            dim: 0,
            max_length: model.max_len(),
        },
        Session::Decide(model) => Facts {
            used_cuda: model.used_cuda(),
            precision: model.precision(),
            dim: 0,
            max_length: model.max_len(),
        },
        Session::Laya(model) => Facts {
            used_cuda: model.used_cuda(),
            precision: model.precision(),
            dim: 0,
            max_length: model.max_len(),
        },
        Session::Decider2B(model) => Facts {
            used_cuda: model.used_cuda(),
            precision: model.precision(),
            dim: 0,
            max_length: model.max_len(),
        },
        #[cfg(test)]
        Session::Stub => {
            Facts { used_cuda: false, precision: embroider::Precision::Fp32, dim: 0, max_length: 0 }
        }
    }
}

type Slot = Arc<Model>;

/// The models this host has open, plus the host-wide open options.
pub struct Pool {
    pub host: Host,
    models: tokio::sync::RwLock<HashMap<String, Slot>>,
    /// One load at a time: two concurrent requests for the same model would
    /// otherwise open two sessions and leak one.
    load: tokio::sync::Mutex<()>,
    pub loaded_at: Mutex<Vec<(String, SystemTime)>>,
}

impl Pool {
    pub fn new(host: Host) -> Self {
        Pool {
            host,
            models: tokio::sync::RwLock::new(HashMap::new()),
            load: tokio::sync::Mutex::new(()),
            loaded_at: Mutex::new(Vec::new()),
        }
    }

    /// Model ids currently warm, oldest load first.
    pub async fn ids(&self) -> Vec<String> {
        // The load log is a std lock: take it before awaiting, so no async
        // guard is held while a short blocking one is taken.
        let log = self.loaded_at.lock().map(|log| log.clone()).unwrap_or_default();
        let models = self.models.read().await;
        let mut ids: Vec<(SystemTime, String)> =
            log.into_iter().filter(|(id, _)| models.contains_key(id)).map(|(id, at)| (at, id)).collect();
        ids.sort_by_key(|(at, _)| *at);
        ids.into_iter().map(|(_, id)| id).collect()
    }

    pub async fn get(&self, model_id: &str) -> Option<Slot> {
        self.models.read().await.get(model_id).cloned()
    }

    /// The model a request without an explicit `model` names: the first loaded
    /// one this need accepts, else the first declared one.
    pub async fn default_for(&self, need: Need, declared: &[String]) -> Option<String> {
        for id in self.ids().await {
            if let Some(model) = self.get(&id).await {
                if need.accepts(&model.row.kind) {
                    return Some(id);
                }
            }
        }
        declared
            .iter()
            .find(|id| identity::registry_row(id).is_some_and(|row| need.accepts(&row.kind)))
            .cloned()
    }

    /// The warm model *model_id*, opening it on first use.
    pub async fn ensure(&self, model_id: &str, need: Need) -> Result<Slot, PoolError> {
        let row = identity::registry_row(model_id).ok_or_else(|| {
            PoolError::BadRequest(format!(
                "'{model_id}' is not in embroider's registry; a host serves registry ids only ({} of them)",
                identity::KINDS.join(", ")
            ))
        })?;
        if !need.accepts(&row.kind) {
            return Err(PoolError::Unsupported(format!(
                "'{model_id}' is a {} model; this route serves {need_kind} models",
                row.kind,
                need_kind = need.describe()
            )));
        }
        if let Some(model) = self.get(model_id).await {
            model.touch();
            return Ok(model);
        }
        let _guard = self.load.lock().await;
        if let Some(model) = self.get(model_id).await {
            model.touch();
            return Ok(model);
        }
        let id = model_id.to_string();
        let host = self.host.clone();
        let open_id = id.clone();
        let open_row = row.clone();
        // Opening reads weights and the session's own facts: both belong on the
        // blocking thread, never on an async one.
        let opened_id = id.clone();
        let model: Slot = tokio::task::spawn_blocking(move || {
            let session = open(&open_id, &open_row, &host)?;
            Ok::<Slot, PoolError>(Arc::new(Model::new(opened_id, row, session)))
        })
        .await
        .map_err(|err| PoolError::Internal(format!("{model_id}: load task failed: {err}")))??;
        self.models.write().await.insert(id.clone(), model.clone());
        if let Ok(mut log) = self.loaded_at.lock() {
            log.push((id, SystemTime::now()));
        }
        eprintln!("silk-onnx-serve: loaded {model_id}");
        Ok(model)
    }

    /// Drop the model. Returns false when it was not open.
    pub async fn unload(&self, model_id: &str) -> bool {
        let removed = self.models.write().await.remove(model_id);
        let dropped = removed.is_some();
        if dropped {
            if let Ok(mut log) = self.loaded_at.lock() {
                log.retain(|(id, _)| id != model_id);
            }
            eprintln!("silk-onnx-serve: unloaded {model_id}");
        }
        if let Some(model) = removed {
            // The last Arc releases the ONNX session, which tears down runtime
            // state: not work for an async thread.
            let _ = tokio::task::spawn_blocking(move || drop(model)).await;
        }
        dropped
    }

    /// Drop every model idle for at least *idle* (a model in the middle of a
    /// call is skipped: its request owns it).
    pub async fn sweep(&self, idle: Duration) -> Vec<String> {
        let mut released = Vec::new();
        if idle.is_zero() {
            return released;
        }
        let stale: Vec<String> = {
            let models = self.models.read().await;
            models.iter().filter(|(_, model)| model.idle_for() >= idle).map(|(id, _)| id.clone()).collect()
        };
        for id in stale {
            let busy = match self.get(&id).await {
                Some(model) => model.session.try_lock().is_err(),
                None => false,
            };
            if busy {
                continue;
            }
            if self.unload(&id).await {
                released.push(id);
            }
        }
        released
    }
}

/// Open one model. Called on a blocking thread.
fn open(model_id: &str, row: &RegistryRow, host: &Host) -> Result<Session, PoolError> {
    let revision = host.revision.as_deref();
    let cache_dir: Option<PathBuf> = host.cache_dir.clone();
    let device: DeviceReq = host.device;
    let precision = host.precision;
    let dim = if host.dim == 0 { row.native_dim } else { host.dim };
    let result = match row.kind.as_str() {
        "embed" => {
            JinaV5::open(model_id, revision, cache_dir, dim, device, host.max_length, precision, false)
                .map(|model| Session::Embed(Box::new(model)))
        }
        "vision" if model_id.starts_with("google/") => {
            GemmaVision::open(model_id, revision, cache_dir, dim, device, precision, None)
                .map(|m| Session::VisionGemma(Box::new(m)))
        }
        "vision" => JinaV5Vision::open(model_id, revision, cache_dir, dim, device, precision, None)
            .map(|m| Session::VisionJina(Box::new(m))),
        "rerank" => Reranker::open(model_id, revision, cache_dir, device, host.max_length, precision, false)
            .map(|m| Session::Rerank(Box::new(m))),
        "decide" => Decider::open(model_id, revision, cache_dir, device, host.max_length, precision, false)
            .map(|m| Session::Decide(Box::new(m))),
        "decide-laya" => {
            LayaDecider::open(model_id, revision, cache_dir, device, host.max_length, precision, false)
                .map(|m| Session::Laya(Box::new(m)))
        }
        "decide-2b" => {
            Decider2B::open(model_id, revision, cache_dir, device, host.max_length, precision, false)
                .map(|m| Session::Decider2B(Box::new(m)))
        }
        other => {
            return Err(PoolError::BadRequest(format!(
                "'{model_id}' has kind '{other}', which this host does not serve"
            )))
        }
    };
    result.map_err(|err| PoolError::Internal(format!("could not open {model_id}: {err:#}")))
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;
    use std::time::Instant;

    /// How long a test thread pretends inference is running.
    const HELD: Duration = Duration::from_millis(1500);

    #[test]
    fn facts_never_wait_on_the_session_lock() {
        let model = Arc::new(Model::new("test/stub".to_string(), RegistryRow::default(), Session::Stub));
        let (held_tx, held_rx) = channel::<()>();
        let (release_tx, release_rx) = channel::<()>();
        let holder = {
            let model = Arc::clone(&model);
            std::thread::spawn(move || {
                let guard = model.lock().expect("session lock");
                held_tx.send(()).expect("signal");
                let _ = release_rx.recv_timeout(HELD);
                drop(guard);
            })
        };
        held_rx.recv_timeout(Duration::from_secs(10)).expect("the holder took the lock");

        let started = Instant::now();
        let facts = model.facts();
        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_millis(200), "facts() waited {elapsed:?} on a session in use");
        assert_eq!(facts.dim, 0);
        assert_eq!(facts.max_length, 0);

        release_tx.send(()).expect("release");
        holder.join().expect("holder");
    }
}
