//! The two-tier pool: `Engine`s (one ONNX session) behind `View`s (one served
//! width).
//!
//! An `Engine` is the expensive half — an ONNX Runtime session opened at the
//! model's native width, the tokenizer, the identity facts, all in RAM/VRAM.
//! It is shared by every width the same `(model_id, revision, precision,
//! max_length)` serves; a `View` is the cheap half — a handle, a width, a
//! refcount — and answers with the engine's vector sliced and re-normalised.
//! That is the MRL ladder served from one session instead of one session per
//! width, and it is what okfgraph's `ExternalEmbedder` gets to pin: one
//! `space` per view, all of them over the same weights.
//!
//! Every model embroider opens is synchronous (ONNX Runtime sessions are), so
//! loading and inference both run on `spawn_blocking`. `Engine`s are opened
//! behind a per-key async mutex: two concurrent requests for the same engine
//! open one session, while loading model A never waits on loading model B.
//! Silk's `OnnxSidecarManager` owns the process-level refcounts and tells this
//! side what to drop (`/admin/load`, `/admin/unload`, `--idle`).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use embroider::{
    Decider, Decider2B, DeviceReq, GemmaVision, JinaV5, JinaV5Vision, LayaDecider, Precision, Reranker,
    TokenizerHandle,
};

use crate::identity::{self, Facts, Host, Overrides, RegistryRow};

/// The narrowest Matryoshka width this host serves. Below this a truncated
/// vector is noise, and every ladder embroider ships starts at 32.
const MIN_DIM: usize = 32;

/// The prefix of every handle id. It must be a word, never a bare number:
/// okfgraph's `ExternalReranker::open` builds its base by stripping a trailing
/// `/v1` from the handle's endpoint **repeatedly** (`src/embed/external.rs`
/// ~1187), so an id that ends in a `v1` segment takes the endpoint
/// (`.../views/v1/v1`) down to `.../views` and every route built from it 404s.
/// `view-1` never reads as a version segment, so the client's base always
/// lands on `.../views/view-1`.
const HANDLE_PREFIX: &str = "view-";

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

/// The identity of one ONNX session: everything `open()` bakes in, so two
/// requests that would open the same session land on the same key.
#[derive(Clone, Debug)]
pub struct EngineKey {
    pub model_id: String,
    /// The resolved snapshot sha (`""` when the model is unpinned and uncached).
    pub revision: String,
    /// The precision tier that landed on this host's device, not the tier that
    /// was asked for: `auto` on CPU and an explicit `fp32` open one session.
    pub precision: Precision,
    /// The effective ceiling. embroider 0.16.1 bakes `max_length` into its
    /// private tokenizer at `open()`, so two ceilings are two sessions.
    pub max_length: usize,
}

// `embroider::Precision` is a foreign, fieldless enum that derives `PartialEq`
// and nothing else, so `Eq`/`Hash` are written out here. `as_str()` is
// injective over its variants, which keeps the `Hash` incidence in step with
// the equality below (a `HashMap` needs exactly that).
impl PartialEq for EngineKey {
    fn eq(&self, other: &Self) -> bool {
        self.model_id == other.model_id
            && self.revision == other.revision
            && self.precision == other.precision
            && self.max_length == other.max_length
    }
}

impl Eq for EngineKey {}

impl Hash for EngineKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.model_id.hash(state);
        self.revision.hash(state);
        self.precision.as_str().hash(state);
        self.max_length.hash(state);
    }
}

/// One served handle: an `EngineKey` plus the width it answers at.
#[derive(Clone, Debug, Hash, Eq, PartialEq)]
pub struct ViewKey {
    pub engine: EngineKey,
    /// The resolved width: `row.native_dim` when the request asked for `0` on
    /// embed/vision, and `0` for the kinds that serve no vectors.
    pub dim: usize,
}

/// One ONNX session, shared by every view of its model.
pub struct Engine {
    pub key: EngineKey,
    pub row: RegistryRow,
    /// The host this engine resolved against (the request's revision,
    /// precision and cache), so a narrower view can publish its identity back.
    pub host: Host,
    /// What the session reported about itself when it opened. Read once: these
    /// do not change after `open()`, and `/health` and `/v1/models` must never
    /// wait on the session lock an inference holds for minutes.
    pub facts: Facts,
    /// Serialises inference on this session (one ONNX session, one call at a
    /// time — bobine's and Python's host do the same).
    session: Mutex<Session>,
    /// `None` until asked; `Some(None)` when the tokenizer cannot open by id.
    tokenizer: Mutex<Option<Option<TokenizerHandle>>>,
    /// Unix seconds of the last use, for the idle sweep.
    last_used: AtomicU64,
    /// How many views point here (a view is what a caller holds, so the engine
    /// is dropped when the last view of it is).
    refcount: AtomicUsize,
}

impl Engine {
    fn new(key: EngineKey, row: RegistryRow, host: Host, session: Session) -> Arc<Self> {
        let facts = facts_of(&session);
        Arc::new(Engine {
            key,
            row,
            host,
            facts,
            session: Mutex::new(session),
            tokenizer: Mutex::new(None),
            last_used: AtomicU64::new(now_secs()),
            refcount: AtomicUsize::new(0),
        })
    }

    pub fn touch(&self) {
        self.last_used.store(now_secs(), Ordering::Relaxed);
    }

    /// A view is mid-call when this session lock is held; the idle sweep
    /// leaves such an engine alone.
    pub fn is_busy(&self) -> bool {
        self.session.try_lock().is_err()
    }

    /// Take the session lock. Called inside `spawn_blocking` only: sessions are
    /// synchronous and one call at a time.
    pub fn lock(&self) -> Result<std::sync::MutexGuard<'_, Session>, String> {
        self.session.lock().map_err(|_| format!("{}: session lock poisoned", self.key.model_id))
    }

    /// Token ids for *text*, or `None` when the model's tokenizer will not open
    /// by id (Python's `[0] * count` placeholder then applies).
    pub fn tokenize(&self, text: &str) -> Option<Vec<u32>> {
        let mut slot = self.tokenizer.lock().ok()?;
        if slot.is_none() {
            *slot = Some(
                TokenizerHandle::open(
                    &self.key.model_id,
                    self.host.revision.as_deref(),
                    self.host.cache_dir.clone(),
                )
                .ok(),
            );
        }
        slot.as_ref()?.as_ref()?.encode_ids(text).ok()
    }

    /// The number of views pointing here.
    pub fn refcount(&self) -> usize {
        self.refcount.load(Ordering::SeqCst)
    }

    fn add_view(&self) {
        self.refcount.fetch_add(1, Ordering::SeqCst);
    }

    fn drop_view(&self) -> usize {
        let mut current = self.refcount.load(Ordering::SeqCst);
        while current > 0 {
            match self.refcount.compare_exchange_weak(
                current,
                current - 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return current - 1,
                Err(actual) => current = actual,
            }
        }
        0
    }
}

/// One served handle over a shared engine.
pub struct View {
    /// `"view-1"`, `"view-2"`, … ([`HANDLE_PREFIX`]): stable and unique for its
    /// whole life, never reused (a graph that pinned a handle must never reach
    /// another model through it), and never a `v1`-like segment, so okfgraph's
    /// `/v1`-stripping base keeps the handle.
    pub handle_id: String,
    pub key: ViewKey,
    pub engine: Arc<Engine>,
    /// The width this view answers at (the slice length).
    pub dim: usize,
    pub max_length: usize,
    last_used: AtomicU64,
    /// Explicit `/admin/load` count. An ad-hoc `/v1/*` view is created at `0`
    /// and may be dropped by `--idle`; a pinned view is not.
    refcount: AtomicUsize,
}

impl View {
    fn new(handle_id: String, engine: Arc<Engine>, dim: usize, max_length: usize) -> Arc<Self> {
        engine.add_view();
        Arc::new(View {
            handle_id,
            key: ViewKey { engine: engine.key.clone(), dim },
            engine,
            dim,
            max_length,
            last_used: AtomicU64::new(now_secs()),
            refcount: AtomicUsize::new(0),
        })
    }

    pub fn model_id(&self) -> &str {
        &self.key.engine.model_id
    }

    pub fn row(&self) -> &RegistryRow {
        &self.engine.row
    }

    pub fn touch(&self) {
        self.last_used.store(now_secs(), Ordering::Relaxed);
        self.engine.touch();
    }

    pub fn idle_for(&self) -> Duration {
        Duration::from_secs(now_secs().saturating_sub(self.last_used.load(Ordering::Relaxed)))
    }

    /// The engine's facts at this view's width and ceiling: what `describe()`
    /// publishes for this handle.
    pub fn facts(&self) -> Facts {
        Facts { dim: self.dim, max_length: self.max_length, ..self.engine.facts }
    }

    /// The host to `describe()` this view with: the engine's resolution (device,
    /// tier, revision, cache) with this view's width and ceiling over it, so
    /// the published `space` is the one this handle actually serves.
    pub fn host(&self) -> Host {
        Host {
            device: self.engine.host.device,
            precision: self.engine.host.precision,
            cache_dir: self.engine.host.cache_dir.clone(),
            revision: self.engine.host.revision.clone(),
            dim: self.dim,
            max_length: Some(self.max_length),
        }
    }

    /// The vector this view serves.
    ///
    /// A narrower view slices the session's native vector and re-normalises it
    /// (Matryoshka truncation is only meaningful on a unit vector); a
    /// native-width view returns the session's vector **untouched**, so the
    /// host and an in-process `embroider` caller stay bit-identical (`abs = 0`)
    /// rather than a division apart.
    pub fn project(&self, mut vector: Vec<f32>) -> Vec<f32> {
        if self.dim == 0 || self.dim >= vector.len() {
            return vector;
        }
        vector.truncate(self.dim);
        let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut vector {
                *x /= norm;
            }
        }
        vector
    }

    /// The explicit `/admin/load` count.
    pub fn refcount(&self) -> usize {
        self.refcount.load(Ordering::SeqCst)
    }

    fn pin(&self) -> usize {
        self.refcount.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Drop one explicit load. Never goes below zero: an ad-hoc view was never
    /// pinned, and unloading it just closes it.
    fn release(&self) -> usize {
        let mut current = self.refcount.load(Ordering::SeqCst);
        while current > 0 {
            match self.refcount.compare_exchange_weak(
                current,
                current - 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return current - 1,
                Err(actual) => current = actual,
            }
        }
        0
    }
}

/// The facts an opened session reports. Called once, from `Engine::new`.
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

/// What one engine open is told to build.
#[derive(Clone, Debug)]
pub struct OpenSpec {
    pub model_id: String,
    pub row: RegistryRow,
    pub revision: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub device: DeviceReq,
    /// The tier the request asked for; `open()` lands it (and warns when an
    /// explicit `fp16` meets a CPU session).
    pub precision: Precision,
    /// The ceiling as the caller asked for it (`None` = the model's own).
    pub max_length: Option<usize>,
    /// The width to open the session at: the model's native width for the
    /// vector kinds, `0` otherwise. Views slice; the session does not.
    pub dim: usize,
}

/// How a pool opens a session. Real hosts open through embroider; tests inject
/// a stub so the sharing rules can be exercised without weights on disk.
pub type Opener = Arc<dyn Fn(&OpenSpec) -> Result<Session, PoolError> + Send + Sync>;

/// What one view is asked for: `/admin/load`'s body, or an ad-hoc `/v1/*` call
/// resolved against the host defaults.
#[derive(Clone, Debug)]
pub struct ViewRequest {
    pub model_id: String,
    pub revision: Option<String>,
    pub precision: Option<Precision>,
    pub dim: Option<usize>,
    pub max_length: Option<usize>,
    pub need: Need,
}

impl ViewRequest {
    /// A request that overrides nothing: the host defaults this process was
    /// started with.
    pub fn defaults(model_id: impl Into<String>, need: Need) -> Self {
        ViewRequest {
            model_id: model_id.into(),
            revision: None,
            precision: None,
            dim: None,
            max_length: None,
            need,
        }
    }
}

/// What `/admin/unload` names: a handle, or the same fields `/admin/load`
/// takes (a caller that only knows the model can still drop it).
#[derive(Clone, Debug)]
pub enum UnloadRequest {
    Handle(String),
    View(ViewRequest),
}

/// `/admin/unload`'s answer.
pub struct Unload {
    /// The view was closed (its last explicit load released).
    pub unloaded: bool,
    /// The view's explicit count after this call.
    pub view_refcount: usize,
    /// The engine went with it (no view points at it any more).
    pub engine_dropped: bool,
}

/// What a view request resolves to: the registry row, the effective settings,
/// and the keys built from them.
struct Resolved {
    row: RegistryRow,
    host: Host,
    facts: Facts,
    engine: EngineKey,
    view: ViewKey,
}

/// The models this host serves, in two tiers.
pub struct Pool {
    pub host: Host,
    engines: tokio::sync::RwLock<HashMap<EngineKey, Arc<Engine>>>,
    views: tokio::sync::RwLock<HashMap<String, Arc<View>>>,
    /// One open at a time *per engine key*: two concurrent requests for the
    /// same key open one session, while loading model A never waits on B. The
    /// map is bounded by the distinct keys this process has been asked for.
    opening: tokio::sync::Mutex<HashMap<EngineKey, Arc<tokio::sync::Mutex<()>>>>,
    /// Handle ids, in creation order (`view-1`, `view-2`, …
    /// [`HANDLE_PREFIX`]).
    next_handle: AtomicU64,
    /// Handle ids in load order, for `/health` and `GET /v1/models`.
    loaded_at: Mutex<Vec<(String, SystemTime)>>,
    opener: Opener,
}

impl Pool {
    pub fn new(host: Host) -> Self {
        Pool::with_opener(host, Arc::new(open_session))
    }

    /// A pool whose sessions come from *opener*: the tests' stub, and the seam
    /// that keeps `open()` out of the pool's own logic.
    pub fn with_opener(host: Host, opener: Opener) -> Self {
        Pool {
            host,
            engines: tokio::sync::RwLock::new(HashMap::new()),
            views: tokio::sync::RwLock::new(HashMap::new()),
            opening: tokio::sync::Mutex::new(HashMap::new()),
            next_handle: AtomicU64::new(0),
            loaded_at: Mutex::new(Vec::new()),
            opener,
        }
    }

    /// The model ids with a warm session, oldest load first.
    pub async fn ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = Vec::new();
        for view in self.ordered_views().await {
            if !ids.iter().any(|id| id == view.model_id()) {
                ids.push(view.model_id().to_string());
            }
        }
        ids
    }

    /// The served handles, oldest load first.
    pub async fn views(&self) -> Vec<Arc<View>> {
        self.ordered_views().await
    }

    pub async fn view(&self, handle_id: &str) -> Option<Arc<View>> {
        self.views.read().await.get(handle_id).cloned()
    }

    /// The model a request without an explicit `model` names: the model of the
    /// first served view this need accepts, else the first declared one.
    pub async fn default_for(&self, need: Need, declared: &[String]) -> Option<String> {
        for view in self.ordered_views().await {
            if need.accepts(&view.row().kind) {
                return Some(view.model_id().to_string());
            }
        }
        declared
            .iter()
            .find(|id| identity::registry_row(id).is_some_and(|row| need.accepts(&row.kind)))
            .cloned()
    }

    /// The view a request names, opening its engine on first use. The returned
    /// view carries no explicit load: `/admin/load` pins it, an ad-hoc `/v1/*`
    /// call leaves it at `refcount == 0` for `--idle` to sweep.
    pub async fn view_for(&self, request: ViewRequest) -> Result<Arc<View>, PoolError> {
        let resolved = self.resolve(&request).await?;
        if let Some(view) = self.view_by_key(&resolved.view).await {
            view.touch();
            return Ok(view);
        }
        let engine = self.engine(&resolved).await?;
        let mut views = self.views.write().await;
        // Two requests can race past the lookup above; the loser finds the
        // winner's view and reuses it instead of inserting a second one.
        if let Some(view) = views.values().find(|view| view.key == resolved.view) {
            return Ok(Arc::clone(view));
        }
        let handle_id = format!("{HANDLE_PREFIX}{}", self.next_handle.fetch_add(1, Ordering::SeqCst) + 1);
        let view = View::new(handle_id.clone(), engine, resolved.facts.dim, resolved.facts.max_length);
        views.insert(handle_id.clone(), Arc::clone(&view));
        drop(views);
        if let Ok(mut log) = self.loaded_at.lock() {
            log.push((handle_id.clone(), SystemTime::now()));
        }
        eprintln!(
            "silk-onnx-serve: loaded {handle_id} {} at dim {} (engine refcount {})",
            view.model_id(),
            view.dim,
            view.engine.refcount()
        );
        Ok(view)
    }

    /// `/admin/load`: get or open the view and hold it (`refcount += 1`).
    pub async fn pin(&self, request: ViewRequest) -> Result<Arc<View>, PoolError> {
        let view = self.view_for(request).await?;
        view.pin();
        Ok(view)
    }

    /// `/admin/unload`: drop one explicit load, and the view with its last one.
    pub async fn unpin(&self, request: UnloadRequest) -> Result<Unload, PoolError> {
        let view = match request {
            UnloadRequest::Handle(handle_id) => self.view(&handle_id).await,
            UnloadRequest::View(request) => {
                let resolved = self.resolve(&request).await?;
                self.view_by_key(&resolved.view).await
            }
        };
        let Some(view) = view else {
            return Ok(Unload { unloaded: false, view_refcount: 0, engine_dropped: false });
        };
        let left = view.release();
        if left > 0 {
            return Ok(Unload { unloaded: false, view_refcount: left, engine_dropped: false });
        }
        Ok(self.retire(&view).await)
    }

    /// Drop every view idle for at least *idle*. Only an unpinned view
    /// (`refcount == 0`, what an ad-hoc `/v1/*` call leaves behind) is swept,
    /// and never one whose session is mid-call.
    pub async fn sweep(&self, idle: Duration) -> Vec<String> {
        let mut released = Vec::new();
        if idle.is_zero() {
            return released;
        }
        let stale: Vec<Arc<View>> = self
            .ordered_views()
            .await
            .into_iter()
            .filter(|view| view.refcount() == 0 && view.idle_for() >= idle && !view.engine.is_busy())
            .collect();
        for view in stale {
            if self.retire(&view).await.unloaded {
                released.push(view.handle_id.clone());
            }
        }
        released
    }

    /// Close *view* and, when it was the last one, its engine. Both teardowns
    /// happen off the async threads: releasing an ONNX session tears down
    /// runtime state.
    ///
    /// Only the call that removes the handle from the map releases the engine,
    /// so a sweep racing an unload cannot count one view twice.
    async fn retire(&self, view: &Arc<View>) -> Unload {
        let removed = self.views.write().await.remove(&view.handle_id);
        if removed.is_none() {
            return Unload { unloaded: false, view_refcount: view.refcount(), engine_dropped: false };
        }
        if let Ok(mut log) = self.loaded_at.lock() {
            log.retain(|(handle_id, _)| handle_id != &view.handle_id);
        }
        let left = view.engine.drop_view();
        let mut engine_dropped = false;
        if left == 0 {
            let removed = self.engines.write().await.remove(&view.key.engine);
            engine_dropped = removed.is_some();
            if let Some(engine) = removed {
                let _ = tokio::task::spawn_blocking(move || drop(engine)).await;
            }
        }
        eprintln!(
            "silk-onnx-serve: unloaded {} {} (engine dropped: {engine_dropped})",
            view.handle_id,
            view.model_id()
        );
        Unload { unloaded: true, view_refcount: 0, engine_dropped }
    }

    async fn view_by_key(&self, key: &ViewKey) -> Option<Arc<View>> {
        self.views.read().await.values().find(|view| &view.key == key).cloned()
    }

    /// Handle ids in load order. The load log is a std lock: it is read and
    /// released before the map is awaited.
    async fn ordered_views(&self) -> Vec<Arc<View>> {
        let log = self.loaded_at.lock().map(|log| log.clone()).unwrap_or_default();
        let views = self.views.read().await;
        let mut ordered: Vec<(SystemTime, Arc<View>)> = log
            .iter()
            .filter_map(|(handle_id, at)| views.get(handle_id).map(|view| (*at, Arc::clone(view))))
            .collect();
        ordered.sort_by_key(|(at, _)| *at);
        ordered.into_iter().map(|(_, view)| view).collect()
    }

    /// Resolve a request off the async threads: the registry row, the landed
    /// tier (a device probe) and the snapshot sha (a hub-cache read) all block.
    async fn resolve(&self, request: &ViewRequest) -> Result<Resolved, PoolError> {
        let host = self.host.clone();
        let request = request.clone();
        match tokio::task::spawn_blocking(move || resolve(&host, &request)).await {
            Ok(result) => result,
            Err(err) => Err(PoolError::Internal(format!("resolve task failed: {err}"))),
        }
    }

    /// The engine for *resolved*, opening it on first use. Opening runs under a
    /// per-key mutex so a concurrent request for the same key waits for the one
    /// session rather than opening a second.
    async fn engine(&self, resolved: &Resolved) -> Result<Arc<Engine>, PoolError> {
        if let Some(engine) = self.engines.read().await.get(&resolved.engine) {
            return Ok(Arc::clone(engine));
        }
        let gate = {
            let mut opening = self.opening.lock().await;
            Arc::clone(
                opening
                    .entry(resolved.engine.clone())
                    .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
            )
        };
        let _held = gate.lock().await;
        if let Some(engine) = self.engines.read().await.get(&resolved.engine) {
            return Ok(Arc::clone(engine));
        }
        let spec = OpenSpec {
            model_id: resolved.engine.model_id.clone(),
            row: resolved.row.clone(),
            revision: resolved.host.revision.clone(),
            cache_dir: resolved.host.cache_dir.clone(),
            device: resolved.host.device,
            precision: resolved.host.precision,
            max_length: resolved.host.max_length,
            dim: native_dim(&resolved.row),
        };
        let opener = Arc::clone(&self.opener);
        let key = resolved.engine.clone();
        let row = resolved.row.clone();
        let host = resolved.host.clone();
        // Opening reads weights and the session's own facts: both belong on the
        // blocking thread, never on an async one.
        let opened = tokio::task::spawn_blocking(move || {
            opener(&spec).map(|session| Engine::new(key, row, host, session))
        })
        .await
        .map_err(|err| {
            PoolError::Internal(format!("{}: load task failed: {err}", resolved.engine.model_id))
        })?;
        let engine = opened?;
        self.engines.write().await.insert(resolved.engine.clone(), Arc::clone(&engine));
        Ok(engine)
    }
}

/// The width an engine opens its session at: the native width for the kinds
/// that serve vectors (views slice), and nothing for the score kinds.
fn native_dim(row: &RegistryRow) -> usize {
    match row.kind.as_str() {
        "embed" | "vision" => row.native_dim,
        _ => 0,
    }
}

/// The blocking half of [`Pool::resolve`]: a pure function of the host, the
/// request and the registry. Free, so the tests can hand it a hand-built row.
fn resolve(host: &Host, request: &ViewRequest) -> Result<Resolved, PoolError> {
    let model_id = request.model_id.as_str();
    let row = identity::registry_row(model_id).ok_or_else(|| {
        PoolError::BadRequest(format!(
            "'{model_id}' is not in embroider's registry; a host serves registry ids only ({} of them)",
            identity::KINDS.join(", ")
        ))
    })?;
    if !request.need.accepts(&row.kind) {
        return Err(PoolError::Unsupported(format!(
            "'{model_id}' is a {} model; this route serves {} models",
            row.kind,
            request.need.describe()
        )));
    }
    let host = host.over(&Overrides {
        revision: request.revision.clone(),
        precision: request.precision,
        dim: request.dim,
        max_length: request.max_length,
    });
    let facts = host.facts(&row);
    check_dim(model_id, &row, host.dim)?;
    let revision = identity::resolved_revision(model_id, &row, &host, facts.precision);
    let engine = EngineKey {
        model_id: model_id.to_string(),
        revision,
        precision: facts.precision,
        max_length: facts.max_length,
    };
    let view = ViewKey { engine: engine.clone(), dim: facts.dim };
    Ok(Resolved { row, host, facts, engine, view })
}

/// Matryoshka: a narrower view of an embedding model needs a ladder to slice
/// along and a width inside it.
///
/// `requested == 0` is the model's native width and always allowed. A model
/// with no ladder has nothing to slice (a reranker's row, or a fixed-width
/// embedder), so asking it for a narrower vector is a 400 rather than a
/// silently wrong space.
fn check_dim(model_id: &str, row: &RegistryRow, requested: usize) -> Result<(), PoolError> {
    if !matches!(row.kind.as_str(), "embed" | "vision") || requested == 0 || requested == row.native_dim {
        return Ok(());
    }
    if row.ladder.is_empty() {
        return Err(PoolError::BadRequest(format!(
            "'{model_id}' has no Matryoshka/MRL ladder: it serves {} dimensions only, not {requested}",
            row.native_dim
        )));
    }
    if requested < MIN_DIM || requested > row.native_dim {
        return Err(PoolError::BadRequest(format!(
            "dim={requested}: '{model_id}' serves {MIN_DIM}..={} (its native width) through its ladder {:?}",
            row.native_dim, row.ladder
        )));
    }
    Ok(())
}

/// Open one model. Called on a blocking thread.
fn open_session(spec: &OpenSpec) -> Result<Session, PoolError> {
    let model_id = spec.model_id.as_str();
    let revision = spec.revision.as_deref();
    let cache_dir = spec.cache_dir.clone();
    let device = spec.device;
    let precision = spec.precision;
    let max_length = spec.max_length;
    let dim = spec.dim;
    let result = match spec.row.kind.as_str() {
        "embed" => JinaV5::open(model_id, revision, cache_dir, dim, device, max_length, precision, false)
            .map(|model| Session::Embed(Box::new(model))),
        "vision" if model_id.starts_with("google/") => {
            GemmaVision::open(model_id, revision, cache_dir, dim, device, precision, None)
                .map(|m| Session::VisionGemma(Box::new(m)))
        }
        "vision" => JinaV5Vision::open(model_id, revision, cache_dir, dim, device, precision, None)
            .map(|m| Session::VisionJina(Box::new(m))),
        "rerank" => Reranker::open(model_id, revision, cache_dir, device, max_length, precision, false)
            .map(|m| Session::Rerank(Box::new(m))),
        "decide" => Decider::open(model_id, revision, cache_dir, device, max_length, precision, false)
            .map(|m| Session::Decide(Box::new(m))),
        "decide-laya" => {
            LayaDecider::open(model_id, revision, cache_dir, device, max_length, precision, false)
                .map(|m| Session::Laya(Box::new(m)))
        }
        "decide-2b" => Decider2B::open(model_id, revision, cache_dir, device, max_length, precision, false)
            .map(|m| Session::Decider2B(Box::new(m))),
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

/// A pool whose sessions are stubs, for tests that exercise the sharing rules
/// (a real session needs weights on disk). The counter is how many sessions
/// were opened: one engine is one open.
#[cfg(test)]
pub fn stub_pool(host: Host) -> (Pool, Arc<AtomicUsize>) {
    let opens = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&opens);
    let pool = Pool::with_opener(
        host,
        Arc::new(move |_spec: &OpenSpec| {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(Session::Stub)
        }),
    );
    (pool, opens)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EMBED: &str = "google/embeddinggemma-2";
    const RERANK: &str = "cross-encoder/ms-marco-MiniLM-L-6-v2";

    fn host() -> Host {
        Host {
            device: DeviceReq::Cpu,
            precision: Precision::Auto,
            cache_dir: None,
            revision: None,
            dim: 0,
            max_length: None,
        }
    }

    fn at(model_id: &str, dim: Option<usize>, need: Need) -> ViewRequest {
        ViewRequest { dim, ..ViewRequest::defaults(model_id, need) }
    }

    #[tokio::test]
    async fn handle_ids_never_read_as_a_version_segment() {
        let (pool, _opens) = stub_pool(host());
        let mut handles = Vec::new();
        for dim in [128, 256, 512, 768] {
            let view = pool.pin(at(EMBED, Some(dim), Need::Text)).await.expect("load a width");
            handles.push(view.handle_id.clone());
            // okfgraph's `ExternalReranker::open` strips a trailing `/v1`
            // repeatedly; the base it lands on has to keep the handle.
            let endpoint = format!("http://127.0.0.1:1/views/{}/v1", view.handle_id);
            let base = endpoint.trim_end_matches("/v1").trim_end_matches('/');
            assert_eq!(
                base,
                format!("http://127.0.0.1:1/views/{}", view.handle_id),
                "handle {} does not survive the client's /v1 strip ({endpoint})",
                view.handle_id
            );
        }
        assert_eq!(handles, vec!["view-1", "view-2", "view-3", "view-4"], "the handle scheme");
    }

    #[tokio::test]
    async fn two_views_of_one_model_share_one_engine() {
        let (pool, opens) = stub_pool(host());
        let wide = pool.pin(at(EMBED, Some(512), Need::Text)).await.expect("load the 512 view");
        let narrow = pool.pin(at(EMBED, Some(256), Need::Text)).await.expect("load the 256 view");
        assert_ne!(wide.handle_id, narrow.handle_id, "each view gets its own handle");
        assert!(Arc::ptr_eq(&wide.engine, &narrow.engine), "both views must share one ONNX session");
        assert_eq!(opens.load(Ordering::SeqCst), 1, "one session for both widths");
        assert_eq!(wide.engine.refcount(), 2, "the engine counts its views");
        assert_eq!((wide.refcount(), narrow.refcount()), (1, 1));

        // A native-width view is the third view of the same session, and it
        // returns the session's vector untouched: no redundant division.
        let native = pool.pin(at(EMBED, None, Need::Text)).await.expect("load the native view");
        assert_eq!(native.dim, 768, "dim 0 resolves to the model's native width");
        assert_eq!(native.engine.refcount(), 3);
        assert_eq!(opens.load(Ordering::SeqCst), 1, "a width never opens a second session");
        let raw: Vec<f32> = (1..=768).map(|index| index as f32).collect();
        assert_eq!(native.project(raw.clone()), raw, "a native view must not touch the vector");

        // 512: sliced and unit-norm.
        let sliced = wide.project(raw.clone());
        assert_eq!(sliced.len(), 512);
        let norm = sliced.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6, "the 512 view must be unit-norm, got {norm}");
        assert!(sliced.iter().zip(&raw).all(|(a, b)| (*a - b).abs() > 1e-6), "the slice is re-normalised");
        // 256: half the width, still unit-norm.
        let narrower = narrow.project(raw);
        assert_eq!(narrower.len(), 256);
        let norm = narrower.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "the 256 view must be unit-norm, got {norm}");

        // Refcounts drop in stages: the 256 view goes, the session stays for
        // the 512 and native views.
        let first = pool.unpin(UnloadRequest::Handle(narrow.handle_id.clone())).await.expect("unload 256");
        assert!(first.unloaded, "the last load of the 256 view closes it");
        assert_eq!(first.view_refcount, 0);
        assert!(!first.engine_dropped, "the session is still held by the 512 view");
        assert!(pool.view(&narrow.handle_id).await.is_none());
        assert_eq!(wide.engine.refcount(), 2);
        assert_eq!(opens.load(Ordering::SeqCst), 1, "no reload: the engine was never dropped");

        let second =
            pool.unpin(UnloadRequest::Handle(native.handle_id.clone())).await.expect("unload native");
        assert!(second.unloaded);
        assert!(!second.engine_dropped, "the 512 view still holds the session");

        let last = pool.unpin(UnloadRequest::Handle(wide.handle_id.clone())).await.expect("unload 512");
        assert!(last.unloaded);
        assert!(last.engine_dropped, "the last view releases the ONNX session");
        assert!(pool.view(&wide.handle_id).await.is_none());
        assert!(pool.views().await.is_empty());
    }

    #[tokio::test]
    async fn two_loads_of_one_handle_increment_its_refcount() {
        let (pool, opens) = stub_pool(host());
        let first = pool.pin(at(EMBED, Some(512), Need::Text)).await.expect("first load");
        let second = pool.pin(at(EMBED, Some(512), Need::Text)).await.expect("second load");
        assert_eq!(first.handle_id, second.handle_id, "one key is one view");
        assert_eq!(first.refcount(), 2);
        assert_eq!(opens.load(Ordering::SeqCst), 1);

        let one = pool.unpin(UnloadRequest::Handle(first.handle_id.clone())).await.expect("unload once");
        assert!(!one.unloaded, "a pinned view stays served");
        assert_eq!(one.view_refcount, 1);
        assert!(pool.view(&first.handle_id).await.is_some());

        let none = pool.unpin(UnloadRequest::Handle(first.handle_id.clone())).await.expect("unload twice");
        assert!(none.unloaded);
        assert!(none.engine_dropped);
    }

    #[tokio::test]
    async fn an_unload_can_name_the_model_instead_of_the_handle() {
        let (pool, _opens) = stub_pool(host());
        let view = pool.pin(at(EMBED, Some(512), Need::Text)).await.expect("load");
        let answer =
            pool.unpin(UnloadRequest::View(at(EMBED, Some(512), Need::Text))).await.expect("unload by model");
        assert!(answer.unloaded, "the model's 512 view was the one asked for");
        assert!(answer.engine_dropped);
        assert!(pool.view(&view.handle_id).await.is_none());

        // A model this pool never served is not an error: nothing to unload.
        let none = pool.unpin(UnloadRequest::View(at(EMBED, Some(512), Need::Text))).await.expect("again");
        assert!(!none.unloaded);
    }

    #[tokio::test]
    async fn an_ad_hoc_view_is_swept_and_a_pinned_one_is_not() {
        let (pool, _opens) = stub_pool(host());
        let pinned = pool.pin(at(EMBED, Some(512), Need::Text)).await.expect("pin 512");
        let ad_hoc = pool.view_for(at(EMBED, Some(256), Need::Text)).await.expect("ad-hoc 256");
        assert_eq!(ad_hoc.refcount(), 0, "an ad-hoc view is not pinned");
        let same = pool.view_for(at(EMBED, Some(256), Need::Text)).await.expect("reuse");
        assert_eq!(same.handle_id, ad_hoc.handle_id, "a matching view is reused, not reopened");

        // Pretend both sat unused for an hour: only the unpinned one goes.
        pinned.last_used.store(0, Ordering::Relaxed);
        ad_hoc.last_used.store(0, Ordering::Relaxed);
        let released = pool.sweep(Duration::from_secs(60)).await;
        assert_eq!(released, vec![ad_hoc.handle_id.clone()], "only the unpinned view is swept");
        assert!(pool.view(&pinned.handle_id).await.is_some());
        assert!(pool.view(&ad_hoc.handle_id).await.is_none());
        assert_eq!(pinned.engine.refcount(), 1, "the engine survives for the pinned view");
    }

    #[tokio::test]
    async fn a_swept_view_cannot_take_an_engine_another_view_holds() {
        let (pool, opens) = stub_pool(host());
        let pinned = pool.pin(at(EMBED, None, Need::Text)).await.expect("pin native");
        let narrow = pool.view_for(at(EMBED, Some(256), Need::Text)).await.expect("ad-hoc 256");
        narrow.last_used.store(0, Ordering::Relaxed);
        pinned.last_used.store(0, Ordering::Relaxed);
        let released = pool.sweep(Duration::from_secs(60)).await;
        assert_eq!(released.len(), 1, "only the ad-hoc view is swept: {released:?}");
        assert_eq!(opens.load(Ordering::SeqCst), 1, "the engine was not reopened");
        assert_eq!(pinned.engine.refcount(), 1);
    }

    #[test]
    fn a_narrower_view_needs_a_matryoshka_ladder() {
        let fixed = RegistryRow {
            kind: "embed".to_string(),
            native_dim: 768,
            max_tokens: 512,
            ladder: Vec::new(),
            ..RegistryRow::default()
        };
        let err = check_dim("test-org/fixed-width", &fixed, 256).expect_err("no ladder, no 256");
        match err {
            PoolError::BadRequest(message) => {
                assert!(message.contains("no Matryoshka"), "{message}");
                assert!(message.contains("768"), "the message names the width it serves: {message}");
            }
            other => panic!("a narrower view of a fixed-width model is a 400: {other:?}"),
        }
        // The native width is not a truncation, so it needs no ladder, and the
        // score kinds serve no vectors at all.
        assert!(check_dim("test-org/fixed-width", &fixed, 768).is_ok());
        assert!(check_dim("test-org/fixed-width", &fixed, 0).is_ok());
        let reranker = RegistryRow { kind: "rerank".to_string(), native_dim: 0, ..RegistryRow::default() };
        assert!(check_dim("test-org/reranker", &reranker, 0).is_ok());
    }

    #[test]
    fn a_width_off_the_ladder_range_is_refused() {
        let mrl = RegistryRow {
            kind: "embed".to_string(),
            native_dim: 768,
            max_tokens: 8192,
            ladder: vec![128, 256, 512, 768],
            ..RegistryRow::default()
        };
        for bad in [1, 31, 769] {
            match check_dim("test-org/mrl", &mrl, bad) {
                Err(PoolError::BadRequest(message)) => {
                    assert!(message.contains("32..=768"), "the message states the range: {message}")
                }
                other => panic!("dim={bad} must be a 400: {other:?}"),
            }
        }
        for good in [32, 128, 256, 512, 768] {
            assert!(check_dim("test-org/mrl", &mrl, good).is_ok(), "dim={good} is inside the ladder");
        }
    }

    #[tokio::test]
    async fn a_reranker_and_two_embedding_widths_are_separate_views() {
        let (pool, opens) = stub_pool(host());
        let rerank = pool.pin(at(RERANK, None, Need::Rerank)).await.expect("reranker");
        let wide = pool.pin(at(EMBED, Some(512), Need::Text)).await.expect("512");
        let narrow = pool.pin(at(EMBED, Some(256), Need::Text)).await.expect("256");
        assert_eq!(rerank.dim, 0, "a reranker serves no vectors");
        assert_eq!((wide.dim, narrow.dim), (512, 256));
        assert_eq!(opens.load(Ordering::SeqCst), 2, "one session per model, two for two models");
        let handles: Vec<String> = pool.views().await.iter().map(|view| view.handle_id.clone()).collect();
        assert_eq!(
            handles,
            vec![rerank.handle_id.clone(), wide.handle_id.clone(), narrow.handle_id.clone()],
            "load order"
        );
        assert_eq!(pool.ids().await, vec![RERANK.to_string(), EMBED.to_string()]);
    }

    #[tokio::test]
    async fn a_request_for_another_kind_is_a_501_and_an_unknown_id_a_400() {
        let (pool, _opens) = stub_pool(host());
        match pool.view_for(at(RERANK, None, Need::Text)).await {
            Err(PoolError::Unsupported(message)) => assert!(message.contains("rerank"), "{message}"),
            Err(other) => panic!("a kind mismatch is a 501: {other:?}"),
            Ok(_) => panic!("a reranker cannot serve /v1/embeddings"),
        }
        match pool.view_for(at("nobody/nothing", None, Need::Any)).await {
            Err(PoolError::BadRequest(message)) => assert!(message.contains("registry"), "{message}"),
            Err(other) => panic!("an unknown id is a 400: {other:?}"),
            Ok(_) => panic!("nothing is not a model"),
        }
    }

    #[tokio::test]
    async fn views_of_one_engine_are_opened_once_under_concurrency() {
        let (pool, opens) = stub_pool(host());
        let pool = Arc::new(pool);
        let mut tasks = Vec::new();
        for _ in 0..8 {
            let pool = Arc::clone(&pool);
            tasks.push(tokio::spawn(async move {
                pool.pin(at(EMBED, Some(512), Need::Text)).await.map(|view| view.handle_id.clone())
            }));
        }
        let mut handles = Vec::new();
        for task in tasks {
            handles.push(task.await.expect("task").expect("load"));
        }
        assert_eq!(opens.load(Ordering::SeqCst), 1, "eight concurrent loads opened one session");
        assert!(handles.iter().all(|handle| handle == &handles[0]), "one key is one view: {handles:?}");
        assert_eq!(pool.views().await[0].refcount(), 8, "every load pinned the same view");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn loading_one_model_does_not_block_another() {
        // An opener that parks the embedder's open until the reranker is done:
        // the per-key gate must not be one process-wide lock.
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let gate = Arc::new(Mutex::new(Some(release_rx)));
        let opener: Opener = Arc::new(move |spec: &OpenSpec| {
            if spec.model_id == EMBED {
                if let Some(release) = gate.lock().expect("the gate").take() {
                    let _ = release.recv_timeout(Duration::from_secs(10));
                }
            }
            Ok(Session::Stub)
        });
        let pool = Arc::new(Pool::with_opener(host(), opener));
        let slow = {
            let pool = Arc::clone(&pool);
            tokio::spawn(async move { pool.pin(at(EMBED, Some(512), Need::Text)).await })
        };
        // Long enough for the embedder to be inside its open.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let fast =
            tokio::time::timeout(Duration::from_secs(5), pool.pin(at(RERANK, None, Need::Rerank))).await;
        assert!(fast.is_ok(), "loading the reranker waited on the embedder's open");
        assert!(fast.expect("no timeout").is_ok(), "the reranker loaded");

        release_tx.send(()).expect("release the embedder");
        let embedder = slow.await.expect("task").expect("the embedder loads after the release");
        assert_eq!(embedder.dim, 512);
    }
}
