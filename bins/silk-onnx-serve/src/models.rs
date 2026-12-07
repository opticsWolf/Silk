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

use std::collections::hash_map::Entry;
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
///
/// Upstream follow-up (not required while this prefix holds): okfgraph could
/// use `strip_suffix("/v1")` there, as its `ExternalEmbedder::tokenize_url`
/// already does. Keep this prefix even then, for okfgraph releases before
/// that change. Tracked in Weave's `docs/OKFGRAPH_INTEGRATION_PLAN.md`.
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
    /// Test-only tokenizer, so the `/tokenize` lock discipline and the ceiling
    /// can be tested without weights on disk (see [`Engine::stub_tokenizer`]).
    #[cfg(test)]
    fake_tokenizer: Mutex<Option<Arc<FakeTokenizer>>>,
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
            #[cfg(test)]
            fake_tokenizer: Mutex::new(None),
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
    ///
    /// Never takes the session lock: the tokenizer is its own object, so a
    /// `/tokenize` does not wait behind a minute-long inference.
    pub fn tokenize(&self, text: &str) -> Option<Vec<u32>> {
        #[cfg(test)]
        if let Some(fake) = self.fake_tokenizer.lock().ok().and_then(|slot| slot.clone()) {
            return Some(fake(text));
        }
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

    /// Answer [`Engine::tokenize`] from *ids* instead of a real tokenizer file.
    /// Test-only: a real one needs the model's `tokenizer.json` on disk.
    #[cfg(test)]
    pub fn stub_tokenizer(&self, ids: impl Fn(&str) -> Vec<u32> + Send + Sync + 'static) {
        if let Ok(mut slot) = self.fake_tokenizer.lock() {
            *slot = Some(Arc::new(ids));
        }
    }

    /// The number of views pointing here. It changes only under the pool's
    /// state lock (see `Loaded`), so a reader outside it gets a snapshot.
    pub fn refcount(&self) -> usize {
        self.refcount.load(Ordering::SeqCst)
    }

    /// Count *view* for a session that is about to serve it. Called by
    /// `Loaded::insert`, under the pool's state lock and in the same step that
    /// takes the session from the map.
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
    /// and may be dropped by `--idle`; a pinned view is not. Changes only under
    /// the pool's state lock (see `Loaded`), which is what makes "pin it" and
    /// "retire it only while nothing holds it" the same decision.
    refcount: AtomicUsize,
}

impl View {
    /// A view over *engine*. The engine's view count is not bumped here: the
    /// pool counts the view when it inserts it (`Loaded::insert`), because that
    /// is the step that must be atomic with taking the engine from the map.
    fn new(handle_id: String, engine: Arc<Engine>, dim: usize, max_length: usize) -> Arc<Self> {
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

    /// Make this view look *secs* seconds older than it is, for tests that need
    /// a stale view without sleeping. Test-only.
    #[cfg(test)]
    pub fn age(&self, secs: u64) {
        self.last_used.store(now_secs().saturating_sub(secs), Ordering::Relaxed);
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
            // A vision slot's partner ceiling, resolved when this view's engine
            // was pinned (a request's, the text lease's, or none). It belongs to
            // the *view's* host and not to `text_partner_space` alone: the
            // identity a graph pins has to read the same from `/admin/load`,
            // `/v1/models` and the scoped route.
            partner_max_length: self.engine.host.partner_max_length,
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
    /// A vision slot's text-partner ceiling (`/admin/load`'s
    /// `partner_max_length`): what the image vectors are compared against.
    /// `None` = the text lease this pool already serves, else the partner's
    /// registry row.
    pub partner_max_length: Option<usize>,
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
            partner_max_length: None,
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

/// Test-only seam: a callback the pool runs at the moment it decides what a
/// load means, so a test can drive the interleaving (a sweep, an unload) that
/// production scheduling would only hit by chance.
#[cfg(test)]
type Seam = Arc<dyn Fn() + Send + Sync>;

/// Test-only tokenizer: text in, the ids a real tokenizer would answer.
#[cfg(test)]
type FakeTokenizer = dyn Fn(&str) -> Vec<u32> + Send + Sync;

/// The pool's maps and the refcounts that have to move with them, under one
/// lock.
///
/// **Lock order.** No pool lock is taken while another is held, with one
/// exception, and it is the first one taken: `Pool::opening` (the per-key open
/// gate) is acquired before this state and released before it. The state is a
/// `std::sync::Mutex`, so no critical section may `.await`: a session is
/// opened outside it (blocking, on a blocking thread), and an `Arc<Engine>`
/// that has to be dropped is handed to `spawn_blocking` *after* the guard is
/// released. Every critical section is a handful of map operations, which is
/// what makes a `std` mutex the right tool: it cannot be held across an await
/// point by accident.
///
/// Because the maps and the counters share it, each of these is one step:
/// looking a view up and pinning it, taking an engine from the map and
/// counting a new view on it, releasing a view and retiring it. That is the
/// fix for the pool races the review found: the old pool took three locks in
/// sequence, so a `sweep` or an `unpin` running in a gap could evict a view a
/// load had just answered, or drop a session that was about to gain a view
/// (and the next load then opened a second ONNX session for it).
struct Loaded {
    /// Sessions by identity, each held by at least one view: a session is
    /// inserted only by the critical section that first counts a view on it,
    /// and removed only with the last view of it.
    engines: HashMap<EngineKey, Arc<Engine>>,
    /// Served handles by id.
    views: HashMap<String, Arc<View>>,
    /// Handle ids in load order, for `/health` and `GET /v1/models`.
    loaded_at: Vec<(String, SystemTime)>,
    /// The number the last handle id ended with.
    last_handle: u64,
}

impl Loaded {
    /// The view serving *key*, if one is loaded.
    fn view_by_key(&self, key: &ViewKey) -> Option<Arc<View>> {
        self.views.values().find(|view| &view.key == key).cloned()
    }

    /// The next handle id ([`HANDLE_PREFIX`]), never reused.
    fn next_handle(&mut self) -> String {
        self.last_handle += 1;
        format!("{HANDLE_PREFIX}{}", self.last_handle)
    }

    /// The served views, oldest load first.
    fn ordered_views(&self) -> Vec<Arc<View>> {
        let mut ordered: Vec<(SystemTime, Arc<View>)> = self
            .loaded_at
            .iter()
            .filter_map(|(handle_id, at)| self.views.get(handle_id).map(|view| (*at, Arc::clone(view))))
            .collect();
        ordered.sort_by_key(|(at, _)| *at);
        ordered.into_iter().map(|(_, view)| view).collect()
    }

    /// Serve *view*, counting it as a view of its engine. Both halves are one
    /// step, so no session can be dropped for having no views while a view of
    /// it is being made.
    fn insert(&mut self, view: Arc<View>) -> Arc<View> {
        view.engine.add_view();
        self.loaded_at.push((view.handle_id.clone(), SystemTime::now()));
        self.views.insert(view.handle_id.clone(), Arc::clone(&view));
        view
    }

    /// Close *view*, and its engine when it held the last view of it.
    fn remove(&mut self, view: &View) -> Removed {
        if self.views.remove(&view.handle_id).is_none() {
            return Removed { removed: false, engine: None };
        }
        self.loaded_at.retain(|(handle_id, _)| handle_id != &view.handle_id);
        if view.engine.drop_view() > 0 {
            return Removed { removed: true, engine: None };
        }
        // Only the session this view was opened on: a replacement opened for
        // the same key must never be evicted by a stale removal.
        let engine = match self.engines.get(&view.key.engine) {
            Some(engine) if Arc::ptr_eq(engine, &view.engine) => self.engines.remove(&view.key.engine),
            _ => None,
        };
        Removed { removed: true, engine }
    }
}

/// What [`Loaded::remove`] did.
struct Removed {
    /// The view was still served (`false`: another caller had removed it).
    removed: bool,
    /// The session went with the last view of it, for the caller to drop off
    /// the async threads.
    engine: Option<Arc<Engine>>,
}

/// What one pass at the pool's maps produced.
enum Lease {
    /// A view this call found and (when asked) pinned.
    View(Arc<View>),
    /// A view this call opened and inserted; the caller logs it once the lock
    /// is released.
    Opened(Arc<View>),
    /// The pool holds no session for the key: open one and ask again.
    Open,
}

impl Unload {
    /// Nothing was held: the answer for a handle this pool does not serve.
    fn none() -> Unload {
        Unload { unloaded: false, view_refcount: 0, engine_dropped: false }
    }
}

/// The models this host serves, in two tiers.
pub struct Pool {
    pub host: Host,
    /// Both maps and every refcount that has to move with them; see [`Loaded`]
    /// for the lock order and why it is one lock.
    loaded: Mutex<Loaded>,
    /// One open at a time *per engine key*: two concurrent requests for the
    /// same key open one session, while loading model A never waits on B. The
    /// map is bounded by the distinct keys this process has been asked for.
    opening: tokio::sync::Mutex<HashMap<EngineKey, Arc<tokio::sync::Mutex<()>>>>,
    opener: Opener,
    /// The tests' interleaving seam; see [`Seam`].
    #[cfg(test)]
    seam: Mutex<Option<Seam>>,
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
            loaded: Mutex::new(Loaded {
                engines: HashMap::new(),
                views: HashMap::new(),
                loaded_at: Vec::new(),
                last_handle: 0,
            }),
            opening: tokio::sync::Mutex::new(HashMap::new()),
            opener,
            #[cfg(test)]
            seam: Mutex::new(None),
        }
    }

    /// The pool's state. A panic inside a critical section cannot leave a map
    /// half-updated (every mutation is a whole step), so a poisoned lock is
    /// still consistent and is kept in use rather than taken down with the
    /// process.
    fn state(&self) -> std::sync::MutexGuard<'_, Loaded> {
        self.loaded.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Park the pool at the seam until *seam* returns. Test-only.
    #[cfg(test)]
    fn set_seam(&self, seam: Seam) {
        if let Ok(mut slot) = self.seam.lock() {
            *slot = Some(seam);
        }
    }

    /// Run the tests' seam, if one is set. The seam sits inside the critical
    /// section that decides what a load means, which is where a concurrent
    /// `unpin` or `sweep` has to wait — that is the property the test asserts.
    ///
    /// The seam's own lock is a leaf: it is taken while `Loaded` is held and
    /// never held while `Loaded` is taken.
    #[cfg(test)]
    fn at_seam(&self) {
        let seam = self.seam.lock().ok().and_then(|slot| slot.clone());
        if let Some(seam) = seam {
            seam();
        }
    }

    /// The model ids with a warm session, oldest load first.
    pub async fn ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = Vec::new();
        for view in self.state().ordered_views() {
            if !ids.iter().any(|id| id == view.model_id()) {
                ids.push(view.model_id().to_string());
            }
        }
        ids
    }

    /// The served handles, oldest load first.
    pub async fn views(&self) -> Vec<Arc<View>> {
        self.state().ordered_views()
    }

    pub async fn view(&self, handle_id: &str) -> Option<Arc<View>> {
        self.state().views.get(handle_id).cloned()
    }

    /// The model a request without an explicit `model` names: the model of the
    /// first served view this need accepts, else the first declared one.
    pub async fn default_for(&self, need: Need, declared: &[String]) -> Option<String> {
        for view in self.state().ordered_views() {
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
        self.lease(request, false).await
    }

    /// `/admin/load`: get or open the view and hold it (`refcount += 1`).
    pub async fn pin(&self, request: ViewRequest) -> Result<Arc<View>, PoolError> {
        self.lease(request, true).await
    }

    /// The view *request* names — found, or opened — and, when *pin*, its
    /// explicit load count bumped.
    ///
    /// The lookup and the count are one critical section, so a concurrent
    /// `unpin` or `sweep` either runs before it (and this call finds or opens
    /// the view again) or after it (and sees `refcount == 1`, so it leaves the
    /// view alone). A handle `/admin/load` answers can therefore never be
    /// retired before the answer is written.
    async fn lease(&self, request: ViewRequest, pin: bool) -> Result<Arc<View>, PoolError> {
        let resolved = self.resolve(&request).await?;
        loop {
            match self.lease_locked(&resolved, pin) {
                Lease::View(view) => return Ok(view),
                Lease::Opened(view) => {
                    eprintln!(
                        "silk-onnx-serve: loaded {} {} at dim {} (engine refcount {})",
                        view.handle_id,
                        view.model_id(),
                        view.dim,
                        view.engine.refcount()
                    );
                    return Ok(view);
                }
                // No session for this key (or the one that was there went away
                // with its last view): open it outside the lock, then come back
                // to count the view in the same critical section that takes the
                // session from the map. The second pass sees the session this
                // call just inserted.
                Lease::Open => self.open_engine(&resolved).await?,
            }
        }
    }

    /// One pass at the pool's maps, with no await in it: a synchronous
    /// function so that the state lock cannot be held across one.
    fn lease_locked(&self, resolved: &Resolved, pin: bool) -> Lease {
        let mut loaded = self.state();
        #[cfg(test)]
        self.at_seam();
        if let Some(view) = loaded.view_by_key(&resolved.view) {
            if pin {
                view.pin();
            }
            view.touch();
            return Lease::View(view);
        }
        let Some(engine) = loaded.engines.get(&resolved.engine).cloned() else {
            return Lease::Open;
        };
        let handle_id = loaded.next_handle();
        let view = loaded.insert(View::new(handle_id, engine, resolved.facts.dim, resolved.facts.max_length));
        if pin {
            view.pin();
        }
        Lease::Opened(view)
    }

    /// `/admin/unload`: drop one explicit load, and the view with its last one.
    pub async fn unpin(&self, request: UnloadRequest) -> Result<Unload, PoolError> {
        // A model-shaped request resolves to a key off the async threads
        // first, so that the lookup and the release below are one step too.
        let key = match &request {
            UnloadRequest::Handle(_) => None,
            UnloadRequest::View(view) => Some(self.resolve(view).await?.view),
        };
        let (answer, engine, log) = {
            let mut loaded = self.state();
            let view = match &request {
                UnloadRequest::Handle(handle_id) => loaded.views.get(handle_id).cloned(),
                UnloadRequest::View(_) => key.and_then(|key| loaded.view_by_key(&key)),
            };
            let Some(view) = view else {
                return Ok(Unload::none());
            };
            let left = view.release();
            if left > 0 {
                (Unload { unloaded: false, view_refcount: left, engine_dropped: false }, None, None)
            } else {
                // The last explicit load: the view goes in the same step, so no
                // pin can land on it between the release and the removal.
                let removed = loaded.remove(&view);
                let log = format!(
                    "silk-onnx-serve: unloaded {} {} (engine dropped: {})",
                    view.handle_id,
                    view.model_id(),
                    removed.engine.is_some()
                );
                (
                    Unload {
                        unloaded: removed.removed,
                        view_refcount: 0,
                        engine_dropped: removed.engine.is_some(),
                    },
                    removed.engine,
                    Some(log),
                )
            }
        };
        drop_engine(engine).await;
        if let Some(log) = log {
            eprintln!("{log}");
        }
        Ok(answer)
    }

    /// Drop every view idle for at least *idle*. Only an unpinned view
    /// (`refcount == 0`, what an ad-hoc `/v1/*` call leaves behind) is swept,
    /// and never one whose session is mid-call.
    ///
    /// Selecting and retiring are one critical section: a view pinned between
    /// the two would otherwise be evicted after its pin was answered.
    pub async fn sweep(&self, idle: Duration) -> Vec<String> {
        if idle.is_zero() {
            return Vec::new();
        }
        let (released, engines, log) = {
            let mut loaded = self.state();
            let stale: Vec<Arc<View>> = loaded
                .ordered_views()
                .into_iter()
                .filter(|view| view.refcount() == 0 && view.idle_for() >= idle && !view.engine.is_busy())
                .collect();
            let mut released = Vec::with_capacity(stale.len());
            let mut engines = Vec::new();
            let mut log = String::new();
            for view in stale {
                let removed = loaded.remove(&view);
                if !removed.removed {
                    continue;
                }
                log.push_str(&format!(
                    "silk-onnx-serve: unloaded {} {} (engine dropped: {})
",
                    view.handle_id,
                    view.model_id(),
                    removed.engine.is_some()
                ));
                released.push(view.handle_id.clone());
                if let Some(engine) = removed.engine {
                    engines.push(engine);
                }
            }
            (released, engines, log)
        };
        if !log.is_empty() {
            eprint!("{log}");
        }
        // A session tears down runtime state: never on the async threads, and
        // never while the pool's maps are held.
        for engine in engines {
            drop_engine(Some(engine)).await;
        }
        released
    }

    /// Resolve a request off the async threads: the registry row, the landed
    /// tier (a device probe) and the snapshot sha (a hub-cache read) all block.
    async fn resolve(&self, request: &ViewRequest) -> Result<Resolved, PoolError> {
        // A vision slot's partner ceiling, as the host can see it: the request
        // pins it, else the text lease this pool already serves pins it, else
        // `describe()` falls back to the partner's registry row. Reading the
        // pool's maps is one cheap step, so it happens here rather than on the
        // blocking thread.
        let host = Host { partner_max_length: self.partner_ceiling(&request.model_id), ..self.host.clone() };
        let request = request.clone();
        match tokio::task::spawn_blocking(move || resolve(&host, &request)).await {
            Ok(result) => result,
            Err(err) => Err(PoolError::Internal(format!("resolve task failed: {err}"))),
        }
    }

    /// The ceiling a vision slot's text partner is already served at, when this
    /// pool holds a lease on it with an explicit ceiling.
    ///
    /// The image lane pins both leases itself, and until the vision slot could
    /// name the text one's ceiling, a vision slot opened beside a 4 096-token
    /// text lease published the partner's 8 192-token registry row: the image
    /// vectors then named a space the text vectors were not in. "Explicit"
    /// means the lease's own `/admin/load` `max_length` or the process's
    /// `--max-length`, and nothing else — a partner held at its registry
    /// ceiling keeps publishing that ceiling, byte for byte, as before.
    fn partner_ceiling(&self, model_id: &str) -> Option<usize> {
        let row = identity::registry_row(model_id)?;
        if !identity::shares_text_space(model_id, &row) {
            return None;
        }
        let partner = row.text_partner.as_deref()?;
        // Load order decides when one host serves two ceilings of one partner:
        // the oldest pinned lease, and the same one on every call.
        self.state().ordered_views().into_iter().find_map(|view| {
            (view.model_id() == partner && view.engine.host.max_length.is_some()).then_some(view.max_length)
        })
    }

    /// Make sure the pool holds a session for *resolved*, opening it on first
    /// use. Opening runs under a per-key mutex so a concurrent request for the
    /// same key waits for the one session rather than opening a second.
    ///
    /// No `Arc<Engine>` escapes: the caller re-reads the map in the critical
    /// section that counts its view, which is what keeps a session that is
    /// already being dropped from gaining a view.
    async fn open_engine(&self, resolved: &Resolved) -> Result<(), PoolError> {
        if self.state().engines.contains_key(&resolved.engine) {
            return Ok(());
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
        if self.state().engines.contains_key(&resolved.engine) {
            return Ok(());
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
        let displaced = {
            let mut loaded = self.state();
            // The gate keeps one open per key in flight, but a session another
            // request inserted before this one took the gate is the one the
            // pool keeps: replacing it would leave its views pointing at a
            // session no lookup can find.
            match loaded.engines.entry(resolved.engine.clone()) {
                Entry::Occupied(_) => Some(engine),
                Entry::Vacant(slot) => {
                    slot.insert(engine);
                    None
                }
            }
        };
        drop_engine(displaced).await;
        Ok(())
    }
}

/// Drop a released session off the async threads: releasing an ONNX session
/// tears down runtime state, and it must never happen while the pool's maps are
/// locked.
async fn drop_engine(engine: Option<Arc<Engine>>) {
    if let Some(engine) = engine {
        let _ = tokio::task::spawn_blocking(move || drop(engine)).await;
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
        partner_max_length: request.partner_max_length,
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
    const VISION: &str = "google/embeddinggemma-2-vision";
    const RERANK: &str = "cross-encoder/ms-marco-MiniLM-L-6-v2";

    fn host() -> Host {
        Host {
            device: DeviceReq::Cpu,
            precision: Precision::Auto,
            cache_dir: None,
            revision: None,
            dim: 0,
            max_length: None,
            partner_max_length: None,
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

    /// The interleaving the pool has to make impossible: a pin that has found
    /// its view but has not counted it yet, while a sweep decides the same view
    /// is idle and unpinned.
    ///
    /// The seam parks the load where the pool decides what a load means. In a
    /// pool whose lookup-and-count is one critical section the sweep is still
    /// waiting there when the seam gives up — that is the property asserted
    /// here, and the reason the seam waits with a timeout rather than for a
    /// completion it would never see. Before the fix the sweep ran to the end
    /// inside the seam and retired the view under the load: the handle was
    /// orphaned, and the next request for that width opened a second ONNX
    /// session.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_sweep_cannot_orphan_the_view_a_pin_is_counting() {
        let (pool, opens) = stub_pool(host());
        let pool = Arc::new(pool);
        let ad_hoc = pool.view_for(at(EMBED, Some(256), Need::Text)).await.expect("ad-hoc 256");
        assert_eq!(ad_hoc.refcount(), 0, "an ad-hoc view holds no lease");
        assert_eq!(opens.load(Ordering::SeqCst), 1);

        let (at_seam_tx, at_seam_rx) = std::sync::mpsc::channel::<()>();
        let (swept_tx, swept_rx) = std::sync::mpsc::channel::<()>();
        // `mpsc::Receiver` is not `Sync`; the seam itself only runs once.
        let swept_rx = Mutex::new(swept_rx);
        let stale = Arc::clone(&ad_hoc);
        pool.set_seam(Arc::new(move || {
            // The load found this view and touched it; from the sweep's point of
            // view it is still an hour old and holding nothing, which is the
            // only question a sweep may ask.
            stale.last_used.store(0, Ordering::Relaxed);
            let _ = at_seam_tx.send(());
            let waited = swept_rx.lock().expect("the seam channel").recv_timeout(Duration::from_secs(1));
            let _ = waited;
        }));
        let sweeper = {
            let pool = Arc::clone(&pool);
            tokio::spawn(async move {
                at_seam_rx.recv_timeout(Duration::from_secs(30)).expect("the pin reached the seam");
                let released = pool.sweep(Duration::from_secs(60)).await;
                let _ = swept_tx.send(());
                released
            })
        };
        let pinned = pool.pin(at(EMBED, Some(256), Need::Text)).await.expect("pin 256");
        let released = sweeper.await.expect("the sweep task");

        assert!(released.is_empty(), "a sweep retired the view a pin was counting: {released:?}");
        assert_eq!(pinned.refcount(), 1);
        assert!(
            pool.view(&pinned.handle_id).await.is_some(),
            "{} was answered to /admin/load but is not served",
            pinned.handle_id
        );
        // One key, one handle, one session: the load must not have left a
        // second view (or a second ONNX session) behind.
        let same = pool.view_for(at(EMBED, Some(256), Need::Text)).await.expect("the same width again");
        assert_eq!(same.handle_id, pinned.handle_id, "one key is one handle");
        assert_eq!(opens.load(Ordering::SeqCst), 1, "one ONNX session for one key");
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

    /// The space a view publishes, as every route publishes it.
    fn space_of(view: &View) -> serde_json::Value {
        let described = identity::describe(view.model_id(), view.row(), &view.host(), view.facts());
        described["space"].clone()
    }

    /// The partner space a vision view publishes.
    fn partner_space_of(view: &View) -> String {
        let described = identity::describe(view.model_id(), view.row(), &view.host(), view.facts());
        described
            .get("text_partner_space")
            .and_then(serde_json::Value::as_str)
            .expect("a fused vision slot publishes a partner space")
            .to_string()
    }

    /// The carry-over this closes: the image lane pins the text lease it will
    /// compare against at an explicit ceiling, then opens the vision slot
    /// without naming one. The vision slot has to name the space the text
    /// lease actually serves, or `ExternalVision` compares image vectors
    /// against embeddings that are not in the same space.
    #[tokio::test]
    async fn a_vision_slot_aligns_to_the_text_lease_it_is_compared_with() {
        let (pool, _opens) = stub_pool(host());
        let text = pool
            .pin(ViewRequest { max_length: Some(4096), ..ViewRequest::defaults(EMBED, Need::Text) })
            .await
            .expect("the pinned text lease");
        assert_eq!(text.max_length, 4096, "the lease's own ceiling");

        let vision = pool.pin(ViewRequest::defaults(VISION, Need::Image)).await.expect("the vision slot");
        let partner_space = partner_space_of(&vision);
        assert_eq!(
            partner_space,
            space_of(&text).as_str().unwrap_or_default(),
            "the image lane names a space the text lease does not serve: {partner_space}"
        );
        assert!(partner_space.ends_with(":768:4096:text_embed:v1"), "partner space: {partner_space}");
        // The image identity itself is the vision tower's, ceiling and all.
        assert!(space_of(&vision).as_str().unwrap_or_default().ends_with(":768:0:vision:v1"));
    }

    /// A caller that pins the partner itself wins over the lease the pool
    /// holds: `/admin/load`'s `partner_max_length` is the request's word.
    #[tokio::test]
    async fn a_vision_slot_pins_its_own_partner_ceiling_over_the_text_lease() {
        let (pool, _opens) = stub_pool(host());
        let text = pool
            .pin(ViewRequest { max_length: Some(4096), ..ViewRequest::defaults(EMBED, Need::Text) })
            .await
            .expect("the pinned text lease");
        assert_eq!(text.max_length, 4096);

        let vision = pool
            .pin(ViewRequest { partner_max_length: Some(2048), ..ViewRequest::defaults(VISION, Need::Image) })
            .await
            .expect("the vision slot");
        let partner_space = partner_space_of(&vision);
        assert!(partner_space.ends_with(":768:2048:text_embed:v1"), "partner space: {partner_space}");
    }

    /// Nothing pinned anywhere: the partner space is the one this host
    /// published before `partner_max_length` existed — the partner row's own
    /// ceiling, and the very same string as the unpinned text view's `space`.
    #[tokio::test]
    async fn an_unpinned_vision_slot_names_the_partners_registry_ceiling() {
        let (pool, _opens) = stub_pool(host());
        let text = pool.pin(at(EMBED, None, Need::Text)).await.expect("the text lease at its own ceiling");
        let vision = pool.pin(at(VISION, None, Need::Image)).await.expect("the vision slot");
        let registry_ceiling =
            identity::registry_row(EMBED).expect("the text model is in the registry").max_tokens;
        assert_eq!(text.max_length, registry_ceiling, "the lease serves the registry ceiling");
        assert_eq!(
            partner_space_of(&vision),
            space_of(&text).as_str().unwrap_or_default(),
            "an unpinned host must publish the partner's own space"
        );
        assert!(
            partner_space_of(&vision).ends_with(&format!(":768:{registry_ceiling}:text_embed:v1")),
            "partner space: {}",
            partner_space_of(&vision)
        );
    }

    /// An image slot with no fused text tower publishes no partner space, and a
    /// pinned ceiling there cannot invent one.
    #[tokio::test]
    async fn an_unfused_image_slot_ignores_the_text_leases_ceiling() {
        let (pool, _opens) = stub_pool(host());
        let jina = "jina-v5-omni-nano-retrieval-vision";
        let text = "jinaai/jina-embeddings-v5-text-nano-retrieval";
        pool.pin(ViewRequest { max_length: Some(4096), ..ViewRequest::defaults(text, Need::Text) })
            .await
            .expect("the pinned text lease");
        let vision = pool.pin(at(jina, None, Need::Image)).await.expect("the image slot");
        assert!(
            vision.host().partner_max_length.is_none(),
            "no fused tower, nothing to align: {:?}",
            vision.host().partner_max_length
        );
        let described = identity::describe(vision.model_id(), vision.row(), &vision.host(), vision.facts());
        assert!(described.get("text_partner_space").is_none(), "{described}");
    }
}
