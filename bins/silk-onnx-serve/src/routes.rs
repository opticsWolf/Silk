//! The routes: embroider's model wire and bobine's converter wire.
//!
//! Three groups:
//!
//! - **Model wire** — `GET /health`, `GET /v1/models`, `POST /v1/embeddings`,
//!   `POST /v1/images/embeddings`, `POST /v1/rerank`, `POST /v1/systemone`,
//!   `POST /tokenize`, in embroider's Python-host shapes. `GET /v1/models` and
//!   the inference routes answer for an *ad-hoc* view: the host defaults, or a
//!   loaded view that matches. okfgraph's `docs/external-api.md` is the
//!   contract for this group, and lane B attaches to it.
//! - **Scoped wire** — `/views/{handle_id}/…`, the same routes pinned to one
//!   loaded view. This is what `okfgraph` 0.18.1's `ExternalEmbedder` is given
//!   (`endpoint_url = <host>/views/<handle_id>/v1`): it reads `GET
//!   /v1/models` and inspects only the first `embroider` row, so the row it
//!   finds has to be the view it asked for and not some other width or a
//!   reranker that happens to be loaded.
//! - **Admin wire** — `POST /admin/load`, `/admin/unload`, `/admin/shutdown`:
//!   loopback only, and bearer-guarded whenever the process was started with a
//!   token (`--token-stdin`, `SILK_ONNX_TOKEN`). The model wire stays open on
//!   loopback so `okf serve` can attach with a plain `endpoint_url`.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, FromRequest, FromRequestParts, Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::convert::ConverterPool;
use crate::identity::{self, Facts, Host, RegistryRow};
use crate::models::{Need, Pool, PoolError, Session, UnloadRequest, View, ViewRequest};
use crate::systemone;
use crate::vision;

/// Largest request body accepted, in bytes (Python's `MAX_BODY`).
const MAX_BODY: usize = 32 * 1024 * 1024;

/// Everything the handlers share.
pub struct App {
    pub pool: Arc<Pool>,
    pub converters: Arc<ConverterPool>,
    /// Models this process declares (`--model`, in order). `/v1/models` lists
    /// them first, then anything else a request has opened.
    pub declared: Vec<String>,
    pub host: Host,
    /// `configure_runtime`'s report, answered by `/health`.
    pub runtime: Value,
    /// The address actually bound (after `--listen`/`--host`/`--port`):
    /// `/health` says whether serving it exposes an unauthenticated host.
    pub bound: SocketAddr,
    /// The startup bearer token for the admin routes, when one was configured.
    /// Never printed or logged; `/health` says only that it is on.
    pub token: Option<Arc<str>>,
    /// Flips to `true` on `POST /admin/shutdown`, which `main` hands to
    /// `axum::serve` as its graceful-shutdown signal.
    pub shutdown: tokio::sync::watch::Sender<bool>,
}

impl App {
    /// The scoped endpoint one view is served at: what a manager hands
    /// okfgraph as `endpoint_url` (lane B).
    pub fn view_endpoint(&self, handle_id: &str) -> String {
        format!("http://{}/views/{handle_id}/v1", self.bound)
    }
}

/// A refusal, in the shape the Python hosts answer.
#[derive(Debug)]
pub enum ApiError {
    /// The model cannot answer this route (HTTP 501).
    Unsupported(String),
    /// The request is malformed or names something unserved (HTTP 400).
    BadRequest(String),
    /// The model failed (HTTP 500).
    Internal(String),
    /// No such route (HTTP 404).
    NotFound(String),
}

impl From<PoolError> for ApiError {
    fn from(err: PoolError) -> Self {
        match err {
            PoolError::Unsupported(message) => ApiError::Unsupported(message),
            PoolError::BadRequest(message) => ApiError::BadRequest(message),
            PoolError::Internal(message) => ApiError::Internal(message),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, message) = match self {
            ApiError::Unsupported(message) => (StatusCode::NOT_IMPLEMENTED, message),
            ApiError::BadRequest(message) => (StatusCode::BAD_REQUEST, message),
            ApiError::Internal(message) => (StatusCode::INTERNAL_SERVER_ERROR, message),
            ApiError::NotFound(message) => (StatusCode::NOT_FOUND, message),
        };
        (status, Json(json!({ "error": message }))).into_response()
    }
}

/// Whether a `Host` header names this machine's loopback (`localhost`,
/// `127.x.x.x`, `[::1]`, with or without a port).
///
/// A bracketed IPv6 literal is read as exactly that: the `]` closes the name,
/// and only a port may follow it. `[::1]evil.com` is another host's name with
/// an IPv6 address glued to the front — the shape a DNS-rebinding page wants —
/// so it is not this machine.
pub fn is_loopback_host(host: &str) -> bool {
    let host = host.trim();
    let name = if let Some(rest) = host.strip_prefix('[') {
        let Some((literal, after)) = rest.split_once(']') else {
            return false;
        };
        let port_only = after
            .strip_prefix(':')
            .is_some_and(|port| !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()));
        if !after.is_empty() && !port_only {
            return false;
        }
        literal
    } else {
        host.rsplit_once(':').map(|(name, _)| name).unwrap_or(host)
    };
    let name = name.trim_end_matches('.').to_ascii_lowercase();
    name == "localhost" || name.parse::<std::net::IpAddr>().map(|ip| ip.is_loopback()).unwrap_or(false)
}

/// The token of an `Authorization` header value, or `None` for another scheme.
///
/// RFC 7235 makes the auth scheme case-insensitive (`Bearer`, `bearer`,
/// `BEARER`), so the comparison is too; the token after it is not, and is
/// compared byte for byte by the caller.
fn bearer_token(header: &str) -> Option<&str> {
    let (scheme, token) = header.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then(|| token.trim())
}

/// Refuse a request whose `Host` is not loopback with 421, as okfgraph's
/// `okf serve` does. `/v1/convert` reads and writes paths it is given, so a web
/// page that rebinds its own name to 127.0.0.1 must not reach it.
pub async fn loopback_host_only(request: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let host = request.headers().get(header::HOST).and_then(|h| h.to_str().ok()).unwrap_or("");
    if !is_loopback_host(host) {
        return misdirected(host);
    }
    next.run(request).await
}

fn misdirected(host: &str) -> Response {
    (
        StatusCode::MISDIRECTED_REQUEST,
        Json(json!({"error": {"message": format!("Host {host:?} is not a loopback name"), "type": "host_refused"}})),
    )
        .into_response()
}

/// The admin routes' answer to a missing or wrong token.
fn unauthorized() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        [(header::WWW_AUTHENTICATE, "Bearer")],
        Json(json!({"error": {"message": "valid bearer token required", "type": "auth_required"}})),
    )
        .into_response()
}

/// Compare two secrets without stopping at the first differing byte (`==` on
/// slices does, and an attacker who can time the answer learns the prefix).
fn constant_time_eq(presented: &[u8], expected: &[u8]) -> bool {
    if presented.len() != expected.len() {
        return false;
    }
    let mut differing = 0u8;
    for (left, right) in presented.iter().zip(expected) {
        differing |= left ^ right;
    }
    differing == 0
}

/// Guard the admin routes: a loopback `Host`, and — whenever the process was
/// started with a token — `Authorization: Bearer <token>`.
///
/// The model wire is deliberately not guarded: okfgraph's `okf serve` attaches
/// to it with a plain `endpoint_url`, and it cannot be made to read or write
/// arbitrary paths the way `/v1/convert` can.
pub async fn admin_guard(
    State(app): State<Arc<App>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let host = request.headers().get(header::HOST).and_then(|h| h.to_str().ok()).unwrap_or("");
    if !is_loopback_host(host) {
        return misdirected(host);
    }
    if let Some(token) = app.token.as_deref() {
        let header = request.headers().get(header::AUTHORIZATION).and_then(|h| h.to_str().ok()).unwrap_or("");
        let presented = bearer_token(header).unwrap_or("");
        if !constant_time_eq(presented.as_bytes(), token.as_bytes()) {
            return unauthorized();
        }
    }
    next.run(request).await
}

/// Why a bind outside loopback is dangerous, or `None` for a loopback bind.
///
/// The model wire has no authentication and `/v1/convert` reads the file it is
/// given and writes into the directory it is given: anything that can reach the
/// port can convert (and so read) any path this user can. A loopback bind is
/// the default; an address chosen on purpose is served as asked, with this
/// warning on stderr at startup and in `/health`.
pub fn exposure_warning(address: &SocketAddr) -> Option<String> {
    if address.ip().is_loopback() {
        return None;
    }
    Some(format!(
        "bound {address}, which is not loopback, and this host has no authentication: anything that \
         can reach {address} can call /v1/convert, which reads any path and writes into any directory \
         this user can. Bind 127.0.0.1 (the default) unless that exposure is intended."
    ))
}

pub fn router(app: Arc<App>) -> Router {
    let admin = Router::new()
        .route("/admin/load", post(admin_load))
        .route("/admin/unload", post(admin_unload))
        .route("/admin/shutdown", post(admin_shutdown))
        .route_layer(axum::middleware::from_fn_with_state(Arc::clone(&app), admin_guard));
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models_list))
        .route("/models", get(models_list))
        .route("/v1/embeddings", post(embeddings))
        .route("/embeddings", post(embeddings))
        .route("/v1/images/embeddings", post(image_embeddings))
        .route("/v1/rerank", post(rerank))
        .route("/rerank", post(rerank))
        .route("/v1/systemone", post(systemone_answer))
        .route("/systemone", post(systemone_answer))
        .route("/tokenize", post(tokenize))
        .route("/v1/convert", post(convert_document))
        // Scoped routes: the same wire pinned to one loaded view, and the same
        // handlers — `ModelRef` reads which of the two a request arrived on.
        .route("/views/{handle_id}/v1/models", get(view_models))
        .route("/views/{handle_id}/models", get(view_models))
        .route("/views/{handle_id}/v1/embeddings", post(embeddings))
        .route("/views/{handle_id}/embeddings", post(embeddings))
        .route("/views/{handle_id}/v1/images/embeddings", post(image_embeddings))
        .route("/views/{handle_id}/v1/rerank", post(rerank))
        .route("/views/{handle_id}/rerank", post(rerank))
        .route("/views/{handle_id}/v1/systemone", post(systemone_answer))
        .route("/views/{handle_id}/systemone", post(systemone_answer))
        .route("/views/{handle_id}/tokenize", post(tokenize))
        .merge(admin)
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .fallback(not_found)
        .with_state(app)
}

async fn not_found(uri: axum::http::Uri) -> ApiError {
    ApiError::NotFound(format!("no route {}", uri.path()))
}

// ---------------------------------------------------------------------------
// health and identity
// ---------------------------------------------------------------------------

/// The device sessions actually land on. `auto` is resolved here (from the
/// runtime report the process configured ONNX Runtime with) and is never
/// published as `auto`: a manager has to be able to tell a GPU host from a CPU
/// one at a glance.
fn resolved_device(report: &Value, requested: embroider::DeviceReq) -> &'static str {
    if requested == embroider::DeviceReq::Cpu {
        return "cpu";
    }
    let usable = report.get("cuda_usable").and_then(Value::as_bool).unwrap_or_else(embroider::cuda_available);
    if usable {
        "cuda"
    } else {
        "cpu"
    }
}

fn requested_device(requested: embroider::DeviceReq) -> &'static str {
    match requested {
        embroider::DeviceReq::Auto => "auto",
        embroider::DeviceReq::Cuda => "cuda",
        embroider::DeviceReq::Cpu => "cpu",
    }
}

async fn health(State(app): State<Arc<App>>) -> Json<Value> {
    let views = app.pool.views().await;
    let loaded = app.pool.ids().await;
    // `describe()` stats the hub cache: it belongs on a blocking thread, and it
    // runs there once for both the view summaries and the model pins.
    let described = {
        let views = views.clone();
        blocking(move || Ok(describe_views(&views))).await
    };
    let (summaries, pins) = described.unwrap_or_default();
    // `report()` takes the pool's map lock (briefly) and `describe()` probes
    // the device: neither belongs on an async thread, and `try_lock` inside
    // means a converter mid-conversion answers `busy: true` instead of holding
    // this request for minutes.
    let converters = Arc::clone(&app.converters);
    let warm_converters = blocking(move || Ok(converters.report())).await.unwrap_or_default();
    let device = resolved_device(&app.runtime, app.host.device);
    let providers = if device == "cuda" { json!(["cuda", "cpu"]) } else { json!(["cpu"]) };
    Json(json!({
        "ok": true,
        "status": "ok",
        "engine": "embroider",
        "engine_version": identity::ENGINE_VERSION,
        "crate_version": env!("CARGO_PKG_VERSION"),
        // `ort` 2.0-rc exposes no version string through its public API; the
        // dylib this process would load is the honest answer instead.
        "ort_version": Value::Null,
        "ort_dylib": app.runtime.get("ort_dylib").cloned().unwrap_or(Value::Null),
        "ort_dylib_exists": app.runtime.get("ort_dylib_exists").cloned().unwrap_or(Value::Null),
        "providers": providers,
        "device": device,
        "requested_device": requested_device(app.host.device),
        "loaded": loaded,
        "views": summaries,
        "pins": pins,
        "warm_converters": warm_converters,
        "exposed": !app.bound.ip().is_loopback(),
        "warning": exposure_warning(&app.bound),
        // The token itself is never published, only whether one guards the
        // admin routes.
        "auth": if app.token.is_some() { "bearer" } else { "none" },
        "runtime": app.runtime,
    }))
}

/// The per-view rows `/health` publishes plus the space pin per served model.
/// Every one of those is a `describe()` answer, which reads the hub cache, so
/// this runs on a blocking thread.
fn describe_views(views: &[Arc<View>]) -> (Vec<Value>, Map<String, Value>) {
    let mut summaries = Vec::with_capacity(views.len());
    let mut pins = Map::new();
    for view in views {
        let host = view.host();
        let identity = identity::describe(view.model_id(), view.row(), &host, view.facts());
        let space = identity["space"].clone();
        summaries.push(json!({
            "handle_id": view.handle_id,
            "model_id": view.model_id(),
            "kind": view.row().kind,
            "dim": view.dim,
            "max_length": view.max_length,
            "precision": view.facts().precision.as_str(),
            "revision": view.key.engine.revision,
            "refcount": view.refcount(),
            "space": space.clone(),
        }));
        pins.entry(view.model_id().to_string()).or_insert(space);
    }
    (summaries, pins)
}

#[derive(Debug, Deserialize)]
struct ModelsQuery {
    kind: Option<String>,
    model: Option<String>,
}

/// One row of `GET /v1/models`: the id, the registry row, and — when a view is
/// loaded — that view's host and facts, which are what its identity is built
/// from.
type ModelRow = (String, RegistryRow, Option<(Host, Facts)>);

async fn models_list(
    State(app): State<Arc<App>>,
    Query(query): Query<ModelsQuery>,
) -> Result<Json<Value>, ApiError> {
    let views = app.pool.views().await;
    let mut ids = app.declared.clone();
    for view in &views {
        if !ids.iter().any(|id| id == view.model_id()) {
            ids.push(view.model_id().to_string());
        }
    }
    // `(id, row, loaded)`: a loaded model's facts and host come from the view
    // it is served by, an unloaded one's are computed below.
    let mut rows: Vec<ModelRow> = Vec::new();
    for id in ids {
        if let Some(wanted) = &query.model {
            if wanted != &id {
                continue;
            }
        }
        let Some(row) = identity::registry_row(&id) else {
            continue;
        };
        if let Some(wanted) = &query.kind {
            if wanted != &row.kind {
                continue;
            }
        }
        let loaded = views.iter().find(|view| view.model_id() == id).map(|view| (view.host(), view.facts()));
        rows.push((id, row, loaded));
    }
    // `describe()` stats the hub cache and probes the device: both block, so
    // they run off the async threads like every other filesystem read.
    let host = app.host.clone();
    let data = blocking(move || {
        let mut data = Vec::with_capacity(rows.len());
        for (id, row, loaded) in rows {
            let (host, facts) = match loaded {
                Some((host, facts)) => (host, facts),
                None => (host.clone(), host.facts(&row)),
            };
            data.push(identity::describe(&id, &row, &host, facts));
        }
        Ok(data)
    })
    .await?;
    Ok(Json(json!({"object": "list", "data": data})))
}

/// `GET /views/{handle_id}/v1/models`: that handle's own row, and nothing else.
///
/// Both clients that read this list take the *first* row whose `engine` is
/// `"embroider"`: okfgraph 0.18.1's `ExternalEmbedder::open` refuses a host
/// whose first row is not `kind == "embed"` at the graph's width, and
/// `ExternalVision::open` refuses one whose first row is not `kind == "vision"`
/// with a `text_partner`. Neither ever looks at a second row. So a handle lists
/// exactly the model it serves: the image lane gets its own vision handle (its
/// own `/admin/load` lease, and `image_endpoint_url = <host>/views/<handle>/v1`)
/// rather than a partner row appended under the text handle, which the image
/// client could not find there anyway.
async fn view_models(
    State(app): State<Arc<App>>,
    Path(handle_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let view = app
        .pool
        .view(&handle_id)
        .await
        .ok_or_else(|| ApiError::NotFound(format!("no view '{handle_id}' on this host")))?;
    view.touch();
    let data = blocking(move || Ok(scoped_models(&view))).await?;
    Ok(Json(json!({"object": "list", "data": data})))
}

fn scoped_models(view: &View) -> Vec<Value> {
    let host = view.host();
    vec![identity::describe(view.model_id(), view.row(), &host, view.facts())]
}

// ---------------------------------------------------------------------------
// the ad-hoc path: a request without a handle
// ---------------------------------------------------------------------------

/// The view an ad-hoc `/v1/*` call names: a matching loaded view, or one opened
/// at the host defaults (`refcount == 0`, so `--idle` may drop it). A pinned
/// view is never swept.
async fn ad_hoc_view(
    app: &App,
    body: &Value,
    need: Need,
    dimensions: Option<u64>,
) -> Result<Arc<View>, ApiError> {
    let model_id = match body.get("model").and_then(Value::as_str).filter(|id| !id.is_empty()) {
        Some(model_id) => model_id.to_string(),
        None => app.pool.default_for(need, &app.declared).await.ok_or_else(|| {
            ApiError::BadRequest(format!(
                "no model named and this host declares none for {}; pass \"model\" or start it \
                 with --model <id>",
                need.describe()
            ))
        })?,
    };
    let request = ViewRequest { dim: width_of(dimensions), ..ViewRequest::defaults(model_id, need) };
    app.pool.view_for(request).await.map_err(ApiError::from)
}

/// The view a scoped route names, refused when it serves another kind.
///
/// A scoped call is a use: it resets the view's idle timer, so a handle a
/// caller is working through cannot be swept between two of its requests.
async fn scoped_view(app: &App, handle_id: &str, need: Need) -> Result<Arc<View>, ApiError> {
    let view = app
        .pool
        .view(handle_id)
        .await
        .ok_or_else(|| ApiError::NotFound(format!("no view '{handle_id}' on this host")))?;
    if !need.accepts(&view.row().kind) {
        return Err(ApiError::Unsupported(format!(
            "view {handle_id} serves a {} model; this route serves {} models",
            view.row().kind,
            need.describe()
        )));
    }
    view.touch();
    Ok(view)
}

/// `dimensions` (0 = the view's own width, as in the OpenAI shape).
fn width_of(dimensions: Option<u64>) -> Option<usize> {
    dimensions.filter(|dim| *dim != 0).map(|dim| dim as usize)
}

/// `dimensions` on a scoped route must be the view's own width: a view answers
/// exactly one width, and silently slicing would break the space it was pinned
/// at.
fn check_dimensions(view: &View, dimensions: Option<u64>) -> Result<(), ApiError> {
    match width_of(dimensions) {
        Some(dim) if dim != view.dim => Err(ApiError::BadRequest(format!(
            "dimensions={dim}: view {} serves {}-wide vectors",
            view.handle_id, view.dim
        ))),
        _ => Ok(()),
    }
}

/// The view a model-wire route answers for, taken from the request itself.
///
/// Every inference route is served twice: `/v1/…` for the ad-hoc wire, and
/// `/views/{handle_id}/…` for a view pinned to one handle. Those were two
/// handlers per operation whose bodies differed by the single line that took
/// the view — and every field, check or status added to one had to be added to
/// the other. As an extractor the wire is decided once, from the path axum
/// matched, so one handler serves both and neither can drift.
struct ModelRef {
    /// The handle the path pinned, or `None` on the ad-hoc wire.
    handle: Option<String>,
    /// The JSON object the request carried.
    body: Value,
}

impl ModelRef {
    /// The JSON object the request carried.
    fn body(&self) -> &Value {
        &self.body
    }

    /// The view this route answers for: the handle its path pins, or the
    /// ad-hoc view its body names — opened unpinned, at `dimensions` where the
    /// route takes a width.
    async fn view(&self, app: &App, need: Need, dimensions: Option<u64>) -> Result<Arc<View>, ApiError> {
        match self.handle.as_deref() {
            Some(handle_id) => scoped_view(app, handle_id, need).await,
            None => ad_hoc_view(app, &self.body, need, dimensions).await,
        }
    }
}

impl FromRequest<Arc<App>> for ModelRef {
    type Rejection = ApiError;

    async fn from_request(
        request: axum::extract::Request,
        state: &Arc<App>,
    ) -> Result<Self, Self::Rejection> {
        let (mut parts, body) = request.into_parts();
        // An ad-hoc route has no path parameter at all, so `None` here is the
        // other wire rather than a broken one.
        let handle = match Option::<Path<String>>::from_request_parts(&mut parts, state).await {
            Ok(handle) => handle.map(|Path(handle)| handle),
            Err(rejection) => return Err(ApiError::BadRequest(rejection.body_text())),
        };
        let request = axum::extract::Request::from_parts(parts, body);
        let body = body_value(Json::<Value>::from_request(request, state).await)?;
        Ok(ModelRef { handle, body })
    }
}

// ---------------------------------------------------------------------------
// embeddings
// ---------------------------------------------------------------------------

async fn embeddings(State(app): State<Arc<App>>, model: ModelRef) -> Result<Json<Value>, ApiError> {
    let body = model.body();
    let texts = texts_of(body.get("input"))?;
    let task = task_of(body);
    let dimensions = dimensions_of(body);
    let view = model.view(&app, Need::Text, dimensions).await?;
    embeddings_of(view, texts, task, dimensions).await
}

async fn embeddings_of(
    view: Arc<View>,
    texts: Vec<String>,
    task: String,
    dimensions: Option<u64>,
) -> Result<Json<Value>, ApiError> {
    check_dimensions(&view, dimensions)?;
    let model_id = view.model_id().to_string();
    let engine = Arc::clone(&view.engine);
    let (vectors, used) = blocking(move || {
        let mut guard = engine.lock().map_err(ApiError::Internal)?;
        match &mut *guard {
            Session::Embed(embedder) => {
                let vectors = embedder
                    .encode_many(&texts, &task)
                    .map_err(|err| ApiError::Internal(format!("{err:#}")))?;
                let used: usize = texts.iter().map(|text| embedder.count_tokens(text).unwrap_or(0)).sum();
                Ok((vectors, used))
            }
            _ => Err(ApiError::Internal("model is not an embedder".to_string())),
        }
    })
    .await?;
    // The run is the use: a long one must not age the view out from under the
    // client that is waiting for it.
    view.touch();
    let vectors = vectors.into_iter().map(|vector| view.project(vector)).collect::<Vec<_>>();
    Ok(Json(embedding_list(&model_id, &vectors, used)))
}

async fn image_embeddings(State(app): State<Arc<App>>, model: ModelRef) -> Result<Json<Value>, ApiError> {
    let body = model.body();
    let images = images_of(body.get("image").or_else(|| body.get("input")))?;
    let view = model.view(&app, Need::Image, None).await?;
    embed_images(view, images).await
}

async fn embed_images(view: Arc<View>, images: Vec<Vec<u8>>) -> Result<Json<Value>, ApiError> {
    let model_id = view.model_id().to_string();
    let prepared = {
        let model_id = model_id.clone();
        blocking(move || {
            images
                .iter()
                .map(|bytes| vision::prepare_image(bytes, &model_id))
                .collect::<Result<Vec<_>, _>>()
                .map_err(ApiError::BadRequest)
        })
        .await?
    };
    let engine = Arc::clone(&view.engine);
    let vectors = blocking(move || {
        let mut guard = engine.lock().map_err(ApiError::Internal)?;
        match &mut *guard {
            Session::VisionGemma(encoder) => prepared
                .iter()
                .map(|(rgb, height, width)| encoder.encode_image(rgb, *height, *width))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|err| ApiError::Internal(format!("{err:#}"))),
            Session::VisionJina(encoder) => prepared
                .iter()
                .map(|(rgb, height, width)| encoder.encode_image(rgb, *height, *width))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|err| ApiError::Internal(format!("{err:#}"))),
            _ => Err(ApiError::Internal("model is not a vision encoder".to_string())),
        }
    })
    .await?;
    view.touch();
    let vectors = vectors.into_iter().map(|vector| view.project(vector)).collect::<Vec<_>>();
    Ok(Json(embedding_list(&model_id, &vectors, 0)))
}

fn embedding_list(model_id: &str, vectors: &[Vec<f32>], used: usize) -> Value {
    let data: Vec<Value> = vectors
        .iter()
        .enumerate()
        .map(|(index, vector)| {
            json!({
                "object": "embedding",
                "index": index,
                "embedding": vector.iter().map(|x| f64::from(*x)).collect::<Vec<f64>>(),
            })
        })
        .collect();
    json!({
        "object": "list",
        "model": model_id,
        "data": data,
        "usage": {"prompt_tokens": used, "total_tokens": used},
    })
}

fn dimensions_of(body: &Value) -> Option<u64> {
    body.get("dimensions").and_then(Value::as_u64)
}

// ---------------------------------------------------------------------------
// rerank
// ---------------------------------------------------------------------------

async fn rerank(State(app): State<Arc<App>>, model: ModelRef) -> Result<Json<Value>, ApiError> {
    let body = model.body();
    let query = body.get("query").and_then(Value::as_str).unwrap_or("").to_string();
    let documents = documents_of(body.get("documents").or_else(|| body.get("texts")))?;
    let top_n = body.get("top_n").and_then(Value::as_u64).filter(|n| *n > 0).map(|n| n as usize);
    let view = model.view(&app, Need::Rerank, None).await?;
    rank_of(view, query, documents, top_n).await
}

async fn rank_of(
    view: Arc<View>,
    query: String,
    documents: Vec<String>,
    top_n: Option<usize>,
) -> Result<Json<Value>, ApiError> {
    let model_id = view.model_id().to_string();
    let engine = Arc::clone(&view.engine);
    let (scores, used) = blocking(move || {
        let mut guard = engine.lock().map_err(ApiError::Internal)?;
        match &mut *guard {
            Session::Rerank(reranker) => {
                let pairs: Vec<(&str, &str)> =
                    documents.iter().map(|document| (query.as_str(), document.as_str())).collect();
                let scores =
                    reranker.score_many(&pairs).map_err(|err| ApiError::Internal(format!("{err:#}")))?;
                let used: usize =
                    documents.iter().map(|document| reranker.count_tokens(document).unwrap_or(0)).sum();
                Ok((scores, used))
            }
            _ => Err(ApiError::Internal("model is not a reranker".to_string())),
        }
    })
    .await?;
    view.touch();
    let mut results: Vec<Value> = scores
        .iter()
        .enumerate()
        .map(|(index, score)| json!({"index": index, "relevance_score": f64::from(*score)}))
        .collect();
    results.sort_by(|a, b| {
        b["relevance_score"].as_f64().unwrap_or(0.0).total_cmp(&a["relevance_score"].as_f64().unwrap_or(0.0))
    });
    if let Some(top_n) = top_n {
        results.truncate(top_n);
    }
    Ok(Json(json!({
        "model": model_id,
        "object": "list",
        "results": results,
        "usage": {"prompt_tokens": used, "total_tokens": used},
    })))
}

// ---------------------------------------------------------------------------
// systemone
// ---------------------------------------------------------------------------

async fn systemone_answer(State(app): State<Arc<App>>, model: ModelRef) -> Result<Json<Value>, ApiError> {
    let body = model.body();
    let (state, specs) = systemone::validate(
        body.get("state").unwrap_or(&Value::Null),
        body.get("questions").unwrap_or(&Value::Null),
    )
    .map_err(ApiError::BadRequest)?;
    let view = model.view(&app, Need::SystemOne, None).await?;
    answer_of(view, state, specs).await
}

async fn answer_of(
    view: Arc<View>,
    state: String,
    specs: Vec<systemone::QSpec>,
) -> Result<Json<Value>, ApiError> {
    let model_id = view.model_id().to_string();
    let engine = Arc::clone(&view.engine);
    let (answers, used) = blocking(move || {
        let mut guard = engine.lock().map_err(ApiError::Internal)?;
        let (answers, used) = match &mut *guard {
            Session::Decide(decider) => {
                (systemone::decide(decider, &state, &specs), decider.count_tokens(&state).unwrap_or(0))
            }
            Session::Laya(decider) => {
                (systemone::decide_laya(decider, &state, &specs), decider.count_tokens(&state).unwrap_or(0))
            }
            Session::Decider2B(decider) => {
                (systemone::decide_2b(decider, &state, &specs), decider.count_tokens(&state).unwrap_or(0))
            }
            _ => return Err(ApiError::Unsupported("this route serves decide models only".to_string())),
        };
        match answers {
            Ok(answers) => Ok((answers, used)),
            // The loaded head cannot answer the question (llama.cpp answers
            // 501 there), not a failed run.
            Err(systemone::Unsupported(message)) => Err(ApiError::Unsupported(message)),
        }
    })
    .await?;
    view.touch();
    Ok(Json(json!({
        "answers": answers,
        "usage": {"input_tokens": used, "output_tokens": 0},
        "model": model_id,
    })))
}

// ---------------------------------------------------------------------------
// tokenize
// ---------------------------------------------------------------------------

async fn tokenize(State(app): State<Arc<App>>, model: ModelRef) -> Result<Json<Value>, ApiError> {
    let content = model.body().get("content").and_then(Value::as_str).unwrap_or("").to_string();
    let view = model.view(&app, Need::AnyText, None).await?;
    tokenize_of(view, content).await
}

/// `{tokens, count}` from the view's tokenizer, capped at its ceiling.
///
/// The tokenizer handle is an object of its own, so this answers while an
/// inference holds the session — the lock is taken only when the model has no
/// tokenizer that opens by id, and then the session's own counter is the only
/// thing that can answer.
async fn tokenize_of(view: Arc<View>, content: String) -> Result<Json<Value>, ApiError> {
    // A kind that tokenizes no text is a 501 before anything opens (a vision
    // slot tokenizes images).
    if !Need::AnyText.accepts(&view.row().kind) {
        return Err(ApiError::Unsupported(format!(
            "{} is a {} model: this route tokenizes text",
            view.model_id(),
            view.row().kind
        )));
    }
    let engine = Arc::clone(&view.engine);
    let max_length = view.max_length;
    let (count, ids) = blocking(move || {
        if let Some(ids) = engine.tokenize(&content) {
            // The ceiling is part of the answer: a view cannot take more tokens
            // than `max_length`, so the ids (and their count) stop there.
            let ids: Vec<u32> = match max_length {
                0 => ids,
                max_length => ids.into_iter().take(max_length).collect(),
            };
            let count = ids.len();
            return Ok((count, Some(ids)));
        }
        // No tokenizer by id: the session's counter, under the lock inference
        // holds.
        let mut guard = engine.lock().map_err(ApiError::Internal)?;
        let count = match &mut *guard {
            Session::Embed(model) => model.count_tokens(&content),
            Session::Rerank(model) => model.count_tokens(&content),
            Session::Decide(model) => model.count_tokens(&content),
            Session::Laya(model) => model.count_tokens(&content),
            Session::Decider2B(model) => model.count_tokens(&content),
            _ => return Err(ApiError::Unsupported("this model has no text tokenizer".to_string())),
        }
        .map_err(|err| ApiError::Internal(format!("{err:#}")))?;
        let count = match max_length {
            0 => count,
            max_length => count.min(max_length),
        };
        Ok((count, None))
    })
    .await?;
    view.touch();
    let tokens: Vec<u32> = ids.unwrap_or_else(|| vec![0; count]);
    Ok(Json(json!({"tokens": tokens, "count": count})))
}

// ---------------------------------------------------------------------------
// convert
// ---------------------------------------------------------------------------

async fn convert_document(
    State(app): State<Arc<App>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<Response, ApiError> {
    let body = body_value(body)?;
    let path = body
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::BadRequest("missing field 'path'".to_string()))?
        .to_string();
    let output_dir = body
        .get("output_dir")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::BadRequest("missing field 'output_dir'".to_string()))?
        .to_string();
    let settings =
        body.get("settings").filter(|value| !value.is_null()).cloned().unwrap_or_else(|| json!({}));
    let converters = Arc::clone(&app.converters);
    let (tx, rx) = tokio::sync::mpsc::channel::<String>(64);
    tokio::task::spawn_blocking(move || {
        let send = |line: Value| {
            let _ = tx.blocking_send(format!("{line}\n"));
        };
        let entry = match converters.acquire(&settings) {
            Ok(entry) => entry,
            Err(message) => {
                send(json!({"error": message, "path": path}));
                return;
            }
        };
        let progress = tx.clone();
        let hooks = crate::convert::progress_hooks(&tx, move |page, total| {
            let _ = progress.blocking_send(format!("{{\"page\":{page},\"total\":{total}}}\n"));
        });
        let result = crate::convert::convert(
            &entry,
            std::path::Path::new(&path),
            std::path::Path::new(&output_dir),
            &hooks,
        );
        match result {
            Ok(line) => send(line),
            Err(message) => send(json!({"error": message, "path": path})),
        }
        converters.release_idle();
    });
    let stream = futures::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|line| (Ok::<String, Infallible>(line), rx))
    });
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response()))
}

// ---------------------------------------------------------------------------
// admin
// ---------------------------------------------------------------------------

/// The view a body asks for: `/admin/load`'s fields, with `"model"` accepted as
/// the historical alias of `"model_id"`.
fn view_request(body: &Value, need: Need) -> Result<ViewRequest, ApiError> {
    let model_id = body
        .get("model_id")
        .or_else(|| body.get("model"))
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .ok_or_else(|| ApiError::BadRequest("missing field 'model_id'".to_string()))?
        .to_string();
    let precision = match body.get("precision").filter(|value| !value.is_null()).and_then(Value::as_str) {
        Some(raw) => Some(
            embroider::Precision::parse(raw)
                .map_err(|err| ApiError::BadRequest(format!("precision: {err:#}")))?,
        ),
        None => None,
    };
    Ok(ViewRequest {
        model_id,
        revision: body.get("revision").and_then(Value::as_str).filter(|r| !r.is_empty()).map(str::to_string),
        precision,
        dim: usize_of(body, "dim")?,
        max_length: usize_of(body, "max_length")?,
        // A vision slot only: the ceiling of the text lease the image vectors
        // are compared with. Every other kind ignores it (nothing else
        // publishes a partner space), so an over-sent field is inert rather
        // than a 400.
        partner_max_length: usize_of(body, "partner_max_length")?,
        need,
    })
}

fn usize_of(body: &Value, field: &str) -> Result<Option<usize>, ApiError> {
    match body.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => match value.as_u64() {
            Some(number) => Ok(Some(number as usize)),
            None => Err(ApiError::BadRequest(format!("{field} must be a non-negative integer"))),
        },
    }
}

async fn admin_load(
    State(app): State<Arc<App>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let body = body_value(body)?;
    let view = app.pool.pin(view_request(&body, Need::Any)?).await?;
    // `describe()` stats the hub cache: off the async threads, like every other
    // filesystem read here.
    let described = {
        let view = Arc::clone(&view);
        blocking(move || {
            let host = view.host();
            Ok(identity::describe(view.model_id(), view.row(), &host, view.facts()))
        })
        .await?
    };
    Ok(Json(json!({
        "ok": true,
        "handle_id": view.handle_id,
        "model_id": view.model_id(),
        "kind": view.row().kind,
        "dim": view.dim,
        "max_length": view.max_length,
        "precision": view.facts().precision.as_str(),
        "revision": view.key.engine.revision,
        "device": if view.facts().used_cuda { "cuda" } else { "cpu" },
        "space": described["space"],
        "refcount": view.refcount(),
        "engine_refcount": view.engine.refcount(),
        "endpoint": app.view_endpoint(&view.handle_id),
    })))
}

async fn admin_unload(
    State(app): State<Arc<App>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let body = body_value(body)?;
    let request = match body.get("handle_id").and_then(Value::as_str).filter(|id| !id.is_empty()) {
        Some(handle_id) => UnloadRequest::Handle(handle_id.to_string()),
        None => UnloadRequest::View(view_request(&body, Need::Any)?),
    };
    let unloaded = app.pool.unpin(request).await?;
    Ok(Json(json!({
        "ok": true,
        "unloaded": unloaded.unloaded,
        "view_refcount": unloaded.view_refcount,
        "engine_dropped": unloaded.engine_dropped,
    })))
}

async fn admin_shutdown(State(app): State<Arc<App>>) -> Json<Value> {
    // A `watch` keeps the request: a client that shuts the host down never has
    // to know whether the server had polled its shutdown future yet.
    let _ = app.shutdown.send(true);
    eprintln!("silk-onnx-serve: shutdown requested on /admin/shutdown");
    Json(json!({"ok": true, "shutting_down": true}))
}

// ---------------------------------------------------------------------------
// plumbing
// ---------------------------------------------------------------------------

fn body_value(body: Result<Json<Value>, JsonRejection>) -> Result<Value, ApiError> {
    match body {
        Ok(Json(value)) if value.is_object() => Ok(value),
        Ok(Json(_)) => Err(ApiError::BadRequest("request body must be a JSON object".to_string())),
        Err(rejection) => Err(ApiError::BadRequest(rejection.body_text())),
    }
}

/// `input`: a string or a list of strings.
fn texts_of(value: Option<&Value>) -> Result<Vec<String>, ApiError> {
    match value {
        Some(Value::String(text)) => Ok(vec![text.clone()]),
        Some(Value::Array(items)) if items.iter().all(Value::is_string) => {
            Ok(items.iter().filter_map(Value::as_str).map(str::to_string).collect())
        }
        _ => Err(ApiError::BadRequest("input must be a string or a list of strings".to_string())),
    }
}

/// `image` (or `input`): base64 strings, one or many.
fn images_of(value: Option<&Value>) -> Result<Vec<Vec<u8>>, ApiError> {
    let items: Vec<&Value> = match value {
        Some(Value::String(_)) => value.into_iter().collect(),
        Some(Value::Array(items)) if !items.is_empty() => items.iter().collect(),
        _ => {
            return Err(ApiError::BadRequest(
                "image (or input) must be a base64 string or a list of them".to_string(),
            ))
        }
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(text) = item.as_str() else {
            return Err(ApiError::BadRequest(
                "image (or input) must be a base64 string or a list of them".to_string(),
            ));
        };
        let text = text.split_once(',').map(|(_, rest)| rest).unwrap_or(text);
        let text: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        // Padded first (what okfgraph sends), then unpadded for looser clients.
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&text)
            .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&text))
            .map_err(|err| ApiError::BadRequest(format!("image is not base64: {err}")))?;
        out.push(bytes);
    }
    Ok(out)
}

/// `documents`: plain strings, or `{text}` rows as Cohere-style clients send.
fn documents_of(value: Option<&Value>) -> Result<Vec<String>, ApiError> {
    let Some(Value::Array(items)) = value else {
        return Err(ApiError::BadRequest("documents must be a list".to_string()));
    };
    Ok(items
        .iter()
        .map(|item| match item {
            Value::Object(map) => map
                .get("text")
                .map(|text| match text {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .unwrap_or_default(),
            Value::String(s) => s.clone(),
            other => other.to_string(),
        })
        .collect())
}

/// `task` is embroider's (`Document` by default, `Query`); `input_type`
/// (`query`, `document`, `search_query`, `passage`) reads as `task` too.
fn task_of(body: &Value) -> String {
    let task = body.get("task").and_then(Value::as_str).unwrap_or("");
    if !task.is_empty() {
        return match task.to_ascii_lowercase().as_str() {
            "query" | "search_query" => "Query".to_string(),
            "document" | "passage" | "search_document" => "Document".to_string(),
            _ => task.to_string(),
        };
    }
    match body.get("input_type").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase().as_str() {
        "query" | "search_query" => "Query".to_string(),
        _ => "Document".to_string(),
    }
}

/// Run a blocking closure off the async threads.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    match tokio::task::spawn_blocking(work).await {
        Ok(result) => result,
        Err(err) => Err(ApiError::Internal(format!("blocking task failed: {err}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::time::{Duration, Instant};

    const EMBED: &str = "google/embeddinggemma-2";
    const VISION: &str = "google/embeddinggemma-2-vision";
    const RERANK: &str = "cross-encoder/ms-marco-MiniLM-L-6-v2";

    /// How long a test thread pretends a conversion is running.
    const HELD: Duration = Duration::from_millis(1500);

    fn host(device: embroider::DeviceReq) -> Host {
        Host {
            device,
            precision: embroider::Precision::Auto,
            cache_dir: None,
            revision: None,
            dim: 0,
            max_length: None,
            partner_max_length: None,
        }
    }

    fn test_app() -> Arc<App> {
        let (shutdown, _stop) = tokio::sync::watch::channel(false);
        Arc::new(App {
            pool: Arc::new(Pool::new(host(embroider::DeviceReq::Cpu))),
            converters: Arc::new(ConverterPool::new(Some(std::env::temp_dir()), Duration::from_secs(600))),
            declared: Vec::new(),
            host: host(embroider::DeviceReq::Cpu),
            runtime: json!({"cuda_usable": false}),
            bound: SocketAddr::from(([127, 0, 0, 1], 8099)),
            token: None,
            shutdown,
        })
    }

    /// A live host: the real router on a real loopback socket, over a pool of
    /// stub sessions, so the tests speak HTTP without weights on disk.
    struct TestHost {
        url: String,
        /// The state behind the router, for the few assertions a response
        /// cannot carry (a view's `last_used`, its session lock).
        app: Arc<App>,
        task: tokio::task::JoinHandle<()>,
    }

    /// One HTTP answer.
    struct Answer {
        status: u16,
        headers: String,
        body: String,
    }

    impl Answer {
        fn json(&self) -> Value {
            serde_json::from_str(&self.body)
                .unwrap_or_else(|err| panic!("answer is not JSON ({err}): {}\n{}", self.status, self.body))
        }
    }

    impl TestHost {
        async fn start(token: Option<&str>) -> TestHost {
            TestHost::start_device(token, embroider::DeviceReq::Cpu).await
        }

        async fn start_device(token: Option<&str>, device: embroider::DeviceReq) -> TestHost {
            let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
            let address = listener.local_addr().expect("the bound address");
            let host = host(device);
            let (pool, _opens) = crate::models::stub_pool(host.clone());
            let (shutdown, mut stop) = tokio::sync::watch::channel(false);
            let app = Arc::new(App {
                pool: Arc::new(pool),
                converters: Arc::new(ConverterPool::new(
                    Some(std::env::temp_dir()),
                    Duration::from_secs(600),
                )),
                declared: Vec::new(),
                host,
                // A host with no GPU, so `/health` resolves `auto` to `cpu`
                // without probing ONNX Runtime.
                runtime: json!({"cuda_usable": false}),
                bound: address,
                token: token.map(Arc::from),
                shutdown,
            });
            let router = router(Arc::clone(&app));
            let task = tokio::spawn(async move {
                let _ = axum::serve(listener, router)
                    .with_graceful_shutdown(async move {
                        let _ = stop.wait_for(|down| *down).await;
                    })
                    .await;
            });
            TestHost { url: format!("http://{address}"), app, task }
        }

        fn address(&self) -> String {
            self.url.trim_start_matches("http://").to_string()
        }

        async fn get(&self, path: &str) -> Answer {
            self.request(None, "GET", path, None, None).await
        }

        async fn post(&self, path: &str, body: &str) -> Answer {
            self.request(None, "POST", path, Some(body), None).await
        }

        /// A POST carrying a bearer token (or not, for the refusals).
        async fn post_with(&self, path: &str, body: &str, token: Option<&str>) -> Answer {
            self.request(None, "POST", path, Some(body), token).await
        }

        /// A POST whose `Authorization` header is *header* verbatim, for the
        /// scheme cases (`bearer`, `BEARER`, `Basic`).
        async fn post_with_authorization(&self, path: &str, body: &str, header: &str) -> Answer {
            let address = self.address();
            let request = format!(
                "POST {path} HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\n\
                 Content-Length: {}\r\nAuthorization: {header}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            tokio::task::spawn_blocking(move || send(&address, &request)).await.expect("client task")
        }

        async fn post_as(&self, name: &str, path: &str, body: &str) -> Answer {
            self.request(Some(name), "POST", path, Some(body), None).await
        }

        async fn request(
            &self,
            host_header: Option<&str>,
            method: &str,
            path: &str,
            body: Option<&str>,
            token: Option<&str>,
        ) -> Answer {
            let address = self.address();
            let host_header = host_header.unwrap_or(&address).to_string();
            let body = body.unwrap_or("");
            let mut request = format!(
                "{method} {path} HTTP/1.1\r\nHost: {host_header}\r\nContent-Type: application/json\r\n\
                 Content-Length: {}\r\nConnection: close\r\n",
                body.len()
            );
            if let Some(token) = token {
                request.push_str(&format!("Authorization: Bearer {token}\r\n"));
            }
            request.push_str("\r\n");
            request.push_str(body);
            tokio::task::spawn_blocking(move || send(&address, &request)).await.expect("client task")
        }
    }

    /// One HTTP/1.1 round trip on a blocking thread: the tests bring no HTTP
    /// client dependency into the workspace's lock file.
    fn send(address: &str, request: &str) -> Answer {
        let mut stream = std::net::TcpStream::connect(address)
            .unwrap_or_else(|err| panic!("cannot reach {address}: {err}"));
        stream.set_read_timeout(Some(Duration::from_secs(60))).expect("the read timeout");
        stream.write_all(request.as_bytes()).expect("write the request");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("read the answer");
        let split = raw.windows(4).position(|window| window == b"\r\n\r\n").expect("the header terminator");
        let headers = String::from_utf8_lossy(&raw[..split]).into_owned();
        let body = String::from_utf8_lossy(&raw[split + 4..]).into_owned();
        let status = headers
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or_else(|| panic!("no status line in {headers}"));
        Answer { status, headers, body }
    }

    /// `/admin/load`'s body for one model and width.
    fn load(model_id: &str, dim: Option<usize>) -> String {
        match dim {
            Some(dim) => format!(r#"{{"model_id": "{model_id}", "dim": {dim}}}"#),
            None => format!(r#"{{"model_id": "{model_id}"}}"#),
        }
    }

    /// The base okfgraph's `ExternalEmbedder` and `ExternalVision` derive from
    /// a handle's endpoint: `normalize_endpoint` (`external.rs:55`), which adds
    /// `/v1` when missing and never strips it.
    fn okfgraph_base(endpoint_url: &str) -> String {
        let mut base = endpoint_url.trim().trim_end_matches('/').to_string();
        for suffix in ["/images/embeddings", "/embeddings", "/rerank"] {
            if base.ends_with(suffix) {
                base.truncate(base.len() - suffix.len());
            }
        }
        if !base.ends_with("/v1") {
            base.push_str("/v1");
        }
        base
    }

    /// The base okfgraph's `ExternalReranker` derives from a handle's
    /// `endpoint_url`: `normalize_endpoint` and then
    /// `.trim_end_matches("/v1")`, which strips a trailing `/v1`
    /// **repeatedly** (`external.rs:1187`). Copied from the client on purpose:
    /// this is the string the client actually builds, not the one the server
    /// wishes it built.
    fn okfgraph_rerank_base(endpoint_url: &str) -> String {
        okfgraph_base(endpoint_url).trim_end_matches("/v1").trim_end_matches('/').to_string()
    }

    /// The path part of `url` on *host*, so a test can ask for the routes
    /// okfgraph derives from a handle's endpoint.
    fn path_on(host: &TestHost, url: &str) -> String {
        url.strip_prefix(&host.url).unwrap_or_else(|| panic!("{url} is not on {}", host.url)).to_string()
    }

    #[tokio::test]
    async fn health_answers_at_once_while_a_converter_is_busy() {
        let app = test_app();
        let entry = app.converters.acquire(&json!({"routing_mode": "never"})).expect("acquire");
        let (held_tx, held_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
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
        let Json(body) = health(State(Arc::clone(&app))).await;
        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_millis(200), "/health waited {elapsed:?} on a converter in use");
        assert_eq!(body["warm_converters"][0]["busy"], json!(true), "{body}");
        assert!(body["warm_converters"][0]["describe"].is_null(), "{body}");
        assert_eq!(body["exposed"], json!(false), "a loopback bind is not exposed: {body}");
        assert!(body["warning"].is_null(), "{body}");

        release_tx.send(()).expect("release");
        holder.join().expect("holder");
    }

    #[test]
    fn a_non_loopback_bind_explains_its_exposure() {
        let loopback = SocketAddr::from(([127, 0, 0, 1], 8099));
        assert_eq!(exposure_warning(&loopback), None);
        let all = SocketAddr::from(([0, 0, 0, 0], 8099));
        let warning = exposure_warning(&all).expect("a 0.0.0.0 bind is exposed");
        assert!(warning.contains("0.0.0.0:8099"), "{warning}");
        assert!(warning.contains("no authentication"), "{warning}");
        assert!(warning.contains("/v1/convert"), "{warning}");
    }

    #[tokio::test]
    async fn health_names_the_resolved_device_and_both_versions() {
        let host = TestHost::start(None).await;
        let answer = host.get("/health").await;
        assert_eq!(answer.status, 200, "{}", answer.body);
        let body = answer.json();
        assert_eq!(body["ok"], true);
        assert_eq!(body["engine"], "embroider");
        assert_eq!(body["engine_version"], "0.16.1");
        assert_eq!(body["crate_version"], env!("CARGO_PKG_VERSION"), "{body}");
        assert_eq!(body["device"], "cpu");
        assert_eq!(body["requested_device"], "cpu");
        assert_eq!(body["providers"][0], "cpu");
        assert_eq!(body["views"].as_array().map(Vec::len), Some(0));
        assert_eq!(body["auth"], "none", "no token was configured");

        // An `auto` host reports the device it resolved to, never `auto`.
        let auto = TestHost::start_device(None, embroider::DeviceReq::Auto).await;
        let body = auto.get("/health").await.json();
        assert_eq!(body["device"], "cpu", "no CUDA here, so auto lands on CPU: {body}");
        assert_eq!(body["requested_device"], "auto");
    }

    #[tokio::test]
    async fn the_admin_routes_need_the_bearer_token() {
        let host = TestHost::start(Some("s3cret")).await;
        let body = load(EMBED, Some(512));
        for path in ["/admin/load", "/admin/unload", "/admin/shutdown"] {
            let refused = host.post(path, &body).await;
            assert_eq!(refused.status, 401, "{path} without a token: {}", refused.body);
            assert!(
                refused.headers.to_ascii_lowercase().contains("www-authenticate: bearer"),
                "{path}: {}",
                refused.headers
            );
            let error = refused.json();
            assert_eq!(error["error"]["type"], "auth_required", "{path}: {error}");
            assert_eq!(error["error"]["message"], "valid bearer token required", "{path}: {error}");

            let wrong = host.post_with(path, &body, Some("not-the-token")).await;
            assert_eq!(wrong.status, 401, "{path} with a wrong token: {}", wrong.body);
            assert_eq!(wrong.json()["error"]["type"], "auth_required");
        }
        // The model wire stays open on loopback: `okf serve` attaches with a
        // plain `endpoint_url` and never sees the token.
        assert_eq!(host.get("/health").await.status, 200);
        assert_eq!(host.get("/v1/models").await.status, 200);

        // The right token opens the admin routes.
        let loaded = host.post_with("/admin/load", &body, Some("s3cret")).await;
        assert_eq!(loaded.status, 200, "{}", loaded.body);
        let unloaded = host
            .post_with(
                "/admin/unload",
                &format!(r#"{{"handle_id": "{}"}}"#, loaded.json()["handle_id"].as_str().unwrap()),
                Some("s3cret"),
            )
            .await;
        assert_eq!(unloaded.status, 200, "{}", unloaded.body);
        assert_eq!(unloaded.json()["unloaded"], true);
        assert_eq!(unloaded.json()["engine_dropped"], true);
    }

    #[tokio::test]
    async fn the_admin_routes_refuse_a_non_loopback_host_even_with_a_token() {
        let host = TestHost::start(Some("s3cret")).await;
        let answer = host.post_as("attacker.example:8080", "/admin/load", &load(EMBED, None)).await;
        assert_eq!(answer.status, 421, "{}", answer.body);
        assert_eq!(answer.json()["error"]["type"], "host_refused");
    }

    #[tokio::test]
    async fn admin_shutdown_stops_the_server() {
        let mut host = TestHost::start(Some("s3cret")).await;
        let answer = host.post_with("/admin/shutdown", "{}", Some("s3cret")).await;
        assert_eq!(answer.status, 200, "{}", answer.body);
        assert_eq!(answer.json(), json!({"ok": true, "shutting_down": true}));
        tokio::time::timeout(Duration::from_secs(15), &mut host.task)
            .await
            .expect("/admin/shutdown must stop the server")
            .expect("the server task");
    }

    #[tokio::test]
    async fn two_widths_share_one_engine_and_one_handle_each() {
        let host = TestHost::start(None).await;
        let wide = host.post("/admin/load", &load(EMBED, Some(512))).await;
        assert_eq!(wide.status, 200, "{}", wide.body);
        let wide = wide.json();
        assert_eq!(wide["ok"], true);
        assert_eq!(wide["model_id"], EMBED);
        assert_eq!(wide["kind"], "embed");
        assert_eq!(wide["dim"], 512);
        assert_eq!(wide["max_length"], 8192);
        assert_eq!(wide["precision"], "fp32");
        assert_eq!(wide["device"], "cpu");
        assert_eq!(wide["refcount"], 1);
        assert_eq!(wide["engine_refcount"], 1, "{wide}");
        assert_eq!(wide["handle_id"], "view-1");
        let endpoint = wide["endpoint"].as_str().expect("endpoint");
        assert!(endpoint.ends_with("/views/view-1/v1"), "{endpoint}");
        assert!(endpoint.starts_with("http://127.0.0.1:"), "{endpoint}");

        let narrow = host.post("/admin/load", &load(EMBED, Some(256))).await.json();
        assert_eq!(narrow["dim"], 256);
        assert_eq!(narrow["engine_refcount"], 2, "both widths share one session: {narrow}");
        assert_eq!(narrow["refcount"], 1);

        // The 256 view goes: the session stays for the 512 one.
        let first = host
            .post(
                "/admin/unload",
                &format!(r#"{{"handle_id": "{}"}}"#, narrow["handle_id"].as_str().unwrap()),
            )
            .await
            .json();
        assert_eq!(first["ok"], true);
        assert_eq!(first["unloaded"], true);
        assert_eq!(first["engine_dropped"], false, "{first}");

        let last = host
            .post("/admin/unload", &format!(r#"{{"handle_id": "{}"}}"#, wide["handle_id"].as_str().unwrap()))
            .await
            .json();
        assert_eq!(last["unloaded"], true);
        assert_eq!(last["engine_dropped"], true, "the last view releases the session: {last}");
        let health = host.get("/health").await.json();
        assert_eq!(health["views"].as_array().map(Vec::len), Some(0), "{health}");
        assert_eq!(health["loaded"].as_array().map(Vec::len), Some(0), "{health}");
    }

    #[tokio::test]
    async fn a_handle_endpoint_survives_okfgraphs_v1_trimming() {
        let host = TestHost::start(None).await;
        // Handle 1 is the interesting one: the old `v{n}` scheme made its
        // endpoint `.../views/v1/v1`.
        let rerank = host.post("/admin/load", &load(RERANK, None)).await.json();
        let handle = rerank["handle_id"].as_str().expect("handle_id");
        let endpoint = rerank["endpoint"].as_str().expect("endpoint");
        assert_eq!(endpoint, format!("{}/views/{handle}/v1", host.url), "{rerank}");

        let base = okfgraph_rerank_base(endpoint);
        assert_eq!(
            base,
            format!("{}/views/{handle}", host.url),
            "the client's base must name the handle ({endpoint})"
        );

        // The routes `ExternalReranker` builds off that base: `{base}/v1/rerank`,
        // `{base}/tokenize` (external.rs:1265-1267) and the identity probe
        // `{base}/v1/models`.
        let base = path_on(&host, &base);
        let reranked = host.post(&format!("{base}/v1/rerank"), r#"{"query": "q", "documents": ["d"]}"#).await;
        assert_ne!(reranked.status, 404, "{}", reranked.body);
        let counted = host.post(&format!("{base}/tokenize"), r#"{"content": "hi"}"#).await;
        assert_ne!(counted.status, 404, "{}", counted.body);
        let probed = host.get(&format!("{base}/v1/models")).await;
        assert_eq!(probed.status, 200, "{}", probed.body);
        assert_eq!(probed.json()["data"][0]["id"], RERANK);

        // A vision handle: `ExternalVision` posts `{base}/images/embeddings`
        // with the base it normalized from `image_endpoint_url`
        // (external.rs:1599, 1727) — no `/v1` stripping there.
        let vision = host.post("/admin/load", &load(VISION, Some(512))).await.json();
        let vision_handle = vision["handle_id"].as_str().expect("handle_id");
        let vision_base = okfgraph_base(vision["endpoint"].as_str().expect("endpoint"));
        assert_eq!(vision_base, format!("{}/views/{vision_handle}/v1", host.url), "{vision}");
        let images = host
            .post(&format!("{}/images/embeddings", path_on(&host, &vision_base)), r#"{"image": "aGk="}"#)
            .await;
        assert_ne!(images.status, 404, "{}", images.body);

        // And the text lane: `ExternalEmbedder` reads `{base}/v1/models`, posts
        // `{base}/v1/embeddings` and counts at `{base}/tokenize`
        // (`tokenize_url` strips the `/v1`, external.rs:68).
        let text = host.post("/admin/load", &load(EMBED, Some(512))).await.json();
        let text_handle = text["handle_id"].as_str().expect("handle_id");
        let text_base = okfgraph_base(text["endpoint"].as_str().expect("endpoint"));
        assert_eq!(text_base, format!("{}/views/{text_handle}/v1", host.url), "{text}");
        let text_base = path_on(&host, &text_base);
        assert_eq!(host.get(&format!("{text_base}/models")).await.status, 200);
        let embedded = host.post(&format!("{text_base}/embeddings"), r#"{"input": "hi"}"#).await;
        assert_ne!(embedded.status, 404, "{}", embedded.body);
        let counted = host.post(&format!("{}/tokenize", text_base.trim_end_matches("/v1")), "{}").await;
        assert_ne!(counted.status, 404, "{}", counted.body);
    }

    #[tokio::test]
    async fn a_scoped_models_route_publishes_only_its_own_view() {
        let host = TestHost::start(None).await;
        let rerank = host.post("/admin/load", &load(RERANK, None)).await.json();
        let wide = host.post("/admin/load", &load(EMBED, Some(512))).await.json();
        let narrow = host.post("/admin/load", &load(EMBED, Some(256))).await.json();
        assert_eq!(rerank["dim"], 0, "a reranker serves no vectors");
        assert_eq!(wide["engine_refcount"], 1, "the first width opened the session: {wide}");
        assert_eq!(narrow["engine_refcount"], 2, "the second width shares it: {narrow}");

        let handle = wide["handle_id"].as_str().expect("handle");
        let rows = host.get(&format!("/views/{handle}/v1/models")).await;
        assert_eq!(rows.status, 200, "{}", rows.body);
        let rows = rows.json();
        assert_eq!(rows["object"], "list");
        let data = rows["data"].as_array().expect("data[]");
        assert_eq!(data.len(), 1, "only the asked-for view, though three are loaded: {rows}");
        assert_eq!(data[0]["id"], EMBED);
        assert_eq!(data[0]["kind"], "embed");
        assert_eq!(data[0]["engine"], "embroider", "the first row is what okfgraph reads");
        assert_eq!(data[0]["dim"], 512);
        assert_eq!(data[0]["max_length"], 8192);
        assert_eq!(data[0]["space"], wide["space"], "the row is the handle's own space");
        assert!(data[0]["space"].as_str().unwrap_or_default().ends_with(":fp32:512:8192:text_embed:v1"));

        // The alias route answers the same list, and the other width answers
        // its own.
        let alias = host.get(&format!("/views/{handle}/models")).await.json();
        assert_eq!(alias["data"][0]["space"], data[0]["space"]);
        let narrower =
            host.get(&format!("/views/{}/v1/models", narrow["handle_id"].as_str().unwrap())).await.json();
        assert_eq!(narrower["data"].as_array().map(Vec::len), Some(1));
        assert_eq!(narrower["data"][0]["dim"], 256);
        assert_eq!(narrower["data"][0]["space"], narrow["space"]);
        let reranker =
            host.get(&format!("/views/{}/v1/models", rerank["handle_id"].as_str().unwrap())).await.json();
        assert_eq!(reranker["data"][0]["id"], RERANK);
        assert_eq!(reranker["data"][0]["kind"], "rerank");
        assert!(reranker["data"][0].get("dim").is_none(), "a reranker publishes no width: {reranker}");

        // The unscoped list still names the model, and `/health` counts views.
        let all = host.get("/v1/models").await.json();
        let ids: Vec<&str> =
            all["data"].as_array().expect("data[]").iter().filter_map(|row| row["id"].as_str()).collect();
        assert!(ids.contains(&EMBED) && ids.contains(&RERANK), "{all}");
        let health = host.get("/health").await.json();
        let views = health["views"].as_array().expect("views[]");
        assert_eq!(views.len(), 3, "{health}");
        assert_eq!(views[1]["handle_id"], wide["handle_id"]);
        assert_eq!(views[1]["refcount"], 1);
        assert_eq!(views[1]["space"], wide["space"]);
        assert!(health["pins"][EMBED].is_string(), "a pin per served model: {health}");
    }

    /// Each handle is one model, and its scoped list says so.
    ///
    /// okfgraph's `ExternalVision::open` reads `{base}/models` where `base` is
    /// the *vision* handle's endpoint, and takes the first row whose `engine`
    /// is `"embroider"`: it must be `kind == "vision"` with a `text_partner`.
    /// `ExternalEmbedder::open` takes the first such row too and refuses a host
    /// that serves anything but `kind == "embed"` at `embedding_dim`. Neither
    /// client ever looks at a second row, so a vision row listed under a text
    /// handle is invisible to the image lane and noise to the text one.
    #[tokio::test]
    async fn a_scoped_models_route_publishes_exactly_its_own_model() {
        let host = TestHost::start(None).await;
        let text = host.post("/admin/load", &load(EMBED, Some(512))).await.json();
        let image = host.post("/admin/load", &load(VISION, Some(512))).await.json();
        assert_eq!(image["dim"], 512);

        // The text handle names the text model, alone, even though a vision
        // view with the same width and fusion space is loaded.
        let data =
            host.get(&format!("/views/{}/v1/models", text["handle_id"].as_str().unwrap())).await.json();
        let rows = data["data"].as_array().expect("data[]");
        assert_eq!(rows.len(), 1, "a text handle lists one model: {data}");
        assert_eq!(rows[0]["id"], EMBED);
        assert_eq!(rows[0]["kind"], "embed");
        assert_eq!(rows[0]["space"], text["space"]);

        // The vision handle is the one `ExternalVision` is pointed at: its own
        // row first and only, naming the text model whose space its vectors
        // share.
        let vision_data =
            host.get(&format!("/views/{}/v1/models", image["handle_id"].as_str().unwrap())).await.json();
        let vision_rows = vision_data["data"].as_array().expect("data[]");
        assert_eq!(vision_rows.len(), 1, "a vision handle lists one model: {vision_data}");
        assert_eq!(vision_rows[0]["kind"], "vision");
        assert_eq!(vision_rows[0]["id"], VISION);
        assert_eq!(vision_rows[0]["dim"], 512);
        assert_eq!(vision_rows[0]["text_partner"], EMBED, "the image lane names its text model");
        assert_eq!(
            vision_rows[0]["text_partner_space"], rows[0]["space"],
            "the image lane runs on the text prefix: {vision_data}"
        );
    }

    /// The image lane's carry-over, end to end: `/admin/load` pins the vision
    /// slot's partner ceiling, and `GET /v1/models` publishes it as the space
    /// the text lease was loaded with — byte for byte, the text row's `space`.
    #[tokio::test]
    async fn a_vision_load_pins_the_partner_ceiling_it_is_loaded_with() {
        let host = TestHost::start(None).await;
        // The text lease the image vectors will be compared with: 4096, not
        // the registry's own ceiling.
        let text = host
            .post("/admin/load", &format!(r#"{{"model_id": "{EMBED}", "dim": 512, "max_length": 4096}}"#))
            .await
            .json();
        assert!(
            text["space"].as_str().unwrap_or_default().ends_with(":fp32:512:4096:text_embed:v1"),
            "{text}"
        );

        let image = host
            .post(
                "/admin/load",
                &format!(r#"{{"model_id": "{VISION}", "dim": 512, "partner_max_length": 4096}}"#),
            )
            .await
            .json();
        let listed = host.get("/v1/models?kind=vision").await.json();
        let rows = listed["data"].as_array().expect("data[]");
        assert_eq!(rows.len(), 1, "{listed}");
        assert_eq!(
            rows[0]["text_partner_space"], text["space"],
            "the image row must name the space the text lease serves: {listed}"
        );
        // The image identity is the tower's: the partner ceiling names the text
        // space, never the vision one.
        assert_eq!(image["space"], rows[0]["space"]);
        assert!(image["space"].as_str().unwrap_or_default().ends_with(":fp32:512:0:vision:v1"), "{image}");
    }

    /// A vision slot loaded with no partner ceiling, beside a text lease at its
    /// own ceiling: the identity is the one this host published before
    /// `partner_max_length` existed — the partner row's ceiling, unchanged.
    #[tokio::test]
    async fn a_vision_load_without_a_partner_ceiling_is_unchanged() {
        let host = TestHost::start(None).await;
        let text = host.post("/admin/load", &load(EMBED, Some(512))).await.json();
        assert_eq!(text["max_length"], 8192, "the registry's own ceiling: {text}");
        host.post("/admin/load", &load(VISION, Some(512))).await.json();
        let listed = host.get("/v1/models?kind=vision").await.json();
        let row = &listed["data"][0];
        assert_eq!(
            row["text_partner_space"], text["space"],
            "an unpinned vision slot publishes the partner's own space: {listed}"
        );
        assert!(
            row["text_partner_space"].as_str().unwrap_or_default().ends_with(":fp32:512:8192:text_embed:v1"),
            "{listed}"
        );
    }

    /// The auto-alignment: the text lease is pinned and the vision slot names
    /// nothing, so the host aligns the image lane to the lease it already
    /// serves instead of publishing a space the text vectors are not in.
    #[tokio::test]
    async fn a_vision_load_aligns_to_the_text_lease_already_pinned() {
        let host = TestHost::start(None).await;
        let text = host
            .post("/admin/load", &format!(r#"{{"model_id": "{EMBED}", "dim": 512, "max_length": 4096}}"#))
            .await
            .json();
        host.post("/admin/load", &load(VISION, Some(512))).await.json();
        let listed = host.get("/v1/models?kind=vision").await.json();
        assert_eq!(
            listed["data"][0]["text_partner_space"], text["space"],
            "the image lane must follow the text lease it will be compared with: {listed}"
        );

        // A partner ceiling that is not a number is the same 400 as every other
        // width/ceiling field.
        let bad = host
            .post("/admin/load", &format!(r#"{{"model_id": "{VISION}", "partner_max_length": "many"}}"#))
            .await;
        assert_eq!(bad.status, 400, "{}", bad.body);
        assert!(
            bad.json()["error"].as_str().unwrap_or_default().contains("partner_max_length"),
            "{}",
            bad.body
        );
    }

    /// A scoped call is a use: it must reset the view's idle timer, or a slow
    /// client can have its handle swept between two calls it is making.
    #[tokio::test]
    async fn a_scoped_call_touches_its_view() {
        let host = TestHost::start(None).await;
        let loaded = host.post("/admin/load", &load(EMBED, Some(512))).await.json();
        let handle = loaded["handle_id"].as_str().expect("handle_id").to_string();
        let view = host.app.pool.view(&handle).await.expect("the loaded view");
        // No tokenizer file is read: this test is about the idle timer.
        view.engine.stub_tokenizer(|text| vec![1; text.chars().count()]);

        // An hour unused, as `--idle` would see it.
        view.age(3600);
        assert!(view.idle_for() >= Duration::from_secs(3600), "the view looks stale: {:?}", view.idle_for());
        let rows = host.get(&format!("/views/{handle}/v1/models")).await;
        assert_eq!(rows.status, 200, "{}", rows.body);
        // `idle_for` counts whole seconds; allow a clock tick or two between
        // the call and this check on a busy CI runner.
        assert!(
            view.idle_for() < Duration::from_secs(5),
            "a scoped call must touch its view: idle {:?}",
            view.idle_for()
        );

        // `/tokenize` is a scoped call too (it answers from the tokenizer, not
        // the session: see `tokenize_answers_while_the_session_is_busy`).
        view.age(3600);
        let counted = host.post(&format!("/views/{handle}/tokenize"), r#"{"content": "hi"}"#).await;
        assert_ne!(counted.status, 404, "{}", counted.body);
        assert!(
            view.idle_for() < Duration::from_secs(5),
            "a scoped /tokenize must touch its view: idle {:?}",
            view.idle_for()
        );
    }

    /// `/tokenize` answers from the engine's own tokenizer handle, so it must
    /// not wait for the session lock an inference holds — and its answer is
    /// capped at the view's ceiling, because that is how many tokens the view
    /// can actually take.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn tokenize_answers_while_the_session_is_busy() {
        let host = TestHost::start(None).await;
        let loaded = host
            .post("/admin/load", &format!(r#"{{"model_id": "{EMBED}", "dim": 512, "max_length": 4}}"#))
            .await
            .json();
        assert_eq!(loaded["max_length"], 4, "{loaded}");
        let handle = loaded["handle_id"].as_str().expect("handle_id").to_string();
        let view = host.app.pool.view(&handle).await.expect("the loaded view");
        assert_eq!(view.max_length, 4);
        // A tokenizer that answers one id per character: a real one needs the
        // model's `tokenizer.json` on disk.
        view.engine.stub_tokenizer(|text| vec![7; text.chars().count()]);

        // Hold the session lock the way an inference does, on its own thread.
        let engine = Arc::clone(&view.engine);
        let (held_tx, held_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let guard = engine.lock().expect("the session lock");
            held_tx.send(()).expect("signal");
            let _ = release_rx.recv_timeout(Duration::from_secs(60));
            drop(guard);
        });
        held_rx.recv_timeout(Duration::from_secs(30)).expect("the session lock was taken");

        let asked = tokio::time::timeout(
            Duration::from_secs(5),
            host.post(&format!("/views/{handle}/tokenize"), r#"{"content": "hello world"}"#),
        )
        .await;
        release_tx.send(()).expect("release the session");
        holder.join().expect("the lock holder");
        let answer = asked.expect("/tokenize waited for the session lock");
        assert_eq!(answer.status, 200, "{}", answer.body);
        let body = answer.json();
        assert_eq!(body["count"], 4, "the answer is capped at the view's ceiling: {body}");
        assert_eq!(body["tokens"], json!([7, 7, 7, 7]), "{body}");
    }

    #[tokio::test]
    async fn a_width_the_model_cannot_serve_is_a_400() {
        let host = TestHost::start(None).await;
        let narrow = host.post("/admin/load", &load(EMBED, Some(16))).await;
        assert_eq!(narrow.status, 400, "{}", narrow.body);
        assert!(narrow.json()["error"].as_str().unwrap_or_default().contains("32..=768"), "{}", narrow.body);

        let wide = host.post("/admin/load", &load(EMBED, Some(1024))).await;
        assert_eq!(wide.status, 400, "{}", wide.body);
        assert!(wide.json()["error"].as_str().unwrap_or_default().contains("32..=768"), "{}", wide.body);

        // Nothing loaded: a refused width must not leave a handle behind.
        assert_eq!(host.get("/health").await.json()["views"].as_array().map(Vec::len), Some(0));

        // `dimensions` on an ad-hoc request is a width too, refused the same way.
        let ad_hoc = host.post("/v1/embeddings", r#"{"input": "hello", "dimensions": 16}"#).await;
        assert_eq!(ad_hoc.status, 400, "{}", ad_hoc.body);
    }

    #[tokio::test]
    async fn a_scoped_route_refuses_another_kind_a_wrong_width_and_an_unknown_handle() {
        let host = TestHost::start(None).await;
        let rerank = host.post("/admin/load", &load(RERANK, None)).await.json();
        let wide = host.post("/admin/load", &load(EMBED, Some(512))).await.json();
        let vision = host.post("/admin/load", &load(VISION, Some(512))).await.json();

        let wrong_kind = host
            .post(
                &format!("/views/{}/v1/embeddings", rerank["handle_id"].as_str().unwrap()),
                r#"{"input": "hi"}"#,
            )
            .await;
        assert_eq!(wrong_kind.status, 501, "{}", wrong_kind.body);
        assert!(wrong_kind.json()["error"].as_str().unwrap_or_default().contains("rerank"));

        let wrong_width = host
            .post(
                &format!("/views/{}/v1/embeddings", wide["handle_id"].as_str().unwrap()),
                r#"{"input": "hi", "dimensions": 256}"#,
            )
            .await;
        assert_eq!(wrong_width.status, 400, "{}", wrong_width.body);
        assert!(wrong_width.json()["error"].as_str().unwrap_or_default().contains("512-wide"));

        // A vision slot has no text tokenizer, on either wire.
        let tokenize = host
            .post(
                &format!("/views/{}/tokenize", vision["handle_id"].as_str().unwrap()),
                r#"{"content": "hi"}"#,
            )
            .await;
        assert_eq!(tokenize.status, 501, "{}", tokenize.body);

        let unknown = host.post("/views/view-99/v1/embeddings", r#"{"input": "hi"}"#).await;
        assert_eq!(unknown.status, 404, "{}", unknown.body);
        assert_eq!(host.get("/views/view-99/v1/models").await.status, 404);
    }

    /// One handler answers both wires, so the paired routes must stay paired:
    /// a body check that runs before any view is opened answers the same on
    /// `/v1/…` and on `/views/{handle_id}/…`, and a scoped route answers for
    /// the view it names rather than for the ad-hoc default.
    #[tokio::test]
    async fn the_scoped_wire_answers_exactly_like_the_ad_hoc_one() {
        let host = TestHost::start(None).await;
        let rerank = host.post("/admin/load", &load(RERANK, None)).await.json();
        let handle = rerank["handle_id"].as_str().expect("handle_id").to_string();

        for route in ["/v1/embeddings", "/v1/images/embeddings", "/v1/rerank", "/v1/systemone"] {
            let ad_hoc = host.post(route, "{}").await;
            let scoped = host.post(&format!("/views/{handle}{route}"), "{}").await;
            assert_eq!(ad_hoc.status, scoped.status, "{route}: {} / scoped: {}", ad_hoc.body, scoped.body);
            assert_eq!(ad_hoc.status, 400, "{route} with no fields: {}", ad_hoc.body);
            assert_eq!(ad_hoc.json()["error"], scoped.json()["error"], "{route}");
        }

        // The scoped route resolves its own view: a reranker is not a decider,
        // so it is a 501 — and the ad-hoc wire, which has no handle, does not
        // get that far.
        let scoped = host
            .post(
                &format!("/views/{handle}/v1/systemone"),
                r#"{"state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}}"#,
            )
            .await;
        assert_eq!(scoped.status, 501, "{}", scoped.body);
        assert!(scoped.json()["error"].as_str().unwrap_or_default().contains("rerank"), "{}", scoped.body);
        let health = host.get("/health").await.json();
        assert_eq!(health["views"].as_array().map(Vec::len), Some(1), "nothing else was opened: {health}");
    }

    #[tokio::test]
    async fn an_ad_hoc_request_reuses_a_matching_view_or_opens_an_unpinned_one() {
        let host = TestHost::start(None).await;
        let pinned = host.post("/admin/load", &load(EMBED, Some(512))).await.json();
        // No `dimensions` and no `--dim`: the request lands on the host default
        // width (the model's native one), which is not the pinned view.
        let nothing_named =
            host.post("/v1/embeddings", r#"{"input": "hi", "model": "google/embeddinggemma-2"}"#).await;
        // The stub session cannot embed, so the answer is the 500 from the
        // session kind — what matters is that a view was created for it, not
        // that a second engine was opened.
        assert_eq!(nothing_named.status, 500, "{}", nothing_named.body);
        let health = host.get("/health").await.json();
        let views = health["views"].as_array().expect("views[]");
        assert_eq!(views.len(), 2, "the pinned 512 view and the ad-hoc native one: {health}");
        assert_eq!(views[1]["dim"], 768, "an ad-hoc view is not pinned: {health}");
        assert_eq!(views[1]["refcount"], 0);
        assert_eq!(views[0]["handle_id"], pinned["handle_id"]);
    }

    /// A bracketed IPv6 literal is loopback only when the bracket closes the
    /// name: `[::1]evil.com` is another host's name with an IPv6 address glued
    /// to the front, which is exactly the shape a DNS-rebinding page wants.
    #[test]
    fn a_bracketed_ipv6_name_must_end_at_the_bracket() {
        for name in ["[::1]", "[::1]:8080", "[::1]:1", "[0:0:0:0:0:0:0:1]", "[::1]:65535"] {
            assert!(is_loopback_host(name), "{name} names this machine");
        }
        for name in [
            "[::1]evil.com",
            "[::1].evil.com:80",
            "[::1]:8080evil",
            "[::1]:evil",
            "[::1]:",
            "[::1]:8080/",
            "[2606:4700::1]",
            "[::2]",
            "[::1",
        ] {
            assert!(!is_loopback_host(name), "{name} must not pass as loopback");
        }
        // The plain names keep working.
        for name in ["localhost", "LOCALHOST.", "127.0.0.1", "127.0.0.1:8099", "127.9.9.9:1"] {
            assert!(is_loopback_host(name), "{name} names this machine");
        }
        assert!(!is_loopback_host("attacker.example:8080"));
        assert!(!is_loopback_host(""));
    }

    /// RFC 7235 makes the auth scheme case-insensitive, and clients spell it
    /// every way.
    #[tokio::test]
    async fn the_bearer_scheme_is_matched_case_insensitively() {
        let host = TestHost::start(Some("s3cret")).await;
        let body = load(EMBED, None);
        for scheme in ["Bearer", "bearer", "BEARER", "bEaReR"] {
            let header = format!("{scheme} s3cret");
            let answer = host.post_with_authorization("/admin/unload", &body, &header).await;
            assert_eq!(answer.status, 200, "{header}: {}", answer.body);
        }
        for header in ["Basic s3cret", "Bearer s3cre", "Bearer ", "s3cret", "Token s3cret"] {
            let answer = host.post_with_authorization("/admin/unload", &body, header).await;
            assert_eq!(answer.status, 401, "{header} must not open the admin routes: {}", answer.body);
            assert_eq!(answer.json()["error"]["type"], "auth_required", "{header}");
        }
    }

    #[test]
    fn a_secret_is_compared_without_stopping_at_the_first_byte() {
        assert!(constant_time_eq(b"secret", b"secret"));
        assert!(!constant_time_eq(b"secret", b"secreT"));
        assert!(!constant_time_eq(b"secret", b"secret2"));
        assert!(!constant_time_eq(b"", b"secret"));
        assert!(constant_time_eq(b"", b""));
    }
}
