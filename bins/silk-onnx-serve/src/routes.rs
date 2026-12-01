//! The routes: embroider's model wire and bobine's converter wire.
//!
//! `GET /health`, `GET /v1/models`, `POST /v1/embeddings`,
//! `POST /v1/images/embeddings`, `POST /v1/rerank`, `POST /v1/systemone`,
//! `POST /tokenize` answer in embroider's Python-host shapes; `POST /v1/convert`
//! answers bobine's NDJSON. okfgraph's `docs/external-api.md` is the contract
//! for the first group, and lane B attaches to it.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::convert::ConverterPool;
use crate::identity::{self, Facts, Host};
use crate::models::{Need, Pool, PoolError, Session};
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

/// The router, ready for `axum::serve`.
/// Whether a `Host` header names this machine's loopback (`localhost`,
/// `127.x.x.x`, `[::1]`, with or without a port).
pub fn is_loopback_host(host: &str) -> bool {
    let host = host.trim();
    let name = if let Some(rest) = host.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        host.rsplit_once(':').map(|(name, _)| name).unwrap_or(host)
    };
    let name = name.trim_end_matches('.').to_ascii_lowercase();
    name == "localhost" || name.parse::<std::net::IpAddr>().map(|ip| ip.is_loopback()).unwrap_or(false)
}

/// Refuse a request whose `Host` is not loopback with 421, as okfgraph's
/// `okf serve` does. The process has no token, and `/v1/convert` reads and
/// writes paths it is given, so a web page that rebinds its own name to
/// 127.0.0.1 must not reach it.
pub async fn loopback_host_only(request: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let host = request.headers().get(header::HOST).and_then(|h| h.to_str().ok()).unwrap_or("");
    if !is_loopback_host(host) {
        return (
            StatusCode::MISDIRECTED_REQUEST,
            Json(json!({"error": {"message": format!("Host {host:?} is not a loopback name"), "type": "host_refused"}})),
        )
            .into_response();
    }
    next.run(request).await
}

/// Why a bind outside loopback is dangerous, or `None` for a loopback bind.
///
/// This wire has no authentication and `/v1/convert` reads the file it is given
/// and writes into the directory it is given: anything that can reach the port
/// can convert (and so read) any path this user can. A loopback bind is the
/// default; an address chosen on purpose is served as asked, with this warning
/// on stderr at startup and in `/health`.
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
        .route("/admin/load", post(admin_load))
        .route("/admin/unload", post(admin_unload))
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .fallback(not_found)
        .with_state(app)
}

async fn not_found(uri: axum::http::Uri) -> ApiError {
    ApiError::NotFound(format!("no route {}", uri.path()))
}

/// The registry row for *model_id*, refused when this route cannot serve its
/// kind — the check Python's hosts make after opening, made before opening.
fn check_kind(model_id: &str, need: Need) -> Result<identity::RegistryRow, ApiError> {
    let row = identity::registry_row(model_id).ok_or_else(|| {
        ApiError::BadRequest(format!(
            "'{model_id}' is not in embroider's registry; a host serves registry ids only"
        ))
    })?;
    if !need.accepts(&row.kind) {
        return Err(ApiError::Unsupported(format!(
            "'{model_id}' is a {} model; this route serves {} models",
            row.kind,
            need.describe()
        )));
    }
    Ok(row)
}

// ---------------------------------------------------------------------------
// health and identity
// ---------------------------------------------------------------------------

async fn health(State(app): State<Arc<App>>) -> Json<Value> {
    let loaded = app.pool.ids().await;
    let mut rows = Vec::new();
    for id in &loaded {
        if let Some(model) = app.pool.get(id).await {
            // `facts()` is a field read: a model in the middle of a run (its
            // session lock held) still answers here at once.
            rows.push((id.clone(), model.row.clone(), model.facts()));
        }
    }
    let pins = space_pins(rows, app.host.clone()).await;
    // `report()` takes the pool's map lock (briefly) and `describe()` probes
    // the device: neither belongs on an async thread, and `try_lock` inside
    // means a converter mid-conversion answers `busy: true` instead of holding
    // this request for minutes.
    let converters = Arc::clone(&app.converters);
    let warm_converters = blocking(move || Ok(converters.report())).await.unwrap_or_default();
    let cuda = app.runtime.get("cuda_usable").and_then(Value::as_bool).unwrap_or(false);
    let providers = if cuda { json!(["cuda", "cpu"]) } else { json!(["cpu"]) };
    Json(json!({
        "ok": true,
        "status": "ok",
        "engine": "embroider",
        "engine_version": identity::ENGINE_VERSION,
        // `ort` 2.0-rc exposes no version string through its public API; the
        // dylib this process would load is the honest answer instead.
        "ort_version": Value::Null,
        "ort_dylib": app.runtime.get("ort_dylib").cloned().unwrap_or(Value::Null),
        "ort_dylib_exists": app.runtime.get("ort_dylib_exists").cloned().unwrap_or(Value::Null),
        "providers": providers,
        "device": match app.host.device {
            embroider::DeviceReq::Cpu => "cpu",
            embroider::DeviceReq::Cuda => "cuda",
            embroider::DeviceReq::Auto => "auto",
        },
        "loaded": loaded,
        "pins": pins,
        "warm_converters": warm_converters,
        "exposed": !app.bound.ip().is_loopback(),
        "warning": exposure_warning(&app.bound),
        "runtime": app.runtime,
    }))
}

/// `space` per loaded model, the pins okfgraph reads. `describe()` stats the hub
/// cache, so it runs on a blocking thread like every other filesystem read.
async fn space_pins(rows: Vec<(String, identity::RegistryRow, Facts)>, host: Host) -> Map<String, Value> {
    if rows.is_empty() {
        return Map::new();
    }
    blocking(move || {
        let pins = rows
            .iter()
            .map(|(id, row, facts)| (id.clone(), identity::describe(id, row, &host, *facts)["space"].clone()))
            .collect::<Map<String, Value>>();
        Ok(pins)
    })
    .await
    .unwrap_or_default()
}

#[derive(Debug, Deserialize)]
struct ModelsQuery {
    kind: Option<String>,
    model: Option<String>,
}

async fn models_list(
    State(app): State<Arc<App>>,
    Query(query): Query<ModelsQuery>,
) -> Result<Json<Value>, ApiError> {
    let mut ids = app.declared.clone();
    for id in app.pool.ids().await {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    let mut rows: Vec<(String, identity::RegistryRow, Option<Facts>)> = Vec::new();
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
        // A loaded model's facts are stored (`facts()` takes no lock); an
        // unloaded one's are computed with the cache and device reads below.
        let facts = app.pool.get(&id).await.map(|model| model.facts());
        rows.push((id, row, facts));
    }
    // `describe()` stats the hub cache and probes the device: both block, so
    // they run off the async threads like every other filesystem read.
    let host = app.host.clone();
    let data = blocking(move || {
        Ok(rows
            .iter()
            .map(|(id, row, facts)| {
                let facts = facts.unwrap_or_else(|| host.facts(row));
                identity::describe(id, row, &host, facts)
            })
            .collect::<Vec<Value>>())
    })
    .await?;
    Ok(Json(json!({"object": "list", "data": data})))
}

// ---------------------------------------------------------------------------
// embeddings
// ---------------------------------------------------------------------------

async fn embeddings(
    State(app): State<Arc<App>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let body = body_value(body)?;
    let texts = texts_of(body.get("input"))?;
    let task = task_of(&body);
    let model_id = resolve_model(&app, &body, Need::Text).await?;
    let row = check_kind(&model_id, Need::Text)?;
    // `Host::facts` probes the device (once) and the cache: it belongs on a
    // blocking thread, not on an async one.
    let host = app.host.clone();
    let served_dim = blocking(move || Ok(host.facts(&row).dim)).await?;
    if let Some(dimensions) = body.get("dimensions").and_then(Value::as_u64) {
        if dimensions != 0 && dimensions as usize != served_dim {
            return Err(ApiError::BadRequest(format!(
                "dimensions={dimensions}: this host serves {served_dim}-wide vectors \
                 (open it with --dim {dimensions})"
            )));
        }
    }
    let model = app.pool.ensure(&model_id, Need::Text).await?;
    let model_id = model_id.clone();
    let vectors = blocking(move || {
        let mut guard = model.lock().map_err(ApiError::Internal)?;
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
    Ok(Json(embedding_list(&model_id, &vectors.0, vectors.1)))
}

async fn image_embeddings(
    State(app): State<Arc<App>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let body = body_value(body)?;
    let images = images_of(body.get("image").or_else(|| body.get("input")))?;
    let model_id = resolve_model(&app, &body, Need::Image).await?;
    check_kind(&model_id, Need::Image)?;
    let model = app.pool.ensure(&model_id, Need::Image).await?;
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
    let vectors = blocking(move || {
        let mut guard = model.lock().map_err(ApiError::Internal)?;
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

// ---------------------------------------------------------------------------
// rerank
// ---------------------------------------------------------------------------

async fn rerank(
    State(app): State<Arc<App>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let body = body_value(body)?;
    let query = body.get("query").and_then(Value::as_str).unwrap_or("").to_string();
    let documents = documents_of(body.get("documents").or_else(|| body.get("texts")))?;
    let top_n = body.get("top_n").and_then(Value::as_u64).filter(|n| *n > 0).map(|n| n as usize);
    let model_id = resolve_model(&app, &body, Need::Rerank).await?;
    check_kind(&model_id, Need::Rerank)?;
    let model = app.pool.ensure(&model_id, Need::Rerank).await?;
    let scores = blocking(move || {
        let mut guard = model.lock().map_err(ApiError::Internal)?;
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
    let mut results: Vec<Value> = scores
        .0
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
    let used = scores.1;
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

async fn systemone_answer(
    State(app): State<Arc<App>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let body = body_value(body)?;
    let (state, specs) = systemone::validate(
        body.get("state").unwrap_or(&Value::Null),
        body.get("questions").unwrap_or(&Value::Null),
    )
    .map_err(ApiError::BadRequest)?;
    let model_id = resolve_model(&app, &body, Need::SystemOne).await?;
    check_kind(&model_id, Need::SystemOne)?;
    let model = app.pool.ensure(&model_id, Need::SystemOne).await?;
    let answer = blocking(move || {
        let mut guard = model.lock().map_err(ApiError::Internal)?;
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
    Ok(Json(json!({
        "answers": answer.0,
        "usage": {"input_tokens": answer.1, "output_tokens": 0},
        "model": model_id,
    })))
}

// ---------------------------------------------------------------------------
// tokenize
// ---------------------------------------------------------------------------

async fn tokenize(
    State(app): State<Arc<App>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let body = body_value(body)?;
    let content = body.get("content").and_then(Value::as_str).unwrap_or("").to_string();
    let model_id = resolve_model(&app, &body, Need::AnyText).await?;
    check_kind(&model_id, Need::AnyText)?;
    let model = app.pool.ensure(&model_id, Need::AnyText).await?;
    let host = app.host.clone();
    let (count, ids) = blocking(move || {
        let mut guard = model.lock().map_err(ApiError::Internal)?;
        let count = match &mut *guard {
            Session::Embed(model) => model.count_tokens(&content),
            Session::Rerank(model) => model.count_tokens(&content),
            Session::Decide(model) => model.count_tokens(&content),
            Session::Laya(model) => model.count_tokens(&content),
            Session::Decider2B(model) => model.count_tokens(&content),
            _ => return Err(ApiError::Unsupported("this model has no text tokenizer".to_string())),
        }
        .map_err(|err| ApiError::Internal(format!("{err:#}")))?;
        drop(guard);
        let ids = model.tokenize(&content, &host);
        Ok((count, ids))
    })
    .await?;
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

async fn admin_load(
    State(app): State<Arc<App>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let body = body_value(body)?;
    let model_id = body
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::BadRequest("missing field 'model'".to_string()))?
        .to_string();
    let model = app.pool.ensure(&model_id, Need::Any).await?;
    let host = app.host.clone();
    let loaded =
        blocking(move || Ok(identity::describe(&model_id, &model.row, &host, model.facts()))).await?;
    Ok(Json(json!({"loaded": loaded})))
}

async fn admin_unload(
    State(app): State<Arc<App>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let body = body_value(body)?;
    let model_id = body
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::BadRequest("missing field 'model'".to_string()))?;
    let unloaded = app.pool.unload(model_id).await;
    Ok(Json(json!({"unloaded": unloaded, "model": model_id})))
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

/// The model a request names, or the host's default for this route.
async fn resolve_model(app: &App, body: &Value, need: Need) -> Result<String, ApiError> {
    if let Some(model_id) = body.get("model").and_then(Value::as_str).filter(|id| !id.is_empty()) {
        return Ok(model_id.to_string());
    }
    app.pool.default_for(need, &app.declared).await.ok_or_else(|| {
        ApiError::BadRequest(format!(
            "no model named and this host declares none for {}; pass \"model\" or start it \
                 with --model <id>",
            need.describe()
        ))
    })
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
    use std::sync::mpsc::channel;
    use std::time::{Duration, Instant};

    /// How long a test thread pretends a conversion is running.
    const HELD: Duration = Duration::from_millis(1500);

    fn test_app() -> Arc<App> {
        let host = Host {
            device: embroider::DeviceReq::Cpu,
            precision: embroider::Precision::Auto,
            cache_dir: None,
            revision: None,
            dim: 0,
            max_length: None,
        };
        Arc::new(App {
            pool: Arc::new(Pool::new(host.clone())),
            converters: Arc::new(ConverterPool::new(Some(std::env::temp_dir()), Duration::from_secs(600))),
            declared: Vec::new(),
            host,
            runtime: json!({}),
            bound: SocketAddr::from(([127, 0, 0, 1], 8099)),
        })
    }

    #[tokio::test]
    async fn health_answers_at_once_while_a_converter_is_busy() {
        let app = test_app();
        let entry = app.converters.acquire(&json!({"routing_mode": "never"})).expect("acquire");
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
}
