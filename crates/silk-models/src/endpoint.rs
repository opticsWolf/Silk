// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Remote and local endpoints as config, not as live objects
//! (SILK_RUST_PLAN §5.1 `endpoint`, §10.5, Python `model_endpoint.py`).
//!
//! An endpoint is where a model listens and what it calls its key. Nothing
//! here is probed until a model node asks, which is Python's docstring and
//! the reason a graph full of unwired endpoints costs nothing.
//!
//! **One wire format reaches everything that speaks it.** OpenRouter,
//! LM Studio, a llama.cpp or vLLM server, Ollama and litellm's proxy all
//! speak the OpenAI chat API, so one HTTP client reaches all of them and a
//! per-provider SDK would only wrap what `OpenAiCompat` already does. A
//! provider that does *not* speak it (Anthropic, Gemini) gets its own
//! client, and nothing else changes.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value as J;

use silk_core::secrets::{missing_credential, SecretResolver};

/// How long to wait on a model listing before calling the endpoint down.
/// Generous for a cold local server, short enough that a wrong URL is a
/// mistake you find out about rather than a node that sits there.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(20);

/// OpenCode routes and caches by conversation, and Go refuses a chat
/// request without this header ("MissingSessionID").
pub const OPENCODE_SESSION_HEADER: &str = "x-opencode-session";

/// urllib's default User-Agent is banned outright by Cloudflare-fronted
/// gateways (OpenCode Zen answers 403 "error code: 1010"), which reads
/// exactly like a refused key. One name for the whole layer.
pub fn user_agent() -> String {
    format!("silk/{}", env!("CARGO_PKG_VERSION"))
}

/// Which wire format an endpoint speaks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Api {
    /// `POST {base}/chat/completions`, SSE.
    #[default]
    OpenAi,
    /// `POST {base}/messages`, native SSE events.
    Anthropic,
    /// `POST {base}/models/{model}:streamGenerateContent`.
    Gemini,
    /// `POST {root}/api/chat`, NDJSON.
    Ollama,
}

/// One preset: where it listens, and what it calls its key.
///
/// A preset is a *default*, never a constraint — every field stays
/// editable, because the useful endpoint is often someone's own proxy on a
/// port nobody can guess.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Provider {
    pub key: &'static str,
    pub label: &'static str,
    pub base_url: &'static str,
    pub credential: &'static str,
    pub note: &'static str,
    /// The header the gateway reads a conversation id from, if it wants one.
    pub session_header: &'static str,
    pub api: Api,
}

const fn provider(
    key: &'static str,
    label: &'static str,
    base_url: &'static str,
    credential: &'static str,
    note: &'static str,
    session_header: &'static str,
    api: Api,
) -> Provider {
    Provider { key, label, base_url, credential, note, session_header, api }
}

/// The presets, local first: a local server is the case with no bill and no
/// key, so it should be the one reachable without reading anything.
pub const PROVIDERS: [Provider; 11] = [
    provider(
        "custom",
        "Custom (any OpenAI-compatible URL)",
        "",
        "",
        "Anything that serves /v1/chat/completions -- a hosted gateway, a colleague's box, your own proxy.",
        "",
        Api::OpenAi,
    ),
    provider(
        "lmstudio",
        "LM Studio",
        "http://localhost:1234/v1",
        "",
        "LM Studio's local server, default port 1234.",
        "",
        Api::OpenAi,
    ),
    provider(
        "llamacpp",
        "llama.cpp server",
        "http://localhost:8080/v1",
        "",
        "A llama-server you started yourself, rather than the one the GGUF Loader spawns.",
        "",
        Api::OpenAi,
    ),
    provider(
        "ollama",
        "Ollama",
        "http://localhost:11434/v1",
        "",
        "Ollama's OpenAI-compatible endpoint. The native /api/chat client is used when the api says so.",
        "",
        Api::OpenAi,
    ),
    provider(
        "vllm",
        "vLLM",
        "http://localhost:8000/v1",
        "",
        "A vLLM server, including one serving a fine-tune, which is an ordinary model once it is served.",
        "",
        Api::OpenAi,
    ),
    provider(
        "litellm",
        "LiteLLM proxy",
        "http://localhost:4000/v1",
        "LITELLM_API_KEY",
        "The proxy, not the library: it fronts providers that do not speak the OpenAI API, and speaks it to us.",
        "",
        Api::OpenAi,
    ),
    provider(
        "openrouter",
        "OpenRouter",
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        "Hosted, many models, one key. Requests cost money, so the model name is worth reading twice.",
        "",
        Api::OpenAi,
    ),
    provider(
        "opencode",
        "OpenCode Zen",
        "https://opencode.ai/zen/v1",
        "OPENCODE_API_KEY",
        "OpenCode's pay-as-you-go gateway.",
        OPENCODE_SESSION_HEADER,
        Api::OpenAi,
    ),
    provider(
        "opencode-go",
        "OpenCode Go",
        "https://opencode.ai/zen/go/v1",
        "OPENCODE_API_KEY",
        "OpenCode's subscription plan.",
        OPENCODE_SESSION_HEADER,
        Api::OpenAi,
    ),
    provider(
        "anthropic",
        "Anthropic",
        "https://api.anthropic.com/v1",
        "ANTHROPIC_API_KEY",
        "The Messages API: native SSE events, tool use, prompt caching.",
        "",
        Api::Anthropic,
    ),
    provider(
        "gemini",
        "Google Gemini",
        "https://generativelanguage.googleapis.com/v1beta",
        "GEMINI_API_KEY",
        "streamGenerateContent, keyed by the x-goog-api-key header.",
        "",
        Api::Gemini,
    ),
];

/// The preset by key; `custom` for anything unknown.
///
/// Unknown is not an error: a graph saved against a later Silk may name a
/// preset this version has never heard of, and the URL in the graph is what
/// actually matters.
pub fn provider_for(key: &str) -> &'static Provider {
    let key = key.trim().to_ascii_lowercase();
    PROVIDERS
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| PROVIDERS.iter().find(|p| p.key == "custom").expect("custom is a preset"))
}

/// Every preset key, in display order.
pub fn provider_keys() -> Vec<&'static str> {
    PROVIDERS.iter().map(|p| p.key).collect()
}

/// The `endpoint` wire value (port type `endpoint`, colour 81).
///
/// Config only: nothing is probed until a model node asks. The credential
/// travels by name (D22) — resolved at connect time, never carried as a
/// value.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EndpointSpec {
    pub provider: String,
    pub base_url: String,
    #[serde(default)]
    pub credential: String,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    #[serde(default)]
    pub api: Api,
    /// The header a gateway reads a conversation id from, if it wants one.
    #[serde(default)]
    pub session_header: String,
}

impl Default for EndpointSpec {
    fn default() -> Self {
        EndpointSpec {
            provider: "custom".into(),
            base_url: String::new(),
            credential: String::new(),
            headers: BTreeMap::new(),
            api: Api::OpenAi,
            session_header: String::new(),
        }
    }
}

impl EndpointSpec {
    /// An OpenAI-compatible endpoint, normalised.
    pub fn openai(base_url: impl Into<String>) -> Self {
        EndpointSpec { base_url: normalise_base_url(&base_url.into()), ..Default::default() }
    }

    /// A preset, filled in.
    pub fn preset(key: &str) -> Self {
        let p = provider_for(key);
        EndpointSpec {
            provider: p.key.to_string(),
            base_url: p.base_url.to_string(),
            credential: p.credential.to_string(),
            headers: BTreeMap::new(),
            api: p.api,
            session_header: p.session_header.to_string(),
        }
    }

    /// Whether the wire value is usable (a base URL is the one field a
    /// request cannot live without).
    pub fn is_configured(&self) -> bool {
        !self.base_url.trim().is_empty()
    }

    /// The provider preset this endpoint names.
    pub fn provider(&self) -> &'static Provider {
        provider_for(&self.provider)
    }

    /// The request headers: the user agent, the key when the name resolved,
    /// and the endpoint's own extras.
    pub fn headers(&self, secrets: &dyn SecretResolver) -> Result<BTreeMap<String, String>, String> {
        let mut headers = self.headers.clone();
        headers.entry("User-Agent".into()).or_insert_with(user_agent);
        if !self.credential.trim().is_empty() {
            let value =
                secrets.resolve(&self.credential).ok_or_else(|| missing_credential(&self.credential))?;
            match self.api {
                Api::Anthropic => {
                    headers.insert("x-api-key".into(), value.clone());
                    headers.insert("anthropic-version".into(), "2023-06-01".into());
                }
                Api::Gemini => {
                    // Gemini takes its key as the `x-goog-api-key` header,
                    // which the client adds; never in the URL.
                }
                _ => {
                    headers.insert("Authorization".into(), format!("Bearer {value}"));
                }
            }
        }
        Ok(headers)
    }

    /// The base URL without a trailing slash.
    pub fn url(&self) -> String {
        normalise_base_url(&self.base_url)
    }

    /// The provider key as a string, for cache keys and labels.
    pub fn api_provider(&self) -> &str {
        provider_for(&self.provider).key
    }

    /// The server root: the OpenAI base without its `/v1`, for the routes
    /// llama.cpp serves at the root (`/tokenize`, `/health`, `/props`).
    pub fn root_url(&self) -> String {
        root_url(&self.url())
    }

    /// The session header, by preset or by host when a Custom URL was
    /// pasted from OpenCode.
    pub fn session_header(&self) -> String {
        let preset = provider_for(&self.provider);
        if !preset.session_header.is_empty() {
            return preset.session_header.to_string();
        }
        if !self.session_header.is_empty() {
            return self.session_header.clone();
        }
        if self.url().contains("://opencode.ai/") {
            return OPENCODE_SESSION_HEADER.to_string();
        }
        String::new()
    }
}

/// The base URL as a client wants it: no trailing slash.
///
/// A bare host gains `/v1`, because every server here mounts the OpenAI API
/// there and `http://localhost:1234` is what a person copies out of a UI. A
/// URL that already has a path is left exactly alone — guessing at someone's
/// reverse proxy is how you get a 404 that reads like an outage.
pub fn normalise_base_url(url: &str) -> String {
    let text = url.trim().trim_end_matches('/');
    if text.is_empty() {
        return String::new();
    }
    let text = if text.contains("://") { text.to_string() } else { format!("http://{text}") };
    let tail = text.split_once("://").map(|(_, rest)| rest).unwrap_or("");
    if tail.contains('/') {
        text
    } else {
        format!("{text}/v1")
    }
}

/// The server root behind an OpenAI base: `.../v1` loses its `v1`.
pub fn root_url(base_url: &str) -> String {
    let text = base_url.trim_end_matches('/');
    match text.rsplit_once('/') {
        Some((head, "v1")) => head.to_string(),
        _ => text.to_string(),
    }
}

static HTTP: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();

/// The process-wide HTTP client: one connection pool, HTTP/2 where the
/// server offers it, one user agent.
pub fn http_client() -> reqwest::Client {
    HTTP.get_or_init(|| {
        reqwest::Client::builder()
            .user_agent(user_agent())
            .connect_timeout(Duration::from_secs(10))
            .pool_idle_timeout(Duration::from_secs(90))
            .build()
            .unwrap_or_default()
    })
    .clone()
}

/// A client pool: one `reqwest::Client` per endpoint, kept for the life of
/// the process (SILK_RUST_PLAN §4.2 `ClientPool`).
#[derive(Clone, Default)]
pub struct ClientPool {
    inner: Arc<tokio::sync::Mutex<BTreeMap<String, reqwest::Client>>>,
}

impl ClientPool {
    pub fn new() -> Self {
        ClientPool::default()
    }

    /// The client for an endpoint. Today they differ only in keep-alive
    /// tuning; the point is that a caller cannot accidentally build a new
    /// pool per request.
    pub async fn client(&self, spec: &EndpointSpec) -> reqwest::Client {
        let key = spec.url();
        let mut map = self.inner.lock().await;
        map.entry(key).or_insert_with(http_client).clone()
    }
}

/// Everything `/models` said, keyed by id.
///
/// The same one request that answers "which models" also answers, on a
/// gateway that bothers to say, what each costs, how large its context is
/// and whether it takes a `tools` field. Asking once and keeping the whole
/// entry means the node never makes a second request to learn something the
/// first one already carried.
pub async fn list_model_specs(
    http: &reqwest::Client,
    base_url: &str,
    headers: &BTreeMap<String, String>,
    timeout: Duration,
) -> Result<BTreeMap<String, J>, String> {
    let url = format!("{}/models", normalise_base_url(base_url));
    let mut request = http.get(&url).timeout(timeout);
    for (name, value) in headers {
        request = request.header(name, value);
    }
    let response = request.send().await.map_err(|e| {
        format!(
            "could not reach {url}: {e}. Is the server running, and is the URL its OpenAI base \
(usually ending in /v1)?"
        )
    })?;
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    if !status.is_success() {
        let detail = crate::errors::detail_of(&body);
        let detail = if detail.is_empty() { String::new() } else { format!(": {detail}") };
        if status.as_u16() == 403 && detail.contains("error code: 1010") {
            return Err(format!(
                "{url} blocked this client before checking any key (Cloudflare error 1010: the \
User-Agent was refused)."
            ));
        }
        if matches!(status.as_u16(), 401 | 403) {
            return Err(format!(
                "{url} refused the credentials ({}). The key is resolved from the credential \
*name* in this node{detail}.",
                status.as_u16()
            ));
        }
        return Err(format!("{url} answered {}{detail}", status.as_u16()));
    }
    let payload: J = serde_json::from_str(&body).map_err(|e| {
        format!("{url} did not answer with JSON -- this is usually a URL that points at a web page rather than at an API ({e}).")
    })?;
    let rows = payload.get("data").cloned().unwrap_or(payload);
    let Some(rows) = rows.as_array() else { return Ok(BTreeMap::new()) };
    let mut found = BTreeMap::new();
    for row in rows {
        let name = match row {
            J::Object(o) => o.get("id").and_then(|id| id.as_str()).unwrap_or("").to_string(),
            J::String(s) => s.clone(),
            _ => String::new(),
        };
        if !name.is_empty() {
            found.insert(name, row.clone());
        }
    }
    Ok(found)
}

/// A model handle built by asking a remote endpoint (§10.5, Python's
/// `connect`), reduced to what this crate needs: the model name, the
/// context window, whether it takes tools and what it costs.
#[derive(Clone, Debug, PartialEq)]
pub struct ConnectedEndpoint {
    pub spec: EndpointSpec,
    pub model: String,
    pub models: Vec<String>,
    pub context_length: Option<u64>,
    pub supports_tools: Option<bool>,
    pub pricing: Option<crate::pricing::Pricing>,
    pub status: String,
}

/// Ask an endpoint what it serves, then say what a run against `model`
/// would be. Nothing raises for an unreachable endpoint: it is an ordinary
/// state of the world, and a node that throws on it takes the graph
/// evaluation with it.
pub async fn connect(
    http: &reqwest::Client,
    spec: &EndpointSpec,
    model: &str,
    secrets: &dyn SecretResolver,
    timeout: Duration,
) -> Result<ConnectedEndpoint, String> {
    let url = spec.url();
    if url.is_empty() {
        return Err("No URL. Pick a preset, or type the endpoint's base URL.".into());
    }
    let headers = spec.headers(secrets)?;
    let specs = list_model_specs(http, &url, &headers, timeout).await?;
    let models: Vec<String> = specs.keys().cloned().collect();

    let mut chosen = model.trim().to_string();
    if chosen.is_empty() {
        match models.len() {
            0 => {
                return Err("No model set, and this endpoint lists none -- type the model name the \
provider documents."
                    .into())
            }
            1 => chosen = models[0].clone(),
            _ => {
                let preview = models.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
                let more =
                    if models.len() > 5 { format!(" (+{} more)", models.len() - 5) } else { String::new() };
                return Err(format!("Pick a model. This endpoint serves: {preview}{more}"));
            }
        }
    }
    let entry = specs.get(&chosen).cloned().unwrap_or(J::Null);
    let pricing = crate::pricing::price_from_spec(&entry, provider_for(&spec.provider).key);
    let context_length =
        entry.get("context_length").or_else(|| entry.get("context_window")).and_then(|v| v.as_u64());
    let supports_tools = entry
        .get("supported_parameters")
        .and_then(|v| v.as_array())
        .map(|params| params.iter().any(|p| p.as_str() == Some("tools")));

    let mut parts = vec![format!("Connected: {chosen} @ {url}")];
    if !spec.credential.is_empty() {
        parts.push(format!("key '{}' ok", spec.credential));
    }
    if !models.is_empty() {
        parts.push(format!("{} model(s) advertised", models.len()));
    }
    parts.push(match context_length {
        Some(n) => format!("context {n}"),
        None => "context unknown (compaction has no denominator)".into(),
    });
    if supports_tools == Some(true) {
        parts.push("native tools".into());
    }
    parts.push(match &pricing {
        Some(p) => p.describe(),
        None => "price not quoted".into(),
    });

    Ok(ConnectedEndpoint {
        spec: spec.clone(),
        model: chosen,
        models,
        context_length,
        supports_tools,
        pricing,
        status: parts.join("  ·  "),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use silk_core::secrets::Secrets;

    #[test]
    fn a_bare_host_gains_its_v1() {
        assert_eq!(normalise_base_url("http://localhost:1234"), "http://localhost:1234/v1");
        assert_eq!(normalise_base_url("localhost:1234"), "http://localhost:1234/v1");
        assert_eq!(normalise_base_url("localhost:1234/"), "http://localhost:1234/v1");
    }

    #[test]
    fn a_url_with_a_path_is_left_alone() {
        assert_eq!(normalise_base_url("https://openrouter.ai/api/v1/"), "https://openrouter.ai/api/v1");
        assert_eq!(normalise_base_url("http://host/proxy/openai"), "http://host/proxy/openai");
        assert_eq!(normalise_base_url("  "), "");
    }

    #[test]
    fn the_root_drops_only_a_trailing_v1() {
        assert_eq!(root_url("http://127.0.0.1:8080/v1"), "http://127.0.0.1:8080");
        assert_eq!(root_url("http://127.0.0.1:8080/v1/"), "http://127.0.0.1:8080");
        assert_eq!(root_url("http://h/api"), "http://h/api");
    }

    #[test]
    fn presets_are_defaults_not_constraints() {
        let p = provider_for("OpenRouter");
        assert_eq!(p.key, "openrouter");
        assert_eq!(p.credential, "OPENROUTER_API_KEY");
        assert_eq!(provider_for("a-preset-from-2027").key, "custom");
    }

    #[test]
    fn a_preset_fills_in_a_usable_endpoint() {
        let spec = EndpointSpec::preset("ollama");
        assert_eq!(spec.url(), "http://localhost:11434/v1");
        assert!(spec.is_configured());
        assert_eq!(spec.session_header(), "");
        assert_eq!(EndpointSpec::preset("opencode").session_header(), OPENCODE_SESSION_HEADER);
        assert_eq!(EndpointSpec::default().session_header(), "");
    }

    #[test]
    fn an_opencode_url_says_so_by_its_host() {
        let spec = EndpointSpec::openai("https://opencode.ai/zen/v1");
        assert_eq!(spec.session_header(), OPENCODE_SESSION_HEADER);
    }

    #[test]
    fn the_key_is_resolved_by_name_or_the_message_says_where_to_put_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("secrets.json");
        std::fs::write(&path, r#"{"SILK_ENDPOINT_KEY": "sk-test"}"#).unwrap();
        let secrets = Secrets::at(&path);
        let mut spec = EndpointSpec::openai("http://localhost:1234");
        spec.credential = "SILK_ENDPOINT_KEY".into();
        let headers = spec.headers(&secrets).unwrap();
        assert_eq!(headers.get("Authorization").map(String::as_str), Some("Bearer sk-test"));
        assert!(headers.contains_key("User-Agent"));

        spec.credential = "SILK_ENDPOINT_KEY_UNSET".into();
        let err = spec.headers(&secrets).unwrap_err();
        assert!(err.contains("secrets.json"));

        spec.api = Api::Anthropic;
        spec.credential = "SILK_ENDPOINT_KEY".into();
        let headers = spec.headers(&secrets).unwrap();
        assert_eq!(headers.get("x-api-key").map(String::as_str), Some("sk-test"));
        assert!(headers.contains_key("anthropic-version"));
    }

    #[test]
    fn an_endpoint_round_trips_through_json() {
        let spec = EndpointSpec {
            provider: "openrouter".into(),
            base_url: "https://openrouter.ai/api/v1".into(),
            credential: "OPENROUTER_API_KEY".into(),
            headers: BTreeMap::from([("X-Title".to_string(), "Silk".to_string())]),
            api: Api::OpenAi,
            session_header: String::new(),
        };
        let text = serde_json::to_string(&spec).unwrap();
        assert_eq!(serde_json::from_str::<EndpointSpec>(&text).unwrap(), spec);
    }

    #[test]
    fn an_empty_endpoint_is_not_configured() {
        assert!(!EndpointSpec::default().is_configured());
        assert_eq!(EndpointSpec::default().url(), "");
    }
}
