// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Live model clients for `run` and `acp` (SILK_RUST_PLAN §20's carry-over).
//!
//! Both front ends take one [`EngineFactory`]; what differs is where the
//! answers come from:
//!
//! * `--script <file>` — [`crate::script`]'s list of answers, unchanged, so a
//!   test that must not touch a socket still has one;
//! * `--model <provider>:<model>` — a real client, refined by `--base-url`
//!   and `--api-key-env`;
//! * `--config <file>`, else `~/.weave/silk/acp.toml` — the same thing
//!   written down ([`File`]).
//!
//! ## A model is a name, and the runtime holds the socket
//!
//! [`Live`] never builds an HTTP client. It asks the process's one
//! [`SilkRuntime`] for the client of an endpoint
//! ([`ModelRegistry::endpoint_client`]), which is §4.2's rule: one
//! `reqwest::Client` per endpoint for the life of the process, and no second
//! construction site to drift from it.
//!
//! ## The label is the wire's `model`
//!
//! `GraphEngine` sends a member's `label` as the request's `model` field, and
//! an endpoint knows its model by its bare id (`gpt-4o`, `qwen3:8b`). So the
//! [`ResolvedModel`] built here carries the bare id as its label, and the
//! preset key (`openai`, `anthropic`, `ollama`) as its `backend` — which is
//! what the ledger and the status line read.
//!
//! ## The generation parameters reach the wire for `acp` too
//!
//! `acp.toml`'s `temperature` and `max_tokens` are applied by
//! [`Defaults`], a thin [`AgentEngine`] over `GraphEngine`. It has to be a
//! decorator rather than a field: `silk-acp` starts a session's runs itself
//! (`RunInput::text`, an empty `GenParams`), so an engine that filled them in
//! only for `run` would make half of the config a lie.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use futures::stream::BoxStream;
use serde::Deserialize;
use serde_json::{json, Map};
use silk_acp::EngineFactory;
use silk_core::engine::{AgentEngine, CancelToken, GenParams, HistoryObserver, ModelError, RequestStats};
use silk_core::message::Message;
use silk_core::tools::ToolSchema;
use silk_models::client::ToolSupport;
use silk_models::endpoint::{normalise_base_url, provider_for, EndpointSpec};
use silk_models::engine::{GraphEngine, ResolvedModel};
use silk_runtime::SilkRuntime;
use silk_wire::ToolCall;

/// The name of the file both commands fall back to, under the runtime's root.
pub const CONFIG_FILE: &str = "acp.toml";

/// `<provider>:<model>`, split at the *first* colon because a model id may
/// carry its own (`ollama:qwen3:8b`, `custom:meta-llama/Llama-3:8b`).
///
/// The provider is a `silk-models` preset key, lowercased, plus `openai` —
/// the one endpoint that crate leaves out of its table because it is the
/// format everything else is compatible with.
pub fn split_spec(text: &str) -> Result<(String, String), String> {
    let text = text.trim();
    let Some((provider, model)) = text.split_once(':') else {
        return Err(format!(
            "--model is '<provider>:<model>' (openai:gpt-4o, anthropic:claude-sonnet-4-20250514, \
gemini:gemini-2.5-flash, ollama:qwen3:8b, custom:<model> with --base-url), not '{text}'"
        ));
    };
    let provider = provider.trim().to_ascii_lowercase();
    let model = model.trim().to_string();
    if provider.is_empty() {
        return Err(format!("--model '{text}' names a model but no provider before the colon"));
    }
    if model.is_empty() {
        return Err(format!("--model '{text}' names a provider but no model after the colon"));
    }
    Ok((provider, model))
}

/// One model to talk to: the `[model]` table of `acp.toml`, or a `--model`
/// spec with its flags.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Model {
    /// A preset key (`openai`, `anthropic`, `gemini`, `ollama`, `custom`), as
    /// `silk-models` names providers.
    pub provider: String,
    /// The id the endpoint knows the model by — what the wire is sent.
    pub model: String,
    /// An OpenAI-compatible base URL, when it is not the preset's.
    pub base_url: Option<String>,
    /// The environment variable the key lives in, when it is not the preset's.
    pub api_key_env: Option<String>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u64>,
    /// What the model is told before the conversation (D26).
    pub system_prompt: Option<String>,
}

impl Model {
    /// A `--model` spec, with the flags that refine it.
    pub fn from_spec(
        spec: &str,
        base_url: Option<String>,
        api_key_env: Option<String>,
    ) -> Result<Model, String> {
        let (provider, model) = split_spec(spec)?;
        Ok(Model { provider, model, base_url, api_key_env, ..Default::default() })
    }

    /// `<provider>:<model>`, for the lines a run prints.
    pub fn label(&self) -> String {
        format!("{}:{}", self.provider, self.model)
    }

    /// The endpoint this model listens on.
    ///
    /// A preset fills in the URL and the credential name; `--base-url` and
    /// `--api-key-env` replace them one field at a time, because the useful
    /// endpoint is often a proxy on a port nobody can guess (D22 keeps the
    /// key a *name*).
    pub fn endpoint(&self) -> Result<EndpointSpec, String> {
        let mut spec = match self.provider.as_str() {
            "openai" => openai_spec(),
            other => EndpointSpec::preset(provider_for(other).key),
        };
        if let Some(url) = self.base_url.as_deref() {
            let url = normalise_base_url(url);
            if !(url.starts_with("http://") || url.starts_with("https://")) {
                return Err(format!("--base-url is an http(s) URL, not '{url}'"));
            }
            spec.base_url = url;
        }
        if let Some(name) = self.api_key_env.as_deref() {
            spec.credential = name.trim().to_string();
        }
        if !spec.is_configured() {
            return Err(format!(
                "'{}' has no base URL: pass --base-url <url> for the OpenAI-compatible endpoint \
that serves it, or name a preset with one ({})",
                self.provider,
                presets()
            ));
        }
        Ok(spec)
    }

    /// The generation parameters this model's config asks for, in the shape
    /// `AgentEngine::stream_response` takes.
    pub fn gen(&self) -> GenParams {
        let mut gen = Map::new();
        if let Some(temperature) = self.temperature {
            gen.insert("temperature".into(), json!(temperature));
        }
        if let Some(max_tokens) = self.max_tokens {
            gen.insert("max_tokens".into(), json!(max_tokens));
        }
        gen
    }

    /// Everything the wire would refuse, refused here, in the words the file
    /// would have to change.
    pub fn validate(&self) -> Result<(), String> {
        if self.provider.trim().is_empty() {
            return Err("a model needs a provider (openai, anthropic, gemini, ollama, custom, …)".into());
        }
        if self.model.trim().is_empty() {
            return Err("a model needs a model name (gpt-4o, claude-sonnet-4-20250514, qwen3:8b, …)".into());
        }
        if let Some(temperature) = self.temperature {
            if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
                return Err(format!("temperature is between 0.0 and 2.0, not {temperature}"));
            }
        }
        if self.max_tokens == Some(0) {
            return Err("max_tokens is 1 or more".into());
        }
        Ok(())
    }
}

/// `api.openai.com`, which `silk-models`' preset table does not carry: every
/// other preset is a deviation from this format.
fn openai_spec() -> EndpointSpec {
    EndpointSpec {
        provider: "openai".into(),
        base_url: "https://api.openai.com/v1".into(),
        credential: "OPENAI_API_KEY".into(),
        ..Default::default()
    }
}

/// The presets a person can name without a URL, `openai` first because it is
/// the one this binary adds.
fn presets() -> String {
    let mut keys = vec!["openai"];
    keys.extend(silk_models::PROVIDERS.iter().filter(|p| !p.base_url.is_empty()).map(|p| p.key));
    keys.join(", ")
}

/// `acp.toml`: the file `run` and `acp` start a model and an agent from.
///
/// ```toml
/// [model]
/// provider = "openai"          # openai | anthropic | gemini | ollama | custom | a preset
/// model = "gpt-4o"
/// base_url = "https://api.openai.com/v1"   # optional; a proxy, a local server
/// api_key_env = "OPENAI_API_KEY"           # optional; the *name*, never the key
/// temperature = 0.2                        # optional
/// max_tokens = 4096                        # optional
/// system_prompt = "Be brief."              # optional
///
/// [agent]                                  # optional
/// approval = "standard"                    # standard | none
/// max_rounds = 24
/// cwd = "C:\\work\\project"
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct File {
    pub model: ModelTable,
    /// What the run is allowed to do, and where. Absent is [`Agent::default`].
    #[serde(default)]
    pub agent: Agent,
}

/// The `[model]` table.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelTable {
    pub provider: String,
    pub model: String,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
    #[serde(default)]
    pub system_prompt: Option<String>,
}

/// The `[agent]` table: a flag's default, never its override.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Agent {
    /// `standard` or `none`; `--approval` wins when both are said.
    #[serde(default)]
    pub approval: Option<String>,
    #[serde(default)]
    pub max_rounds: Option<u32>,
    /// Where a `run` works when `--cwd` is not given. `acp` takes its
    /// sessions' directories from the client, so this is `run`'s alone.
    #[serde(default)]
    pub cwd: Option<PathBuf>,
}

impl File {
    /// Read and check one `acp.toml`.
    pub fn load(path: &Path) -> Result<File, String> {
        let raw =
            std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        File::parse(&raw, path)
    }

    /// [`load`](Self::load) without the file: a test's text, and the body of
    /// the error naming the path.
    pub fn parse(raw: &str, path: &Path) -> Result<File, String> {
        let file: File = toml::from_str(raw)
            .map_err(|e| format!("{} is not a usable {}: {e}", path.display(), CONFIG_FILE))?;
        // Both tables are checked here, so a wrong word is the file's error
        // and not the first run's.
        file.model()?;
        file.approval()?;
        Ok(file)
    }

    /// The model this file names, checked.
    pub fn model(&self) -> Result<Model, String> {
        let model = Model {
            provider: self.model.provider.trim().to_ascii_lowercase(),
            model: self.model.model.trim().to_string(),
            base_url: self.model.base_url.clone(),
            api_key_env: self.model.api_key_env.clone(),
            temperature: self.model.temperature,
            max_tokens: self.model.max_tokens,
            system_prompt: self.model.system_prompt.clone(),
        };
        model.validate()?;
        // The endpoint is built here too, so a missing base URL is the
        // file's error and not the first request's.
        model.endpoint()?;
        Ok(model)
    }

    /// The `[agent].approval` value, when it is one of the two words.
    pub fn approval(&self) -> Result<Option<String>, String> {
        match self.agent.approval.as_deref() {
            None => Ok(None),
            Some(word @ ("standard" | "none")) => Ok(Some(word.to_string())),
            Some(other) => {
                Err(format!("{}: [agent].approval is 'standard' or 'none', not '{other}'", CONFIG_FILE))
            }
        }
    }
}

/// `~/.weave/silk/acp.toml` — the file a bare `silk-cli run`/`acp` starts
/// from when nothing else named a model.
pub fn home() -> Option<PathBuf> {
    let root = silk_runtime::RuntimeConfig::default().root;
    let path = root.join(CONFIG_FILE);
    path.is_file().then_some(path)
}

/// The live factory: one endpoint, a client from the runtime, and an engine
/// per session.
pub struct Live {
    runtime: Arc<SilkRuntime>,
    model: Model,
    spec: EndpointSpec,
    /// D47: each engine gets its own conversation id, so two ACP sessions on
    /// one endpoint are not one affinity slot.
    sessions: AtomicU64,
}

impl Live {
    pub fn new(runtime: Arc<SilkRuntime>, model: Model) -> Result<Live, String> {
        model.validate()?;
        let spec = model.endpoint()?;
        Ok(Live { runtime, model, spec, sessions: AtomicU64::new(0) })
    }

    /// The model as `GraphEngine` wants it: one member, its capabilities,
    /// and the label the wire reads as the request's `model`.
    fn resolved(&self) -> Result<ResolvedModel, String> {
        let client = self
            .runtime
            .models
            .endpoint_client(&self.spec, &self.model.model)
            .map_err(|e| format!("{} ({}) is not usable: {e}", self.model.label(), self.spec.url()))?;
        let mut resolved = ResolvedModel::new(client);
        resolved.label = self.model.model.clone();
        resolved.backend = self.model.provider.clone();
        // Every client this crate builds speaks `tools`; a fence-only
        // transport is the GGUF path's, not an endpoint's.
        resolved.capabilities.tools = ToolSupport::Native;
        Ok(resolved)
    }
}

impl EngineFactory for Live {
    fn engine(&self, history: Vec<Message>) -> Result<Box<dyn AgentEngine>, String> {
        let session = self.sessions.fetch_add(1, Ordering::Relaxed) + 1;
        let engine = GraphEngine::new(vec![self.resolved()?])
            .with_session(format!("silk-cli-{session}"))
            .with_system(self.model.system_prompt.clone().unwrap_or_default())
            .with_history(history);
        Ok(Box::new(Defaults::new(Box::new(engine), self.model.gen())))
    }
}

/// An engine that fills in the config's generation parameters.
///
/// The loop's own [`GenParams`] win: a caller that names `temperature` (a
/// `RunInput`, a test) is asking for that request, and the file is only the
/// default.
pub struct Defaults {
    inner: Box<dyn AgentEngine>,
    defaults: GenParams,
    /// The merged map the stream borrows. A field, not a local, because the
    /// returned stream may outlive this call and must borrow it from `self`.
    merged: GenParams,
}

impl Defaults {
    pub fn new(inner: Box<dyn AgentEngine>, defaults: GenParams) -> Defaults {
        Defaults { inner, defaults, merged: Map::new() }
    }

    /// `gen` with every default it does not already carry.
    fn fill(&self, gen: &GenParams) -> GenParams {
        let mut merged = gen.clone();
        for (key, value) in &self.defaults {
            merged.entry(key.clone()).or_insert_with(|| value.clone());
        }
        merged
    }
}

#[async_trait]
impl AgentEngine for Defaults {
    fn stream_response<'a>(
        &'a mut self,
        gen: &'a GenParams,
        cancel: CancelToken,
    ) -> BoxStream<'a, Result<String, ModelError>> {
        // Disjoint field borrows: the engine runs on the merged map this
        // struct owns, and neither borrow is of the whole struct.
        self.merged = self.fill(gen);
        self.inner.stream_response(&self.merged, cancel)
    }

    fn append(&mut self, message: Message) {
        self.inner.append(message);
    }

    fn history(&self) -> &[Message] {
        self.inner.history()
    }

    fn replace_history_prefix(&mut self, upto: usize, summary: Message) -> usize {
        self.inner.replace_history_prefix(upto, summary)
    }

    async fn count_prompt_tokens(&self) -> Result<u64, ModelError> {
        self.inner.count_prompt_tokens().await
    }

    fn last_stats(&self) -> &RequestStats {
        self.inner.last_stats()
    }

    /// The compactor's summarizer keeps the same defaults: a second request
    /// on the same model is the same request.
    fn sibling(&self) -> Option<Box<dyn AgentEngine>> {
        let inner = self.inner.sibling()?;
        Some(Box::new(Defaults::new(inner, self.defaults.clone())))
    }

    fn observe(&mut self, observer: Arc<dyn HistoryObserver>) {
        self.inner.observe(observer);
    }

    fn system_prompt(&self) -> Option<String> {
        self.inner.system_prompt()
    }

    fn context_length(&self) -> Option<u64> {
        self.inner.context_length()
    }

    fn model_name(&self) -> String {
        self.inner.model_name()
    }

    fn native_tools(&self) -> bool {
        self.inner.native_tools()
    }

    fn set_tool_schemas(&mut self, schemas: &[ToolSchema]) {
        self.inner.set_tool_schemas(schemas);
    }

    fn take_tool_calls(&mut self) -> Vec<ToolCall> {
        self.inner.take_tool_calls()
    }

    fn advance_model(&mut self) -> Option<String> {
        self.inner.advance_model()
    }

    fn chain_position(&self) -> (u32, u32) {
        self.inner.chain_position()
    }

    fn can_price(&self) -> bool {
        self.inner.can_price()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path() -> PathBuf {
        PathBuf::from("acp.toml")
    }

    #[test]
    fn a_spec_is_a_provider_and_a_model() {
        assert_eq!(split_spec("openai:gpt-4o").unwrap(), ("openai".into(), "gpt-4o".into()));
        assert_eq!(split_spec(" OpenAI : gpt-4o ").unwrap(), ("openai".into(), "gpt-4o".into()));
        // The model's own colon is not the separator.
        assert_eq!(split_spec("ollama:qwen3:8b").unwrap(), ("ollama".into(), "qwen3:8b".into()));
        assert_eq!(
            split_spec("custom:meta-llama/Llama-3.1:8B").unwrap(),
            ("custom".into(), "meta-llama/Llama-3.1:8B".into())
        );
    }

    #[test]
    fn a_spec_without_a_provider_says_what_one_looks_like() {
        let error = split_spec("gpt-4o").unwrap_err();
        assert!(error.contains("<provider>:<model>"), "{error}");
        assert!(error.contains("openai:gpt-4o"), "{error}");
        assert!(split_spec(":gpt-4o").unwrap_err().contains("no provider"));
        assert!(split_spec("openai:").unwrap_err().contains("no model"));
        assert!(split_spec("   ").unwrap_err().contains("<provider>:<model>"));
    }

    #[test]
    fn a_flag_spec_carries_its_overrides() {
        let model =
            Model::from_spec("custom:qwen3-8b", Some("http://127.0.0.1:8080".into()), Some("MY_KEY".into()))
                .unwrap();
        assert_eq!(model.label(), "custom:qwen3-8b");
        let spec = model.endpoint().unwrap();
        assert_eq!(spec.url(), "http://127.0.0.1:8080/v1", "a bare host gains /v1");
        assert_eq!(spec.credential, "MY_KEY");
        assert!(model.gen().is_empty(), "no generation parameters were asked for");
    }

    #[test]
    fn openai_is_a_preset_even_though_the_table_has_none() {
        let spec = Model::from_spec("openai:gpt-4o", None, None).unwrap().endpoint().unwrap();
        assert_eq!(spec.url(), "https://api.openai.com/v1");
        assert_eq!(spec.credential, "OPENAI_API_KEY");
        assert_eq!(spec.api, silk_models::endpoint::Api::OpenAi);
    }

    #[test]
    fn the_named_presets_keep_their_urls_and_wire_formats() {
        let anthropic =
            Model::from_spec("anthropic:claude-sonnet-4-20250514", None, None).unwrap().endpoint().unwrap();
        assert_eq!(anthropic.url(), "https://api.anthropic.com/v1");
        assert_eq!(anthropic.credential, "ANTHROPIC_API_KEY");
        assert_eq!(anthropic.api, silk_models::endpoint::Api::Anthropic);

        let gemini = Model::from_spec("gemini:gemini-2.5-flash", None, None).unwrap();
        let gemini = gemini.endpoint().unwrap();
        assert_eq!(gemini.api, silk_models::endpoint::Api::Gemini);
        assert_eq!(gemini.credential, "GEMINI_API_KEY");

        let ollama = Model::from_spec("ollama:qwen3:8b", None, None).unwrap();
        let ollama = ollama.endpoint().unwrap();
        assert_eq!(ollama.url(), "http://localhost:11434/v1");
        assert_eq!(ollama.credential, "", "a local server needs no key");
    }

    #[test]
    fn a_provider_with_no_url_says_where_the_url_goes() {
        let error = Model::from_spec("custom:local", None, None).unwrap().endpoint().unwrap_err();
        assert!(error.contains("--base-url"), "{error}");
        assert!(error.contains("openai"), "the presets with URLs are listed: {error}");
    }

    #[test]
    fn a_base_url_must_be_http() {
        let error =
            Model::from_spec("custom:m", Some("ftp://box/v1".into()), None).unwrap().endpoint().unwrap_err();
        assert!(error.contains("http(s)"), "{error}");
    }

    #[test]
    fn a_full_file_names_a_model_and_an_agent() {
        let raw = r#"
[model]
provider = "openai"
model = "gpt-4o"
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
temperature = 0.2
max_tokens = 4096
system_prompt = "Be brief."

[agent]
approval = "none"
max_rounds = 12
cwd = "C:\\work\\project"
"#;
        let file = File::parse(raw, &path()).unwrap();
        let model = file.model().unwrap();
        assert_eq!(model.label(), "openai:gpt-4o");
        assert_eq!(model.temperature, Some(0.2));
        assert_eq!(model.max_tokens, Some(4096));
        assert_eq!(model.system_prompt.as_deref(), Some("Be brief."));
        assert_eq!(file.agent.approval.as_deref(), Some("none"));
        assert_eq!(file.agent.max_rounds, Some(12));
        assert_eq!(file.agent.cwd, Some(PathBuf::from("C:\\work\\project")));
        assert_eq!(file.approval().unwrap().as_deref(), Some("none"));
        assert_eq!(model.gen().get("temperature").unwrap(), &json!(0.2));
        assert_eq!(model.gen().get("max_tokens").unwrap(), &json!(4096));
    }

    #[test]
    fn a_partial_file_takes_the_defaults() {
        let raw = "[model]\nprovider = \"ollama\"\nmodel = \"qwen3:8b\"\n";
        let file = File::parse(raw, &path()).unwrap();
        let model = file.model().unwrap();
        assert_eq!(model.label(), "ollama:qwen3:8b");
        assert!(model.base_url.is_none());
        assert!(model.system_prompt.is_none());
        assert_eq!(model.gen(), Map::new());
        assert_eq!(file.agent, Agent::default(), "no [agent] table is no opinion");
        assert_eq!(file.approval().unwrap(), None);
    }

    #[test]
    fn a_file_that_is_not_toml_says_so_with_its_path() {
        let error = File::parse("model = = 3", Path::new("d/acp.toml")).unwrap_err();
        assert!(error.contains("d/acp.toml"), "{error}");
        assert!(error.contains("acp.toml"), "{error}");
    }

    #[test]
    fn a_file_missing_a_field_names_the_field() {
        let error = File::parse("[model]\nprovider = \"openai\"\n", &path()).unwrap_err();
        assert!(error.contains("model"), "{error}");
        assert!(error.contains("missing field"), "{error}");
        let error = File::parse("[model]\nmodel = \"gpt-4o\"\n", &path()).unwrap_err();
        assert!(error.contains("provider"), "{error}");
    }

    #[test]
    fn a_misspelled_key_is_refused_rather_than_ignored() {
        let raw = "[model]\nprovider = \"openai\"\nmodel = \"gpt-4o\"\nmax_token = 9\n";
        let error = File::parse(raw, &path()).unwrap_err();
        assert!(error.contains("max_token"), "{error}");
        assert!(error.contains("unknown field"), "{error}");
    }

    #[test]
    fn the_silly_values_are_refused_with_the_range() {
        let raw = "[model]\nprovider = \"openai\"\nmodel = \"gpt-4o\"\ntemperature = -1.0\n";
        let error = File::parse(raw, &path()).unwrap_err();
        assert!(error.contains("temperature"), "{error}");
        assert!(error.contains("2.0"), "the range is named: {error}");

        let raw = "[model]\nprovider = \"openai\"\nmodel = \"gpt-4o\"\nmax_tokens = 0\n";
        assert!(File::parse(raw, &path()).unwrap_err().contains("max_tokens"));

        let raw = "[model]\nprovider = \"openai\"\nmodel = \"\"\n";
        assert!(File::parse(raw, &path()).unwrap_err().contains("model name"));
    }

    #[test]
    fn an_approval_word_that_is_neither_is_refused() {
        let raw = "[model]\nprovider = \"openai\"\nmodel = \"gpt-4o\"\n\n[agent]\napproval = \"ask\"\n";
        let error = File::parse(raw, &path()).unwrap_err();
        assert!(error.contains("'ask'"), "{error}");
        assert!(error.contains("standard"), "{error}");
    }

    #[test]
    fn a_file_with_no_model_table_is_refused() {
        let error = File::parse("[agent]\nmax_rounds = 3\n", &path()).unwrap_err();
        assert!(error.contains("missing field `model`"), "{error}");
    }

    #[test]
    fn a_missing_file_names_the_path_it_could_not_read() {
        let error = File::load(Path::new("no/such/acp.toml")).unwrap_err();
        assert!(error.contains("no/such/acp.toml"), "{error}");
        assert!(error.contains("cannot read"), "{error}");
    }

    #[test]
    fn the_default_file_is_the_runtime_roots_acp_toml() {
        let root = silk_runtime::RuntimeConfig::default().root;
        // `home` answers only when the file is there, so a machine without
        // one gets `None` rather than a path to nothing.
        assert_eq!(home().is_some(), root.join(CONFIG_FILE).is_file());
        assert!(root.join(CONFIG_FILE).ends_with(CONFIG_FILE));
    }

    /// A runtime over a temporary root that owns its own tokio runtime: these
    /// tests ask it for a client cache and a clean teardown, nothing else.
    fn runtime(root: &Path) -> Arc<SilkRuntime> {
        SilkRuntime::builder()
            .root(root)
            .secrets(Arc::new(silk_core::secrets::Secrets::environment_only()))
            .build()
            .expect("a Silk runtime")
    }

    #[test]
    fn the_engine_speaks_the_bare_model_id_and_names_its_backend() {
        let tmp = tempfile::tempdir().unwrap();
        let live = Live::new(
            runtime(tmp.path()),
            Model::from_spec("custom:meta-llama/Llama-3:8b", Some("http://127.0.0.1:9".into()), None)
                .unwrap(),
        )
        .unwrap();
        let resolved = live.resolved().unwrap();
        assert_eq!(resolved.label, "meta-llama/Llama-3:8b", "the wire gets the id, not the preset");
        assert_eq!(resolved.backend, "custom");
        assert!(resolved.native_tools(), "an endpoint is offered the tools natively");
        // A runtime that handed out a client still tears down in order.
        let report = live.runtime.shutdown_blocking().expect("the teardown runs outside a runtime");
        assert!(report.complete, "{}", report.describe());
    }

    #[test]
    fn a_missing_key_names_the_variable_that_holds_it() {
        let tmp = tempfile::tempdir().unwrap();
        let live = Live::new(
            runtime(tmp.path()),
            Model::from_spec("openai:gpt-4o", None, Some("SILK_SURELY_UNSET_KEY".into())).unwrap(),
        )
        .unwrap();
        let error = match live.engine(Vec::new()) {
            Ok(_) => panic!("a key that is nowhere is no client"),
            Err(error) => error,
        };
        assert!(error.contains("SILK_SURELY_UNSET_KEY"), "{error}");
        assert!(error.contains("openai:gpt-4o"), "the model is named: {error}");
    }

    #[test]
    fn each_engine_is_its_own_session() {
        let tmp = tempfile::tempdir().unwrap();
        let live = Live::new(
            runtime(tmp.path()),
            Model::from_spec("custom:m", Some("http://127.0.0.1:9".into()), None).unwrap(),
        )
        .unwrap();
        // D47: two sessions on one endpoint are not one affinity slot.
        assert_eq!(live.sessions.load(Ordering::Relaxed), 0);
        let first = live.engine(Vec::new()).unwrap();
        assert_eq!(first.system_prompt(), None, "the first session's engine");
        let second = live.engine(Vec::new()).unwrap();
        assert_eq!(live.sessions.load(Ordering::Relaxed), 2);
        assert_eq!(second.system_prompt(), None, "no system prompt was configured");
    }

    #[test]
    fn the_defaults_fill_only_what_the_caller_left_empty() {
        let mut defaults = Map::new();
        defaults.insert("temperature".into(), json!(0.2));
        defaults.insert("max_tokens".into(), json!(4096));
        let filler = Defaults::new(Box::new(silk_core::fake::FakeEngine::new(Vec::new())), defaults);

        let mut asked = Map::new();
        asked.insert("temperature".into(), json!(1.0));
        let filled = filler.fill(&asked);
        assert_eq!(filled.get("temperature").unwrap(), &json!(1.0), "the call wins");
        assert_eq!(filled.get("max_tokens").unwrap(), &json!(4096));
        assert_eq!(filler.fill(&Map::new()).len(), 2);
    }
}
