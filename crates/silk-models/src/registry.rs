// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! From a `model_handle` to something that can answer (SILK_RUST_PLAN
//! §4.2 `ClientPool`, §5.2 `ModelHandle`, §10.5).
//!
//! A handle is a *description*: a pool id, an endpoint, or a chain. The
//! registry is the one place that turns it into live clients, and it is
//! deliberately the only one: one `reqwest` client per endpoint, kept for
//! the life of the process, and pools looked up in the `LlamaPoolManager`
//! rather than started. A model node never builds a socket.
//!
//! Two failures this reports instead of hiding:
//!
//! * a pool id nobody is running (the GGUF Loader was ejected, or the graph
//!   was saved against another machine) — the message names the pool and the
//!   action;
//! * an endpoint with no URL or an unset credential — the message names the
//!   field to fill in.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use silk_core::secrets::{SecretResolver, Secrets};

use crate::client::ChatClient;
use crate::endpoint::{Api, EndpointSpec};
use crate::engine::{GraphEngine, ResolvedModel};
use crate::handle::{ModelHandle, ModelRoute};
use crate::llama_pool::LlamaPoolManager;
use crate::providers::{Anthropic, Gemini, Ollama};

/// The live clients behind model handles.
pub struct ModelRegistry {
    http: reqwest::Client,
    secrets: Arc<dyn SecretResolver>,
    pools: Option<LlamaPoolManager>,
    clients: Mutex<BTreeMap<String, Arc<dyn ChatClient>>>,
}

impl Default for ModelRegistry {
    fn default() -> Self {
        ModelRegistry::new(Arc::new(Secrets::from_home()))
    }
}

impl ModelRegistry {
    pub fn new(secrets: Arc<dyn SecretResolver>) -> Self {
        ModelRegistry {
            http: crate::endpoint::http_client(),
            secrets,
            pools: None,
            clients: Mutex::new(BTreeMap::new()),
        }
    }

    /// A registry that can find running pools (the runtime's).
    pub fn with_pools(mut self, pools: LlamaPoolManager) -> Self {
        self.pools = Some(pools);
        self
    }

    /// The pool manager behind this registry, for the runtime that owns it:
    /// `status()` and `shutdown()` need the same handle `resolve` uses, and a
    /// second one would be a second actor.
    pub fn pools(&self) -> Option<&LlamaPoolManager> {
        self.pools.as_ref()
    }

    /// The HTTP client the layer shares. Nothing else builds one.
    pub fn http(&self) -> &reqwest::Client {
        &self.http
    }

    pub fn secrets(&self) -> &dyn SecretResolver {
        self.secrets.as_ref()
    }

    /// Resolve a handle to the models it names, first tried first.
    pub async fn resolve(&self, handle: &ModelHandle) -> Result<Vec<ResolvedModel>, String> {
        let members = handle.flatten();
        if members.is_empty() {
            return Err("model_handle is empty: wire a GGUF Loader or a Model node into it".to_string());
        }
        let mut resolved = Vec::with_capacity(members.len());
        for member in &members {
            resolved.push(self.resolve_one(member).await?);
        }
        Ok(resolved)
    }

    async fn resolve_one(&self, handle: &ModelHandle) -> Result<ResolvedModel, String> {
        match &handle.route {
            ModelRoute::Pool { pool, .. } => {
                let manager = self.pools.as_ref().ok_or_else(|| {
                    format!(
                        "Pool '{pool}' is named, but this process has no pool manager: \
GGUF Loader pools live in the Silk runtime."
                    )
                })?;
                let running = manager.get(pool).await.ok_or_else(|| {
                    format!(
                        "No llama-server is running as '{pool}'. Evaluate the GGUF Loader again \
(it ejects its pool when it re-runs), or wire the Model node instead."
                    )
                })?;
                let mut model = ResolvedModel::new(running.client());
                model.pricing = handle.pricing.clone();
                if handle.context_len > 0 {
                    model.context_length = Some(handle.context_len as u64);
                }
                if handle.capabilities.tools == crate::client::ToolSupport::Native {
                    model.capabilities.tools = crate::client::ToolSupport::Native;
                }
                Ok(model)
            }
            ModelRoute::Endpoint(spec) => {
                let client = self.endpoint_client(spec, &handle.alias)?;
                let mut model = ResolvedModel::new(client);
                model.pricing = handle.pricing.clone();
                if handle.context_len > 0 {
                    model.context_length = Some(handle.context_len as u64);
                }
                if handle.capabilities.context_length.is_some() {
                    model.context_length = handle.capabilities.context_length;
                }
                if handle.capabilities.tools != crate::client::ToolSupport::None {
                    model.capabilities.tools = handle.capabilities.tools;
                }
                model.capabilities.vision |= handle.capabilities.vision;
                model.capabilities.json_schema |= handle.capabilities.json_schema;
                model.capabilities.reasoning |= handle.capabilities.reasoning;
                Ok(model)
            }
            ModelRoute::Chain(_) => unreachable!("flatten has no chain members"),
        }
    }

    /// The client for one endpoint, from the cache when it is there.
    pub fn endpoint_client(&self, spec: &EndpointSpec, model: &str) -> Result<Arc<dyn ChatClient>, String> {
        if !spec.is_configured() {
            return Err("No URL. Pick a preset, or type the endpoint's base URL.".into());
        }
        let key = format!("{}|{}|{}", spec.url(), spec.api_provider(), model);
        let mut clients = self.clients.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(client) = clients.get(&key) {
            return Ok(client.clone());
        }
        let client: Arc<dyn ChatClient> = match spec.api {
            Api::OpenAi => Arc::new(crate::openai::OpenAiCompat::new(
                self.http.clone(),
                spec.clone(),
                model,
                self.secrets.as_ref(),
            )?),
            Api::Anthropic => {
                Arc::new(Anthropic::new(self.http.clone(), spec.clone(), model, self.secrets.as_ref())?)
            }
            Api::Gemini => {
                Arc::new(Gemini::new(self.http.clone(), spec.clone(), model, self.secrets.as_ref())?)
            }
            Api::Ollama => {
                Arc::new(Ollama::new(self.http.clone(), spec.clone(), model, self.secrets.as_ref())?)
            }
        };
        clients.insert(key, client.clone());
        Ok(client)
    }

    /// The engine a run needs: the whole chain, its own history, and the
    /// conversation's id for D47 affinity.
    pub async fn engine(
        &self,
        handle: &ModelHandle,
        session: &str,
        system: &str,
    ) -> Result<GraphEngine, String> {
        let models = self.resolve(handle).await?;
        Ok(GraphEngine::new(models).with_session(session).with_system(system))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::ToolSupport;
    use crate::endpoint::EndpointSpec;
    use silk_core::engine::AgentEngine;

    fn registry() -> ModelRegistry {
        ModelRegistry::new(Arc::new(Secrets::environment_only()))
    }

    #[tokio::test]
    async fn an_empty_handle_says_what_to_wire() {
        let error = registry().resolve(&ModelHandle::default()).await.unwrap_err();
        assert!(error.contains("GGUF Loader"), "{error}");
    }

    #[tokio::test]
    async fn an_endpoint_without_a_url_says_so() {
        let handle = ModelHandle::endpoint(EndpointSpec::default(), "m");
        let error = registry().resolve(&handle).await.unwrap_err();
        assert!(error.contains("No URL"), "{error}");
    }

    #[tokio::test]
    async fn a_pool_nobody_is_running_names_the_pool_and_the_fix() {
        let error = registry().resolve(&ModelHandle::pool("gguf:qwen3-8b", None)).await.unwrap_err();
        assert!(error.contains("gguf:qwen3-8b"), "{error}");
        assert!(error.contains("GGUF Loader"), "{error}");
    }

    #[tokio::test]
    async fn an_endpoint_resolves_to_a_client_and_keeps_its_capabilities() {
        let mut endpoint = EndpointSpec::openai("http://127.0.0.1:1234");
        endpoint.provider = "custom".into();
        let mut handle = ModelHandle::endpoint(endpoint, "local-model");
        handle.capabilities.tools = ToolSupport::Native;
        handle.context_len = 8192;
        handle.pricing = Some(crate::pricing::Pricing::manual(1.0, 2.0));

        let models = registry().resolve(&handle).await.unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].label, "custom:local-model");
        assert_eq!(models[0].context_length, Some(8192));
        assert!(models[0].native_tools());
        assert!(models[0].pricing.is_some());
    }

    #[tokio::test]
    async fn the_same_endpoint_is_one_client() {
        let registry = registry();
        let endpoint = EndpointSpec::openai("http://127.0.0.1:1234");
        let first = registry.endpoint_client(&endpoint, "m").unwrap();
        let second = registry.endpoint_client(&endpoint, "m").unwrap();
        assert!(Arc::ptr_eq(&first, &second));
    }

    #[tokio::test]
    async fn each_api_gets_its_own_client() {
        let registry = registry();
        let mut anthropic = EndpointSpec::openai("https://api.anthropic.com/v1");
        anthropic.api = Api::Anthropic;
        let client = registry.endpoint_client(&anthropic, "claude-3").unwrap();
        assert_eq!(client.label(), "anthropic:claude-3");

        let mut gemini = EndpointSpec::openai("https://generativelanguage.googleapis.com/v1beta");
        gemini.api = Api::Gemini;
        let client = registry.endpoint_client(&gemini, "gemini-2.0-flash").unwrap();
        assert_eq!(client.label(), "gemini:gemini-2.0-flash");

        let mut ollama = EndpointSpec::openai("http://localhost:11434/v1");
        ollama.api = Api::Ollama;
        let client = registry.endpoint_client(&ollama, "llama3").unwrap();
        assert_eq!(client.label(), "ollama:llama3");
    }

    #[tokio::test]
    async fn a_chain_resolves_in_order() {
        let mut first = ModelHandle::endpoint(EndpointSpec::openai("http://127.0.0.1:1234"), "a");
        first.context_len = 32768;
        let mut second = ModelHandle::endpoint(EndpointSpec::openai("http://127.0.0.1:1235"), "b");
        second.context_len = 8192;
        let chain = ModelHandle::chain(vec![first, second]);
        let engine = registry().engine(&chain, "conv-1", "be brief").await.unwrap();
        assert_eq!(engine.chain().len(), 2);
        assert_eq!(engine.context_length(), Some(8192), "the smallest known window");
        assert_eq!(engine.session_id(), "conv-1");
        assert_eq!(engine.system_prompt().as_deref(), Some("be brief"));
    }
}
