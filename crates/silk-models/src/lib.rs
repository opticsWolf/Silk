// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! # silk-models: the model layer
//!
//! Python Silk's `model_pool`, `model_endpoint`, `endpoint_settings`,
//! `gguf_meta`, `llama_server`, `model_catalog`, `model_fallback`,
//! `model_errors`, `pricing`, `session_affinity`, `hf_cache`, `hf_hub`,
//! `classifier`, `triage`, `ensemble` and the client half of `embeddings` /
//! `rerank_pool` / `systemone` (SILK_RUST_PLAN §10).
//!
//! The shape of the crate is one trait and three facts:
//!
//! * [`client::ChatClient`]: four wire formats, one normalised delta stream.
//!   OpenAI-compatible, Anthropic, Gemini and Ollama are all HTTP + SSE (or
//!   NDJSON) and all produce [`client::ModelDelta`].
//! * [`engine::GraphEngine`]: the production [`silk_core::AgentEngine`], so
//!   `silk-core`'s `AgentLoop` runs on a real model with no other change.
//! * [`errors`]: classify a failure before anything reacts to it. Overflow
//!   is compaction's, transient is a retry's, terminal is the end of the
//!   line or the next model in the chain.
//! * [`gguf`]: what a model file says about itself before it is loaded.
//!
//! Three rules run through the whole layer, and they are worth stating
//! once:
//!
//! * **Nothing here loads weights in-process.** A GGUF runs in a
//!   `llama-server` ([`llama_pool`]); an endpoint is an HTTP client. A
//!   local pool and a paid endpoint differ in failure mode and bill, which
//!   is why the model's label always names its backend first.
//! * **A price is a fact about someone else's service.** Read from the
//!   endpoint when it says, `None` when it does not, never a kept table
//!   ([`pricing`]).
//! * **Confirm every download.** The Hub cache is read offline; a download
//!   only happens when a person presses Download ([`hf`]).

pub mod affinity;
pub mod catalog;
pub mod classifier;
pub mod client;
pub mod endpoint;
pub mod engine;
pub mod ensemble;
pub mod errors;
pub mod gguf;
pub mod handle;
pub mod hf;
pub mod llama_pool;
pub mod onnx;
pub mod openai;
pub mod pricing;
pub mod providers;
pub mod registry;
/// The one wait every response stream makes: next item, cancel, silence.
mod streams;
/// The scripted `ChatClient` (`ScriptedClient`) the engine's tests drive.
///
/// Gated (W6.5): unit tests get it through `cfg(test)`, another crate's tests
/// through the `testing` feature. A release build carries neither.
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use classifier::{
    check_answers, confidence_of, validate_questions, Backend, Bands, ClassifierChain, Llm, Question,
    QuestionKind, QuestionSet, Rules, SystemOne, Verdict,
};
pub use client::{
    estimate_tokens, model_label, wire_messages, Capabilities, ChatClient, ChatRequest, ModelDelta,
    Tokenizer, ToolSupport, WireMessage,
};
pub use endpoint::{normalise_base_url, provider_for, EndpointSpec, Provider, PROVIDERS};
pub use engine::{GraphEngine, ResolvedModel, Spend};
pub use ensemble::{combine, EnsembleVerdict};
pub use errors::{backoff_delay, ErrorKind, ModelFailure};
pub use gguf::{read_embedding_meta, read_gguf_meta, GgufError, GgufMeta};
pub use handle::{build_chain, ModelHandle, ModelRoute, PoolId};
pub use hf::{
    describe_size, download, list_repo_files, parse_ref, scan_cache, search_repos, CachedRepo, DownloadError,
    HubHit, HubRef, RepoFile, RepoListing, HUB_BASE,
};
pub use llama_pool::{
    find_llama_server, model_stem, LlamaPool, LlamaPoolManager, LlamaSpec, LlamaVersion, PoolState,
    PoolStatus,
};
pub use openai::{OpenAiCompat, RerankScore};
pub use pricing::{cost_of, price_from_spec, Pricing};
pub use providers::{Anthropic, Gemini, Ollama};
pub use registry::ModelRegistry;
