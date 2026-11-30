// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A model as a value (SILK_RUST_PLAN §5.2 `ModelHandle`, D45, D87, D89).
//!
//! The `model_handle` port carries this, and it is a *descriptor*: it names
//! a pool, an endpoint or a chain of them, and holds no socket, no thread
//! and no closure. The live client is looked up in the registry at the
//! moment a run needs it, so a saved graph stays a saved graph.
//!
//! Three rules belong to the whole chain rather than to one member, because
//! they are decided once and cannot be renegotiated mid-run:
//!
//! * **Tools**: the transport is chosen before the first request, and the
//!   system prompt is written to match it. One fence-only member puts every
//!   member on fences ([`ModelHandle::supports_native_tools`]).
//! * **Context**: the smallest *known* window, because a conversation grown
//!   to fit the primary must still fit whatever catches it
//!   ([`ModelHandle::context_length`]).
//! * **Price**: only when every member quotes one. A cost cap that stops
//!   binding halfway through a run is not a cap (D88).
//!
//! `None` is a first-class answer for the window and the price: an unknown
//! window means nothing can be measured, which is honest, and an unpriced
//! model is not a free one.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::client::{model_label, Capabilities, ToolSupport};
use crate::endpoint::EndpointSpec;
use crate::pricing::Pricing;

/// The id of a running `llama-server` in the pool manager.
pub type PoolId = String;

/// Where a model comes from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "route", rename_all = "snake_case")]
pub enum ModelRoute {
    /// A local `llama-server`; a slot is checked out per conversation
    /// (D47).
    Pool {
        pool: PoolId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model_path: Option<PathBuf>,
    },
    /// A remote (or separately started local) endpoint.
    Endpoint(EndpointSpec),
    /// A fallback chain: transient errors retry, terminal ones move on
    /// (D87/D89).
    Chain(Vec<ModelHandle>),
}

impl Default for ModelRoute {
    fn default() -> Self {
        ModelRoute::Chain(Vec::new())
    }
}

/// A model to generate with: what the canvas passes and the registry
/// resolves.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelHandle {
    #[serde(default)]
    pub route: ModelRoute,
    /// What the canvas label shows (`qwen3-8b`, `gpt-4o`).
    #[serde(default)]
    pub alias: String,
    #[serde(default)]
    pub capabilities: Capabilities,
    /// The context window. `0` means unknown, which is not a small one.
    #[serde(default)]
    pub context_len: u32,
    /// What the model costs, when the provider quoted a price (D88/D90).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pricing: Option<Pricing>,
    /// A single-step successor (D89).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub successor: Option<Box<ModelHandle>>,
}

impl ModelHandle {
    /// A local pool handle.
    pub fn pool(pool: impl Into<String>, model_path: Option<PathBuf>) -> Self {
        ModelHandle { route: ModelRoute::Pool { pool: pool.into(), model_path }, ..Default::default() }
    }

    /// A remote endpoint handle.
    pub fn endpoint(spec: EndpointSpec, alias: impl Into<String>) -> Self {
        ModelHandle { route: ModelRoute::Endpoint(spec), alias: alias.into(), ..Default::default() }
    }

    /// A chain of handles, first tried first.
    pub fn chain(members: Vec<ModelHandle>) -> Self {
        ModelHandle { route: ModelRoute::Chain(members), ..Default::default() }
    }

    /// Whether the handle names anything at all (an unwired port is
    /// empty, and an empty map passes the validator).
    pub fn is_wired(&self) -> bool {
        match &self.route {
            ModelRoute::Pool { pool, .. } => !pool.is_empty(),
            ModelRoute::Endpoint(spec) => spec.is_configured(),
            ModelRoute::Chain(members) => members.iter().any(|m| m.is_wired()),
        }
    }

    pub fn pool_id(&self) -> Option<&str> {
        match &self.route {
            ModelRoute::Pool { pool, .. } => Some(pool),
            _ => None,
        }
    }

    pub fn endpoint_spec(&self) -> Option<&EndpointSpec> {
        match &self.route {
            ModelRoute::Endpoint(spec) => Some(spec),
            _ => None,
        }
    }

    /// `<backend: name>`: backend first, because a local pool and a paid
    /// endpoint have different failure modes and a different bill.
    pub fn label(&self) -> String {
        match &self.route {
            ModelRoute::Pool { model_path, .. } => {
                let name = model_path
                    .as_deref()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| self.alias.clone());
                model_label("gguf", &name)
            }
            ModelRoute::Endpoint(spec) => model_label(spec.provider().key, &self.alias),
            ModelRoute::Chain(_members) => format!("chain[{}]", self.flatten().len()),
        }
    }

    /// The handle with its successor folded in, in the order they are tried.
    ///
    /// Flattened once, here, so nothing downstream has to recurse; a plain
    /// handle flattens to one element, which is what lets every caller
    /// treat "has a fallback" as the general case.
    pub fn flatten(&self) -> Vec<ModelHandle> {
        let mut out: Vec<ModelHandle> = Vec::new();
        self.push_flattened(&mut out);
        out
    }

    fn push_flattened(&self, out: &mut Vec<ModelHandle>) {
        match &self.route {
            ModelRoute::Chain(members) => {
                for member in members {
                    member.push_flattened(out);
                }
            }
            _ => {
                let mut head = self.clone();
                head.successor = None;
                if !out.iter().any(|m| same_model(m, &head)) {
                    out.push(head);
                }
                if let Some(next) = &self.successor {
                    next.push_flattened(out);
                }
            }
        }
    }

    /// Whether every member calls tools natively. All, not any: the
    /// transport is picked once and the system prompt is written to match
    /// it.
    pub fn supports_native_tools(&self) -> bool {
        let members = self.flatten();
        !members.is_empty() && members.iter().all(|m| m.capabilities.tools == ToolSupport::Native)
    }

    /// Whether the chain has *any* tool support (fenced or native).
    pub fn supports_tools(&self) -> bool {
        let members = self.flatten();
        !members.is_empty() && members.iter().all(|m| m.capabilities.tools != ToolSupport::None)
    }

    /// The smallest known context window in the chain, or `None`.
    pub fn context_length(&self) -> Option<u64> {
        let known: Vec<u64> = self
            .flatten()
            .iter()
            .filter_map(|m| (m.context_len > 0).then_some(m.context_len as u64))
            .collect();
        known.iter().copied().min()
    }

    /// Whether spend stays measurable however far the chain is walked. One
    /// unpriced member is enough to answer no (D88).
    pub fn can_price(&self) -> bool {
        let members = self.flatten();
        !members.is_empty() && members.iter().all(|m| m.pricing.is_some())
    }

    /// The price of the member at `index`.
    pub fn price_at(&self, index: usize) -> Option<Pricing> {
        self.flatten().get(index).and_then(|m| m.pricing.clone())
    }

    /// `gguf:qwen3-8b → openai:gpt-4o` — the chain as the canvas reads it.
    pub fn describe_chain(&self) -> String {
        let members = self.flatten();
        if members.is_empty() {
            return "<no model>".into();
        }
        members.iter().map(|m| m.label()).collect::<Vec<_>>().join(" → ")
    }
}

/// Two handles naming the same model, for deduplication.
///
/// Falling back from a model to itself is the one arrangement that is
/// certainly useless: the failure that exhausted the retries would simply
/// happen again.
fn same_model(a: &ModelHandle, b: &ModelHandle) -> bool {
    match (&a.route, &b.route) {
        (ModelRoute::Pool { pool: pa, .. }, ModelRoute::Pool { pool: pb, .. }) => pa == pb,
        (ModelRoute::Endpoint(ea), ModelRoute::Endpoint(eb)) => ea.url() == eb.url() && a.alias == b.alias,
        _ => false,
    }
}

/// One handle standing for all of `handles`, tried in the order given.
/// `None` when nothing usable was passed: an unconnected endpoint upstream
/// must not become an empty chain that fails at the agent instead of here.
pub fn build_chain(handles: Vec<ModelHandle>) -> Option<ModelHandle> {
    let mut flat: Vec<ModelHandle> = Vec::new();
    for handle in handles.iter().filter(|h| h.is_wired()) {
        for member in handle.flatten() {
            if !flat.iter().any(|m| same_model(m, &member)) {
                flat.push(member);
            }
        }
    }
    match flat.len() {
        0 => None,
        1 => Some(flat.remove(0)),
        _ => Some(ModelHandle::chain(flat)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::endpoint::EndpointSpec;

    fn local(name: &str) -> ModelHandle {
        ModelHandle { alias: name.into(), ..ModelHandle::pool("p1", None) }
    }

    fn remote(name: &str) -> ModelHandle {
        ModelHandle::endpoint(EndpointSpec::openai("http://localhost:1234"), name)
    }

    #[test]
    fn a_pool_handle_labels_as_a_gguf() {
        let handle = ModelHandle::pool("p1", Some(PathBuf::from("C:\\models\\qwen3-8b.gguf")));
        assert_eq!(handle.label(), "gguf:qwen3-8b.gguf");
        assert!(handle.is_wired());
        assert_eq!(handle.pool_id(), Some("p1"));
    }

    #[test]
    fn an_endpoint_handle_labels_by_provider() {
        let mut spec = EndpointSpec::openai("https://openrouter.ai/api/v1");
        spec.provider = "openrouter".into();
        let handle = ModelHandle::endpoint(spec, "openai/gpt-4o");
        assert_eq!(handle.label(), "openrouter:gpt-4o");
        assert_eq!(handle.describe_chain(), "openrouter:gpt-4o");
    }

    #[test]
    fn an_unwired_handle_names_nothing() {
        assert!(!ModelHandle::default().is_wired());
        assert_eq!(ModelHandle::default().flatten().len(), 0);
        assert_eq!(ModelHandle::default().describe_chain(), "<no model>");
    }

    #[test]
    fn a_chain_flattens_once_and_drops_duplicates() {
        let chain = ModelHandle::chain(vec![local("a"), remote("b"), local("a")]);
        let flat = chain.flatten();
        assert_eq!(flat.len(), 2);
        assert_eq!(chain.describe_chain(), "gguf:a → custom:b");
    }

    #[test]
    fn a_successor_is_the_single_step_chain() {
        let mut primary = remote("primary");
        primary.successor = Some(Box::new(remote("backup")));
        assert_eq!(primary.flatten().len(), 2);
        assert_eq!(primary.describe_chain(), "custom:primary → custom:backup");
        // A chain of the two is not doubled.
        let chain = ModelHandle::chain(vec![primary.clone(), remote("backup")]);
        assert_eq!(chain.flatten().len(), 2);
    }

    #[test]
    fn build_chain_keeps_the_wiring_order() {
        let built = build_chain(vec![local("a"), remote("b")]).unwrap();
        assert_eq!(built.describe_chain(), "gguf:a → custom:b");
        assert!(build_chain(vec![ModelHandle::default()]).is_none());
        let single = build_chain(vec![local("only")]).unwrap();
        assert_eq!(single.flatten().len(), 1);
    }

    #[test]
    fn tools_are_native_only_when_every_member_is() {
        let mut a = remote("a");
        a.capabilities.tools = ToolSupport::Native;
        let mut b = remote("b");
        b.capabilities.tools = ToolSupport::Fenced;
        assert!(a.supports_native_tools());
        assert!(!ModelHandle::chain(vec![a.clone(), b.clone()]).supports_native_tools());
        assert!(ModelHandle::chain(vec![a.clone(), b]).supports_tools());
    }

    #[test]
    fn the_context_window_is_the_smallest_known() {
        let mut a = remote("a");
        a.context_len = 32768;
        let mut b = remote("b");
        b.context_len = 8192;
        assert_eq!(ModelHandle::chain(vec![a, b]).context_length(), Some(8192));
        let mut unknown = remote("c");
        unknown.context_len = 0;
        assert_eq!(unknown.context_length(), None);
        assert_eq!(
            ModelHandle::chain(vec![unknown, ModelHandle { context_len: 4096, ..remote("d") }])
                .context_length(),
            Some(4096)
        );
    }

    #[test]
    fn a_price_only_counts_when_every_member_quotes_one() {
        let mut priced = remote("priced");
        priced.pricing = Some(Pricing::manual(1.0, 2.0));
        assert!(priced.can_price());
        assert!(!ModelHandle::chain(vec![priced.clone(), remote("free")]).can_price());
        assert_eq!(priced.price_at(0).unwrap().input_per_million, 1.0);
    }

    #[test]
    fn a_handle_round_trips_through_json() {
        let handle = ModelHandle {
            context_len: 8192,
            pricing: Some(Pricing::manual(1.0, 2.0)),
            ..ModelHandle::endpoint(EndpointSpec::openai("http://localhost:1234"), "m")
        };
        let text = serde_json::to_string(&handle).unwrap();
        assert_eq!(serde_json::from_str::<ModelHandle>(&text).unwrap(), handle);
    }
}
