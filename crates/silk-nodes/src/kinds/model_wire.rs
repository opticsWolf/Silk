// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A `model_handle` as one wire value: the vocabulary this group of kinds shares
//! (§5.1, §5.2, D45, D87, D89).
//!
//! Python's `functions/model_fallback.py` and `functions/model_endpoint.py` own
//! this vocabulary there — `build_chain`, `chain_of`, `model_label`,
//! `describe_chain`, and the `fallbacks` key a chained handle carries. It is one
//! body of rules, not five, so it is one module here too: the loader that makes a
//! handle, the three endpoint kinds that make one from a provider, and the
//! fallback node that stacks them all speak [`ModelHandle`] and nothing else.
//!
//! ## One type, and it is `silk-models`'
//!
//! The port carries [`silk_models::ModelHandle`] — the §5.2 descriptor: a
//! `route` (a pool, an endpoint or a chain of them), an `alias`, what the model
//! can do, its window, its price and its successor. That type is the *only*
//! model handle in the workspace; this module is where a node turns one into
//! JSON and back, and nowhere in `silk-nodes` is a second spelling of it.
//!
//! Its own serde shape is the wire shape:
//!
//! ```json
//! {"route": {"route": "pool", "pool": "gguf:qwen3-8b",
//!            "model_path": "C:\\models\\qwen3-8b.gguf"},
//!  "alias": "", "capabilities": {"tools": "native", "context_length": 32768},
//!  "context_len": 32768}
//! {"route": {"route": "endpoint", "provider": "openrouter",
//!            "base_url": "https://openrouter.ai/api/v1", "api": "open_ai"},
//!  "alias": "openai/gpt-4o", "context_len": 128000}
//! {"route": {"route": "pool", …}, "successor": {"route": {"route": "endpoint", …}}}
//! ```
//!
//! The last line is how a chain goes on a wire, and it is not the `route` shape:
//! `ModelRoute::Chain(Vec<ModelHandle>)` holds a *sequence*, and an internally
//! tagged enum (`#[serde(tag = "route")]`) can only tag a map, so serde cannot
//! put one in JSON at all. A chain is therefore written the way the type
//! already models a one-step fallback — [`ModelHandle::successor`] — linked
//! once per member; [`ModelHandle::flatten`] reads it back as the same list of
//! models to try in order, so nothing downstream needs to know which spelling
//! it was handed. [`build_chain`] is the only place that shape is built.
//!
//! ## A chain is as capable as its weakest link
//!
//! [`capabilities_summary`] answers what the whole chain can do — tools only if
//! every member calls them natively, the smallest *known* window, a price only
//! if every member quotes one. Those are D87/D89's rules, and they are stated
//! once for the type (`ModelHandle::supports_native_tools`, `context_length`,
//! `can_price`) and once in Python's words here, for the status line.
//!
//! ## It names a resource, never holds one
//!
//! Python put the live pool object under `pool` and the live client under
//! `model`; a JSON wire cannot (§5), so a pool handle names the pool's id and an
//! endpoint handle names where the model listens. The registry resolves the
//! name at the moment a run needs the socket, so a saved graph stays a saved
//! graph.

use std::path::Path;

use serde_json::Value;

use silk_models::endpoint::{provider_for, EndpointSpec};
use silk_models::{ModelHandle, ModelRoute, ToolSupport};

/// A local `llama-server` pool, named by its id.
///
/// `model_path` rides along because that is what a canvas label shows and what
/// the registry needs to restart the pool (§10.3); `pool_id` is
/// `gguf_pool::pool_id`'s own string, so the pool a loader starts and the pool
/// its handle names are the same by construction.
pub fn pool(pool_id: &str, model_path: Option<&Path>) -> ModelHandle {
    ModelHandle::pool(pool_id, model_path.map(Path::to_path_buf))
}

/// A remote (or separately started local) endpoint's model.
///
/// `provider_key` is a preset key; an unknown one is `custom`, as Python's
/// `provider_for` says, because the URL in the graph is what matters. The
/// preset also decides the wire format, which is the one thing a client is
/// chosen by.
pub fn endpoint(provider_key: &str, base_url: &str, model: &str) -> ModelHandle {
    let preset = provider_for(provider_key);
    let mut spec = EndpointSpec::openai(base_url);
    spec.provider = preset.key.to_string();
    spec.api = preset.api;
    ModelHandle::endpoint(spec, model)
}

/// The handle *value* carries, when it is one something can run with.
///
/// Stricter than `ports::validate("model_handle", …)` on purpose: the validator
/// accepts absence, because an unwired port must not be invalid by its own
/// type's definition, while this asks whether there is something to *generate*
/// with ([`ModelHandle::is_wired`]).
pub fn from_value(value: &Value) -> Option<ModelHandle> {
    let handle: ModelHandle = serde_json::from_value(value.clone()).ok()?;
    handle.is_wired().then_some(handle)
}

/// The wire value of *handle*; `Null` when it names no model at all.
///
/// A `route: chain` handle is written as the linked successors the wire can
/// carry (see the module note); everything else is the type's own JSON, so
/// there is no second shape to keep in step.
pub fn to_value(handle: &ModelHandle) -> Value {
    match link(handle.flatten()) {
        Some(wire) => serde_json::to_value(wire).expect("a model handle is JSON"),
        None => Value::Null,
    }
}

/// *members*, in order, as one handle: the first is the route, the rest are its
/// successors.
fn link(mut members: Vec<ModelHandle>) -> Option<ModelHandle> {
    let mut tail: Option<Box<ModelHandle>> = None;
    while let Some(mut member) = members.pop() {
        member.successor = tail;
        tail = Some(Box::new(member));
    }
    tail.map(|handle| *handle)
}

/// One handle standing for all of *handles*, tried in the order given (Python's
/// `build_chain`).
///
/// `None` when nothing usable was passed: an unconnected endpoint upstream must
/// not become an empty chain that fails at the agent instead of here. Nested
/// chains are flattened and a model that would fall back to itself is dropped by
/// [`ModelHandle::flatten`] — the type states that rule once, so it is not
/// restated here — and two fallback nodes in series compose the way the canvas
/// reads them.
pub fn build_chain(handles: &[ModelHandle]) -> Option<ModelHandle> {
    let members: Vec<ModelHandle> =
        handles.iter().filter(|handle| handle.is_wired()).flat_map(ModelHandle::flatten).collect();
    // Linked first so the type's own deduplication answers across the members
    // handed in, not just within each one.
    let deduplicated = link(members)?.flatten();
    link(deduplicated)
}

/// `gguf:qwen3-8b → openai:gpt-4o` — the chain as the canvas reads it.
pub fn describe_chain(handle: &ModelHandle) -> String {
    handle.describe_chain()
}

/// What the chain can do, as the sentence the status line shows (Python's
/// `describe_capabilities`).
///
/// Written as the *intersection*, and phrased so a lost capability reads as a
/// consequence rather than a fault: someone who wired a fence-only local model
/// behind a native-tools gateway has not made a mistake, they have made a trade,
/// and the line should let them see it and decide. One model is not a chain, so
/// it promises nothing and this is empty.
pub fn capabilities_summary(handle: &ModelHandle) -> String {
    let members = handle.flatten();
    if members.len() < 2 {
        return String::new();
    }
    let tools = if members.iter().all(|member| member.capabilities.tools == ToolSupport::Native) {
        "native tool calling".to_string()
    } else {
        "tool fences (not every model here takes a tools field)".to_string()
    };
    let window: Vec<i64> =
        members.iter().filter_map(|member| member.context_length().map(|known| known as i64)).collect();
    let context = match window.iter().min() {
        Some(smallest) => format!("context {} (the smallest in the chain)", thousands(*smallest)),
        None => "context unknown".to_string(),
    };
    let price = if members.iter().all(|member| member.pricing.is_some()) {
        "priced".to_string()
    } else {
        "unpriced -- a cost budget cannot bind on this chain".to_string()
    };
    [tools, context, price].join(" - ")
}

/// The first member of *handle*'s chain that names a `llama-server` pool.
///
/// What `silk.pool_monitor` reports on: a chain of pools has one pool behind its
/// first member, and an endpoint names none at all.
pub fn pool_member(handle: &ModelHandle) -> Option<ModelHandle> {
    handle.flatten().into_iter().find(|member| member.pool_id().is_some())
}

/// Whether *handle* is a local pool, which is the one route that carries the
/// model file's own path.
pub fn is_local_pool(handle: &ModelHandle) -> bool {
    matches!(handle.route, ModelRoute::Pool { .. })
}

/// The model file a pool handle names, when it names one.
pub fn model_path(handle: &ModelHandle) -> Option<&Path> {
    match &handle.route {
        ModelRoute::Pool { model_path, .. } => model_path.as_deref(),
        _ => None,
    }
}

/// `4096` → `4,096`: Python's `f"{value:,}"`, which the capability line uses.
pub(crate) fn thousands(value: i64) -> String {
    let digits = value.unsigned_abs().to_string();
    let mut out = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    if value < 0 {
        format!("-{out}")
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use silk_models::Pricing;

    fn local(name: &str) -> ModelHandle {
        pool("gguf:p1", Some(Path::new(name)))
    }

    fn remote(name: &str) -> ModelHandle {
        endpoint("custom", "http://localhost:1234", name)
    }

    #[test]
    fn a_pool_handle_names_its_pool_and_labels_as_a_gguf() {
        let handle = pool("gguf:qwen3-8b", Some(Path::new(r"C:\models\qwen3-8b.gguf")));
        assert_eq!(handle.pool_id(), Some("gguf:qwen3-8b"));
        assert_eq!(handle.label(), "gguf:qwen3-8b.gguf");
        assert_eq!(model_path(&handle), Some(Path::new(r"C:\models\qwen3-8b.gguf")));
        assert!(is_local_pool(&handle));
        assert_eq!(to_value(&handle)["route"]["route"], "pool");
        // A handle with no file still names its pool, which is what pool_monitor reads.
        assert_eq!(to_value(&local("b.gguf"))["route"]["pool"], "gguf:p1");
    }

    #[test]
    fn an_endpoint_handle_normalises_its_url_and_names_its_provider() {
        let handle = endpoint("openrouter", " https://openrouter.ai/api/v1/ ", "gpt-4o");
        let value = to_value(&handle);
        assert_eq!(value["route"]["base_url"], "https://openrouter.ai/api/v1");
        assert_eq!(value["route"]["provider"], "openrouter");
        assert_eq!(value["alias"], "gpt-4o");
        assert_eq!(handle.label(), "openrouter:gpt-4o");
        // A bare host gains /v1, as normalise_base_url says.
        assert_eq!(
            to_value(&endpoint("lmstudio", "http://localhost:1234", "m"))["route"]["base_url"],
            "http://localhost:1234/v1"
        );
        // An unknown preset is custom, not an error.
        assert_eq!(to_value(&endpoint("nonsense", "http://x/v1", "m"))["route"]["provider"], "custom");
        assert!(!is_local_pool(&handle), "an endpoint is nobody's pool");
        assert_eq!(pool_member(&handle), None);
    }

    #[test]
    fn the_presets_own_wire_format_is_kept() {
        assert_eq!(to_value(&endpoint("openrouter", "http://x/v1", "m"))["route"]["api"], "open_ai");
        assert_eq!(to_value(&endpoint("anthropic", "http://x/v1", "m"))["route"]["api"], "anthropic");
        assert_eq!(to_value(&endpoint("gemini", "http://x/v1", "m"))["route"]["api"], "gemini");
    }

    #[test]
    fn an_unusable_value_is_not_a_handle() {
        assert_eq!(from_value(&Value::Null), None);
        assert_eq!(from_value(&json!({})), None);
        // Python's dict, which the wire no longer carries: no route, nothing to run.
        assert_eq!(from_value(&json!({"backend": "gguf", "pool": "p"})), None);
        // A route that names nothing.
        assert_eq!(from_value(&json!({"route": {"route": "pool", "pool": ""}})), None);
        assert_eq!(from_value(&json!({"route": {"route": "chain"}})), None);
        // A route this build does not know.
        assert_eq!(from_value(&json!({"route": {"route": "telepathy", "pool": "p"}})), None);
        assert!(from_value(&json!({"route": {"route": "pool", "pool": "p"}})).is_some());
        assert!(from_value(&to_value(&remote("m"))).is_some());
    }

    #[test]
    fn a_value_round_trips_through_the_wire() {
        let handle =
            ModelHandle { context_len: 8192, pricing: Some(Pricing::manual(1.0, 2.0)), ..remote("m") };
        assert_eq!(from_value(&to_value(&handle)), Some(handle));
    }

    #[test]
    fn a_chain_is_its_members_linked_as_successors() {
        // `ModelRoute::Chain` holds a sequence, which an internally tagged enum
        // cannot put in JSON; a chain is therefore the successor link, and it is
        // the same list of models to try once flattened.
        let chain = build_chain(&[remote("primary"), local("backup.gguf")]).unwrap();
        let value = to_value(&chain);
        assert_eq!(value["route"]["route"], "endpoint", "the head keeps the primary's route");
        assert_eq!(value["successor"]["route"]["route"], "pool");
        assert_eq!(from_value(&value).map(|back| back.describe_chain()), Some(chain.describe_chain()));
        assert_eq!(chain.describe_chain(), "custom:primary → gguf:backup.gguf");
        assert_eq!(describe_chain(&chain), chain.describe_chain());
    }

    #[test]
    fn a_nested_chain_composes_and_drops_a_model_that_repeats() {
        let primary = remote("primary");
        let inner = build_chain(&[local("backup.gguf"), remote("third")]).unwrap();
        let outer = build_chain(&[primary.clone(), inner]).unwrap();
        assert_eq!(outer.flatten().len(), 3);
        assert_eq!(outer.describe_chain(), "custom:primary → gguf:backup.gguf → custom:third");
        // The same model twice is one member: the failure that exhausted the
        // retries would simply happen again.
        let doubled = build_chain(&[primary.clone(), primary]).unwrap();
        assert_eq!(doubled.flatten().len(), 1);
        assert!(to_value(&doubled).get("successor").is_none(), "one member is not a chain");
    }

    #[test]
    fn nothing_usable_builds_no_chain() {
        assert_eq!(build_chain(&[]), None);
        assert_eq!(build_chain(&[ModelHandle::default()]), None, "an unwired handle is not a member");
        let one = build_chain(&[local("only.gguf")]).unwrap();
        assert_eq!(one.flatten().len(), 1);
        assert!(to_value(&one).get("successor").is_none());
    }

    #[test]
    fn the_capability_line_is_the_intersection_in_pythons_words() {
        let mut both = remote("a");
        both.capabilities.tools = ToolSupport::Native;
        both.context_len = 32_768;
        both.pricing = Some(Pricing::manual(1.0, 2.0));

        let mut smaller = local("b.gguf");
        smaller.capabilities.tools = ToolSupport::Native;
        smaller.context_len = 8192;
        smaller.pricing = Some(Pricing::manual(0.0, 0.0));

        let chain = build_chain(&[both.clone(), smaller.clone()]).unwrap();
        assert_eq!(
            capabilities_summary(&chain),
            "native tool calling - context 8,192 (the smallest in the chain) - priced"
        );

        let mut fenced = smaller;
        fenced.capabilities.tools = ToolSupport::Fenced;
        fenced.pricing = None;
        let mixed = build_chain(&[both, fenced]).unwrap();
        assert_eq!(
            capabilities_summary(&mixed),
            "tool fences (not every model here takes a tools field) - context 8,192 (the smallest in \
             the chain) - unpriced -- a cost budget cannot bind on this chain"
        );
        // One model is not a chain, so it has nothing to promise.
        assert_eq!(capabilities_summary(&remote("solo")), "");
    }

    #[test]
    fn an_unknown_window_is_not_a_small_one() {
        let mut unknown = remote("a");
        unknown.context_len = 0;
        let mut known = remote("b");
        known.context_len = 4096;
        let chain = build_chain(&[unknown, known]).unwrap();
        assert!(capabilities_summary(&chain).contains("context 4,096"));
        assert_eq!(thousands(1_048_576), "1,048,576");
        assert_eq!(thousands(0), "0");
    }

    #[test]
    fn a_chain_of_pools_reports_its_first_one() {
        let chain = build_chain(&[local("a.gguf"), local("b.gguf")]).unwrap();
        assert_eq!(
            pool_member(&chain).and_then(|member| member.pool_id().map(str::to_string)).as_deref(),
            Some("gguf:p1")
        );
        assert_eq!(pool_member(&remote("m")), None);
    }
}
