// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A `model_handle` as one wire value: the vocabulary six kinds in this group
//! share (§5.1, §5.2, D45, D87, D89).
//!
//! Python's `functions/model_fallback.py` and `functions/model_endpoint.py` own
//! this vocabulary there — `build_chain`, `chain_of`, `model_label`,
//! `describe_chain`, and the `fallbacks` key a chained handle carries. It is
//! one body of rules, not five, so it is one module here too: the loader that
//! makes a handle, the three endpoint kinds that make one from a provider, and
//! the fallback node that stacks them all speak [`Handle`] and nothing else.
//!
//! ## The wire
//!
//! A map, with Python's keys, because what crosses this seam is JSON (R3):
//!
//! ```json
//! {"backend": "gguf", "pool": "gguf:qwen3-8b", "model_path": "...",
//!  "supports_tools": true, "gen_params": {...}}
//! {"backend": "openai", "model": "gpt-4o", "model_alias": "gpt-4o",
//!  "base_url": "...", "provider": "openrouter", "context_length": 128000}
//! {"backend": "openai", ..., "fallbacks": [{"backend": "gguf", ...}]}
//! ```
//!
//! Two rules it keeps, and they are the reason these keys are spelled here
//! rather than per kind:
//!
//! * **it names a resource, never holds one** (§5). Python put the live pool
//!   object under `pool` and the live client under `model`; a JSON wire cannot,
//!   so `pool` is the pool's id and `model` is the model's name. The registry
//!   resolves the name at the moment a run needs the socket;
//! * **it passes `ports::validate("model_handle", …)`**, which is Python's own
//!   rule kept word for word: a populated handle needs a `backend` and one of
//!   `model` / `pool`. A descriptor that failed its own port's validator would
//!   be refused at the wire on the canvas.
//!
//! ## A chain is as capable as its weakest link
//!
//! [`Handle::chain`] flattens nested fallbacks and drops a model that would
//! fall back to itself, and [`Handle::capabilities`] answers what the whole
//! chain can do — tools only if every member calls them natively, the smallest
//! *known* window, a price only if every member quotes one. Those are D87/D89's
//! rules; `silk-models` states the same three for [`silk_models::ModelHandle`],
//! and this module is where they hold for the JSON wire.
//!
//! ## One gap, reported rather than papered over
//!
//! `silk-models`' `ModelHandle` is the §5.2 descriptor, and its serde shape is
//! `{route: {route: "pool" | "endpoint" | "chain", …}, alias, capabilities,
//! context_len, pricing, successor}` — which does *not* carry a `backend` key
//! and so fails `ports::validate("model_handle", …)`. Nothing in the workspace
//! converts between the two yet: `weave-silk` will need that bridge (or one of
//! the two shapes will have to move), and until then these kinds emit Python's
//! shape, which is the one the port's validator accepts and the fixture harness
//! defines. Both sides of the seam are in this module, so a bridge has one
//! place to land.

use std::path::Path;

use serde_json::{json, Map, Value};

use silk_models::endpoint::{normalise_base_url, provider_for, Api};

/// What a model handle's `backend` names: the wire format, not the vendor.
///
/// Python wrote `openai` for every remote endpoint because every endpoint it
/// could reach spoke that API (§10.5's one-wire-format note). A `provider` that
/// speaks another one — an Anthropic or Gemini preset — names its own format
/// here, because that is what the client and the failure mode are chosen by.
pub fn backend_of(api: Api) -> &'static str {
    match api {
        Api::OpenAi => "openai",
        Api::Anthropic => "anthropic",
        Api::Gemini => "gemini",
        Api::Ollama => "ollama",
    }
}

/// A `model_handle` wire value.
#[derive(Clone, Debug, PartialEq)]
pub struct Handle(Map<String, Value>);

impl Handle {
    /// A remote (or separately started local) endpoint's model.
    ///
    /// `provider_key` is a preset key; an unknown one is `custom`, as Python's
    /// `provider_for` says, because the URL in the graph is what matters.
    pub fn endpoint(provider_key: &str, base_url: &str, model: &str) -> Self {
        let preset = provider_for(provider_key);
        let mut map = Map::new();
        map.insert("backend".into(), json!(backend_of(preset.api)));
        map.insert("model".into(), json!(model));
        map.insert("model_alias".into(), json!(model));
        map.insert("base_url".into(), json!(normalise_base_url(base_url)));
        map.insert("provider".into(), json!(preset.key));
        Handle(map)
    }

    /// A local `llama-server` pool, named by its id.
    ///
    /// Python carried the pool *object*; a descriptor names it, and
    /// `model_path` rides along because that is what a canvas label shows and
    /// what the registry needs to restart the pool (§10.3).
    pub fn pool(pool_id: &str, model_path: &Path) -> Self {
        let mut map = Map::new();
        map.insert("backend".into(), json!("gguf"));
        map.insert("pool".into(), json!(pool_id));
        map.insert("model_path".into(), json!(model_path.to_string_lossy()));
        Handle(map)
    }

    /// This handle with one more field; `None` removes it.
    ///
    /// The optional facts a handle carries (`pricing`, `context_length`,
    /// `supports_tools`) are only ever set when they are *known* — D25: an
    /// unknown window is not a small one, and an absent price is not free.
    #[must_use]
    pub fn with(mut self, key: &str, value: Value) -> Self {
        self.0.insert(key.to_string(), value);
        self
    }

    /// The handle a wire value carries, when it is usable.
    ///
    /// Python's `_is_handle`, and stricter than the port's validator on
    /// purpose: the validator accepts absence, because an unwired port must not
    /// be invalid by its own type's definition, while this asks whether there
    /// is something to *run*.
    pub fn of(value: &Value) -> Option<Self> {
        let map = value.as_object()?;
        let backend = map.get("backend")?.as_str()?;
        if backend.trim().is_empty() {
            return None;
        }
        if !(map.contains_key("model") || map.contains_key("pool")) {
            return None;
        }
        Some(Handle(map.clone()))
    }

    /// The wire value.
    pub fn to_value(&self) -> Value {
        Value::Object(self.0.clone())
    }

    /// Every key, in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &Value)> {
        self.0.iter()
    }

    /// The `backend` name (`gguf`, `openai`, …).
    pub fn backend(&self) -> &str {
        self.0.get("backend").and_then(Value::as_str).unwrap_or("")
    }

    /// The pool this handle names, when it names one.
    pub fn pool_id(&self) -> Option<&str> {
        self.0.get("pool").and_then(Value::as_str)
    }

    /// The model's own name on its endpoint, when it has one.
    pub fn model(&self) -> Option<&str> {
        self.0.get("model").and_then(Value::as_str)
    }

    /// `<provider>:<name>` — the provider (else the backend) first, because a
    /// local pool and a paid endpoint have different failure modes and a
    /// different bill.
    ///
    /// This is Python's `model_label` with one spelling tightened: Python
    /// always wrote the *wire format* (`openai`), which reads the same for a
    /// vLLM server and for OpenRouter. Naming the preset says which of the two
    /// bills a failure happens on, and it is the spelling `silk-models`
    /// (`ModelHandle::label`) already uses, so a chain reads the same on both
    /// sides of the seam.
    pub fn label(&self) -> String {
        let head = self
            .0
            .get("provider")
            .and_then(Value::as_str)
            .filter(|provider| !provider.is_empty())
            .unwrap_or_else(|| self.backend());
        let alias = self
            .0
            .get("model_alias")
            .or_else(|| self.0.get("model_name"))
            .or_else(|| self.0.get("model_path"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let name = alias.rsplit(['/', '\\']).next().unwrap_or("");
        if name.is_empty() {
            head.to_string()
        } else {
            format!("{head}:{name}")
        }
    }

    /// The context window, when this handle knows it. `0` and absent are both
    /// "unknown" (D25).
    pub fn context_length(&self) -> Option<i64> {
        self.0.get("context_length").and_then(Value::as_i64).filter(|window| *window > 0)
    }

    /// Whether this model calls tools natively, as opposed to never.
    pub fn supports_tools(&self) -> bool {
        self.0.get("supports_tools").is_some_and(crate::kinds::controls::truthy)
    }

    /// Whether this member quotes a price (D88).
    pub fn priced(&self) -> bool {
        self.0.get("pricing").is_some_and(|price| !price.is_null())
    }

    /// What makes two handles the same *model*, for deduplication.
    ///
    /// Python used the client object's identity, because two nodes pointing at
    /// one endpoint produced two dicts around one client. A wire has no object
    /// identity, so the same question is asked of the route: the pool id, or
    /// the endpoint's URL and model name.
    pub fn key(&self) -> String {
        match self.pool_id() {
            Some(pool) => format!("pool:{pool}"),
            None => format!(
                "endpoint:{}:{}",
                self.0.get("base_url").and_then(Value::as_str).unwrap_or(""),
                self.model().unwrap_or("")
            ),
        }
    }

    /// The next members to try, in order, when this one fails for good.
    pub fn fallbacks(&self) -> Vec<Handle> {
        self.0
            .get("fallbacks")
            .and_then(Value::as_array)
            .map(|members| members.iter().filter_map(Handle::of).collect())
            .unwrap_or_default()
    }

    /// This handle as the list of models to try, in order (Python's
    /// `chain_of`).
    ///
    /// The head is this handle with `fallbacks` stripped, so the engine never
    /// re-reads a chain out of a member it is already walking. A plain handle
    /// flattens to one element, which is what lets every caller treat "has a
    /// fallback" as the general case.
    pub fn flatten(&self) -> Vec<Handle> {
        let mut out = Vec::new();
        self.push_flattened(&mut out);
        out
    }

    fn push_flattened(&self, out: &mut Vec<Handle>) {
        let mut head = self.clone();
        head.0.remove("fallbacks");
        if !out.iter().any(|seen| seen.key() == head.key()) {
            out.push(head);
        }
        for next in self.fallbacks() {
            next.push_flattened(out);
        }
    }

    /// One handle standing for all of *handles*, tried in the order given
    /// (Python's `build_chain`).
    ///
    /// `None` when nothing usable was passed: an unconnected endpoint upstream
    /// must not become an empty chain that fails at the agent instead of here.
    /// Nested chains are flattened and duplicates dropped, so two fallback
    /// nodes in series compose the way the canvas reads them.
    pub fn chain(handles: Vec<Handle>) -> Option<Handle> {
        let mut flat: Vec<Handle> = Vec::new();
        for member in handles.iter().flat_map(Handle::flatten) {
            if !flat.iter().any(|seen| seen.key() == member.key()) {
                flat.push(member);
            }
        }
        let mut head = flat.first()?.clone();
        head.0.remove("fallbacks");
        let rest: Vec<Value> = flat.iter().skip(1).map(Handle::to_value).collect();
        if !rest.is_empty() {
            head.0.insert("fallbacks".into(), Value::Array(rest));
        }
        Some(head)
    }

    /// `gguf:qwen3-8b → openai:gpt-4o` — the chain as the canvas reads it.
    pub fn describe_chain(&self) -> String {
        let members = self.flatten();
        if members.is_empty() {
            return "<no model>".into();
        }
        members.iter().map(Handle::label).collect::<Vec<_>>().join(" → ")
    }

    /// What the chain can do, as the sentence the status line shows (Python's
    /// `describe_capabilities`).
    ///
    /// Written as the *intersection*, and phrased so a lost capability reads as
    /// a consequence rather than a fault: someone who wired a fence-only local
    /// model behind a native-tools gateway has not made a mistake, they have
    /// made a trade, and the line should let them see it and decide.
    pub fn capabilities(&self) -> String {
        let members = self.flatten();
        if members.len() < 2 {
            return String::new();
        }
        let tools = if members.iter().all(Handle::supports_tools) {
            "native tool calling".to_string()
        } else {
            "tool fences (not every model here takes a tools field)".to_string()
        };
        let window: Vec<i64> = members.iter().filter_map(Handle::context_length).collect();
        let context = match window.iter().min() {
            Some(smallest) => format!("context {} (the smallest in the chain)", thousands(*smallest)),
            None => "context unknown".to_string(),
        };
        let price = if members.iter().all(Handle::priced) {
            "priced".to_string()
        } else {
            "unpriced -- a cost budget cannot bind on this chain".to_string()
        };
        [tools, context, price].join(" - ")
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

    fn local(name: &str) -> Handle {
        Handle::pool("gguf:p1", Path::new(name))
    }

    fn remote(name: &str) -> Handle {
        Handle::endpoint("custom", "http://localhost:1234", name)
    }

    #[test]
    fn a_pool_handle_names_its_pool_and_labels_as_a_gguf() {
        let handle = Handle::pool("gguf:qwen3-8b", Path::new(r"C:\models\qwen3-8b.gguf"));
        assert_eq!(handle.pool_id(), Some("gguf:qwen3-8b"));
        assert_eq!(handle.label(), "gguf:qwen3-8b.gguf");
        assert_eq!(handle.to_value()["backend"], "gguf");
        assert!(Handle::of(&handle.to_value()).is_some());
    }

    #[test]
    fn an_endpoint_handle_normalises_its_url_and_names_its_provider() {
        let handle = Handle::endpoint("openrouter", " https://openrouter.ai/api/v1/ ", "gpt-4o");
        assert_eq!(handle.to_value()["base_url"], "https://openrouter.ai/api/v1");
        assert_eq!(handle.to_value()["provider"], "openrouter");
        assert_eq!(handle.label(), "openrouter:gpt-4o");
        // A bare host gains /v1, as normalise_base_url says.
        assert_eq!(
            Handle::endpoint("lmstudio", "http://localhost:1234", "m").to_value()["base_url"],
            "http://localhost:1234/v1"
        );
        // An unknown preset is custom, not an error.
        assert_eq!(Handle::endpoint("nonsense", "http://x/v1", "m").to_value()["provider"], "custom");
    }

    #[test]
    fn a_backend_names_the_wire_format_the_provider_speaks() {
        assert_eq!(Handle::endpoint("openrouter", "http://x/v1", "m").backend(), "openai");
        assert_eq!(Handle::endpoint("anthropic", "http://x/v1", "m").backend(), "anthropic");
        assert_eq!(Handle::endpoint("gemini", "http://x/v1", "m").backend(), "gemini");
    }

    #[test]
    fn an_unusable_value_is_not_a_handle() {
        assert!(Handle::of(&Value::Null).is_none());
        assert!(Handle::of(&json!({})).is_none());
        // The port's validator accepts an empty handle; running one needs a route.
        assert!(Handle::of(&json!({"backend": "gguf"})).is_none());
        assert!(Handle::of(&json!({"backend": "", "model": "m"})).is_none());
        assert!(Handle::of(&json!({"backend": "gguf", "pool": "p"})).is_some());
        assert!(Handle::of(&json!({"backend": "openai", "model": "m"})).is_some());
    }

    #[test]
    fn a_chain_flattens_nested_fallbacks_and_drops_a_model_that_repeats() {
        let primary = remote("primary");
        let backup = local("backup.gguf");
        let inner = Handle::chain(vec![backup.clone(), remote("third")]).unwrap();
        let outer = Handle::chain(vec![primary.clone(), inner]).unwrap();
        assert_eq!(outer.flatten().len(), 3);
        assert_eq!(outer.describe_chain(), "custom:primary → gguf:backup.gguf → custom:third");
        // The same model twice is one member: the failure that exhausted the
        // retries would simply happen again.
        let doubled = Handle::chain(vec![primary.clone(), primary]).unwrap();
        assert_eq!(doubled.flatten().len(), 1);
        assert!(doubled.to_value().get("fallbacks").is_none(), "one member is not a chain");
    }

    #[test]
    fn nothing_usable_builds_no_chain() {
        assert!(Handle::chain(vec![]).is_none());
        let one = Handle::chain(vec![local("only.gguf")]).unwrap();
        assert_eq!(one.flatten().len(), 1);
        assert!(one.to_value().get("fallbacks").is_none());
    }

    #[test]
    fn the_head_carries_the_rest_under_fallbacks() {
        let chain = Handle::chain(vec![remote("a"), local("b.gguf")]).unwrap();
        assert_eq!(chain.backend(), "openai", "the head's own route stays the head");
        assert_eq!(chain.fallbacks().len(), 1);
        assert_eq!(chain.fallbacks()[0].backend(), "gguf");
    }

    #[test]
    fn the_capability_line_is_the_intersection_in_pythons_words() {
        let mut both = remote("a");
        both.0.insert("supports_tools".into(), json!(true));
        both.0.insert("context_length".into(), json!(32768));
        both.0.insert("pricing".into(), json!({"input": 1, "output": 2}));

        let mut smaller = local("b.gguf");
        smaller.0.insert("supports_tools".into(), json!(true));
        smaller.0.insert("context_length".into(), json!(8192));
        smaller.0.insert("pricing".into(), json!({"input": 0, "output": 0}));

        let chain = Handle::chain(vec![both.clone(), smaller.clone()]).unwrap();
        assert_eq!(
            chain.capabilities(),
            "native tool calling - context 8,192 (the smallest in the chain) - priced"
        );

        let mut fenced = smaller;
        fenced.0.insert("supports_tools".into(), json!(false));
        fenced.0.remove("pricing");
        let mixed = Handle::chain(vec![both, fenced]).unwrap();
        assert_eq!(
            mixed.capabilities(),
            "tool fences (not every model here takes a tools field) - context 8,192 (the \
             smallest in the chain) - unpriced -- a cost budget cannot bind on this chain"
        );
        // One model is not a chain, so it has nothing to promise.
        assert_eq!(remote("solo").capabilities(), "");
    }

    #[test]
    fn an_unknown_window_is_not_a_small_one() {
        let mut unknown = remote("a");
        unknown.0.insert("context_length".into(), json!(0));
        let mut known = remote("b");
        known.0.insert("context_length".into(), json!(4096));
        let chain = Handle::chain(vec![unknown, known]).unwrap();
        assert!(chain.capabilities().contains("context 4,096"));
        assert_eq!(thousands(1_048_576), "1,048,576");
        assert_eq!(thousands(0), "0");
    }
}
