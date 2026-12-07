// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.model_router` (§20, M-S10): form **D** — a declaration and a kernel.
//!
//! One agent downstream, several models upstream, and a strategy in between. A
//! cheap prompt goes to the fast pool, a proof goes to the reasoning endpoint,
//! and a person can see which one answered on the node instead of guessing from
//! the bill.
//!
//! ## The pool is the fallback node's pool
//!
//! `primary`, `fast`, `reasoning` and a `models` list, deduplicated by the
//! identity [`ModelHandle::describe_chain`] states — the same identity
//! `model_wire::build_chain` uses, so a router and a fallback chain in one graph
//! cannot disagree about whether two wires are the same model. The *slots* are
//! this node's addition: a strategy has to be able to say "the reasoning one",
//! and a chain has no names for its members. The wire value that goes out is
//! [`model_wire::to_value`]'s, because it is a `model_handle` like any other.
//!
//! ## Five strategies, each one sentence
//!
//! * `rule` — the first model whose *known* window fits the prompt (four
//!   characters a token, §6.1's estimate); else the widest known one; else the
//!   primary. It is the default because it never routes *away* from a model that
//!   can do the work.
//! * `length` — past `long_prompt_chars`, the reasoning slot; under it, the fast
//!   slot. Falls back to the primary when a slot is unwired.
//! * `keyword` — a prompt carrying one of `keywords` goes to the reasoning slot,
//!   anything else to the primary.
//! * `cost_cap` — the cheapest quoted model, or the cheapest at or under
//!   `cost_cap` when one is set. An unpriced model never wins a cost race: a
//!   router that guessed a free price would make a budget meaningless.
//! * `round_robin` — the pool in turn, one model per evaluation, kept in the
//!   node's `logic_state` so a reloaded graph continues the rotation rather than
//!   starting it again.
//!
//! ## It never guesses
//!
//! An empty pool is an error naming the port, not an empty handle: a router that
//! answered "nothing" would fail three nodes later. A strategy the declaration
//! does not list is an error too, because a saved graph that says `stratgy` is a
//! graph whose author has to be told.

use serde_json::{json, Value};
use silk_models::ModelHandle;

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::model_wire;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.model_router.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.model_router.json");

/// What is about to be asked.
pub const PROMPT_PORT: &str = "prompt";
/// The model that answers everything not routed away.
pub const PRIMARY_PORT: &str = "primary";
/// The cheap, quick model.
pub const FAST_PORT: &str = "fast";
/// The careful model.
pub const REASONING_PORT: &str = "reasoning";
/// More candidates.
pub const MODELS_PORT: &str = "models";

/// The model the strategy picked.
pub const MODEL_PORT: &str = "model";
/// What was chosen, and why.
pub const ROUTE_PORT: &str = "selected_route";

/// How the pool is read.
pub const STRATEGY_CONTROL: &str = "strategy";
/// Where `length` turns from fast to careful.
pub const LONG_CONTROL: &str = "long_prompt_chars";
/// What sends a prompt to the reasoning model.
pub const KEYWORDS_CONTROL: &str = "keywords";
/// The price ceiling `cost_cap` holds to.
pub const COST_CAP_CONTROL: &str = "cost_cap";
/// The one-line status display.
pub const STATUS_CONTROL: &str = "status";

/// The slot names the strategies speak.
pub const PRIMARY: &str = "primary";
/// The slot a short prompt goes to.
pub const FAST: &str = "fast";
/// The slot a hard prompt goes to.
pub const REASONING: &str = "reasoning";

/// The five strategies, in the declaration's order.
pub const STRATEGIES: [&str; 5] = ["rule", "length", "keyword", "cost_cap", "round_robin"];

/// The strategy that reads windows.
pub const RULE: &str = "rule";
/// The strategy that reads length.
pub const LENGTH: &str = "length";
/// The strategy that reads words.
pub const KEYWORD: &str = "keyword";
/// The strategy that reads prices.
pub const COST_CAP: &str = "cost_cap";
/// The strategy that takes turns.
pub const ROUND_ROBIN: &str = "round_robin";

/// Where `length` turns when nothing says otherwise.
pub const DEFAULT_LONG_CHARS: i64 = 2000;

/// The words that mark a prompt as hard, when nothing says otherwise.
pub const DEFAULT_KEYWORDS: &str = "prove,analyse,analyze,derive,debug,design";

/// What a token is estimated at, as `Message::estimated_tokens` states it.
pub const CHARS_PER_TOKEN: u64 = 4;

/// One candidate: which slot it was wired into, and the model.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    /// The port it arrived on: `primary`, `fast`, `reasoning`, `models`.
    pub slot: String,
    /// The model itself.
    pub handle: ModelHandle,
}

impl Candidate {
    /// `fast:gguf:qwen3-8b` — the slot and the model, as the status line says it.
    pub fn label(&self) -> String {
        format!("{}:{}", self.slot, self.handle.label())
    }
}

/// The settings a strategy reads, as the controls state them.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The strategy's name.
    pub strategy: String,
    /// Above this many characters, `length` picks the reasoning slot.
    pub long_chars: usize,
    /// The words that send a prompt to the reasoning model.
    pub keywords: Vec<String>,
    /// The price ceiling; 0 is none.
    pub cost_cap: f64,
}

/// `silk.model_router`'s registry entry.
pub const ENTRY: KindEntry =
    KindEntry { id: "silk.model_router", declaration: DECLARATION, make: new_kernel };

/// A new `silk.model_router` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(ModelRouterKernel::default())
}

/// The `silk.model_router` kernel.
#[derive(Debug, Default)]
pub struct ModelRouterKernel {
    /// How many evaluations `round_robin` has seen: the rotation's position.
    rotation: u64,
}

impl ModelRouterKernel {
    /// A router that starts the rotation at its first model.
    pub fn new() -> Self {
        Self::default()
    }

    /// How far the rotation has turned.
    pub fn rotation(&self) -> u64 {
        self.rotation
    }
}

impl SilkKernel for ModelRouterKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let prompt = inputs.text(PROMPT_PORT)?;
        let pool = pool(inputs);
        if pool.is_empty() {
            cx.display(STATUS_CONTROL, json!("No model: wire one into `primary`."));
            return Err(NodeError::new(format!(
                "'{PRIMARY_PORT}' names no model: a router needs a pool to choose from"
            )));
        }
        let settings = settings(inputs)?;
        let chosen = choose(&pool, &prompt, &settings, self.rotation);
        if settings.strategy == ROUND_ROBIN {
            self.rotation = self.rotation.wrapping_add(1);
        }
        let candidate = &pool[chosen];

        let route = format!("{} → {}", settings.strategy, candidate.label());
        cx.display(STATUS_CONTROL, json!(&route));
        Ok(Outputs::new()
            .with(MODEL_PORT, model_wire::to_value(&candidate.handle))
            .with(ROUTE_PORT, json!(route)))
    }

    fn get_state(&self) -> Value {
        json!({"rotation": self.rotation})
    }

    fn set_state(&mut self, state: &Value) {
        if let Some(rotation) = state.get("rotation").and_then(Value::as_u64) {
            self.rotation = rotation;
        }
    }
}

/// Every model the ports name, in slot order, deduplicated by the identity a
/// model handle states.
pub fn pool(inputs: &PortValues) -> Vec<Candidate> {
    let mut out: Vec<Candidate> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for slot in [PRIMARY, FAST, REASONING] {
        add(&mut out, &mut seen, slot, inputs.get(slot));
    }
    let extra = inputs.get(MODELS_PORT).and_then(Value::as_array).cloned().unwrap_or_default();
    for entry in &extra {
        add(&mut out, &mut seen, MODELS_PORT, Some(entry));
    }
    out
}

/// One candidate, when it names a model this pool does not already hold.
///
/// A model's identity here is its wire value: two wires carrying the same route
/// serialize identically, and two pools whose files are both unnamed still
/// differ by their pool id. `ModelHandle::label` is not that identity — it is
/// what a person reads, and it says `gguf:` for two different unnamed pools.
fn add(out: &mut Vec<Candidate>, seen: &mut Vec<String>, slot: &str, value: Option<&Value>) {
    let Some(handle) = value.and_then(model_wire::from_value) else {
        return;
    };
    let key = model_wire::to_value(&handle).to_string();
    if seen.iter().any(|existing| existing == &key) {
        return;
    }
    seen.push(key);
    out.push(Candidate { slot: slot.to_string(), handle });
}

/// The controls, read as a strategy reads them.
pub fn settings(inputs: &PortValues) -> Result<Settings, NodeError> {
    let strategy = controls::text(inputs, STRATEGY_CONTROL, RULE)?.trim().to_string();
    if !STRATEGIES.contains(&strategy.as_str()) {
        return Err(NodeError::new(format!(
            "'{STRATEGY_CONTROL}' is '{strategy}', which is not one of {}",
            STRATEGIES.join(", ")
        )));
    }
    let long_chars = controls::int(inputs, LONG_CONTROL, DEFAULT_LONG_CHARS)?.clamp(1, 1_000_000) as usize;
    let keywords = controls::text(inputs, KEYWORDS_CONTROL, DEFAULT_KEYWORDS)?
        .split(',')
        .map(|word| word.trim().to_lowercase())
        .filter(|word| !word.is_empty())
        .collect();
    let cost_cap = controls::number(inputs, COST_CAP_CONTROL, 0.0)?.max(0.0);
    Ok(Settings { strategy, long_chars, keywords, cost_cap })
}

/// Which member of *pool* the strategy picks, by index.
pub fn choose(pool: &[Candidate], prompt: &str, settings: &Settings, rotation: u64) -> usize {
    if pool.is_empty() {
        return 0;
    }
    match settings.strategy.as_str() {
        LENGTH => slot(pool, if prompt.chars().count() > settings.long_chars { REASONING } else { FAST })
            .unwrap_or(0),
        KEYWORD => {
            let lowered = prompt.to_lowercase();
            let hard = settings.keywords.iter().any(|word| lowered.contains(word.as_str()));
            slot(pool, if hard { REASONING } else { PRIMARY }).unwrap_or(0)
        }
        COST_CAP => cheapest(pool, settings.cost_cap),
        ROUND_ROBIN => (rotation % pool.len() as u64) as usize,
        _ => rule(pool, prompt),
    }
}

/// The index of the first candidate wired into *slot*.
fn slot(pool: &[Candidate], slot: &str) -> Option<usize> {
    pool.iter().position(|candidate| candidate.slot == slot)
}

/// The first model whose known window fits *prompt*, else the widest known one.
fn rule(pool: &[Candidate], prompt: &str) -> usize {
    let estimate = (prompt.chars().count() as u64 / CHARS_PER_TOKEN).max(1);
    if let Some(index) =
        pool.iter().position(|candidate| candidate.handle.context_length().is_some_and(|len| len >= estimate))
    {
        return index;
    }
    let mut widest: Option<(usize, u64)> = None;
    for (index, candidate) in pool.iter().enumerate() {
        if let Some(len) = candidate.handle.context_length() {
            if widest.is_none_or(|(_, best)| len > best) {
                widest = Some((index, len));
            }
        }
    }
    widest.map_or(0, |(index, _)| index)
}

/// The cheapest quoted model, at or under *cap* when one is set.
///
/// An unpriced model is not a free one: a cost strategy that treated a missing
/// quote as zero would send every prompt to whatever forgot to declare a price.
fn cheapest(pool: &[Candidate], cap: f64) -> usize {
    let mut best: Option<(usize, f64)> = None;
    for (index, candidate) in pool.iter().enumerate() {
        let Some(pricing) = candidate.handle.pricing.as_ref() else {
            continue;
        };
        let price = pricing.input_per_million;
        if cap > 0.0 && price > cap {
            continue;
        }
        if best.is_none_or(|(_, cheapest)| price < cheapest) {
            best = Some((index, price));
        }
    }
    best.map_or(0, |(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use silk_models::Pricing;
    use std::path::PathBuf;

    fn candidate(slot: &str, name: &str, context: Option<u64>, price: Option<f64>) -> Candidate {
        let mut handle =
            ModelHandle::pool(format!("gguf:{name}"), Some(PathBuf::from(format!("{name}.gguf"))));
        if let Some(context) = context {
            handle.context_len = context as u32;
        }
        handle.pricing = price.map(|price| Pricing::manual(price, price));
        Candidate { slot: slot.to_string(), handle }
    }

    fn setup(strategy: &str) -> Settings {
        Settings {
            strategy: strategy.to_string(),
            long_chars: 1000,
            keywords: vec!["prove".into(), "debug".into()],
            cost_cap: 0.0,
        }
    }

    #[test]
    fn a_pool_keeps_the_slot_order_and_drops_a_repeated_model() {
        let inputs = PortValues::new()
            .with(PRIMARY_PORT, model_wire::to_value(&ModelHandle::pool("gguf:a", None)))
            .with(FAST_PORT, model_wire::to_value(&ModelHandle::pool("gguf:a", None)))
            .with(REASONING_PORT, model_wire::to_value(&ModelHandle::pool("gguf:b", None)));
        let pool = pool(&inputs);
        assert_eq!(pool.len(), 2, "{pool:?}");
        assert_eq!(pool[0].slot, PRIMARY);
        assert_eq!(pool[1].slot, REASONING);
    }

    #[test]
    fn the_rule_strategy_takes_the_first_window_that_fits() {
        let pool = vec![
            candidate(PRIMARY, "small", Some(1000), None),
            candidate(REASONING, "big", Some(100_000), None),
        ];
        // 8000 characters is 2000 tokens, past the small model's window.
        let long = "x".repeat(8000);
        assert_eq!(choose(&pool, &long, &setup(RULE), 0), 1);
        assert_eq!(choose(&pool, "short", &setup(RULE), 0), 0);
    }

    #[test]
    fn a_window_nobody_knows_is_not_the_widest() {
        let pool =
            vec![candidate(PRIMARY, "unknown", None, None), candidate(FAST, "known", Some(4096), None)];
        let long = "x".repeat(400_000);
        assert_eq!(choose(&pool, &long, &setup(RULE), 0), 1);
    }

    #[test]
    fn length_switches_at_the_threshold_and_falls_back_to_the_primary() {
        let pool = vec![
            candidate(PRIMARY, "p", None, None),
            candidate(FAST, "f", None, None),
            candidate(REASONING, "r", None, None),
        ];
        let long = "x".repeat(1001);
        assert_eq!(choose(&pool, &long, &setup(LENGTH), 0), 2);
        assert_eq!(choose(&pool, "x", &setup(LENGTH), 0), 1);
        let only_primary = vec![candidate(PRIMARY, "p", None, None)];
        assert_eq!(choose(&only_primary, &long, &setup(LENGTH), 0), 0);
    }

    #[test]
    fn keyword_reads_the_words_and_defaults_the_rest_to_the_primary() {
        let pool = vec![candidate(PRIMARY, "p", None, None), candidate(REASONING, "r", None, None)];
        assert_eq!(choose(&pool, "please prove this", &setup(KEYWORD), 0), 1);
        assert_eq!(choose(&pool, "say hello", &setup(KEYWORD), 0), 0);
    }

    #[test]
    fn cost_cap_takes_the_cheapest_quoted_model_under_the_ceiling() {
        let pool = vec![
            candidate(PRIMARY, "expensive", None, Some(30.0)),
            candidate(FAST, "cheap", None, Some(1.0)),
            candidate(REASONING, "unknown", None, None),
        ];
        assert_eq!(choose(&pool, "x", &setup(COST_CAP), 0), 1);
        let mut capped = setup(COST_CAP);
        capped.cost_cap = 0.5;
        // Nothing is under the cap: the primary is the answer, not a free model.
        assert_eq!(choose(&pool, "x", &capped, 0), 0);
        // An unpriced model is never the cheapest.
        let unpriced = vec![candidate(PRIMARY, "unknown", None, None)];
        assert_eq!(choose(&unpriced, "x", &setup(COST_CAP), 0), 0);
    }

    #[test]
    fn round_robin_turns_through_the_pool() {
        let pool = vec![
            candidate(PRIMARY, "a", None, None),
            candidate(FAST, "b", None, None),
            candidate(REASONING, "c", None, None),
        ];
        let turns: Vec<usize> =
            (0..4).map(|rotation| choose(&pool, "x", &setup(ROUND_ROBIN), rotation)).collect();
        assert_eq!(turns, vec![0, 1, 2, 0]);
    }

    #[test]
    fn a_strategy_the_declaration_does_not_list_is_named() {
        let inputs = PortValues::new().with(STRATEGY_CONTROL, "telepathy");
        let error = settings(&inputs).unwrap_err();
        assert!(error.message.contains("'telepathy'"), "{error}");
        assert!(settings(&PortValues::new()).unwrap().strategy == RULE);
    }
}
