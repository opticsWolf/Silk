// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.contract_net` (§20, M-S10): form **D** — a declaration and a kernel.
//!
//! The Contract Net Protocol, in one node: announce the task, collect a bid per
//! bidder, award the contract, and let the winner do the work.
//!
//! ## Two ways to bid, one way to award
//!
//! * **with a model.** Every candidate's offer is written by it — one short
//!   prompt per bidder, telling it who it is and what it is good at — so the
//!   offers read like proposals rather than like labels.
//! * **without one.** The deterministic capability score alone: this is the
//!   mode a graph runs in a test, a CLI and a first draft, and it needs no
//!   socket at all.
//!
//! The **award** is the same in both cases, and that is the important part: an
//! award that depended on which mode ran would make the topology untestable and
//! the outcome unreadable. [`score`] is stated once — how well the bidders'
//! skills match the task's words, minus what they charge — and every bid row
//! carries it, so a person can check the arithmetic on the node.
//!
//! ## What a bidder is
//!
//! A name, or `{name, capabilities, cost}`: `capabilities` is a list of skill
//! words ("code", "docs", "review") and `cost` is what the bidder charges on an
//! arbitrary scale (default 0). A bare name bids 0 on an empty skill set, which
//! keeps the node usable as a plain "first one takes it" fan-out — the ties go
//! to whoever was listed first, which is the order the person wrote.
//!
//! ## Ties, and why they are not a coin flip
//!
//! A tie goes to the bidder listed first. An award that broke ties randomly
//! would make two runs of one graph disagree about who answered, and a saved
//! graph is supposed to be reproducible; a person who wants a different winner
//! reorders the list, which is a visible edit rather than a hidden one.

use serde_json::{json, Value};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::model_wire;
use super::parse_declaration;
use super::sub_agent::{self, EngineFactory};

/// The kind's declaration (`declarations/silk.contract_net.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.contract_net.json");

/// What is being contracted out.
pub const TASK_PORT: &str = "task";
/// Who may bid.
pub const BIDDERS_PORT: &str = "bidders";
/// The model that writes the offers.
pub const MODEL_PORT: &str = "model_obj";

/// Who won.
pub const WINNER_PORT: &str = "winner";
/// Every bid.
pub const BIDS_PORT: &str = "bids";
/// What the winner delivered.
pub const RESULT_PORT: &str = "result";

/// How many bidders are announced to.
pub const MAX_BIDDERS_CONTROL: &str = "max_bidders";
/// What every bidder is told first.
pub const SYSTEM_CONTROL: &str = "system_prompt";
/// The one-line status display.
pub const STATUS_CONTROL: &str = "status";

/// Bidders the call goes to when nothing says otherwise.
pub const DEFAULT_BIDDERS: i64 = 8;

/// The ceiling the control's own maximum declares.
pub const MAX_BIDDERS: i64 = 32;

/// What one capability hit is worth, against a bidder's cost.
pub const HIT_WEIGHT: f64 = 2.0;

/// One candidate, as the node reads it off the list.
#[derive(Clone, Debug, PartialEq)]
pub struct Bidder {
    /// The name the award and the status line use.
    pub name: String,
    /// The skill words the task's words are matched against.
    pub capabilities: Vec<String>,
    /// What the bidder charges; smaller is cheaper.
    pub cost: f64,
}

impl Bidder {
    /// A candidate from one entry of `bidders`: a name, or
    /// `{name, capabilities, cost}`.
    pub fn of(value: &Value) -> Option<Bidder> {
        match value {
            Value::String(name) => {
                Some(Bidder { name: name.trim().to_string(), capabilities: Vec::new(), cost: 0.0 })
            }
            Value::Object(map) => {
                let name = map
                    .get("name")
                    .or_else(|| map.get("bidder"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|name| !name.is_empty())?
                    .to_string();
                let capabilities = map
                    .get("capabilities")
                    .and_then(Value::as_array)
                    .map(|words| {
                        words
                            .iter()
                            .filter_map(Value::as_str)
                            .map(|word| word.trim().to_lowercase())
                            .filter(|word| !word.is_empty())
                            .collect()
                    })
                    .unwrap_or_default();
                let cost = map.get("cost").and_then(Value::as_f64).unwrap_or(0.0).max(0.0);
                Some(Bidder { name, capabilities, cost })
            }
            _ => None,
        }
    }
}

/// What a bidder's offer is worth for *task*: two points a matched skill,
/// minus what it charges. Rounded to three places so two runs agree exactly.
pub fn score(task: &str, bidder: &Bidder) -> f64 {
    let task = task.to_lowercase();
    let hits = bidder.capabilities.iter().filter(|word| task.contains(word.as_str())).count();
    let raw = hits as f64 * HIT_WEIGHT - bidder.cost;
    (raw * 1000.0).round() / 1000.0
}

/// `silk.contract_net`'s registry entry.
pub const ENTRY: KindEntry =
    KindEntry { id: "silk.contract_net", declaration: DECLARATION, make: new_kernel };

/// A new `silk.contract_net` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(ContractNetKernel::default())
}

/// The `silk.contract_net` kernel.
#[derive(Default)]
pub struct ContractNetKernel {
    /// `None` in production: the runtime's model registry answers (§5).
    engines: Option<EngineFactory>,
}

impl ContractNetKernel {
    /// A kernel with no engine factory: the runtime's models.
    pub fn new() -> Self {
        Self::default()
    }

    /// This kernel, generating through *factory* instead of the runtime.
    #[must_use]
    pub fn with_engine_factory(mut self, factory: EngineFactory) -> Self {
        self.engines = Some(factory);
        self
    }
}

impl SilkKernel for ContractNetKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let task = inputs.text(TASK_PORT)?;
        if task.is_empty() {
            return Err(NodeError::new("'task' is empty: there is nothing to contract out"));
        }
        let bidders = bidders_of(inputs)?;
        if bidders.is_empty() {
            return Err(NodeError::new(format!(
                "'{BIDDERS_PORT}' is empty: a contract net needs somebody to bid"
            )));
        }
        let limit = controls::int(inputs, MAX_BIDDERS_CONTROL, DEFAULT_BIDDERS)?.clamp(1, MAX_BIDDERS);
        let system = controls::text(inputs, SYSTEM_CONTROL, "")?;
        let model = inputs.get(MODEL_PORT).and_then(model_wire::from_value);

        let mut bids: Vec<Value> = Vec::new();
        let mut best = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for bidder in bidders.iter().take(limit as usize) {
            let offer = match &model {
                Some(handle) => {
                    let asked = announcement(&task, bidder);
                    sub_agent::ask(cx, self.engines.as_ref(), handle, &system, &asked)?
                }
                None => deterministic_offer(bidder),
            };
            let scored = score(&task, bidder);
            let index = bids.len();
            if scored > best_score {
                best_score = scored;
                best = index;
            }
            bids.push(json!({
                "bidder": bidder.name,
                "capabilities": bidder.capabilities,
                "cost": bidder.cost,
                "score": scored,
                "offer": offer,
            }));
        }

        let winner = bids[best]["bidder"].as_str().unwrap_or_default().to_string();
        let result = match &model {
            Some(handle) => {
                let winning = bidders.get(best).cloned().unwrap_or_else(|| Bidder {
                    name: winner.clone(),
                    capabilities: Vec::new(),
                    cost: 0.0,
                });
                let asked = award(&task, &winning);
                sub_agent::ask(cx, self.engines.as_ref(), handle, &system, &asked)?
            }
            None => bids[best]["offer"].as_str().unwrap_or_default().to_string(),
        };

        cx.display(STATUS_CONTROL, json!(status_line(bids.len(), &winner, best_score, model.is_some())));
        Ok(Outputs::new()
            .with(WINNER_PORT, json!(winner))
            .with(BIDS_PORT, Value::Array(bids))
            .with(RESULT_PORT, json!(result)))
    }
}

/// The bidders the list names: entries that are neither a name nor a bidder map
/// are skipped rather than failing the whole call.
fn bidders_of(inputs: &PortValues) -> Result<Vec<Bidder>, NodeError> {
    match inputs.get(BIDDERS_PORT) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => Ok(items.iter().filter_map(Bidder::of).collect()),
        Some(other) => Err(NodeError::new(format!(
            "'{BIDDERS_PORT}' needs a list of bidders, got {}",
            crate::kernel::kind_of(other)
        ))),
    }
}

/// What a bidder says with no model to say it: its skills, in a sentence.
pub fn deterministic_offer(bidder: &Bidder) -> String {
    if bidder.capabilities.is_empty() {
        format!("{} takes the task.", bidder.name)
    } else {
        format!("{} takes the task: {}.", bidder.name, bidder.capabilities.join(", "))
    }
}

/// The prompt that announces the task to one bidder.
pub fn announcement(task: &str, bidder: &Bidder) -> String {
    let skills = if bidder.capabilities.is_empty() {
        "no listed skills".to_string()
    } else {
        bidder.capabilities.join(", ")
    };
    format!(
        "You are {}, bidding on a task. Your skills: {skills}.\n\nTask:\n{task}\n\nWrite your bid in \
         two sentences: what you would do, and why you are the right bidder.",
        bidder.name
    )
}

/// The prompt that hands the contract to the winner.
pub fn award(task: &str, bidder: &Bidder) -> String {
    format!(
        "You won the contract, {}. Do the work now and answer with the result.\n\nTask:\n{task}",
        bidder.name
    )
}

/// The one-line status: how many bid, who won, on what score.
pub fn status_line(bids: usize, winner: &str, score: f64, modelled: bool) -> String {
    let how = if modelled { "awarded by score, bids written by the model" } else { "awarded by score" };
    format!("{bids} bids · {winner} won at {score} · {how}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn writer() -> Bidder {
        Bidder { name: "writer".into(), capabilities: vec!["docs".into(), "writing".into()], cost: 0.2 }
    }

    fn coder() -> Bidder {
        Bidder { name: "coder".into(), capabilities: vec!["code".into()], cost: 0.5 }
    }

    #[test]
    fn a_bidder_is_a_name_or_a_map() {
        assert_eq!(
            Bidder::of(&json!("writer")),
            Some(Bidder { name: "writer".into(), capabilities: vec![], cost: 0.0 })
        );
        assert_eq!(
            Bidder::of(&json!({"name": " writer ", "capabilities": ["Docs"], "cost": 0.5})),
            Some(Bidder { name: "writer".into(), capabilities: vec!["docs".into()], cost: 0.5 })
        );
        // A map with no name is not a bidder at all.
        assert_eq!(Bidder::of(&json!({"cost": 1})), None);
        assert_eq!(Bidder::of(&json!(7)), None);
        // A negative cost is a free bid, not a bonus.
        assert_eq!(Bidder::of(&json!({"name": "x", "cost": -3})).unwrap().cost, 0.0);
    }

    #[test]
    fn the_score_is_matched_skills_minus_cost() {
        assert_eq!(score("write the docs", &writer()), 1.8);
        assert_eq!(score("write the docs", &coder()), -0.5);
        assert_eq!(score("writing the docs", &writer()), 3.8);
        // A capability is matched whatever its case, in the task or the bidder.
        assert_eq!(score("WRITE THE DOCS", &writer()), 1.8);
    }

    #[test]
    fn an_offer_needs_no_model() {
        assert_eq!(deterministic_offer(&writer()), "writer takes the task: docs, writing.");
        assert_eq!(
            deterministic_offer(&Bidder { name: "x".into(), capabilities: vec![], cost: 0.0 }),
            "x takes the task."
        );
    }

    #[test]
    fn the_prompts_name_the_bidder_and_the_task() {
        let asked = announcement("write the docs", &writer());
        assert!(asked.contains("You are writer"), "{asked}");
        assert!(asked.contains("Your skills: docs, writing"), "{asked}");
        assert!(asked.contains("write the docs"), "{asked}");
        let asked = award("write the docs", &writer());
        assert!(asked.starts_with("You won the contract, writer."), "{asked}");
    }

    #[test]
    fn the_status_says_how_the_award_was_made() {
        assert!(status_line(2, "writer", 1.8, false).ends_with("awarded by score"));
        assert!(status_line(2, "writer", 1.8, true).contains("bids written by the model"));
    }
}
