// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.debate` (§20, M-S10): form **D** — a declaration and a kernel.
//!
//! Proposer, Critic, Judge — the one multi-agent topology that needs no new
//! machinery: three roles, one model each (or one model for all three), and a
//! transcript that keeps every turn so the reasoning behind a verdict can be
//! read afterwards.
//!
//! ## Why alternate rather than fan out
//!
//! Because the second round's proposal is the *answer to the first round's
//! objection*: the critic's words become the next prompt, which is the whole
//! difference between a debate and three unrelated opinions. So the turns are
//! strictly ordered — propose, attack, propose better, attack again — and then
//! one synthetic turn from the judge, which reads the last proposal and the
//! last critique together.
//!
//! ## One model is a legitimate debate
//!
//! `critic` and `judge` default to whatever `proposer` names, because a model
//! told to attack its own proposal under a different brief is genuinely useful
//! — it is the reflection step of §6.3 with a contract a graph can see. Wiring
//! a second model is how a person gets two different biases in the room.
//!
//! ## What the transcript holds
//!
//! `{round, role, text}` per turn, `role` one of `proposer`, `critic` and
//! `judge`, and the judge's turn carries the last round's number so a reader can
//! tell it closed the debate. Nothing is trimmed: a debate whose turns are
//! summarised is a verdict with no reasons.

use serde_json::{json, Value};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::model_wire;
use super::parse_declaration;
use super::sub_agent::{self, EngineFactory};

/// The kind's declaration (`declarations/silk.debate.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.debate.json");

/// What the debate is about.
pub const TOPIC_PORT: &str = "topic";
/// The model that proposes.
pub const PROPOSER_PORT: &str = "proposer";
/// The model that attacks each proposal.
pub const CRITIC_PORT: &str = "critic";
/// The model that writes the verdict.
pub const JUDGE_PORT: &str = "judge";

/// The judge's answer.
pub const VERDICT_PORT: &str = "verdict";
/// Every turn.
pub const TRANSCRIPT_PORT: &str = "transcript";

/// How many propose-and-criticise rounds run.
pub const ROUNDS_CONTROL: &str = "rounds";
/// What every role is told first.
pub const SYSTEM_CONTROL: &str = "system_prompt";
/// The one-line status display.
pub const STATUS_CONTROL: &str = "status";

/// The role names the transcript spells.
pub const PROPOSER: &str = "proposer";
/// The role that attacks.
pub const CRITIC: &str = "critic";
/// The role that closes.
pub const JUDGE: &str = "judge";

/// Rounds a debate runs when nothing says otherwise.
pub const DEFAULT_ROUNDS: i64 = 2;

/// The ceiling the control's own maximum declares.
pub const MAX_ROUNDS: i64 = 6;

/// `silk.debate`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.debate", declaration: DECLARATION, make: new_kernel };

/// A new `silk.debate` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(DebateKernel::default())
}

/// The `silk.debate` kernel.
#[derive(Default)]
pub struct DebateKernel {
    /// `None` in production: the runtime's model registry answers (§5).
    engines: Option<EngineFactory>,
}

impl DebateKernel {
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

impl SilkKernel for DebateKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let topic = inputs.text(TOPIC_PORT)?;
        if topic.is_empty() {
            return Err(NodeError::new("'topic' is empty: a debate needs a question"));
        }
        let Some(proposer) = inputs.get(PROPOSER_PORT).and_then(model_wire::from_value) else {
            return Err(NodeError::new(format!(
                "'{PROPOSER_PORT}' names no model: a debate needs one to propose with"
            )));
        };
        let critic =
            inputs.get(CRITIC_PORT).and_then(model_wire::from_value).unwrap_or_else(|| proposer.clone());
        let judge =
            inputs.get(JUDGE_PORT).and_then(model_wire::from_value).unwrap_or_else(|| proposer.clone());
        let rounds = controls::int(inputs, ROUNDS_CONTROL, DEFAULT_ROUNDS)?.clamp(1, MAX_ROUNDS);
        let system = controls::text(inputs, SYSTEM_CONTROL, "")?;

        let mut transcript: Vec<Value> = Vec::new();
        let mut proposal = String::new();
        let mut critique = String::new();
        for round in 1..=rounds {
            let asked = proposal_prompt(&topic, round, &critique);
            let answer = sub_agent::ask(cx, self.engines.as_ref(), &proposer, &system, &asked)?;
            transcript.push(json!({"round": round, "role": PROPOSER, "text": answer}));
            proposal = answer;

            let asked = critique_prompt(&topic, &proposal);
            let answer = sub_agent::ask(cx, self.engines.as_ref(), &critic, &system, &asked)?;
            transcript.push(json!({"round": round, "role": CRITIC, "text": answer}));
            critique = answer;
        }
        let asked = verdict_prompt(&topic, &proposal, &critique);
        let verdict = sub_agent::ask(cx, self.engines.as_ref(), &judge, &system, &asked)?;
        transcript.push(json!({"round": rounds, "role": JUDGE, "text": verdict}));

        cx.display(STATUS_CONTROL, json!(status_line(rounds, transcript.len(), &proposer, &judge)));
        Ok(Outputs::new().with(VERDICT_PORT, json!(verdict)).with(TRANSCRIPT_PORT, Value::Array(transcript)))
    }
}

/// The prompt that opens a round: the topic, and the objection to answer.
pub fn proposal_prompt(topic: &str, round: i64, critique: &str) -> String {
    if critique.trim().is_empty() {
        format!("Topic: {topic}\n\nPropose your best answer. Round {round}.")
    } else {
        format!(
            "Topic: {topic}\n\nThe critic said:\n{critique}\n\nAnswer the objection and propose a \
             better answer. Round {round}."
        )
    }
}

/// The prompt that asks for an attack on *proposal*.
pub fn critique_prompt(topic: &str, proposal: &str) -> String {
    format!(
        "Topic: {topic}\n\nProposal:\n{proposal}\n\nAttack this proposal: name what is wrong, \
         missing or unproven, in two or three sentences."
    )
}

/// The prompt that asks for the verdict.
pub fn verdict_prompt(topic: &str, proposal: &str, critique: &str) -> String {
    format!(
        "Topic: {topic}\n\nFinal proposal:\n{proposal}\n\nLast critique:\n{critique}\n\nWrite the \
         verdict: the answer to the topic, taking the critique into account."
    )
}

/// The one-line status: the rounds, the turns, and which models argued.
pub fn status_line(
    rounds: i64,
    turns: usize,
    proposer: &silk_models::ModelHandle,
    judge: &silk_models::ModelHandle,
) -> String {
    format!("{rounds} round(s) · {turns} turns · {} proposes · {} judges", proposer.label(), judge.label())
}

#[cfg(test)]
mod tests {
    use super::*;
    use silk_models::ModelHandle;
    use std::path::PathBuf;

    #[test]
    fn the_first_round_has_no_objection_to_answer() {
        let asked = proposal_prompt("is X true", 1, "");
        assert!(asked.starts_with("Topic: is X true"), "{asked}");
        assert!(!asked.contains("critic said"), "{asked}");
        assert!(asked.contains("Round 1"), "{asked}");
    }

    #[test]
    fn a_later_round_answers_the_objection() {
        let asked = proposal_prompt("is X true", 2, "no evidence");
        assert!(asked.contains("The critic said:\nno evidence"), "{asked}");
        assert!(asked.contains("Round 2"), "{asked}");
    }

    #[test]
    fn the_judge_reads_the_last_proposal_and_critique() {
        let asked = verdict_prompt("t", "p", "c");
        assert!(asked.contains("Final proposal:\np"), "{asked}");
        assert!(asked.contains("Last critique:\nc"), "{asked}");
        assert!(asked.contains("Write the verdict"), "{asked}");
    }

    #[test]
    fn the_status_names_the_debaters() {
        let proposer = ModelHandle::pool("gguf:a", Some(PathBuf::from("a.gguf")));
        let judge = ModelHandle::pool("gguf:b", Some(PathBuf::from("b.gguf")));
        let line = status_line(2, 5, &proposer, &judge);
        assert!(line.starts_with("2 round(s) · 5 turns"), "{line}");
        assert!(line.contains("gguf:a.gguf proposes"), "{line}");
        assert!(line.contains("gguf:b.gguf judges"), "{line}");
    }
}
