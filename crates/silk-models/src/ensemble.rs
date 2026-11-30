// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The ensemble: several classifiers vote (SILK_RUST_PLAN §10.6, Python
//! `nodes/ensemble.py` over `classifier.py`).
//!
//! Why more than one: a single judge is one model's opinion, and a judge
//! that is wrong in the same direction twice is not corrected by asking it
//! again. Two independent backends — a rule set and a decision model, say —
//! disagree in ways a person can see, and the vote reports the disagreement
//! instead of hiding it behind an average.
//!
//! The vote is per question, over the answers' probability distributions:
//!
//! * `noul` — the mean probability, with the spread kept for the report;
//! * `choice` — the option with the highest summed probability (a tie goes
//!   to the first option, so the answer is deterministic);
//! * `score` — the mean position on the scale.
//!
//! **A vote is not a calibration.** The ensemble's confidence is the mean of
//! its members' confidences; a member that did not answer is left out
//! rather than counted as zero, and a question nobody answered stays
//! unanswered.

use std::collections::BTreeMap;

use serde_json::{json, Value as J};

use crate::classifier::{confidence_of, QuestionKind, QuestionSet, Verdict};

/// One member's contribution, kept so the report can show who said what.
#[derive(Clone, Debug, PartialEq)]
pub struct Vote {
    pub backend: String,
    pub model: String,
    pub answers: J,
    pub confidence: f64,
}

/// What the ensemble decided, per question.
#[derive(Clone, Debug, PartialEq)]
pub struct EnsembleVerdict {
    pub answers: J,
    pub votes: Vec<Vote>,
    /// The mean confidence of the members that answered.
    pub confidence: f64,
    /// Members that failed, with why.
    pub failures: Vec<String>,
    /// Questions the members disagreed on: the absolute spread of a `noul`
    /// probability, or of the winning choice's share.
    pub spread: BTreeMap<String, f64>,
}

impl EnsembleVerdict {
    pub fn noul(&self, name: &str) -> Option<f64> {
        self.answers.get(name).and_then(|a| a.get("noul")).and_then(|p| p.as_f64())
    }

    pub fn choice(&self, name: &str) -> Option<&str> {
        self.answers.get(name).and_then(|a| a.get("choice")).and_then(|c| c.as_str())
    }

    pub fn record(&self) -> J {
        json!({
            "answers": self.answers,
            "confidence": self.confidence,
            "spread": self.spread,
            "votes": self.votes.iter().map(|v| json!({
                "backend": v.backend, "model": v.model,
                "confidence": v.confidence, "answers": v.answers
            })).collect::<Vec<_>>(),
            "failures": self.failures,
        })
    }
}

/// Combine several verdicts into one.
pub fn combine(verdicts: Vec<Verdict>, questions: &QuestionSet) -> EnsembleVerdict {
    let mut votes = Vec::new();
    let mut failures = Vec::new();
    for verdict in verdicts {
        match &verdict.error {
            Some(error) => failures.push(format!("{}: {error}", verdict.backend)),
            None => votes.push(Vote {
                backend: verdict.backend.clone(),
                model: verdict.model.clone(),
                confidence: confidence_of(&verdict.answers),
                answers: verdict.answers.clone(),
            }),
        }
    }
    let confidence = if votes.is_empty() {
        0.0
    } else {
        votes.iter().map(|v| v.confidence).sum::<f64>() / votes.len() as f64
    };
    if votes.is_empty() {
        return EnsembleVerdict {
            answers: J::Null,
            votes,
            confidence: 0.0,
            failures,
            spread: BTreeMap::new(),
        };
    }

    let mut answers = serde_json::Map::new();
    let mut spread = BTreeMap::new();
    for (name, question) in questions {
        let present: Vec<&Vote> = votes
            .iter()
            .filter(|vote| vote.answers.get(name).map(|a| !a.is_null()).unwrap_or(false))
            .collect();
        if present.is_empty() {
            continue;
        }
        match question.kind {
            QuestionKind::Noul => {
                let values: Vec<f64> = present
                    .iter()
                    .filter_map(|vote| vote.answers[name].get("noul").and_then(|p| p.as_f64()))
                    .collect();
                if values.is_empty() {
                    continue;
                }
                let mean = values.iter().sum::<f64>() / values.len() as f64;
                let low = values.iter().cloned().fold(f64::INFINITY, f64::min);
                let high = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                spread.insert(name.clone(), high - low);
                answers.insert(name.clone(), json!({"type": "noul", "noul": mean, "votes": values}));
            }
            QuestionKind::Choice => {
                // Sum each option's share across the members; the highest
                // wins, ties going to the option the questions listed first.
                let mut totals: BTreeMap<String, f64> = BTreeMap::new();
                let options: Vec<String> = question
                    .criteria
                    .as_ref()
                    .and_then(|c| c.as_object())
                    .map(|o| o.keys().cloned().collect())
                    .unwrap_or_default();
                for option in &options {
                    totals.insert(option.clone(), 0.0);
                }
                for vote in &present {
                    let answer = &vote.answers[name];
                    if let Some(probabilities) = answer.get("probabilities").and_then(|p| p.as_object()) {
                        for (option, value) in probabilities {
                            if let Some(share) = value.as_f64() {
                                *totals.entry(option.clone()).or_insert(0.0) += share;
                            }
                        }
                    } else if let Some(choice) = answer.get("choice").and_then(|c| c.as_str()) {
                        *totals.entry(choice.to_string()).or_insert(0.0) += 1.0;
                    }
                }
                let mut ranked: Vec<(String, f64)> = totals.into_iter().collect();
                ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let Some((winner, top)) = ranked.first().cloned() else { continue };
                let second = ranked.get(1).map(|(_, share)| *share).unwrap_or(0.0);
                spread.insert(name.clone(), (top - second) / present.len() as f64);
                answers.insert(
                    name.clone(),
                    json!({"type": "choice", "choice": winner, "confidence": 1.0,
                           "probabilities": ranked.into_iter().collect::<BTreeMap<_, _>>()}),
                );
            }
            QuestionKind::Score => {
                let values: Vec<f64> = present
                    .iter()
                    .filter_map(|vote| vote.answers[name].get("score").and_then(|s| s.as_f64()))
                    .collect();
                if values.is_empty() {
                    continue;
                }
                let mean = values.iter().sum::<f64>() / values.len() as f64;
                let low = values.iter().cloned().fold(f64::INFINITY, f64::min);
                let high = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                spread.insert(name.clone(), high - low);
                answers.insert(
                    name.clone(),
                    json!({"type": "score", "score": mean, "confidence": 1.0, "votes": values}),
                );
            }
        }
    }

    EnsembleVerdict { answers: J::Object(answers), votes, confidence, failures, spread }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classifier::{Question, QuestionKind};

    fn questions() -> QuestionSet {
        let mut questions = QuestionSet::new();
        questions.insert(
            "angry".into(),
            Question { kind: QuestionKind::Noul, instructions: "angry?".into(), criteria: None },
        );
        questions.insert(
            "route".into(),
            Question {
                kind: QuestionKind::Choice,
                instructions: "team?".into(),
                criteria: Some(json!({"billing": null, "shipping": null})),
            },
        );
        questions.insert(
            "risk".into(),
            Question {
                kind: QuestionKind::Score,
                instructions: "how bad?".into(),
                criteria: Some(json!(["none", "low", "high"])),
            },
        );
        questions
    }

    fn verdict(backend: &str, answers: J) -> Verdict {
        Verdict {
            answers,
            backend: backend.into(),
            model: format!("{backend}/1"),
            purpose: "gate".into(),
            cached: false,
            input_tokens: 10,
            cost_usd: 0.0,
            error: None,
            tried: vec![backend.to_string()],
        }
    }

    #[test]
    fn two_members_average_their_probabilities() {
        let combined = combine(
            vec![
                verdict(
                    "a",
                    json!({"angry": {"type": "noul", "noul": 0.9},
                           "route": {"type": "choice", "choice": "billing", "confidence": 0.9,
                                     "probabilities": {"billing": 0.9, "shipping": 0.1}},
                           "risk": {"type": "score", "score": 2, "confidence": 0.8}}),
                ),
                verdict(
                    "b",
                    json!({"angry": {"type": "noul", "noul": 0.5},
                           "route": {"type": "choice", "choice": "shipping", "confidence": 0.6,
                                     "probabilities": {"billing": 0.4, "shipping": 0.6}},
                           "risk": {"type": "score", "score": 1, "confidence": 0.6}}),
                ),
            ],
            &questions(),
        );
        assert_eq!(combined.votes.len(), 2);
        assert!((combined.noul("angry").unwrap() - 0.7).abs() < 1e-9);
        assert_eq!(combined.choice("route"), Some("billing"), "a is more sure");
        assert!((combined.answers["risk"]["score"].as_f64().unwrap() - 1.5).abs() < 1e-9);
        assert!((combined.spread["angry"] - 0.4).abs() < 1e-9);
        // a is confident on everything (0.8 is its weakest: the noul),
        // b's 0.5 coin makes it unsure, so the mean is (0.8 + 0.0) / 2.
        assert!((combined.confidence - 0.4).abs() < 1e-9);
    }

    #[test]
    fn a_failed_member_is_reported_and_not_counted() {
        let mut broken = verdict("broken", J::Null);
        broken.error = Some("connection refused".into());
        let combined = combine(
            vec![broken, verdict("a", json!({"angry": {"type": "noul", "noul": 0.8}}))],
            &questions(),
        );
        assert_eq!(combined.votes.len(), 1);
        assert_eq!(combined.failures.len(), 1);
        assert!((combined.noul("angry").unwrap() - 0.8).abs() < 1e-9);
        // Questions nobody answered stay unanswered.
        assert!(combined.answers.get("route").is_none());
    }

    #[test]
    fn when_nobody_answered_there_is_no_answer() {
        let mut broken = verdict("broken", J::Null);
        broken.error = Some("down".into());
        let combined = combine(vec![broken], &questions());
        assert!(combined.answers.is_null());
        assert_eq!(combined.confidence, 0.0);
        assert_eq!(combined.failures.len(), 1);
    }

    #[test]
    fn a_choice_vote_is_deterministic_on_a_tie() {
        let votes = vec![
            verdict(
                "a",
                json!({"route": {"type": "choice", "choice": "billing",
                                          "probabilities": {"billing": 1.0, "shipping": 0.0}}}),
            ),
            verdict(
                "b",
                json!({"route": {"type": "choice", "choice": "shipping",
                                          "probabilities": {"billing": 0.0, "shipping": 1.0}}}),
            ),
        ];
        let first = combine(votes.clone(), &questions());
        let second = combine(votes, &questions());
        assert_eq!(first.choice("route"), second.choice("route"));
        assert_eq!(first.choice("route"), Some("billing"));
    }

    #[test]
    fn the_record_carries_every_member() {
        let combined =
            combine(vec![verdict("a", json!({"angry": {"type": "noul", "noul": 0.9}}))], &questions());
        let record = combined.record();
        assert_eq!(record["votes"][0]["backend"], "a");
        assert_eq!(record["votes"][0]["model"], "a/1");
    }
}
