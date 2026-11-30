// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The chain part of the classifier: links, thresholds and the circuit
//! breaker (kept beside [`crate::classifier`] so the file stays readable).

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value as J;

use crate::classifier::{check_answers, confidence_of, validate_questions, Backend, QuestionSet, Verdict};

/// Consecutive failures before a link is rested.
pub const MAX_FAILURES: u32 = 3;
/// How long a rested link is skipped.
pub const REST: Duration = Duration::from_secs(120);

/// One link's breaker state.
#[derive(Clone, Debug, Default)]
struct Breaker {
    failures: u32,
    rested_until: Option<Instant>,
}

/// The chain: rules, then a decision model, then a chat model. Each answer
/// below `threshold` falls through to the next link.
///
/// The breakers live under a plain mutex that is never held across an
/// await: a decision model is an HTTP round trip, and a lock held across it
/// would serialise every classifier call in the process.
pub struct ClassifierChain {
    backends: Vec<Arc<dyn Backend>>,
    breakers: Mutex<std::collections::BTreeMap<String, Breaker>>,
    threshold: f64,
    /// `live`, `shadow` or `off`. `off` reports so, and the caller asks a
    /// human; `shadow` computes a would-be answer and records it.
    pub mode: String,
}

impl ClassifierChain {
    pub fn new(backends: Vec<Arc<dyn Backend>>, threshold: f64) -> Self {
        ClassifierChain {
            backends,
            breakers: Mutex::new(std::collections::BTreeMap::new()),
            threshold: threshold.clamp(0.0, 1.0),
            mode: "live".into(),
        }
    }

    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    pub fn set_threshold(&mut self, threshold: f64) {
        self.threshold = threshold.clamp(0.0, 1.0);
    }

    pub fn set_mode(&mut self, mode: &str) {
        self.mode = mode.to_string();
    }

    /// Whether any link leaves the machine.
    pub fn egress(&self) -> bool {
        self.backends.iter().any(|backend| backend.egress())
    }

    /// Ask the links in turn until one answers with enough confidence.
    pub async fn ask(&self, state: &J, questions: &QuestionSet, purpose: &str) -> Verdict {
        let mut verdict = Verdict {
            answers: J::Null,
            backend: String::new(),
            model: String::new(),
            purpose: purpose.to_string(),
            cached: false,
            input_tokens: 0,
            cost_usd: 0.0,
            error: None,
            tried: Vec::new(),
        };
        if self.mode == "off" {
            verdict.error = Some("the classifier is off".into());
            return verdict;
        }
        if let Err(error) = validate_questions(questions) {
            verdict.error = Some(error);
            return verdict;
        }
        let mut last_error: Option<String> = None;
        // A weak answer is kept: better than nothing when nobody else
        // answers, and its own confidence says how weak.
        let mut weak: Option<Verdict> = None;
        for backend in &self.backends {
            if self.resting(backend.name()) {
                verdict.tried.push(format!("{} (resting)", backend.name()));
                continue;
            }
            verdict.tried.push(backend.name().to_string());
            match backend.answer(state, questions).await {
                Ok((answers, tokens)) => {
                    if let Err(error) = check_answers(questions, &answers) {
                        self.failed(backend.name());
                        last_error = Some(format!("{}: {error}", backend.name()));
                        continue;
                    }
                    let confidence = confidence_of(&answers);
                    let mut candidate = Verdict {
                        answers,
                        backend: backend.name().to_string(),
                        model: backend.model().to_string(),
                        purpose: purpose.to_string(),
                        cached: false,
                        input_tokens: tokens,
                        cost_usd: 0.0,
                        error: None,
                        tried: verdict.tried.clone(),
                    };
                    if confidence >= self.threshold {
                        self.succeeded(backend.name());
                        return candidate;
                    }
                    last_error = Some(format!(
                        "{} answered with confidence {confidence:.2}, below {:.2}",
                        backend.name(),
                        self.threshold
                    ));
                    if weak.is_none() {
                        candidate.purpose = purpose.to_string();
                        weak = Some(candidate);
                    }
                }
                Err(error) => {
                    self.failed(backend.name());
                    last_error = Some(format!("{}: {error}", backend.name()));
                }
            }
        }
        if let Some(weak) = weak {
            // A weak answer with its error noted: the caller decides, and
            // nothing is silently promoted to a confident one.
            verdict = weak;
            verdict.error = last_error;
            return verdict;
        }
        verdict.error = Some(last_error.unwrap_or_else(|| "no classifier backend answered".to_string()));
        verdict.answers = J::Null;
        verdict
    }

    fn resting(&self, name: &str) -> bool {
        let breakers = self.breakers.lock().unwrap_or_else(|e| e.into_inner());
        breakers
            .get(name)
            .and_then(|breaker| breaker.rested_until)
            .map(|until| Instant::now() < until)
            .unwrap_or(false)
    }

    fn failed(&self, name: &str) {
        let mut breakers = self.breakers.lock().unwrap_or_else(|e| e.into_inner());
        let breaker = breakers.entry(name.to_string()).or_default();
        breaker.failures += 1;
        if breaker.failures >= MAX_FAILURES {
            breaker.rested_until = Some(Instant::now() + REST);
        }
    }

    fn succeeded(&self, name: &str) {
        let mut breakers = self.breakers.lock().unwrap_or_else(|e| e.into_inner());
        breakers.remove(name);
    }

    /// Every link, in order, with its health.
    pub fn describe(&self) -> String {
        let breakers = self.breakers.lock().unwrap_or_else(|e| e.into_inner());
        let names: Vec<String> = self
            .backends
            .iter()
            .map(|backend| {
                let egress = if backend.egress() { " (egress)" } else { "" };
                let rested = breakers
                    .get(backend.name())
                    .filter(|breaker| breaker.rested_until.is_some())
                    .map(|_| ", resting")
                    .unwrap_or("");
                format!("{}{}{}", backend.name(), egress, rested)
            })
            .collect();
        format!("classifier [{}] threshold {:.2}, {}", names.join(" → "), self.threshold, self.mode)
    }
}
