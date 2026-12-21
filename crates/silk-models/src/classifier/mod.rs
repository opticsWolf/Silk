// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The classifier chain (SILK_RUST_PLAN §10.6, D-S8, Python
//! `classifier.py` / `systemone.py` / `classifier_local.py`).
//!
//! One object, three consumers: an approval gate, a catalog hook, and the
//! `classify` tool. The wire format is Jev's `/v1/systemone` shape
//! everywhere, so a question set written once runs on every backend:
//!
//! ```text
//! questions = {"angry": {"type": "noul",   "instructions": "..."},
//!              "route": {"type": "choice", "instructions": "...",
//!                        "criteria": {"billing": "...", "shipping": null}},
//!              "risk":  {"type": "score",  "instructions": "...",
//!                        "criteria": ["none", "low", "high"]}}
//! answers   = {"angry": {"type": "noul", "noul": 0.9},
//!              "route": {"type": "choice", "choice": "billing",
//!                        "probabilities": {...}, "confidence": 0.8},
//!              "risk":  {"type": "score", "score": 2,
//!                        "legend": {...}, "probabilities": {...},
//!                        "confidence": 0.7}}
//! ```
//!
//! Three kinds of backend, tried in order: [`Rules`] (regex, instant and
//! free), [`SystemOne`] (a `/v1/systemone` model — hosted Jev, a local
//! Laya, or the `embroider` plugin), and [`Llm`] (a chat model answering typed
//! JSON). Each answers with a confidence; below the threshold the chain
//! falls through to the next link. A backend that fails is skipped, and
//! after repeated failures it is *rested* by a circuit breaker.
//!
//! **The classifier never decides alone.** It reports probabilities and, at
//! most, a suggestion; the policy that acts on them (`triage`) is core's.
//! When every backend fails the verdict carries the error and no answers:
//! the caller's fallback is the human, never an LLM's opinion.

use std::collections::BTreeMap;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as J};

pub mod chain;

pub use chain::{ClassifierChain, MAX_FAILURES, REST};

use crate::endpoint::EndpointSpec;
use crate::openai::OpenAiCompat;

/// The three question types the `/v1/systemone` shape accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuestionKind {
    /// A yes/no question, answered with a probability.
    Noul,
    /// One of a named set of options.
    Choice,
    /// A position on an ordered scale.
    Score,
}

/// One question.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Question {
    #[serde(rename = "type")]
    pub kind: QuestionKind,
    pub instructions: String,
    /// Options with an optional description (choice), or ordered level
    /// names (score). `noul` takes none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criteria: Option<J>,
}

/// A question set, keyed by question id.
pub type QuestionSet = BTreeMap<String, Question>;

/// The most options a choice question may offer (the server's own limit).
pub const MAX_CHOICE_OPTIONS: usize = 255;
/// The fewest and most levels a score question may offer.
pub const SCORE_LEVELS: (usize, usize) = (2, 10);

/// Rules for a question id: letters, digits and underscores, not starting
/// with a digit.
pub fn valid_question_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {}
        _ => return false,
    }
    name.len() <= 64 && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Check a question set against the endpoint's rules; the message names
/// the fix, because a bad set should fail on the canvas, not after a round
/// trip.
pub fn validate_questions(questions: &QuestionSet) -> Result<(), String> {
    if questions.is_empty() {
        return Err("a classifier needs at least one question".into());
    }
    for (name, question) in questions {
        if !valid_question_name(name) {
            return Err(format!(
                "'{name}' is not a question name: use letters, digits and underscores, up to 64 \
characters, not starting with a digit"
            ));
        }
        if question.instructions.trim().is_empty() {
            return Err(format!("'{name}' needs instructions: what is being asked, in one sentence"));
        }
        match question.kind {
            QuestionKind::Noul => {
                if question.criteria.is_some() {
                    return Err(format!("'{name}' is a noul question and takes no criteria"));
                }
            }
            QuestionKind::Choice => {
                let count =
                    question.criteria.as_ref().and_then(|c| c.as_object()).map(|o| o.len()).unwrap_or(0);
                if !(2..=MAX_CHOICE_OPTIONS).contains(&count) {
                    return Err(format!(
                        "'{name}' is a choice question and needs 2 to {MAX_CHOICE_OPTIONS} options"
                    ));
                }
            }
            QuestionKind::Score => {
                let count =
                    question.criteria.as_ref().and_then(|c| c.as_array()).map(|a| a.len()).unwrap_or(0);
                if count < SCORE_LEVELS.0 || count > SCORE_LEVELS.1 {
                    return Err(format!(
                        "'{name}' is a score question and needs {} to {} ordered levels",
                        SCORE_LEVELS.0, SCORE_LEVELS.1
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Refuse an answer set that does not match its questions.
pub fn check_answers(questions: &QuestionSet, answers: &J) -> Result<(), String> {
    let Some(answers) = answers.as_object() else {
        return Err("the answer set is not an object".into());
    };
    for (name, question) in questions {
        let answer = answers.get(name).ok_or_else(|| format!("'{name}' has no answer"))?;
        let kind = answer.get("type").and_then(|t| t.as_str());
        let expected = match question.kind {
            QuestionKind::Noul => "noul",
            QuestionKind::Choice => "choice",
            QuestionKind::Score => "score",
        };
        if kind != Some(expected) {
            return Err(format!("'{name}' has a missing or mistyped answer: expected {expected}"));
        }
        match question.kind {
            QuestionKind::Noul => {
                let p = answer
                    .get("noul")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| format!("'{name}' has no probability"))?;
                if !(0.0..=1.0).contains(&p) {
                    return Err(format!("'{name}'''s probability is outside 0..1"));
                }
            }
            QuestionKind::Choice => {
                let choice = answer.get("choice").and_then(|c| c.as_str()).unwrap_or("");
                let options = question.criteria.as_ref().and_then(|c| c.as_object());
                if !options.map(|o| o.contains_key(choice)).unwrap_or(false) {
                    return Err(format!("'{name}''s choice is not among its options"));
                }
            }
            QuestionKind::Score => {
                let score = answer
                    .get("score")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| format!("'{name}' has no score"))?;
                let levels =
                    question.criteria.as_ref().and_then(|c| c.as_array()).map(|a| a.len()).unwrap_or(1);
                if score < 0.0 || score > (levels as f64 - 1.0) {
                    return Err(format!("'{name}''s score is off its scale"));
                }
            }
        }
    }
    Ok(())
}

/// How sure one answer is: the probability, or the model's own confidence.
pub fn confidence_of(answers: &J) -> f64 {
    let Some(answers) = answers.as_object() else { return 0.0 };
    let mut lowest = 1.0f64;
    for answer in answers.values() {
        let confidence = answer
            .get("confidence")
            .and_then(|c| c.as_f64())
            .or_else(|| {
                // A noul answer carries its probability as the confidence:
                // p=0.95 is a confident yes, p=0.5 is a coin.
                answer.get("noul").and_then(|p| p.as_f64()).map(|p| (p - 0.5).abs() * 2.0)
            })
            .unwrap_or(0.0);
        lowest = lowest.min(confidence);
    }
    lowest
}

/// What one question was answered with.
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    pub answers: J,
    /// Which link of the chain answered.
    pub backend: String,
    /// The versioned model id: the key calibrated bands are stored under.
    pub model: String,
    pub purpose: String,
    pub cached: bool,
    pub input_tokens: u64,
    pub cost_usd: f64,
    /// Set when no backend answered.
    pub error: Option<String>,
    /// Every backend tried, in order.
    pub tried: Vec<String>,
}

impl Verdict {
    pub fn ok(&self) -> bool {
        self.error.is_none()
    }

    /// The `noul` probability of one question.
    pub fn noul(&self, name: &str) -> Option<f64> {
        self.answers.get(name).and_then(|a| a.get("noul")).and_then(|p| p.as_f64())
    }

    /// The chosen option of one question.
    pub fn choice(&self, name: &str) -> Option<&str> {
        self.answers.get(name).and_then(|a| a.get("choice")).and_then(|c| c.as_str())
    }

    /// The score of one question.
    pub fn score(&self, name: &str) -> Option<f64> {
        self.answers.get(name).and_then(|a| a.get("score")).and_then(|s| s.as_f64())
    }

    /// The verdict as a record: what a log or a ledger entry keeps.
    pub fn record(&self) -> J {
        json!({
            "backend": self.backend,
            "model": self.model,
            "purpose": self.purpose,
            "cached": self.cached,
            "input_tokens": self.input_tokens,
            "cost_usd": (self.cost_usd * 1e8).round() / 1e8,
            "error": self.error,
            "tried": self.tried,
            "answers": self.answers,
        })
    }
}

/// What a classifier backend must do. `answer` returns the answers and the
/// input tokens the backend billed.
///
/// Async on purpose: a decision model is an HTTP round trip, and blocking a
/// worker thread on it inside a run would stall the runtime.
#[async_trait::async_trait]
pub trait Backend: Send + Sync {
    fn name(&self) -> &str;
    fn model(&self) -> &str;
    /// True when the state leaves the machine.
    fn egress(&self) -> bool;
    async fn answer(&self, state: &J, questions: &QuestionSet) -> Result<(J, u64), String>;
}

/// A rule: a pattern over the state, and the answers it implies.
#[derive(Clone)]
pub struct Rule {
    pub pattern: Regex,
    pub answers: J,
    /// What the rule is for, in a person's words.
    pub note: String,
}

impl Rule {
    pub fn new(pattern: &str, answers: J) -> Result<Rule, String> {
        Ok(Rule {
            pattern: Regex::new(&format!("(?i){pattern}"))
                .map_err(|e| format!("bad pattern '{pattern}': {e}"))?,
            answers,
            note: String::new(),
        })
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.note = note.into();
        self
    }
}

/// The local, instant backend: regexes over the state's text. Free, and the
/// reason a graph with obvious cases never calls a model.
pub struct Rules {
    model: String,
    rules: Vec<Rule>,
}

impl Rules {
    pub fn new(rules: Vec<Rule>) -> Self {
        Rules { model: "rules/1".into(), rules }
    }

    /// A backend with no rules at all: answers nothing, so the chain falls
    /// through immediately.
    pub fn empty() -> Self {
        Rules::new(Vec::new())
    }

    pub fn rules(&self) -> &[Rule] {
        &self.rules
    }
}

#[async_trait::async_trait]
impl Backend for Rules {
    fn name(&self) -> &str {
        "rules"
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn egress(&self) -> bool {
        false
    }

    async fn answer(&self, state: &J, questions: &QuestionSet) -> Result<(J, u64), String> {
        let text = match state {
            J::String(text) => text.clone(),
            other => other.to_string(),
        };
        for rule in &self.rules {
            if rule.pattern.is_match(&text) {
                let mut answers = serde_json::Map::new();
                for name in questions.keys() {
                    if let Some(answer) = rule.answers.get(name) {
                        answers.insert(name.clone(), answer.clone());
                    }
                }
                if answers.len() == questions.len() {
                    return Ok((J::Object(answers), 0));
                }
            }
        }
        Err("no rule matched".into())
    }
}

/// A `/v1/systemone` backend: hosted Jev, a local decision model on
/// llama-server, or the `embroider` plugin.
pub struct SystemOne {
    client: OpenAiCompat,
    model: String,
    egress: bool,
}

impl SystemOne {
    /// A hosted decision endpoint. The model must be pinned: bands are
    /// calibrated per model version.
    pub fn hosted(
        http: reqwest::Client,
        base_url: &str,
        model: &str,
        credential: &str,
        secrets: &dyn silk_core::secrets::SecretResolver,
    ) -> Result<Self, String> {
        if model.trim().is_empty() {
            return Err("a decision model id is required (for example jev/jev-1.13.0)".into());
        }
        if model.ends_with("latest") {
            return Err("pin a model version: bands are calibrated per model".into());
        }
        let mut spec = EndpointSpec::openai(base_url);
        spec.provider = "custom".into();
        spec.credential = credential.to_string();
        let client = OpenAiCompat::new(http, spec, model, secrets)?;
        Ok(SystemOne { client, model: model.to_string(), egress: true })
    }

    /// A decision model on a local llama-server pool (no egress).
    pub fn local(client: OpenAiCompat, model: &str) -> Self {
        SystemOne { client, model: model.to_string(), egress: false }
    }
}

#[async_trait::async_trait]
impl Backend for SystemOne {
    fn name(&self) -> &str {
        "systemone"
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn egress(&self) -> bool {
        self.egress
    }

    async fn answer(&self, state: &J, questions: &QuestionSet) -> Result<(J, u64), String> {
        let body = questions_json(questions)?;
        let response = self.client.systemone(state, &body).await.map_err(|failure| failure.message())?;
        let tokens = response
            .usage
            .get("input_tokens")
            .and_then(|t| t.as_u64())
            .unwrap_or_else(|| crate::client::estimate_tokens(&state.to_string()) as u64);
        Ok((response.answers, tokens))
    }
}

/// A chat model answering a typed question, as JSON.
pub struct Llm {
    client: std::sync::Arc<dyn crate::client::ChatClient>,
    model: String,
    temperature: f64,
}

impl Llm {
    pub fn new(client: std::sync::Arc<dyn crate::client::ChatClient>, temperature: f64) -> Self {
        let model = client.label();
        Llm { client, model, temperature }
    }

    /// The prompt that asks for the answer set as JSON.
    pub fn prompt(questions: &QuestionSet) -> String {
        let schema = json!({
            "answers": {
                "<question id>": {
                    "type": "noul | choice | score",
                    "noul": "0..1 for noul",
                    "choice": "one of the option names",
                    "probabilities": {"<option or level>": "0..1"},
                    "confidence": "0..1"
                }
            }
        });
        format!(
            "Answer the questions about the state. Reply with one JSON object and nothing else, in \
this shape: {}\n\nQuestions: {}",
            schema,
            serde_json::to_string(questions).unwrap_or_default()
        )
    }
}

#[async_trait::async_trait]
impl Backend for Llm {
    fn name(&self) -> &str {
        "llm"
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn egress(&self) -> bool {
        !self.client.base_url().contains("127.0.0.1") && !self.client.base_url().contains("localhost")
    }

    async fn answer(&self, state: &J, questions: &QuestionSet) -> Result<(J, u64), String> {
        let mut gen = serde_json::Map::new();
        gen.insert("temperature".into(), json!(self.temperature));
        gen.insert(
            "grammar".into(),
            json!("root ::= \"{\" ws \"\\\"answers\\\"\" ws \":\" ws object ws \"}\""),
        );
        let request = crate::client::ChatRequest {
            model: String::new(),
            messages: vec![
                crate::client::WireMessage::new("system", Llm::prompt(questions)),
                crate::client::WireMessage::new("user", state.to_string()),
            ],
            gen,
            ..Default::default()
        };
        let text = self.client.complete(request).await.map_err(|e| e.0)?;
        parse_llm_answers(&text, questions)
    }
}

/// Read the JSON an LLM backend produced, refusing anything off the shape.
pub fn parse_llm_answers(text: &str, questions: &QuestionSet) -> Result<(J, u64), String> {
    let start = text.find('{').ok_or_else(|| "the model did not answer with JSON".to_string())?;
    let end = text.rfind('}').ok_or_else(|| "the model did not answer with JSON".to_string())?;
    let value: J = serde_json::from_str(&text[start..=end])
        .map_err(|e| format!("the model's JSON did not parse: {e}"))?;
    let answers = value.get("answers").cloned().unwrap_or(value);
    check_answers(questions, &answers)?;
    let tokens = crate::client::estimate_tokens(text) as u64;
    Ok((answers, tokens))
}

fn questions_json(questions: &QuestionSet) -> Result<J, String> {
    validate_questions(questions)?;
    serde_json::to_value(questions).map_err(|e| format!("the questions did not serialise: {e}"))
}

/// Bands: calibrated thresholds per answer model. An uncalibrated model
/// never skips the human, so `bands_for` returning `None` is the safe
/// answer.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Bands {
    /// model id -> (low, high) noul thresholds for the "clearly fine" and
    /// "clearly not fine" ends.
    pub models: BTreeMap<String, (f64, f64)>,
}

impl Bands {
    pub fn for_model(&self, model: &str) -> Option<(f64, f64)> {
        self.models.get(model).copied()
    }

    pub fn calibrate(&mut self, model: &str, low: f64, high: f64) {
        self.models.insert(model.to_string(), (low, high));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    fn question_set() -> QuestionSet {
        let mut questions = QuestionSet::new();
        questions.insert(
            "angry".into(),
            Question { kind: QuestionKind::Noul, instructions: "is the user angry?".into(), criteria: None },
        );
        questions.insert(
            "route".into(),
            Question {
                kind: QuestionKind::Choice,
                instructions: "which team?".into(),
                criteria: Some(json!({"billing": "payments", "shipping": null})),
            },
        );
        questions
    }

    fn good_answers() -> J {
        json!({
            "angry": {"type": "noul", "noul": 0.95},
            "route": {"type": "choice", "choice": "billing", "confidence": 0.9,
                      "probabilities": {"billing": 0.9, "shipping": 0.1}}
        })
    }

    struct Fixed {
        name: &'static str,
        result: Result<J, String>,
        calls: Arc<AtomicUsize>,
    }

    impl Fixed {
        fn ok(name: &'static str, answers: J) -> Self {
            Fixed { name, result: Ok(answers), calls: Arc::default() }
        }
        fn bad(name: &'static str, message: &str) -> Self {
            Fixed { name, result: Err(message.into()), calls: Arc::default() }
        }
    }

    #[async_trait::async_trait]
    impl Backend for Fixed {
        fn name(&self) -> &str {
            self.name
        }
        fn model(&self) -> &str {
            "fixed/1"
        }
        fn egress(&self) -> bool {
            true
        }
        async fn answer(&self, _state: &J, _questions: &QuestionSet) -> Result<(J, u64), String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.result.clone().map(|answers| (answers, 12))
        }
    }

    #[test]
    fn a_bad_question_set_names_the_fix() {
        let mut questions = QuestionSet::new();
        questions.insert(
            "1bad".into(),
            Question { kind: QuestionKind::Noul, instructions: "x".into(), criteria: None },
        );
        assert!(validate_questions(&questions).unwrap_err().contains("not a question name"));

        let mut questions = QuestionSet::new();
        questions.insert(
            "q".into(),
            Question { kind: QuestionKind::Noul, instructions: "  ".into(), criteria: None },
        );
        assert!(validate_questions(&questions).unwrap_err().contains("needs instructions"));

        let questions = question_set();
        assert!(validate_questions(&questions).is_ok());

        let mut bad_choice = QuestionSet::new();
        bad_choice.insert(
            "c".into(),
            Question {
                kind: QuestionKind::Choice,
                instructions: "pick".into(),
                criteria: Some(json!({"only": null})),
            },
        );
        assert!(validate_questions(&bad_choice).unwrap_err().contains("2 to"));

        let mut bad_score = QuestionSet::new();
        bad_score.insert(
            "s".into(),
            Question {
                kind: QuestionKind::Score,
                instructions: "rate".into(),
                criteria: Some(json!(["one"])),
            },
        );
        assert!(validate_questions(&bad_score).unwrap_err().contains("ordered levels"));

        assert!(validate_questions(&QuestionSet::new()).is_err());
    }

    #[test]
    fn an_answer_set_is_checked_against_its_questions() {
        let questions = question_set();
        check_answers(&questions, &good_answers()).unwrap();
        assert!(check_answers(&questions, &json!({"angry": {"type": "noul", "noul": 1.5}})).is_err());
        assert!(
            check_answers(&questions, &json!({"angry": {"type": "choice", "choice": "billing"}})).is_err()
        );
        let mut wrong = good_answers();
        wrong["route"]["choice"] = json!("not-an-option");
        assert!(check_answers(&questions, &wrong).is_err());
        assert!(check_answers(&questions, &json!({})).is_err());
    }

    #[test]
    fn confidence_is_the_weakest_answer() {
        assert!((confidence_of(&good_answers()) - 0.9).abs() < 1e-9);
        let coin = json!({"angry": {"type": "noul", "noul": 0.5}});
        assert_eq!(confidence_of(&coin), 0.0);
        assert_eq!(confidence_of(&json!("nope")), 0.0);
    }

    #[tokio::test]
    async fn a_rule_answers_instantly_and_for_free() {
        let rule = Rule::new(
            r"\b(delete|drop|wipe)\b",
            json!({"angry": {"type": "noul", "noul": 0.99},
                   "route": {"type": "choice", "choice": "billing", "confidence": 1.0}}),
        )
        .unwrap()
        .with_note("destructive");
        let rules = Rules::new(vec![rule]);
        let questions = question_set();
        let (answers, tokens) = rules.answer(&json!("please delete the database"), &questions).await.unwrap();
        assert_eq!(tokens, 0);
        assert_eq!(answers["angry"]["noul"], 0.99);
        assert!(rules.answer(&json!("read a file"), &questions).await.is_err());
        assert!(Rules::empty().answer(&json!("anything"), &questions).await.is_err());
        assert!(!rules.egress());
        assert_eq!(rules.model(), "rules/1");
    }

    #[tokio::test]
    async fn the_chain_falls_through_a_weak_answer_to_a_confident_one() {
        let weak = json!({"angry": {"type": "noul", "noul": 0.55},
                          "route": {"type": "choice", "choice": "billing", "confidence": 0.4}});
        let chain = ClassifierChain::new(
            vec![Arc::new(Fixed::ok("first", weak)), Arc::new(Fixed::ok("second", good_answers()))],
            0.8,
        );
        let verdict = chain.ask(&json!("state"), &question_set(), "gate").await;
        assert!(verdict.ok());
        assert_eq!(verdict.backend, "second");
        assert_eq!(verdict.tried, vec!["first".to_string(), "second".to_string()]);
        assert!(verdict.noul("angry").unwrap() > 0.9);
        assert_eq!(verdict.choice("route"), Some("billing"));
    }

    #[tokio::test]
    async fn a_weak_answer_alone_is_kept_and_marked_weak() {
        let weak = json!({"angry": {"type": "noul", "noul": 0.6},
                          "route": {"type": "choice", "choice": "billing", "confidence": 0.4}});
        let chain = ClassifierChain::new(vec![Arc::new(Fixed::ok("only", weak))], 0.8);
        let verdict = chain.ask(&json!("state"), &question_set(), "gate").await;
        // The answer is there to use, and the error says why it is not
        // trustworthy: nothing is silently promoted.
        assert!(verdict.noul("angry").unwrap() > 0.5);
        assert!(verdict.error.unwrap().contains("below 0.80"));
    }

    #[tokio::test]
    async fn a_failing_link_is_skipped_and_then_rested() {
        let chain = ClassifierChain::new(
            vec![
                Arc::new(Fixed::bad("broken", "connection refused")),
                Arc::new(Fixed::ok("good", good_answers())),
            ],
            0.5,
        );
        for _ in 0..MAX_FAILURES {
            let verdict = chain.ask(&json!("s"), &question_set(), "hook").await;
            assert_eq!(verdict.backend, "good");
        }
        // The broken link is rested now, and skipped without a call.
        let verdict = chain.ask(&json!("s"), &question_set(), "hook").await;
        assert_eq!(verdict.backend, "good");
        assert!(verdict.tried[0].contains("resting"), "{:?}", verdict.tried);
        assert!(chain.describe().contains("resting"));
    }

    #[tokio::test]
    async fn when_nobody_answers_the_verdict_carries_the_error_and_no_answers() {
        let chain = ClassifierChain::new(vec![Arc::new(Fixed::bad("only", "the server is down"))], 0.5);
        let verdict = chain.ask(&json!("s"), &question_set(), "tool").await;
        assert!(!verdict.ok());
        assert!(verdict.answers.is_null());
        let record = verdict.record();
        assert_eq!(record["backend"], "");
        assert!(verdict.error.as_deref().unwrap().contains("server is down"));
    }

    #[tokio::test]
    async fn an_off_classifier_says_so_rather_than_guessing() {
        let mut chain = ClassifierChain::new(vec![Arc::new(Fixed::ok("any", good_answers()))], 0.5);
        chain.set_mode("off");
        let verdict = chain.ask(&json!("s"), &question_set(), "gate").await;
        assert!(!verdict.ok());
        assert!(verdict.error.unwrap().contains("off"));
    }

    #[test]
    fn an_llm_answer_is_read_from_json_or_refused() {
        let questions = question_set();
        let text = format!("Here you go: {}", good_answers());
        let (answers, _tokens) = parse_llm_answers(&text, &questions).unwrap();
        assert_eq!(answers["route"]["choice"], "billing");
        assert!(parse_llm_answers("no json here", &questions).is_err());
        assert!(parse_llm_answers(r#"{"answers": {"angry": {"type": "noul"}}}"#, &questions).is_err());
    }

    #[test]
    fn bands_are_per_model_and_uncalibrated_means_no_bands() {
        let mut bands = Bands::default();
        assert_eq!(bands.for_model("jev/1.13.0"), None);
        bands.calibrate("jev/1.13.0", 0.2, 0.8);
        assert_eq!(bands.for_model("jev/1.13.0"), Some((0.2, 0.8)));
    }

    #[test]
    fn a_hosted_decision_model_must_be_pinned() {
        let error = match SystemOne::hosted(
            reqwest::Client::new(),
            "https://api.typesafe.ai/v1",
            "jev/latest",
            "",
            &silk_core::secrets::Secrets::environment_only(),
        ) {
            Ok(_) => panic!("latest must be refused: bands are per version"),
            Err(error) => error,
        };
        assert!(error.contains("pin a model version"));
    }

    #[test]
    fn the_llm_prompt_names_the_shape_and_the_questions() {
        let prompt = Llm::prompt(&question_set());
        assert!(prompt.contains("\"answers\""));
        assert!(prompt.contains("is the user angry?"));
    }
}
