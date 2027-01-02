// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Decisions: asking a person (SILK_RUST_PLAN §6.10, D30, D35–D38).
//!
//! The rule that matters is D36: no answerer, a timeout, a stop or a
//! failure all mean *deny*. A decision never blocks a node mid-compute
//! (I12): the answerer is the Agent node's own UI, reached through the
//! [`Answerer`] the run was given.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::FutureExt;
use serde::{Deserialize, Serialize};

use crate::control::RunControl;
use crate::toolbox::{Floor, Risk};

/// Bounds of a question an agent asks the person. They mirror the
/// `weave-agent-ui` contract so no question or answer is cut silently.
pub const MAX_QUESTION_PROMPT: usize = 2000;
pub const MAX_QUESTION_REASON: usize = 1000;
pub const MAX_QUESTION_CHOICES: usize = 5;
pub const MAX_QUESTION_CHOICE: usize = 200;
pub const MAX_ANSWER_TEXT: usize = 4000;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionRequest {
    pub id: String,
    pub run_id: String,
    /// The relay label: which worker under which orchestrator asks.
    pub chain: Vec<String>,
    pub tool: String,
    /// The call asked about (ACP's permission request names it).
    #[serde(default)]
    pub call_id: String,
    /// Redacted per floor; never the full arguments of a write.
    pub args_preview: String,
    pub floor: Floor,
    /// The tool's risk level, beside its floor, for the person answering.
    #[serde(default)]
    pub risk: Risk,
    pub reason: String,
}

/// A question an agent asks a person. Separate from [`DecisionRequest`] so a
/// question can never be answered as an approval or the reverse.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionRequest {
    pub id: String,
    pub run_id: String,
    /// The relay label: which agent asks, outermost first.
    #[serde(default)]
    pub chain: Vec<String>,
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub choices: Option<Vec<String>>,
}

impl QuestionRequest {
    /// Refuse a blank or over-bound question; nothing is truncated.
    pub fn check(&self) -> Result<(), String> {
        check_question_text(&self.prompt, self.reason.as_deref(), self.choices.as_deref())
    }
}

/// The bounds a question is held to, for the tool and the registry.
pub fn check_question_text(
    prompt: &str,
    reason: Option<&str>,
    choices: Option<&[String]>,
) -> Result<(), String> {
    if prompt.trim().is_empty() {
        return Err("a question needs a prompt".into());
    }
    if prompt.chars().count() > MAX_QUESTION_PROMPT {
        return Err(format!("a question prompt is at most {MAX_QUESTION_PROMPT} characters"));
    }
    if let Some(reason) = reason {
        if reason.chars().count() > MAX_QUESTION_REASON {
            return Err(format!("a question reason is at most {MAX_QUESTION_REASON} characters"));
        }
    }
    if let Some(choices) = choices {
        if choices.len() > MAX_QUESTION_CHOICES {
            return Err(format!("a question has at most {MAX_QUESTION_CHOICES} choices"));
        }
        if choices.iter().any(|choice| choice.chars().count() > MAX_QUESTION_CHOICE) {
            return Err(format!("a choice is at most {MAX_QUESTION_CHOICE} characters"));
        }
    }
    Ok(())
}

/// The person's answer to a question: typed text (never blank, bounded) or a
/// decline.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum QuestionAnswer {
    Text { text: String },
    Declined,
}

impl QuestionAnswer {
    /// Refuse blank text and text over [`MAX_ANSWER_TEXT`]; never cut it.
    pub fn check(&self) -> Result<(), String> {
        match self {
            QuestionAnswer::Text { text } => {
                if text.trim().is_empty() {
                    return Err("an empty or blank answer is not an answer".into());
                }
                if text.chars().count() > MAX_ANSWER_TEXT {
                    return Err(format!("an answer is at most {MAX_ANSWER_TEXT} characters"));
                }
                Ok(())
            }
            QuestionAnswer::Declined => Ok(()),
        }
    }

    pub fn as_text(&self) -> Option<&str> {
        match self {
            QuestionAnswer::Text { text } => Some(text),
            QuestionAnswer::Declined => None,
        }
    }
}

/// What asking a question came back with. A question is never an approval:
/// there is no yes/no here, only the person's answer or why none came.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuestionReply {
    Answered(QuestionAnswer),
    /// Nobody could show or take the question (old host, no answerer).
    Unavailable(String),
    /// The run stopped or the wait timed out before an answer.
    Cancelled(String),
}

impl QuestionReply {
    pub fn unavailable(reason: impl Into<String>) -> Self {
        QuestionReply::Unavailable(reason.into())
    }

    pub fn cancelled(reason: impl Into<String>) -> Self {
        QuestionReply::Cancelled(reason.into())
    }

    pub fn declined() -> Self {
        QuestionReply::Answered(QuestionAnswer::Declined)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum Decision {
    Deny {
        reason: Option<String>,
    },
    AllowOnce,
    /// For the rest of this run.
    AllowRun,
    /// A standing grant (`grants.json`, D35).
    AllowAlways,
}

impl Decision {
    pub fn deny(reason: &str) -> Decision {
        Decision::Deny { reason: Some(reason.to_string()) }
    }

    pub fn approved(&self) -> bool {
        !matches!(self, Decision::Deny { .. })
    }

    pub fn reason(&self) -> String {
        match self {
            Decision::Deny { reason } => reason.clone().unwrap_or_default(),
            _ => String::new(),
        }
    }
}

/// Who answers: the DecisionStrip, the inbox dock, a test.
#[async_trait]
pub trait Answerer: Send + Sync {
    async fn answer(&self, request: &DecisionRequest) -> Decision;
    /// Answer a question from an agent. The default says this answerer
    /// cannot show a typed answer; it never turns one into an approval.
    async fn answer_question(&self, _request: &QuestionRequest) -> QuestionReply {
        QuestionReply::unavailable("this answerer cannot show a typed answer")
    }
    /// Who answered, for `decision.response`'s `actor`.
    fn actor(&self) -> String {
        "user".into()
    }
}

static NEXT: AtomicU64 = AtomicU64::new(1);

/// Where a run's decisions go. Cheap to clone; a worker's scope is a
/// [`child`](Self::child) that relays to the same answerer.
#[derive(Clone, Default)]
pub struct DecisionScope {
    answerer: Option<Arc<dyn Answerer>>,
    timeout: Option<Duration>,
    chain: Vec<String>,
}

impl std::fmt::Debug for DecisionScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecisionScope")
            .field("answerer", &self.answerer.is_some())
            .field("timeout", &self.timeout)
            .field("chain", &self.chain)
            .finish()
    }
}

impl DecisionScope {
    /// No one to ask: every decision is a deny.
    pub fn none() -> Self {
        Self::default()
    }

    pub fn new(answerer: Arc<dyn Answerer>) -> Self {
        DecisionScope { answerer: Some(answerer), timeout: None, chain: Vec::new() }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// The scope of a delegated worker (a `RelaySeam`).
    pub fn child(&self, label: &str) -> Self {
        let mut kid = self.clone();
        kid.chain.push(label.to_string());
        kid
    }

    /// A root run with *label* as the first chain name (its node title, or
    /// its agent name when the host has no title).
    pub fn named(&self, label: &str) -> Self {
        self.child(label)
    }

    pub fn chain(&self) -> &[String] {
        &self.chain
    }

    pub fn actor(&self) -> String {
        self.answerer.as_ref().map_or_else(String::new, |a| a.actor())
    }

    pub fn next_id() -> String {
        format!("d{}", NEXT.fetch_add(1, Ordering::Relaxed))
    }

    /// Ask, and deny on every way of not getting a yes (D36).
    pub async fn ask(&self, request: &DecisionRequest, control: &RunControl) -> Decision {
        let Some(answerer) = self.answerer.clone() else {
            return Decision::deny("no one is there to answer");
        };
        if control.stop_level() > crate::control::StopLevel::None {
            return Decision::deny("the run was stopped");
        }
        let answer = std::panic::AssertUnwindSafe(answerer.answer(request)).catch_unwind();
        let timeout = async {
            match self.timeout {
                Some(t) => tokio::time::sleep(t).await,
                None => futures::future::pending::<()>().await,
            }
        };
        tokio::select! {
            a = answer => a.unwrap_or_else(|_| Decision::deny("the answerer failed")),
            _ = timeout => Decision::deny("no answer in time"),
            _ = control.stopped() => Decision::deny("the run was stopped"),
        }
    }

    /// Ask a person a question. A stopped run, a timeout, a failed answerer
    /// or one that cannot show a typed answer all say so; an answer is never
    /// an approval.
    pub async fn ask_question(&self, request: &QuestionRequest, control: &RunControl) -> QuestionReply {
        let Some(answerer) = self.answerer.clone() else {
            return QuestionReply::unavailable("no one is there to answer questions");
        };
        if control.stop_level() > crate::control::StopLevel::None {
            return QuestionReply::cancelled("the run was stopped");
        }
        let answer = std::panic::AssertUnwindSafe(answerer.answer_question(request)).catch_unwind();
        let timeout = async {
            match self.timeout {
                Some(t) => tokio::time::sleep(t).await,
                None => futures::future::pending::<()>().await,
            }
        };
        tokio::select! {
            a = answer => a.unwrap_or_else(|_| QuestionReply::unavailable("the answerer failed")),
            _ = timeout => QuestionReply::cancelled("no answer in time"),
            _ = control.stopped() => QuestionReply::cancelled("the run was stopped"),
        }
    }
}
