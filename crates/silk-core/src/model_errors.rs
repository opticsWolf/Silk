// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Classify a failed model request before anything reacts to it (D40,
//! Python `model_errors.py`).
//!
//! A dead server, a network blip and a prompt that no longer fits all
//! arrive as one failed request, and they want three different answers.
//! Compaction reacts to an overflow only; answering a dead server with a
//! summarization request against it is the failure D40 exists to prevent.
//! An unrecognised message is terminal: a new wording costs one attempt at
//! most, never a retry loop.

use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelErrorKind {
    /// The prompt does not fit. Compaction's trigger, and nothing else's.
    Overflow,
    /// Worth issuing again as it is.
    Retryable,
    /// Repeating the request cannot help.
    Terminal,
    /// The stream ended without a finish reason: the request succeeded and
    /// the answer was cut off (D43).
    Truncated,
}

impl ModelErrorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ModelErrorKind::Overflow => "overflow",
            ModelErrorKind::Retryable => "retryable",
            ModelErrorKind::Terminal => "terminal",
            ModelErrorKind::Truncated => "truncated",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelErrorClass {
    pub kind: ModelErrorKind,
    pub message: String,
}

impl ModelErrorClass {
    pub fn is_overflow(&self) -> bool {
        self.kind == ModelErrorKind::Overflow
    }
    pub fn is_retryable(&self) -> bool {
        self.kind == ModelErrorKind::Retryable
    }
    pub fn is_terminal(&self) -> bool {
        matches!(self.kind, ModelErrorKind::Terminal | ModelErrorKind::Truncated)
    }
}

fn any(patterns: &[&str]) -> Vec<Regex> {
    patterns.iter().map(|p| Regex::new(p).expect("a valid pattern")).collect()
}

/// llama.cpp, the llama-cpp-python server, vLLM and the OpenAI-compatible
/// providers each say "too many tokens" differently; all say one of these.
static OVERFLOW: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    any(&[
        r"exceed\w*\s+context",
        r"context\s+(?:window|length|size)\s+(?:exceeded|overflow)",
        r"requested\s+tokens?\s+\(\d+\)\s+exceed",
        r"maximum\s+context\s+length",
        r"n_ctx",
        r"kv\s+cache\s+(?:is\s+)?full",
        r"prompt\s+is\s+too\s+long",
        r"too\s+many\s+tokens",
        r"input\s+is\s+too\s+long",
    ])
});

static RETRYABLE: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    any(&[
        r"\b(?:429|500|502|503|504)\b",
        r"timed?\s*out",
        r"temporarily\s+unavailable",
        r"rate\s*limit",
        r"connection\s+reset",
        r"connection\s+aborted",
        r"server\s+is\s+busy",
        r"try\s+again",
        r"overloaded",
    ])
});

/// Whether `message` is a backend saying the prompt does not fit.
pub fn is_context_overflow(message: &str) -> bool {
    let text = message.to_lowercase();
    OVERFLOW.iter().any(|r| r.is_match(&text))
}

/// Classify one failure. `truncated` is the D43 case, where nothing raised.
pub fn classify_model_error(message: &str, truncated: bool) -> ModelErrorClass {
    let message = message.trim().to_string();
    if truncated {
        let message = if message.is_empty() { "the response stream ended early".into() } else { message };
        return ModelErrorClass { kind: ModelErrorKind::Truncated, message };
    }
    if is_context_overflow(&message) {
        return ModelErrorClass { kind: ModelErrorKind::Overflow, message };
    }
    let lowered = message.to_lowercase();
    let kind = if RETRYABLE.iter().any(|r| r.is_match(&lowered)) {
        ModelErrorKind::Retryable
    } else {
        ModelErrorKind::Terminal
    };
    ModelErrorClass { kind, message }
}
