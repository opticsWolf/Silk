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
}
