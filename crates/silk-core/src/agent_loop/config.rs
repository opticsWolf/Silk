// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What an [`AgentLoop`] is built from: who its events belong to, what a run
//! is asked, how a transient model failure is retried, and the builder that
//! sets each knob.

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use silk_wire::RunId;

use super::AgentLoop;
use crate::compaction::Compactor;
use crate::control::RunControl;
use crate::decision::DecisionScope;
use crate::engine::{AgentEngine, GenParams};
use crate::hooks::HookChain;
use crate::limits::UsageLimits;
use crate::reflection::ReflectionConfig;
use crate::role::RoleSpec;
use crate::tools::{SignalBox, ToolRegistry};
use crate::validate::OutputValidator;

/// Model requests per run, unless the role says otherwise.
pub const DEFAULT_MAX_ROUNDS: u32 = 100;

/// Who a run's events belong to (the envelope).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunIds {
    pub run_id: RunId,
    pub agent: String,
    pub agent_id: String,
    pub worker: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunInput {
    pub text: Option<String>,
    pub gen: GenParams,
}

impl RunInput {
    pub fn text(text: impl Into<String>) -> Self {
        RunInput { text: Some(text.into()), gen: GenParams::new() }
    }
}

/// Transient model failures (429, 5xx, timeouts) are asked again, after
/// 1 s, 2 s, 4 s with up to 25 % jitter. Retries spend no round (D87).
#[derive(Clone, Debug, PartialEq)]
pub struct RetryPolicy {
    pub retries: u32,
    pub base: Duration,
    pub jitter: f64,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        RetryPolicy { retries: 3, base: Duration::from_secs(1), jitter: 0.25 }
    }
}

impl RetryPolicy {
    pub(super) fn delay(&self, attempt: u32) -> Duration {
        let base = self.base.mul_f64(2f64.powi(attempt as i32));
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
        let r = f64::from(nanos % 1000) / 1000.0;
        base.mul_f64(1.0 + self.jitter * r)
    }
}

impl AgentLoop {
    pub fn new(engine: Box<dyn AgentEngine>) -> Self {
        AgentLoop {
            engine,
            tools: None,
            role: RoleSpec::default(),
            hooks: Arc::new(HookChain::new()),
            limits: Arc::new(UsageLimits::unlimited()),
            control: RunControl::default(),
            decisions: DecisionScope::none(),
            compactor: None,
            validator: None,
            reflection: ReflectionConfig::default(),
            max_rounds: DEFAULT_MAX_ROUNDS,
            follow_ups: false,
            retry: RetryPolicy::default(),
            ids: RunIds::default(),
            signals: SignalBox::default(),
        }
    }

    pub fn tools(mut self, tools: Arc<dyn ToolRegistry>) -> Self {
        self.tools = Some(tools);
        self
    }
    pub fn role(mut self, role: RoleSpec) -> Self {
        self.role = role;
        self
    }
    /// Answer the messages queued during the run before it ends.
    pub fn follow_ups(mut self, on: bool) -> Self {
        self.follow_ups = on;
        self
    }
    pub fn hooks(mut self, hooks: HookChain) -> Self {
        self.hooks = Arc::new(hooks);
        self
    }
    pub fn limits(mut self, limits: Arc<UsageLimits>) -> Self {
        self.limits = limits;
        self
    }
    pub fn control(mut self, control: RunControl) -> Self {
        self.control = control;
        self
    }
    pub fn decisions(mut self, decisions: DecisionScope) -> Self {
        self.decisions = decisions;
        self
    }
    pub fn compactor(mut self, compactor: Compactor) -> Self {
        self.compactor = Some(compactor);
        self
    }
    pub fn validator(mut self, validator: OutputValidator) -> Self {
        self.validator = Some(validator);
        self
    }
    pub fn reflection(mut self, reflection: ReflectionConfig) -> Self {
        self.reflection = reflection;
        self
    }
    pub fn max_rounds(mut self, n: u32) -> Self {
        self.max_rounds = n;
        self
    }
    pub fn retry(mut self, retry: RetryPolicy) -> Self {
        self.retry = retry;
        self
    }
    pub fn ids(mut self, ids: RunIds) -> Self {
        self.ids = ids;
        self
    }
}
