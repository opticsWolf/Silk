// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Usage limits for one run (Python `usage_limits.py`, D26, D52.4, D88).
//!
//! Every limit is optional. A budget shared across a fan-out is one
//! `Arc<UsageLimits>`; a worker's own cap inside it is
//! [`UsageLimits::nested`], which claims from both and refunds its own
//! claim when the parent refuses. Claims are atomic (`reserve_*`), so two
//! workers can never both pass a check before either records.

use std::sync::{Arc, Mutex};

use serde_json::{json, Map, Value as J};

/// Which cap fired. The wire's `limit_type` is [`as_str`](Self::as_str)
/// (G7: "too many turns" and "this prompt is too big" are different things
/// to do about).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitKind {
    Request,
    InputTokens,
    OutputTokens,
    ToolCalls,
    Cost,
}

impl LimitKind {
    pub fn as_str(self) -> &'static str {
        match self {
            LimitKind::Request => "request",
            LimitKind::InputTokens => "input_tokens",
            LimitKind::OutputTokens => "output_tokens",
            LimitKind::ToolCalls => "tool_calls",
            LimitKind::Cost => "cost",
        }
    }
}

/// Whose ceiling it was: the caller's own, or the shared parent's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimitScope {
    Own,
    Shared,
}

impl LimitScope {
    pub fn as_str(self) -> &'static str {
        match self {
            LimitScope::Own => "own",
            LimitScope::Shared => "shared",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LimitExceeded {
    pub kind: LimitKind,
    pub scope: LimitScope,
    pub message: String,
    pub limit: f64,
    pub used: f64,
}

impl std::fmt::Display for LimitExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LimitExceeded {}

/// The caps. `None` is no limit.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Caps {
    pub output_tokens: Option<u64>,
    pub input_tokens: Option<u64>,
    pub requests: Option<u64>,
    pub tool_calls: Option<u64>,
    pub cost: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Usage {
    pub output_tokens: u64,
    pub input_tokens: u64,
    pub requests: u64,
    pub tool_calls: u64,
    pub cost: f64,
}

#[derive(Debug, Default)]
pub struct UsageLimits {
    pub caps: Caps,
    used: Mutex<Usage>,
    parent: Option<Arc<UsageLimits>>,
}

/// Money as a person checks it, never in scientific notation.
pub fn format_cost(amount: f64) -> String {
    if amount != 0.0 && amount.abs() < 0.01 {
        let s = format!("${amount:.6}");
        return s.trim_end_matches('0').trim_end_matches('.').to_string();
    }
    let cents = (amount * 100.0).round() as i64;
    let (whole, frac) = (cents / 100, (cents % 100).abs());
    let digits = whole.abs().to_string();
    let mut grouped = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(c);
    }
    let sign = if whole < 0 { "-" } else { "" };
    format!("${sign}{grouped}.{frac:02}")
}

/// A count as Python's `f"{n:,}"` writes it: `12,345`.
fn grouped(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

impl UsageLimits {
    pub fn new(caps: Caps) -> Self {
        UsageLimits { caps, ..Default::default() }
    }

    pub fn unlimited() -> Self {
        Self::default()
    }

    /// A worker's own budget that also spends from `parent` (D26).
    pub fn nested(parent: Arc<UsageLimits>, caps: Caps) -> Self {
        UsageLimits { caps, used: Mutex::default(), parent: Some(parent) }
    }

    pub fn usage(&self) -> Usage {
        self.used.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Usage> {
        self.used.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn over(kind: LimitKind, limit: f64, used: f64, message: String) -> LimitExceeded {
        LimitExceeded { kind, scope: LimitScope::Own, message, limit, used }
    }

    fn check_locked(&self, u: &Usage, kind: LimitKind, amount: f64) -> Result<(), LimitExceeded> {
        let c = &self.caps;
        match kind {
            LimitKind::Request => match c.requests {
                Some(cap) if u.requests >= cap => Err(Self::over(
                    kind,
                    cap as f64,
                    u.requests as f64,
                    format!("request_limit of {cap} (already made {} requests)", u.requests),
                )),
                _ => Ok(()),
            },
            LimitKind::OutputTokens | LimitKind::InputTokens => {
                let (cap, used, name) = if kind == LimitKind::OutputTokens {
                    (c.output_tokens, u.output_tokens, "output_tokens_limit")
                } else {
                    (c.input_tokens, u.input_tokens, "input_tokens_limit")
                };
                match cap {
                    Some(cap) if used + amount as u64 > cap => Err(Self::over(
                        kind,
                        cap as f64,
                        used as f64,
                        format!(
                            "{name} of {cap} (would use {} but only {} remaining)",
                            grouped(used + amount as u64),
                            cap.saturating_sub(used)
                        ),
                    )),
                    _ => Ok(()),
                }
            }
            LimitKind::ToolCalls => match c.tool_calls {
                Some(cap) if u.tool_calls + amount as u64 > cap => {
                    let would = u.tool_calls + amount as u64;
                    Err(Self::over(
                        kind,
                        cap as f64,
                        u.tool_calls as f64,
                        format!(
                            "tool_calls_limit of {cap} (would use {} but only {} remaining)",
                            grouped(would),
                            cap.saturating_sub(u.tool_calls)
                        ),
                    ))
                }
                _ => Ok(()),
            },
            LimitKind::Cost => match c.cost {
                Some(cap) if u.cost + amount > cap => Err(Self::over(
                    kind,
                    cap,
                    u.cost,
                    format!(
                        "cost_limit of {} (would spend {} but only {} remaining)",
                        format_cost(cap),
                        format_cost(u.cost + amount),
                        format_cost(cap - u.cost)
                    ),
                )),
                _ => Ok(()),
            },
        }
    }

    fn add(u: &mut Usage, kind: LimitKind, amount: f64) {
        match kind {
            LimitKind::Request => u.requests += amount as u64,
            LimitKind::InputTokens => u.input_tokens += amount as u64,
            LimitKind::OutputTokens => u.output_tokens += amount as u64,
            LimitKind::ToolCalls => u.tool_calls += amount as u64,
            LimitKind::Cost => u.cost += amount,
        }
    }

    fn sub(u: &mut Usage, kind: LimitKind, amount: f64) {
        match kind {
            LimitKind::Request => u.requests = u.requests.saturating_sub(amount as u64),
            LimitKind::InputTokens => u.input_tokens = u.input_tokens.saturating_sub(amount as u64),
            LimitKind::OutputTokens => u.output_tokens = u.output_tokens.saturating_sub(amount as u64),
            LimitKind::ToolCalls => u.tool_calls = u.tool_calls.saturating_sub(amount as u64),
            LimitKind::Cost => u.cost = (u.cost - amount).max(0.0),
        }
    }

    /// Would `amount` more of `kind` fit? (Requests: would one more.)
    pub fn check(&self, kind: LimitKind, amount: f64) -> Result<(), LimitExceeded> {
        {
            let u = self.lock();
            self.check_locked(&u, kind, amount)?;
        }
        if let Some(p) = &self.parent {
            p.check(kind, amount).map_err(|mut e| {
                e.scope = LimitScope::Shared;
                e
            })?;
        }
        Ok(())
    }

    pub fn record(&self, kind: LimitKind, amount: f64) {
        Self::add(&mut self.lock(), kind, amount);
        if let Some(p) = &self.parent {
            p.record(kind, amount);
        }
    }

    /// Check and record in one step, or claim nothing.
    pub fn reserve(&self, kind: LimitKind, amount: f64) -> Result<(), LimitExceeded> {
        {
            let mut u = self.lock();
            self.check_locked(&u, kind, amount)?;
            Self::add(&mut u, kind, amount);
        }
        if let Some(p) = &self.parent {
            if let Err(mut e) = p.reserve(kind, amount) {
                Self::sub(&mut self.lock(), kind, amount);
                e.scope = LimitScope::Shared;
                return Err(e);
            }
        }
        Ok(())
    }

    /// Python's `snapshot()` keys, for `run.result`'s `usage_stats`.
    pub fn snapshot(&self) -> Map<String, J> {
        let u = self.usage();
        let J::Object(m) = json!({
            "_output_tokens_used": u.output_tokens,
            "_input_tokens_used": u.input_tokens,
            "_request_count": u.requests,
            "_tool_call_count": u.tool_calls,
            "_cost_used": (u.cost * 1e6).round() / 1e6,
        }) else {
            unreachable!()
        };
        m
    }
}
