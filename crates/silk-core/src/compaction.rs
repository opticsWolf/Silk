// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Context compaction (SILK_RUST_PLAN §6.3, D24/D25/D40/D41, I9; Python
//! `compaction.py`).
//!
//! The policy is Python's, unchanged:
//!
//! * the trigger is pressure (the prompt past the window minus a reserve),
//!   a classified overflow, or an explicit request (`compact_context`);
//! * an unknown window is never a reason to guess;
//! * after a compaction the context has to grow by a hysteresis before the
//!   next pressure compaction;
//! * the cut is snapped *down* to a round boundary (I9): a `tool` turn is
//!   never separated from the call above it;
//! * the summary is made before anything is dropped, so a failed summary
//!   leaves the history whole; an earlier summary is carried forward as a
//!   summary, never re-summarized as one more turn.
//!
//! Not yet ported: the file lists appended to a summary, the pre-compaction
//! ingest round, and archiving the dropped transcript to the spill store.

use std::sync::Arc;

use futures::future::BoxFuture;
use futures::StreamExt;

use crate::calling::has_tool_call;
use crate::engine::{AgentEngine, CancelToken, GenParams};
use crate::message::{Message, Role};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Pressure,
    Overflow,
    Manual,
}

impl Reason {
    pub fn as_str(self) -> &'static str {
        match self {
            Reason::Pressure => "pressure",
            Reason::Overflow => "overflow",
            Reason::Manual => "manual",
        }
    }
}

pub const DEFAULT_RESERVE_RATIO: f64 = 0.25;
pub const DEFAULT_RESERVE: u64 = 1024;
pub const DEFAULT_KEEP_RECENT_RATIO: f64 = 0.30;
pub const DEFAULT_KEEP_RECENT: usize = 8;
pub const DEFAULT_MIN_DROPPED: usize = 4;
pub const DEFAULT_HYSTERESIS: f64 = 0.10;
pub const DEFAULT_MAX_TURN_CHARS: usize = 2000;
pub const DEFAULT_MAX_CALL_ARG_CHARS: usize = 400;

/// How the summary re-enters the history, and how the next compaction
/// finds it.
pub const SUMMARY_MARKER: &str = "[Earlier conversation, summarized to free context]\n\n";

pub const SUMMARY_TEMPLATE: &str = "## Task
[What the agent was asked to do. Several items if the work changed.]

## Constraints & preferences
- [Requirements, limits and preferences that were stated, or \"(none)\"]

## Progress
### Done
- [x] [Completed steps and changes]

### In progress
- [ ] [The step that was under way]

### Blocked
- [What is stuck and why, or \"(none)\"]

## Key decisions
- **[Decision]**: [the reason]

## Facts discovered
- [File paths, names, values, tool results and errors the work depends on]

## Next steps
1. [What to do next, in order]";

pub const SUMMARY_RULES: &str = "Keep every section short. Preserve exact file paths, function and node \
names, values and error messages. Omit pleasantries, restatements and anything the agent can rediscover \
trivially. Write it as notes to itself, not as a report to a reader.";

/// The summarization request's user message (Python's
/// `build_summary_prompt`).
pub fn build_summary_prompt(transcript: &str, previous: &str, focus: &str) -> String {
    let focus = if focus.trim().is_empty() {
        String::new()
    } else {
        format!("\n\nAdditional focus: {}", focus.trim())
    };
    if previous.trim().is_empty() {
        format!(
            "Below is the earlier part of an agent's working transcript. It is about to be removed from the \
agent's context to make room, and your summary is all that will remain of it.\n\n--- transcript begins ---\n\
{transcript}\n--- transcript ends ---\n\nWrite the summary in exactly this format:\n\n{SUMMARY_TEMPLATE}\n\n\
{SUMMARY_RULES}{focus}\n"
        )
    } else {
        format!(
            "Below are the agent's existing summary of its earlier work, and the part of its transcript that \
came after it. Both are about to be removed from the agent's context, and your updated summary is all that \
will remain of them.\n\n--- previous summary begins ---\n{}\n--- previous summary ends ---\n\n\
--- transcript begins ---\n{transcript}\n--- transcript ends ---\n\nUpdate the summary. Rules:\n\
- PRESERVE everything in the previous summary that still holds\n\
- ADD the progress, decisions and facts from the new transcript\n\
- MOVE items from \"In progress\" to \"Done\" when they were completed\n\
- REWRITE \"Next steps\" for where the work now stands\n\
- Remove an item only when the transcript shows it no longer matters\n\n\
Write the summary in exactly this format:\n\n{SUMMARY_TEMPLATE}\n\n{SUMMARY_RULES}{focus}\n",
            previous.trim()
        )
    }
}

/// Indices the history may be cut at without orphaning a result (I9): any
/// turn that is not a `tool` result.
pub fn round_boundaries(history: &[Message]) -> Vec<usize> {
    history.iter().enumerate().filter(|(_, m)| m.role != Role::Tool).map(|(i, _)| i).collect()
}

/// How many leading turns to drop, or `None` when compaction is moot.
pub fn plan_cut(
    history: &[Message],
    keep_recent: usize,
    min_dropped: usize,
    keep_tokens: Option<u64>,
) -> Option<usize> {
    let target = match keep_tokens {
        Some(budget) => {
            let mut target = history.len();
            let mut used = 0;
            for i in (0..history.len()).rev() {
                used += history[i].estimated_tokens();
                if used > budget {
                    break;
                }
                target = i;
            }
            target.min(history.len().saturating_sub(1))
        }
        None => history.len().saturating_sub(keep_recent),
    };
    if target < min_dropped {
        return None;
    }
    let cut = round_boundaries(history).into_iter().filter(|&i| i > 0 && i <= target).max()?;
    (cut >= min_dropped).then_some(cut)
}

pub fn is_summary(m: &Message) -> bool {
    m.content.starts_with(SUMMARY_MARKER)
}

/// Keep both ends of a long text, as Python's `_clip`.
fn clip(text: &str, max: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if max == 0 || chars.len() <= max {
        return text.to_string();
    }
    let half = max / 2;
    let omitted = chars.len() - 2 * half;
    let head: String = chars[..half].iter().collect();
    let tail: String = chars[chars.len() - half..].iter().collect();
    format!("{}\n[... {omitted} characters omitted ...]\n{}", head.trim_end(), tail.trim_start())
}

/// The dropped turns as plain text for the summarizer.
pub fn render_transcript(entries: &[Message], max_turn_chars: usize, max_arg_chars: usize) -> String {
    let fences = crate::calling::parse_tool_calls;
    // Python's `json.dumps(args)`: its separators, ASCII-escaped.
    let dumps = |args: serde_json::Map<String, serde_json::Value>| {
        crate::calling::py_dumps(&serde_json::Value::Object(args), true)
    };
    let mut lines = Vec::new();
    for m in entries {
        let mut role = m.role.as_str().to_string();
        let mut content = m.content.clone();
        let mut calls: Vec<(String, String)> =
            m.tool_calls.iter().map(|c| (c.tool_name.clone(), dumps(c.tool_args.clone()))).collect();
        if m.role == Role::Assistant && has_tool_call(&content) {
            calls.extend(fences(&content).into_iter().map(|c| (c.tool_name, dumps(c.tool_args))));
            content = strip_fences(&content);
        }
        let content = clip(content.trim(), max_turn_chars);
        if m.role == Role::Tool {
            role = format!("tool result ({})", m.name.as_deref().unwrap_or("unknown"));
        }
        if !content.is_empty() || calls.is_empty() {
            lines.push(format!("{role}: {content}"));
        }
        if !calls.is_empty() {
            let rendered: Vec<String> =
                calls.iter().map(|(n, a)| format!("{n}({})", clip(a, max_arg_chars))).collect();
            lines.push(format!("{role} tool calls: {}", rendered.join("; ")));
        }
    }
    lines.join("\n\n")
}

fn strip_fences(text: &str) -> String {
    static RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(?is)```tool_call\s*\n.*?```").expect("a valid pattern")
    });
    RE.replace_all(text, "").into_owned()
}

/// What a compaction did, for `EventCompaction` and `after_compaction`.
#[derive(Clone, Debug, PartialEq)]
pub struct CompactionReport {
    pub reason: Reason,
    pub turns_dropped: u64,
    pub tokens_before: Option<u64>,
    pub tokens_after: Option<u64>,
    pub prefill_tokens: Option<u64>,
    pub summary_ref: String,
}

/// Replaces the model request for the summary (a cheaper model, a test).
pub type Summarizer = Arc<dyn Fn(String) -> BoxFuture<'static, Result<String, String>> + Send + Sync>;

#[derive(Clone)]
pub struct Compactor {
    /// Turns kept verbatim; `None` sizes the tail by tokens.
    pub keep_recent: Option<usize>,
    pub keep_recent_ratio: f64,
    pub min_dropped: usize,
    pub reserve: u64,
    pub reserve_ratio: f64,
    pub hysteresis: f64,
    pub max_turn_chars: usize,
    /// Whether the context itself may trigger one (pressure, overflow).
    pub auto: bool,
    pub focus: String,
    pub summarizer: Option<Summarizer>,
    pub gen: GenParams,
    pub compactions: u32,
    floor: Option<u64>,
}

impl Default for Compactor {
    fn default() -> Self {
        Compactor {
            keep_recent: None,
            keep_recent_ratio: DEFAULT_KEEP_RECENT_RATIO,
            min_dropped: DEFAULT_MIN_DROPPED,
            reserve: DEFAULT_RESERVE,
            reserve_ratio: DEFAULT_RESERVE_RATIO,
            hysteresis: DEFAULT_HYSTERESIS,
            max_turn_chars: DEFAULT_MAX_TURN_CHARS,
            auto: true,
            focus: String::new(),
            summarizer: None,
            gen: GenParams::new(),
            compactions: 0,
            floor: None,
        }
    }
}

impl std::fmt::Debug for Compactor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Compactor")
            .field("keep_recent", &self.keep_recent)
            .field("min_dropped", &self.min_dropped)
            .field("auto", &self.auto)
            .field("compactions", &self.compactions)
            .finish_non_exhaustive()
    }
}

impl Compactor {
    /// The prompt size above which pressure compaction is allowed.
    pub fn threshold(&self, budget: Option<u64>) -> Option<u64> {
        let budget = budget.filter(|b| *b > 0)?;
        let reserve = self.reserve.max((budget as f64 * self.reserve_ratio) as u64);
        budget.checked_sub(reserve).filter(|l| *l > 0)
    }

    /// Whether pressure alone justifies a compaction now.
    pub fn should_compact(&self, tokens: Option<u64>, context_length: Option<u64>) -> bool {
        let Some(limit) = self.threshold(context_length) else { return false };
        let Some(estimate) = tokens.filter(|t| *t > limit) else { return false };
        if let (Some(floor), Some(budget)) = (self.floor, context_length) {
            if (estimate.saturating_sub(floor) as f64) < self.hysteresis * budget as f64 {
                return false;
            }
        }
        true
    }

    fn keep_tokens(&self, budget: Option<u64>) -> Option<u64> {
        if self.keep_recent.is_some() {
            return None;
        }
        budget.filter(|b| *b > 0).map(|b| ((b as f64 * self.keep_recent_ratio) as u64).max(1))
    }

    /// Compact if warranted. `force` skips the threshold (an overflow the
    /// backend reported, or a request); the boundary rule never is skipped.
    /// A compaction that fails is one that did not happen: the run goes on
    /// with its history whole (D25).
    pub async fn maybe_compact(
        &mut self,
        engine: &mut dyn AgentEngine,
        reason: Reason,
        force: bool,
        focus: Option<&str>,
    ) -> Option<CompactionReport> {
        if !self.auto && reason != Reason::Manual {
            return None;
        }
        let context_length = engine.context_length();
        let before = engine.count_prompt_tokens().await.ok();
        if !force && !self.should_compact(before, context_length) {
            return None;
        }
        let history = engine.history().to_vec();
        let keep = self.keep_recent.unwrap_or(DEFAULT_KEEP_RECENT);
        let cut = plan_cut(&history, keep, self.min_dropped, self.keep_tokens(context_length))?;
        let dropping = &history[..cut];
        let previous: Vec<&str> = dropping
            .iter()
            .filter(|m| is_summary(m))
            .map(|m| m.content[SUMMARY_MARKER.len()..].trim())
            .collect();
        let fresh: Vec<Message> = dropping.iter().filter(|m| !is_summary(m)).cloned().collect();
        let transcript = render_transcript(&fresh, self.max_turn_chars, DEFAULT_MAX_CALL_ARG_CHARS);
        let focus = focus.unwrap_or(&self.focus).to_string();
        let prompt = build_summary_prompt(&transcript, &previous.join("\n\n"), &focus);
        let (summary, summary_tokens) = self.summarize(engine, prompt).await?;
        let summary = summary.trim();
        if summary.is_empty() {
            return None;
        }
        let dropped = engine.replace_history_prefix(cut, Message::user(format!("{SUMMARY_MARKER}{summary}")));
        let after = engine.count_prompt_tokens().await.ok();
        self.compactions += 1;
        self.floor = after;
        let prefill = (summary_tokens.is_some() || after.is_some())
            .then(|| summary_tokens.unwrap_or(0) + after.unwrap_or(0));
        Some(CompactionReport {
            reason,
            turns_dropped: dropped as u64,
            tokens_before: before,
            tokens_after: after,
            prefill_tokens: prefill,
            summary_ref: String::new(),
        })
    }

    async fn summarize(&self, engine: &dyn AgentEngine, prompt: String) -> Option<(String, Option<u64>)> {
        if let Some(s) = &self.summarizer {
            // Python's `_estimate_chars`: four characters a token, at least one.
            let estimate = (prompt.chars().count() as u64 / 4).max(1);
            return s(prompt).await.ok().map(|t| (t, Some(estimate)));
        }
        let mut sibling = engine.sibling()?;
        sibling.append(Message::user(prompt));
        let tokens = sibling.count_prompt_tokens().await.ok();
        let mut text = String::new();
        {
            let gen = self.gen.clone();
            let mut stream = sibling.stream_response(&gen, CancelToken::new());
            while let Some(item) = stream.next().await {
                text.push_str(&item.ok()?);
            }
        }
        Some((text, tokens))
    }
}
