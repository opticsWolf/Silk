// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Invariant I11: the model-visible prefix grows only at the tail (Python
//! `prefix_guard.py`, D41).
//!
//! Between two requests in one run, the earlier request's messages must be
//! a prefix of the later one's. Compaction is the one deliberate exception
//! and says so ([`PrefixGuard::note_compaction`]). Anything else breaks the
//! backend's KV cache silently, and costs a re-prefill of everything after
//! the change. The guard reports; it does not repair.

use serde::Serialize;

use crate::message::Message;
use crate::tools::ToolSchema;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BreakKind {
    /// The system prompt changed: volatile content, the most expensive kind.
    System,
    /// The advertised tool schemas changed (a tool loaded mid-run).
    Tools,
    /// An already-sent message was edited or dropped.
    History,
}

impl BreakKind {
    pub fn as_str(self) -> &'static str {
        match self {
            BreakKind::System => "system",
            BreakKind::Tools => "tools",
            BreakKind::History => "history",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixBreak {
    pub kind: BreakKind,
    /// Which request, from zero within the run.
    pub request_index: u64,
    /// For `History`, the message that changed; -1 otherwise.
    pub position: i64,
    pub detail: String,
}

fn fingerprint<T: Serialize>(v: &T) -> String {
    serde_json::to_string(v).unwrap_or_default()
}

#[derive(Debug, Default)]
pub struct PrefixGuard {
    pub breaks: Vec<PrefixBreak>,
    pub requests: u64,
    system: Option<String>,
    tools: String,
    messages: Vec<String>,
    forgiven: bool,
}

impl PrefixGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Declare the next break intentional (a compaction).
    pub fn note_compaction(&mut self) {
        self.forgiven = true;
    }

    /// Record one request; the break it introduced, if any. Only the first
    /// break of a request is reported: after it, everything is re-evaluated
    /// anyway.
    pub fn observe(
        &mut self,
        messages: &[Message],
        system_prompt: &str,
        tools: &[ToolSchema],
    ) -> Option<PrefixBreak> {
        let rendered: Vec<String> = messages.iter().map(fingerprint).collect();
        let tool_sig = if tools.is_empty() { String::new() } else { fingerprint(&tools) };
        let index = self.requests;
        self.requests += 1;
        let previous_system = self.system.replace(system_prompt.to_string());
        let previous_tools = std::mem::replace(&mut self.tools, tool_sig.clone());
        let previous_messages = std::mem::replace(&mut self.messages, rendered.clone());
        let forgiven = std::mem::take(&mut self.forgiven);
        let previous_system = previous_system?;

        let found = if system_prompt != previous_system {
            Some(PrefixBreak {
                kind: BreakKind::System,
                request_index: index,
                position: -1,
                detail:
                    "the system prompt did not render byte-identically; the whole context is re-prefilled"
                        .into(),
            })
        } else if tool_sig != previous_tools {
            Some(PrefixBreak {
                kind: BreakKind::Tools,
                request_index: index,
                position: -1,
                detail: "the advertised tool schemas changed between requests".into(),
            })
        } else if rendered.len() < previous_messages.len() {
            Some(PrefixBreak {
                kind: BreakKind::History,
                request_index: index,
                position: rendered.len() as i64,
                detail: format!(
                    "the history shrank from {} to {} messages",
                    previous_messages.len(),
                    rendered.len()
                ),
            })
        } else {
            rendered.iter().zip(&previous_messages).position(|(a, b)| a != b).map(|p| PrefixBreak {
                kind: BreakKind::History,
                request_index: index,
                position: p as i64,
                detail: "an already-sent message was rewritten".into(),
            })
        };
        let found = found.filter(|_| !forgiven)?;
        self.breaks.push(found.clone());
        Some(found)
    }

    pub fn clean(&self) -> bool {
        self.breaks.is_empty()
    }
}
