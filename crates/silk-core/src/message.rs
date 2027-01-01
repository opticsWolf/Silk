// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! One turn of the history an engine owns.

use serde::{Deserialize, Serialize};
use silk_wire::ToolCall;

/// One speaker in the history.
///
/// The word is the variant name in snake case, once (D10): serde's `rename_all`
/// writes it in a transcript and `strum`'s derive reads it back for
/// [`Role::as_str`], so the wire and the display cannot drift apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, strum::IntoStaticStr)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case", const_into_str)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub const fn as_str(self) -> &'static str {
        self.into_str()
    }
}

/// A history turn. The system prompt is not one: the engine holds it apart
/// (`AgentEngine::system_prompt`), so compaction never has to step round it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// The tool's name, on a `tool` turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The call a `tool` turn answers (native transport).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Structured calls an assistant turn made (native transport). Fenced
    /// calls stay inside `content`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    /// An assistant turn cut short by an interrupt or a stop (§6.4.1).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub partial: bool,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Message {
            role,
            content: content.into(),
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
            finish_reason: None,
            partial: false,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Message::new(Role::User, content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Message::new(Role::Assistant, content)
    }

    pub fn tool(name: impl Into<String>, call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Message {
            name: Some(name.into()),
            tool_call_id: Some(call_id.into()),
            ..Message::new(Role::Tool, content)
        }
    }

    /// Size at the usual four characters a token (Python's
    /// `estimate_entry_tokens`), never zero.
    pub fn estimated_tokens(&self) -> u64 {
        let mut size = self.content.chars().count();
        if !self.tool_calls.is_empty() {
            size += serde_json::to_string(&self.tool_calls).map_or(0, |s| s.len());
        }
        let pictures = crate::pictures::find(&self.content).iter().filter(|p| p.is_raster()).count() as u64;
        (size / 4).max(1) as u64 + pictures * crate::pictures::TOKENS
    }
}
