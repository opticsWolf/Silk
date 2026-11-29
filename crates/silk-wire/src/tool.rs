// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! A tool call and its result, with the field names Python's
//! `EventToolCall` / `EventToolResult` use.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as J};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolCall {
    pub call_id: String,
    pub tool_name: String,
    pub tool_args: Map<String, J>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolResult {
    pub call_id: String,
    pub tool_name: String,
    /// The result text. Content: it never goes on the `events` wire.
    pub result: String,
    pub error: bool,
    pub error_message: Option<String>,
}

impl ToolResult {
    pub fn ok(call: &ToolCall, result: impl Into<String>) -> Self {
        ToolResult {
            call_id: call.call_id.clone(),
            tool_name: call.tool_name.clone(),
            result: result.into(),
            ..Default::default()
        }
    }

    /// A failed call. The message names the fix where there is one: the
    /// model reads it.
    pub fn failed(call: &ToolCall, message: impl Into<String>) -> Self {
        let message = message.into();
        ToolResult {
            call_id: call.call_id.clone(),
            tool_name: call.tool_name.clone(),
            result: message.clone(),
            error: true,
            error_message: Some(message),
        }
    }
}
