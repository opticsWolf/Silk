// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Silk's run events and stored turns as ACP `session/update`s.
//!
//! A live run maps its [`StreamEvent`]s: deltas become
//! `agent_message_chunk`, a tool call `tool_call` (pending), its result
//! `tool_call_update` (completed or failed). An editing call's file is
//! read through the sandbox before and after, so the update carries a
//! diff. A loaded session replays its stored turns the same way.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use agent_client_protocol::v1::schema::{
    Content, ContentBlock, ContentChunk, Diff, SessionUpdate, ToolCall, ToolCallContent, ToolCallLocation,
    ToolCallStatus, ToolCallUpdate, ToolCallUpdateFields, ToolKind,
};
use serde_json::{Map, Value as J};
use silk_core::{Message, Role};
use silk_sandbox::{Access, Sandbox};
use silk_wire::StreamEvent;

/// A result shown to the client is cut here; the model saw all of it.
pub const SHOWN_RESULT: usize = 8000;
/// Files larger than this get no diff.
const DIFF_CAP: u64 = 1 << 20;

/// What ACP calls the kind of a Silk tool.
pub fn kind_of(tool: &str) -> ToolKind {
    match tool {
        "read_file" | "view_file" | "list_directory" | "directory_tree" | "file_info" | "diff_files" => {
            ToolKind::Read
        }
        "write_file" | "append_file" | "edit_file" | "insert_text" | "create_directory" | "copy_file" => {
            ToolKind::Edit
        }
        "delete_file" => ToolKind::Delete,
        "move_file" => ToolKind::Move,
        "find_files" | "search_files" | "ripgrep_search" => ToolKind::Search,
        _ => ToolKind::Other,
    }
}

/// The file a call is about, by the tools' own argument names.
fn target(args: &Map<String, J>) -> Option<String> {
    ["path", "destination"]
        .iter()
        .find_map(|k| args.get(*k).and_then(J::as_str))
        .filter(|p| !p.is_empty())
        .map(str::to_string)
}

fn title(tool: &str, args: &Map<String, J>) -> String {
    match target(args) {
        Some(p) => format!("{tool} {p}"),
        None => tool.to_string(),
    }
}

fn shown(text: &str) -> String {
    if text.chars().count() <= SHOWN_RESULT {
        return text.to_string();
    }
    let cut: String = text.chars().take(SHOWN_RESULT).collect();
    format!("{cut}\n… (cut for display)")
}

/// The pending `tool_call` a call opens with.
pub fn tool_call(call_id: &str, tool: &str, args: &Map<String, J>) -> ToolCall {
    let mut tc = ToolCall::new(call_id.to_string(), title(tool, args))
        .kind(kind_of(tool))
        .status(ToolCallStatus::Pending)
        .raw_input(J::Object(args.clone()));
    if let Some(p) = target(args) {
        tc = tc.locations(vec![ToolCallLocation::new(p)]);
    }
    tc
}

/// The update that ends a call.
pub fn tool_done(call_id: &str, result: &str, failed: bool, diff: Option<Diff>) -> ToolCallUpdate {
    let mut content = Vec::new();
    if let Some(d) = diff {
        content.push(ToolCallContent::Diff(d));
    }
    content.push(ToolCallContent::Content(Content::new(shown(result))));
    let status = if failed { ToolCallStatus::Failed } else { ToolCallStatus::Completed };
    ToolCallUpdate::new(call_id.to_string(), ToolCallUpdateFields::new().status(status).content(content))
}

fn text_chunk(text: &str) -> ContentChunk {
    ContentChunk::new(ContentBlock::from(text.to_string()))
}

/// One run's events to updates.
pub struct Updates {
    sandbox: Arc<Sandbox>,
    /// Editing calls in flight: the file, and its text before (`None`
    /// when it did not exist).
    before: HashMap<String, (PathBuf, Option<String>)>,
}

impl Updates {
    pub fn new(sandbox: Arc<Sandbox>) -> Self {
        Updates { sandbox, before: HashMap::new() }
    }

    /// The file's text, through the sandbox: `Err` when the sandbox
    /// refuses the path or the file is too large to show.
    fn read(&self, raw: &str) -> Result<(PathBuf, Option<String>), ()> {
        let r = self.sandbox.resolve(raw, Access::Read).map_err(|_| ())?;
        if !r.path.is_file() {
            return Ok((r.path, None));
        }
        let (bytes, more) = self.sandbox.read_capped(&r, 0, DIFF_CAP).map_err(|_| ())?;
        if more {
            return Err(());
        }
        Ok((r.path, String::from_utf8(bytes).ok()))
    }

    pub fn update(&mut self, event: &StreamEvent) -> Vec<SessionUpdate> {
        match event {
            StreamEvent::Delta { delta, .. } if !delta.is_empty() => {
                vec![SessionUpdate::AgentMessageChunk(text_chunk(delta))]
            }
            StreamEvent::ToolCall { tool_name, tool_args, call_id } => {
                if kind_of(tool_name) == ToolKind::Edit {
                    if let Some(Ok(snap)) = target(tool_args).map(|p| self.read(&p)) {
                        self.before.insert(call_id.clone(), snap);
                    }
                }
                vec![SessionUpdate::ToolCall(tool_call(call_id, tool_name, tool_args))]
            }
            StreamEvent::ToolResult { result, call_id, error, .. } => {
                let diff = self.before.remove(call_id).filter(|_| !error).and_then(|(path, old)| {
                    let raw = path.to_string_lossy().to_string();
                    let (_, new) = self.read(&raw).ok()?;
                    let new = new?;
                    (old.as_deref() != Some(new.as_str())).then(|| Diff::new(path, new).old_text(old))
                });
                vec![SessionUpdate::ToolCallUpdate(tool_done(call_id, result, *error, diff))]
            }
            StreamEvent::Error { error, recoverable: false, .. } => {
                vec![SessionUpdate::AgentMessageChunk(text_chunk(&format!("\n\nError: {error}")))]
            }
            _ => Vec::new(),
        }
    }
}

/// A stored turn as the updates that replay it (`session/load`).
pub fn replay(message: &Message) -> Vec<SessionUpdate> {
    let mut out = Vec::new();
    match message.role {
        Role::User => out.push(SessionUpdate::UserMessageChunk(text_chunk(&message.content))),
        Role::Assistant => {
            if !message.content.is_empty() {
                out.push(SessionUpdate::AgentMessageChunk(text_chunk(&message.content)));
            }
            for c in &message.tool_calls {
                out.push(SessionUpdate::ToolCall(tool_call(&c.call_id, &c.tool_name, &c.tool_args)));
            }
        }
        Role::Tool => {
            if let Some(id) = &message.tool_call_id {
                out.push(SessionUpdate::ToolCallUpdate(tool_done(id, &message.content, false, None)));
            }
        }
        Role::System => {}
    }
    out
}
