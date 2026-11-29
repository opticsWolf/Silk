// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `AgentMessage`: one self-describing message between agents, as Python's
//! `functions/messaging.py` writes it (`to_dict`) and reads it (`from_dict`).

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value as J};

/// The recipient of a message to everyone.
pub const BROADCAST: &str = "*";

fn broadcast() -> String {
    BROADCAST.to_string()
}

fn task() -> String {
    "task".to_string()
}

/// An empty or null recipient or kind reads as its default, as `from_dict`
/// does with `d.get(k) or default`.
fn recipient_or_broadcast<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let v = Option::<String>::deserialize(d)?.unwrap_or_default();
    Ok(if v.is_empty() { broadcast() } else { v })
}

fn kind_or_task<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let v = Option::<String>::deserialize(d)?.unwrap_or_default();
    Ok(if v.is_empty() { task() } else { v })
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentMessage {
    #[serde(default)]
    pub id: String,
    /// The thread a message belongs to; a first message opens its own.
    #[serde(default)]
    pub correlation_id: String,
    #[serde(default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub sender: String,
    #[serde(default = "broadcast", deserialize_with = "recipient_or_broadcast")]
    pub recipient: String,
    /// `task`, `result`, ...
    #[serde(default = "task", deserialize_with = "kind_or_task")]
    pub kind: String,
    /// The one field a message must have (the port's validator checks it).
    pub content: String,
    #[serde(default)]
    pub artifacts: Map<String, J>,
    #[serde(default)]
    pub ts: f64,
}

impl AgentMessage {
    /// A new message with its own thread.
    pub fn new(id: impl Into<String>, content: impl Into<String>) -> Self {
        let id = id.into();
        AgentMessage {
            correlation_id: id.clone(),
            id,
            parent_id: None,
            sender: String::new(),
            recipient: broadcast(),
            kind: task(),
            content: content.into(),
            artifacts: Map::new(),
            ts: 0.0,
        }
    }

    /// A response in the same thread, addressed back to this message's sender.
    pub fn reply(&self, id: impl Into<String>, content: impl Into<String>, sender: &str) -> Self {
        AgentMessage {
            id: id.into(),
            correlation_id: self.correlation_id.clone(),
            parent_id: Some(self.id.clone()),
            sender: if sender.is_empty() { self.recipient.clone() } else { sender.to_string() },
            recipient: if self.sender.is_empty() { broadcast() } else { self.sender.clone() },
            kind: "result".into(),
            content: content.into(),
            artifacts: Map::new(),
            ts: 0.0,
        }
    }

    /// The canvas label: `<Msg task from Planner>`.
    pub fn label(&self) -> String {
        let from = if self.sender.is_empty() { "?" } else { &self.sender };
        format!("<Msg {} from {from}>", self.kind)
    }
}
