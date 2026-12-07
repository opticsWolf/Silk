// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What can go wrong reaching an MCP server.
//!
//! Every message names what a person or the model has to do next, in the
//! same voice as the rest of Silk: a missing credential says where to put
//! it, an unreachable server says which server, a wedged call says how
//! long it waited. Nothing here holds a secret value — only names (D22).

use std::fmt;

use silk_core::secrets::missing_credential;

/// One failure from `silk-mcp`.
#[derive(Clone, Debug, PartialEq)]
pub enum McpError {
    /// The server description itself is wrong: a stdio server with no
    /// command, a remote one with no URL, an unparseable transport.
    Config(String),
    /// A named credential has no value. The message says where the value
    /// goes; the name is the only thing in it.
    Credential(String),
    /// Nothing answered, or the handshake did not complete.
    Connect { server: String, message: String },
    /// An operation took longer than its budget.
    Timeout { what: String, seconds: f64 },
    /// The connection died under us (a crashed child, a dropped socket).
    /// The supervisor treats this as the trigger to reconnect.
    Transport(String),
    /// The server answered with a JSON-RPC or protocol error.
    Protocol(String),
    /// There is no live session for this server, and the reason.
    NotConnected { server: String, message: String },
    /// The tool ran and failed. The text is what the model reads.
    Tool { tool: String, message: String },
    /// A `resources/read` failed: an unknown URI, a server that does not
    /// offer resources, a resource it refuses to hand over.
    Resource { uri: String, message: String },
    /// A `prompts/get` failed: an unknown prompt, a missing argument, a
    /// server that does not offer prompts.
    Prompt { name: String, message: String },
    /// The session was closed on purpose (node deleted, config changed).
    Closed(String),
}

impl McpError {
    /// A missing credential, said where a person will look for it.
    pub fn credential(name: &str) -> Self {
        McpError::Credential(missing_credential(name))
    }

    /// Whether the failure means the connection is gone, so a supervisor
    /// should reconnect rather than report and move on.
    pub fn is_transport(&self) -> bool {
        matches!(self, McpError::Transport(_) | McpError::Connect { .. } | McpError::NotConnected { .. })
    }

    /// A one-line summary for a node's status line.
    pub fn summary(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for McpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            McpError::Config(s) => write!(f, "{s}"),
            McpError::Credential(s) => write!(f, "{s}"),
            McpError::Connect { server, message } => {
                write!(f, "MCP server '{server}' could not be reached: {message}")
            }
            McpError::Timeout { what, seconds } => {
                write!(f, "{what} did not answer within {seconds}s")
            }
            McpError::Transport(s) => write!(f, "the MCP connection failed: {s}"),
            McpError::Protocol(s) => write!(f, "the MCP server refused: {s}"),
            McpError::NotConnected { server, message } => {
                write!(f, "MCP server '{server}' is not connected: {message}")
            }
            McpError::Tool { tool, message } => write!(f, "MCP tool '{tool}' failed: {message}"),
            McpError::Resource { uri, message } => write!(f, "MCP resource '{uri}' failed: {message}"),
            McpError::Prompt { name, message } => write!(f, "MCP prompt '{name}' failed: {message}"),
            McpError::Closed(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for McpError {}

impl From<tokio::io::Error> for McpError {
    fn from(e: tokio::io::Error) -> Self {
        McpError::Transport(e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_transport_failure_is_what_asks_for_a_reconnect() {
        assert!(McpError::Transport("pipe closed".into()).is_transport());
        assert!(McpError::NotConnected { server: "mcp".into(), message: "closed".into() }.is_transport());
        assert!(!McpError::Tool { tool: "mcp__x".into(), message: "no such row".into() }.is_transport());
        // A resource or a prompt that failed is the server's refusal, not a
        // reason to reconnect.
        let resource = McpError::Resource { uri: "file:///a".into(), message: "no such resource".into() };
        assert!(!resource.is_transport());
        assert!(!McpError::Prompt { name: "greet".into(), message: "no such prompt".into() }.is_transport());
        assert!(resource.to_string().contains("file:///a"), "{resource}");
        assert!(McpError::Config("no command".into()).to_string().contains("no command"));
    }

    #[test]
    fn messages_name_the_subject() {
        let e = McpError::Connect { server: "github".into(), message: "spawn failed".into() };
        let said = e.to_string();
        assert!(said.contains("github") && said.contains("spawn failed"), "{said}");
        let missing = McpError::credential("GITHUB_TOKEN").to_string();
        assert!(missing.contains("GITHUB_TOKEN"), "{missing}");
    }
}
