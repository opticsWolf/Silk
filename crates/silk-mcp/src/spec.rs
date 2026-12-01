// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! How to reach one MCP server, as data (D19–D22).
//!
//! A spec is what a saved graph carries and what a wire shows in a
//! tooltip, so it holds no socket, no secret and no session: a credential
//! is a *name* (D22), resolved when a session connects by
//! [`crate::McpSession::connect`], never stored here.
//!
//! Namespacing is decided in one place (D21): [`McpServerSpec::namespaced`]
//! and [`McpServerSpec::strip_namespace`] are the only two functions that
//! know the separator, so two servers offering `search` cannot collide and
//! every call site agrees on the `<server_id>__<tool>` spelling.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use silk_core::secrets::{missing_credential, SecretResolver};

use crate::error::McpError;

/// The separator between a server id and a tool name (D21).
pub const SEPARATOR: &str = "__";

/// The default `connect` budget: how long a node waits before reporting a
/// failure.
pub const DEFAULT_CONNECT_TIMEOUT: f64 = 30.0;

/// The default `tools/call` budget. A hung server must not hang the run.
pub const DEFAULT_CALL_TIMEOUT: f64 = 120.0;

/// How a server is reached.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Transport {
    /// A child process speaking JSON-RPC on stdin/stdout.
    #[default]
    Stdio,
    /// Streamable HTTP, which is also how a server that pushes messages
    /// down an event stream is reached: the `GET` half is the same
    /// transport's, not a second one.
    Http,
    /// The old spelling for a remote server, kept because a config file in
    /// the wild uses it. It reaches the same client as [`Transport::Http`]:
    /// there is one HTTP transport here, and rmcp 3.11 has no client for a
    /// server that speaks *only* the 2024-11-05 `GET /sse` + `POST /messages`
    /// handshake.
    Sse,
}

impl Transport {
    pub fn as_str(self) -> &'static str {
        match self {
            Transport::Stdio => "stdio",
            Transport::Http => "http",
            Transport::Sse => "sse",
        }
    }

    /// Whether the server is a process on this machine.
    pub fn is_local(self) -> bool {
        matches!(self, Transport::Stdio)
    }

    /// Parse the spelling a graph file or a config file carries.
    pub fn parse(text: &str) -> Result<Transport, McpError> {
        match text.trim().to_ascii_lowercase().as_str() {
            "" | "stdio" | "child" => Ok(Transport::Stdio),
            "http" | "https" | "streamable-http" | "streamablehttp" => Ok(Transport::Http),
            "sse" => Ok(Transport::Sse),
            other => Err(McpError::Config(format!(
                "'{other}' is not an MCP transport: a server is reached over 'stdio', 'http' or 'sse'."
            ))),
        }
    }
}

/// One remote place a server lives, or a child process to start.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct McpServerSpec {
    /// The namespace every tool of this server carries (D21).
    pub id: String,
    pub transport: Transport,
    /// stdio: what to run.
    pub command: String,
    pub args: Vec<String>,
    pub cwd: String,
    /// stdio: extra environment. A value here is configuration, not a
    /// credential; a credential is named below and resolved at connect.
    pub env: BTreeMap<String, String>,
    /// http / sse: where to connect.
    pub url: String,
    /// http / sse: extra headers, as configuration.
    pub headers: BTreeMap<String, String>,
    /// D22: the *name* of a credential, never its value.
    pub credential: String,
    /// Which header the credential goes in. Servers that want their own
    /// header (some use `X-Api-Key`) say so here.
    pub credential_header: String,
    /// What to put before the resolved value. `Bearer ` by default;
    /// empty for a server that wants the raw key.
    pub credential_prefix: String,
    /// An allow-list applied at the server, before the role gate.
    pub allowed_tools: Option<Vec<String>>,
    /// Seconds. `0` means the default.
    pub connect_timeout: f64,
    /// Seconds. `0` means the default. A call that outlives this is
    /// abandoned and reported, never left wedged.
    pub call_timeout: f64,
}

impl Default for McpServerSpec {
    fn default() -> Self {
        McpServerSpec {
            // Python's default id; a graph carries something better.
            id: "mcp".to_string(),
            transport: Transport::Stdio,
            command: String::new(),
            args: Vec::new(),
            cwd: String::new(),
            env: BTreeMap::new(),
            url: String::new(),
            headers: BTreeMap::new(),
            credential: String::new(),
            credential_header: "Authorization".to_string(),
            credential_prefix: "Bearer ".to_string(),
            allowed_tools: None,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            call_timeout: DEFAULT_CALL_TIMEOUT,
        }
    }
}

impl McpServerSpec {
    /// A stdio server, for tests and for a host that builds one itself.
    pub fn stdio(id: &str, command: &str, args: &[&str]) -> Self {
        McpServerSpec {
            id: id.to_string(),
            command: command.to_string(),
            args: args.iter().map(|a| a.to_string()).collect(),
            ..Default::default()
        }
    }

    /// A remote server.
    pub fn http(id: &str, url: &str) -> Self {
        McpServerSpec {
            id: id.to_string(),
            transport: Transport::Http,
            url: url.to_string(),
            ..Default::default()
        }
    }

    /// Whether the description can be connected at all. A missing command
    /// or URL is a node error, not a crash (Python's `is_valid`).
    pub fn is_valid(&self) -> bool {
        if self.id.trim().is_empty() {
            return false;
        }
        match self.transport {
            Transport::Stdio => !self.command.trim().is_empty(),
            Transport::Http | Transport::Sse => !self.url.trim().is_empty(),
        }
    }

    /// What is wrong, in one sentence that names the fix.
    pub fn incomplete(&self) -> Option<String> {
        if self.id.trim().is_empty() {
            return Some(
                "This MCP server needs an id: it is the namespace every tool it offers carries.".to_string(),
            );
        }
        if self.is_valid() {
            return None;
        }
        Some(match self.transport {
            Transport::Stdio => {
                "Incomplete: a stdio MCP server needs a command (for example `npx` or `python`).".to_string()
            }
            Transport::Http | Transport::Sse => {
                "Incomplete: a remote MCP server needs a URL (for example http://localhost:8000/mcp)."
                    .to_string()
            }
        })
    }

    /// The namespace prefix, `"<id>__"`.
    pub fn namespace(&self) -> String {
        format!("{}{}", self.id, SEPARATOR)
    }

    /// `search` → `github__search` (D21).
    pub fn namespaced(&self, tool: &str) -> String {
        format!("{}{}", self.namespace(), tool)
    }

    /// `github__search` → `Some("search")`; a name of another server, or
    /// none, is `None`.
    pub fn strip_namespace<'a>(&self, name: &'a str) -> Option<&'a str> {
        name.strip_prefix(&self.namespace())
    }

    /// Whether this server offers `tool` at all: the allow-list, before
    /// the role gate.
    pub fn allows(&self, tool: &str) -> bool {
        match &self.allowed_tools {
            Some(list) => list.iter().any(|t| t == tool),
            None => true,
        }
    }

    /// The connect budget, as a duration.
    pub fn connect_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs_f64(if self.connect_timeout > 0.0 {
            self.connect_timeout
        } else {
            DEFAULT_CONNECT_TIMEOUT
        })
    }

    /// The call budget, as a duration.
    pub fn call_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs_f64(if self.call_timeout > 0.0 {
            self.call_timeout
        } else {
            DEFAULT_CALL_TIMEOUT
        })
    }

    /// Everything that decides *which* server this is, so a supervisor can
    /// tell a re-evaluation apart from a real change. The timeouts are in
    /// it deliberately: shortening one is a config change.
    pub fn fingerprint(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| self.id.clone())
    }

    /// Connection headers, with the credential resolved (D22).
    ///
    /// Separate from connecting because this is the pure-configuration
    /// half: it can be checked, and its failure explained, with nothing
    /// started. The value is never logged: only the header's *name*-less
    /// presence is observable.
    pub fn resolved_headers(
        &self,
        secrets: &dyn SecretResolver,
    ) -> Result<BTreeMap<String, String>, McpError> {
        let mut headers = self.headers.clone();
        if self.credential.trim().is_empty() {
            return Ok(headers);
        }
        let Some(value) = secrets.resolve(self.credential.trim()) else {
            return Err(McpError::Credential(missing_credential(self.credential.trim())));
        };
        let header = if self.credential_header.trim().is_empty() {
            "Authorization"
        } else {
            self.credential_header.trim()
        };
        headers.insert(header.to_string(), format!("{}{}", self.credential_prefix, value));
        Ok(headers)
    }

    /// The environment the child process gets: the scrubbed part of this
    /// process's, plus the spec's own `env` (D22: a credential is not an
    /// environment value unless it is named as one, and then it is handed
    /// over by name).
    pub fn child_env(&self, secrets: &dyn SecretResolver) -> Vec<(String, String)> {
        let named: Vec<(String, String)> =
            self.env.iter().map(|(k, v)| (k.clone(), resolve_value(v, secrets))).collect();
        let mut env = silk_sandbox::process::scrubbed_env(&named);
        // The spec's own names win, even when one looks like a credential:
        // the person named it here on purpose.
        for (k, v) in named {
            env.retain(|(existing, _)| existing != &k);
            env.push((k, v));
        }
        env
    }

    /// A config-file entry (`mcpServers` shape) as a spec: `command` meanS
    /// stdio, `url` means HTTP, and `type`/`transport` overrides.
    pub fn from_config_entry(id: &str, value: &serde_json::Value) -> Result<Self, McpError> {
        let mut spec = McpServerSpec { id: id.to_string(), ..Default::default() };
        let object = value.as_object().ok_or_else(|| {
            McpError::Config(format!("MCP server '{id}' must be a JSON object with a command or a url"))
        })?;
        let text = |key: &str| object.get(key).and_then(|v| v.as_str()).map(str::to_string);
        let list = |key: &str| -> Vec<String> {
            object
                .get(key)
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_str()).map(str::to_string).collect())
                .unwrap_or_default()
        };
        let map = |key: &str| -> BTreeMap<String, String> {
            object
                .get(key)
                .and_then(|v| v.as_object())
                .map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect())
                .unwrap_or_default()
        };
        if let Some(kind) = text("type").or_else(|| text("transport")) {
            spec.transport = Transport::parse(&kind)?;
        } else if text("url").is_some() {
            spec.transport = Transport::Http;
        }
        spec.command = text("command").unwrap_or_default();
        spec.args = list("args");
        spec.cwd = text("cwd").unwrap_or_default();
        spec.env = map("env");
        spec.url = text("url").unwrap_or_default();
        spec.headers = map("headers");
        spec.credential = text("credential").or_else(|| text("credential_name")).unwrap_or_default();
        if let Some(h) = text("credential_header") {
            spec.credential_header = h;
        }
        if let Some(p) = text("credential_prefix") {
            spec.credential_prefix = p;
        }
        spec.allowed_tools = object
            .get("allowed_tools")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|v| v.as_str()).map(str::to_string).collect());
        if let Some(ms) = object.get("connect_timeout").and_then(|v| v.as_f64()) {
            spec.connect_timeout = ms;
        }
        if let Some(ms) = object.get("call_timeout").and_then(|v| v.as_f64()) {
            spec.call_timeout = ms;
        }
        Ok(spec)
    }

    /// Every server in a config file's `mcpServers` object, in name order.
    pub fn from_config(value: &serde_json::Value) -> Result<Vec<McpServerSpec>, McpError> {
        let servers = match value.get("mcpServers") {
            Some(serde_json::Value::Object(map)) => map,
            Some(_) => {
                return Err(McpError::Config(
                    "In this config, 'mcpServers' must be an object: name → { command | url, ... }."
                        .to_string(),
                ));
            }
            None => {
                return Err(McpError::Config(
                    "The config has no 'mcpServers' object. The shape is the one Claude Desktop and \
                     Cursor use: {\"mcpServers\": {\"name\": {\"command\": \"...\", \"args\": [\"...\"]}}}."
                        .to_string(),
                ));
            }
        };
        let mut out = Vec::with_capacity(servers.len());
        for (id, entry) in servers {
            out.push(McpServerSpec::from_config_entry(id, entry)?);
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(out)
    }
}

/// A `${VAR}` or `${VAR:-default}` reference, expanded where a value is
/// used. A config file is shared by people with different environments, so
/// a reference that resolves to nothing is left as written rather than
/// turning into an empty string.
pub fn expand_env_vars(text: &str) -> String {
    expand_with(text, &|name: &str| std::env::var(name).ok())
}

fn resolve_value(value: &str, secrets: &dyn SecretResolver) -> String {
    expand_with(value, &|name: &str| secrets.resolve(name))
}

fn expand_with(text: &str, lookup: &dyn Fn(&str) -> Option<String>) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find('}') else {
            out.push_str(&rest[start..]);
            return out;
        };
        let inside = &after[..end];
        let (name, fallback) = match inside.split_once(":-") {
            Some((name, fallback)) => (name, Some(fallback)),
            None => (inside, None),
        };
        match lookup(name) {
            Some(value) => out.push_str(&value),
            None => match fallback {
                Some(fallback) => out.push_str(fallback),
                // Unresolved: leave it visible, so the failure names itself.
                None => {
                    out.push_str("${");
                    out.push_str(inside);
                    out.push('}');
                }
            },
        }
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    out
}

/// One server on one wire: which node owns it, and which server it is.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct McpSessionRef {
    /// The node that owns the session (D19). Not the server: two nodes may
    /// name the same server and are two sessions.
    pub node_uid: String,
    pub server_id: String,
}

impl McpSessionRef {
    pub fn new(node_uid: impl Into<String>, server_id: impl Into<String>) -> Self {
        McpSessionRef { node_uid: node_uid.into(), server_id: server_id.into() }
    }

    /// The supervisor's key, as a string that sorts and compares the same
    /// way in a log, a test and a map.
    pub fn key(&self) -> String {
        format!("{}/{}", self.node_uid, self.server_id)
    }
}

/// What travels on an `mcp_servers` wire (§5.1, D20): the live servers,
/// plus what is switched off.
///
/// Exclusions are recorded rather than filtered, because unchecking a tool
/// in the Aggregator is not a reason to tear a connection down and
/// handshake it again when the box is ticked back (D20).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct McpBundle {
    pub servers: Vec<McpSessionRef>,
    /// Whole servers switched off (the Aggregator's category row).
    pub disabled_servers: BTreeSet<String>,
    /// Individual tools switched off, by their namespaced name.
    pub disabled_tools: BTreeSet<String>,
}

impl McpBundle {
    /// This bundle plus one server, replacing any earlier session for the
    /// same server id.
    pub fn with_server(&self, server: McpSessionRef) -> McpBundle {
        let mut servers: Vec<McpSessionRef> =
            self.servers.iter().filter(|s| s.server_id != server.server_id).cloned().collect();
        servers.push(server);
        McpBundle {
            servers,
            disabled_servers: self.disabled_servers.clone(),
            disabled_tools: self.disabled_tools.clone(),
        }
    }

    /// The selection predicate the tool attach asks (D20).
    pub fn permits(&self, server_id: &str, tool: &str) -> bool {
        !self.disabled_servers.contains(server_id) && !self.disabled_tools.contains(tool)
    }

    /// The servers that are on, in order.
    pub fn enabled(&self) -> impl Iterator<Item = &McpSessionRef> {
        let disabled = &self.disabled_servers;
        self.servers.iter().filter(move |s| !disabled.contains(&s.server_id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use silk_core::secrets::Secrets;

    struct Named;
    impl SecretResolver for Named {
        fn resolve(&self, name: &str) -> Option<String> {
            (name == "GITHUB_TOKEN").then(|| "ghp_secret".to_string())
        }
    }

    #[test]
    fn namespacing_is_one_place() {
        let spec = McpServerSpec::stdio("github", "npx", &["server-github"]);
        assert_eq!(spec.namespaced("search"), "github__search");
        assert_eq!(spec.strip_namespace("github__search"), Some("search"));
        assert_eq!(spec.strip_namespace("gitlab__search"), None);
        assert_eq!(spec.strip_namespace("search"), None);
        // A server id containing the separator still strips cleanly.
        let odd = McpServerSpec::stdio("my__odd", "x", &[]);
        assert_eq!(odd.strip_namespace("my__odd__t"), Some("t"));
    }

    #[test]
    fn a_spec_knows_what_it_lacks() {
        let mut spec = McpServerSpec::default();
        assert!(!spec.is_valid());
        assert!(spec.incomplete().unwrap().contains("command"));
        spec.command = "npx".into();
        assert!(spec.is_valid());
        assert!(spec.incomplete().is_none());
        let remote = McpServerSpec { transport: Transport::Http, ..Default::default() };
        assert!(remote.incomplete().unwrap().contains("URL"));
        let nameless = McpServerSpec { id: String::new(), command: "npx".into(), ..Default::default() };
        assert!(nameless.incomplete().unwrap().contains("id"));
    }

    #[test]
    fn a_credential_is_resolved_at_connect_and_never_stored() {
        let spec = McpServerSpec {
            credential: "GITHUB_TOKEN".into(),
            ..McpServerSpec::http("github", "https://example.test/mcp")
        };
        let headers = spec.resolved_headers(&Named).unwrap();
        assert_eq!(headers.get("Authorization").map(String::as_str), Some("Bearer ghp_secret"));
        // The spec itself still carries only the name.
        let json = serde_json::to_string(&spec).unwrap();
        assert!(json.contains("GITHUB_TOKEN"));
        assert!(!json.contains("ghp_secret"), "{json}");
    }

    #[test]
    fn a_missing_credential_says_where_to_put_it() {
        let spec = McpServerSpec {
            credential: "MISSING_TOKEN".into(),
            ..McpServerSpec::http("x", "https://example.test/mcp")
        };
        let err = spec.resolved_headers(&Secrets::environment_only()).unwrap_err();
        let said = err.to_string();
        assert!(said.contains("MISSING_TOKEN"), "{said}");
        assert!(said.contains("secrets.json"), "{said}");
    }

    #[test]
    fn a_custom_header_and_an_empty_prefix_are_honoured() {
        struct Key;
        impl SecretResolver for Key {
            fn resolve(&self, _: &str) -> Option<String> {
                Some("k".into())
            }
        }
        let spec = McpServerSpec {
            credential: "API".into(),
            credential_header: "X-Api-Key".into(),
            credential_prefix: String::new(),
            ..McpServerSpec::http("x", "https://example.test/mcp")
        };
        let headers = spec.resolved_headers(&Key).unwrap();
        assert_eq!(headers.get("X-Api-Key").map(String::as_str), Some("k"));
        assert!(!headers.contains_key("Authorization"));
    }

    #[test]
    fn transports_parse_the_spellings_a_file_carries() {
        assert_eq!(Transport::parse("stdio").unwrap(), Transport::Stdio);
        assert_eq!(Transport::parse("HTTP").unwrap(), Transport::Http);
        assert_eq!(Transport::parse("sse").unwrap(), Transport::Sse);
        assert_eq!(Transport::parse("").unwrap(), Transport::Stdio);
        assert!(Transport::parse("grpc").is_err());
    }

    #[test]
    fn a_config_file_has_the_shape_claude_desktop_uses() {
        let value = serde_json::json!({
            "mcpServers": {
                "zebra": { "url": "http://localhost:1/mcp", "credential": "Z_TOKEN" },
                "alpha": { "command": "npx", "args": ["-y", "server-everything"], "env": {"A": "b"} }
            }
        });
        let specs = McpServerSpec::from_config(&value).unwrap();
        assert_eq!(specs.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), ["alpha", "zebra"]);
        assert_eq!(specs[0].transport, Transport::Stdio);
        assert_eq!(specs[0].env.get("A").map(String::as_str), Some("b"));
        assert_eq!(specs[1].transport, Transport::Http);
        assert_eq!(specs[1].credential, "Z_TOKEN");
        assert!(McpServerSpec::from_config(&serde_json::json!({})).is_err());
        assert!(McpServerSpec::from_config(&serde_json::json!({"mcpServers": []})).is_err());
    }

    #[test]
    fn env_references_expand_with_a_default() {
        // A name nobody sets stays visible, so the failure names itself.
        assert_eq!(expand_env_vars("${SILK_SURELY_UNSET}"), "${SILK_SURELY_UNSET}");
        assert_eq!(expand_env_vars("${SILK_SURELY_UNSET:-fallback}"), "fallback");
        assert_eq!(expand_env_vars("a ${SILK_SURELY_UNSET:-b} c"), "a b c");
        assert_eq!(expand_env_vars("no reference"), "no reference");
        assert_eq!(expand_env_vars("unclosed ${SILK_SURELY_UNSET"), "unclosed ${SILK_SURELY_UNSET");
        // PATH is set on every machine this runs on.
        assert!(!expand_env_vars("${PATH}").contains("${"));
    }

    #[test]
    fn a_bundle_records_exclusions_rather_than_filtering() {
        let bundle = McpBundle::default()
            .with_server(McpSessionRef::new("node1", "github"))
            .with_server(McpSessionRef::new("node2", "gitlab"));
        assert_eq!(bundle.servers.len(), 2);
        // Re-adding one server replaces it; it never doubles.
        let bundle = bundle.with_server(McpSessionRef::new("node1", "github"));
        assert_eq!(bundle.servers.len(), 2);
        assert!(bundle.permits("github", "github__search"));
        let off = McpBundle { disabled_tools: ["github__search".to_string()].into(), ..bundle };
        assert!(!off.permits("github", "github__search"));
        assert!(off.permits("github", "github__issues"));
        assert_eq!(off.servers.len(), 2, "an excluded tool keeps its session");
    }

    #[test]
    fn a_bundle_is_the_wire_type_the_port_declares() {
        // §5.1: `{ servers: [{node_uid, server_id}], disabled_tools: [...] }`,
        // so a saved graph reads the way the plan writes it.
        let json = serde_json::json!({
            "servers": [{"node_uid": "n1", "server_id": "github"}],
            "disabled_tools": ["github__search"],
            "disabled_servers": []
        });
        let bundle: McpBundle = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(bundle.servers, vec![McpSessionRef::new("n1", "github")]);
        assert!(!bundle.permits("github", "github__search"));
        assert_eq!(serde_json::to_value(&bundle).unwrap(), json);
        // Absence passes: an empty wire is an empty bundle.
        let empty: McpBundle = serde_json::from_value(serde_json::json!({})).unwrap();
        assert!(empty.servers.is_empty());
    }

    #[test]
    fn the_child_environment_is_scrubbed_then_named() {
        std::env::set_var("SILK_MCP_TEST_SECRET", "s3cret");
        let spec = McpServerSpec {
            env: [("SILK_HANDED".to_string(), "yes".to_string())].into(),
            ..McpServerSpec::stdio("m", "x", &[])
        };
        let env = spec.child_env(&Secrets::environment_only());
        assert!(env.iter().any(|(k, v)| k == "SILK_HANDED" && v == "yes"));
        // A credential-shaped variable of this process is not inherited.
        assert!(!env.iter().any(|(k, _)| k == "SILK_MCP_TEST_SECRET"));
        assert!(env.iter().any(|(k, _)| k == "PATH"));
    }
}
