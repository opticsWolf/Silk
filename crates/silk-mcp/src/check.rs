// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk-cli mcp-check`: connect, list, call one probe, print the reach
//! report (§13, §20's M-S8 gate).
//!
//! This is the support tool and the CI gate in one: it is what a person
//! runs when a server "does not work", and what a job runs against the
//! reference `everything` server to prove the transports still speak. So it
//! prints everything needed to tell a config error from a protocol error
//! from a dead child, and it exits non-zero when the session could not be
//! opened at all.

use std::path::Path;

use serde_json::Value as J;
use silk_core::secrets::SecretResolver;

use crate::error::McpError;
use crate::reach::ReachReport;
use crate::session::{McpSession, ServerView};
use crate::spec::McpServerSpec;

/// What one probe call did.
#[derive(Clone, Debug, PartialEq)]
pub struct Probe {
    pub tool: String,
    pub args: J,
    pub ok: bool,
    /// The result text (or the server's error), trimmed for a terminal.
    pub text: String,
}

/// Everything `mcp-check` learned.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckReport {
    pub spec: McpServerSpec,
    pub server: ServerView,
    pub reach: ReachReport,
    /// `(namespaced name, floor, one-line annotations)` in name order.
    pub tools: Vec<(String, String, String)>,
    /// `(uri, name)`.
    pub resources: Vec<(String, String)>,
    /// `(uri_template, name)` (M-S10): what can be read but not enumerated.
    pub resource_templates: Vec<(String, String)>,
    /// `(name, description)`.
    pub prompts: Vec<(String, String)>,
    /// What the session could not list, when a roster came back empty
    /// because a listing failed rather than because there is nothing.
    pub notes: Vec<String>,
    pub probe: Option<Probe>,
    /// What the child wrote on stderr, when it wrote anything.
    pub stderr: Vec<String>,
}

/// How much of one probe result is printed.
pub const PROBE_LINES: usize = 20;

/// Connect to one server, list what it offers, and make one call.
///
/// The probe is the named tool, or the first tool that takes no required
/// arguments (a server with only interactive tools gets no probe, which is
/// a fact about the server, not a failure).
pub async fn check(
    spec: McpServerSpec,
    secrets: &dyn SecretResolver,
    probe: Option<&str>,
    args: Option<J>,
) -> Result<CheckReport, McpError> {
    let session = McpSession::connect(spec.clone(), secrets).await?;
    let tools = session
        .tools()
        .iter()
        .map(|entry| (entry.namespaced.clone(), floor_label(entry.floor), annotations_line(entry)))
        .collect();
    let resources =
        session.resources().iter().map(|resource| (resource.uri.clone(), resource.name.clone())).collect();
    let resource_templates = session
        .resource_templates()
        .iter()
        .map(|template| (template.uri_template.clone(), template.name.clone()))
        .collect();
    let prompts = session
        .prompts()
        .iter()
        .map(|prompt| (prompt.name.clone(), prompt.description.clone().unwrap_or_default()))
        .collect();
    let notes = session.listing_notes().to_vec();
    let reach = session.reach();
    let server = session.server().clone();

    let chosen = match probe {
        // A probe may be named the way the model sees it or the way the
        // server does; the report always shows the namespaced spelling.
        Some(name) => Some(match spec.strip_namespace(name) {
            Some(_) => name.to_string(),
            None => spec.namespaced(name),
        }),
        None => session
            .tools()
            .iter()
            .find(|entry| takes_no_arguments(&entry.parameters))
            .map(|entry| entry.namespaced.clone()),
    };
    let mut probe_out = None;
    if let Some(tool) = chosen {
        let arguments = match &args {
            Some(J::Object(map)) => map.clone(),
            Some(other) => {
                return Err(McpError::Config(format!(
                    "--args must be a JSON object, not {other}. Try --args '{{\"query\": \"x\"}}'."
                )))
            }
            None => serde_json::Map::new(),
        };
        let shown = J::Object(arguments.clone());
        let (ok, text) = match session.call(&tool, arguments).await {
            Ok(rendered) => {
                let failed = rendered.is_error;
                let text = rendered.text;
                (!failed, text)
            }
            Err(error) => (false, error.to_string()),
        };
        probe_out = Some(Probe { tool, args: shown, ok, text: trim(&text, PROBE_LINES) });
    }

    session.close().await;
    Ok(CheckReport {
        spec,
        server,
        reach,
        tools,
        resources,
        resource_templates,
        prompts,
        notes,
        probe: probe_out,
        stderr: Vec::new(),
    })
}

/// Read a config file and check every server in it (or just one).
pub async fn check_config(
    path: &Path,
    only: Option<&str>,
    secrets: &dyn SecretResolver,
    probe: Option<&str>,
    args: Option<J>,
) -> Result<Vec<CheckReport>, McpError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| McpError::Config(format!("cannot read MCP config '{}': {e}", path.display())))?;
    let text = crate::spec::expand_env_vars(&text);
    let value: J = serde_json::from_str(&text)
        .map_err(|e| McpError::Config(format!("MCP config '{}' is not JSON: {e}", path.display())))?;
    let mut specs = McpServerSpec::from_config(&value)?;
    if let Some(only) = only {
        specs.retain(|spec| spec.id == only);
        if specs.is_empty() {
            return Err(McpError::Config(format!("the config has no MCP server called '{only}'")));
        }
    }
    if specs.is_empty() {
        return Err(McpError::Config(format!("MCP config '{}' lists no servers to check", path.display())));
    }
    let mut reports = Vec::with_capacity(specs.len());
    for spec in specs {
        reports.push(check(spec, secrets, probe, args.clone()).await?);
    }
    Ok(reports)
}

/// The report, as `mcp-check` prints it.
pub fn render(report: &CheckReport) -> String {
    let mut out = Vec::new();
    out.push(format!(
        "MCP server '{}' ({}) — {}",
        report.spec.id,
        report.spec.transport.as_str(),
        if report.spec.transport.is_local() { report.spec.command.clone() } else { report.spec.url.clone() }
    ));
    out.push(format!(
        "  server: {} {} (protocol {})",
        if report.server.name.is_empty() { "unnamed" } else { &report.server.name },
        report.server.version,
        if report.server.protocol_version.is_empty() { "unstated" } else { &report.server.protocol_version }
    ));
    if let Some(instructions) = &report.server.instructions {
        let first = instructions.lines().next().unwrap_or_default().trim();
        if !first.is_empty() {
            out.push(format!("  instructions: {}", trim(first, 1)));
        }
    }
    let caps = [
        ("tools", report.server.has_tools),
        ("resources", report.server.has_resources),
        ("prompts", report.server.has_prompts),
        ("logging", report.server.has_logging),
    ]
    .iter()
    .filter(|(_, on)| *on)
    .map(|(name, _)| *name)
    .collect::<Vec<_>>();
    out.push(format!(
        "  capabilities: {}",
        if caps.is_empty() { "none advertised".to_string() } else { caps.join(", ") }
    ));

    out.push(format!("  tools ({}):", report.tools.len()));
    for (name, floor, annotations) in &report.tools {
        if annotations.is_empty() {
            out.push(format!("    {name} — {floor}"));
        } else {
            out.push(format!("    {name} — {floor} ({annotations})"));
        }
    }
    if !report.resources.is_empty() {
        out.push(format!("  resources ({}):", report.resources.len()));
        for (uri, name) in &report.resources {
            out.push(format!("    {name} — {uri}"));
        }
    }
    if !report.resource_templates.is_empty() {
        out.push(format!("  resource templates ({}):", report.resource_templates.len()));
        for (uri_template, name) in &report.resource_templates {
            out.push(format!("    {name} — {uri_template}"));
        }
    }
    if !report.prompts.is_empty() {
        out.push(format!("  prompts ({}):", report.prompts.len()));
        for (name, description) in &report.prompts {
            if description.is_empty() {
                out.push(format!("    {name}"));
            } else {
                out.push(format!("    {name} — {description}"));
            }
        }
    }
    match &report.probe {
        Some(probe) => {
            out.push(format!(
                "  probe: {} {} → {}",
                probe.tool,
                probe.args,
                if probe.ok { "ok" } else { "failed" }
            ));
            for line in probe.text.lines() {
                out.push(format!("    {line}"));
            }
        }
        None => out
            .push("  probe: skipped (no tool takes no required arguments; name one with --tool)".to_string()),
    }
    out.push("  reach:".to_string());
    for line in report.reach.lines() {
        out.push(format!("    {line}"));
    }
    for line in &report.notes {
        out.push(format!("  note: {line}"));
    }
    for line in &report.stderr {
        out.push(format!("  stderr: {line}"));
    }
    out.join("\n")
}

fn floor_label(floor: silk_core::Floor) -> String {
    match floor {
        silk_core::Floor::ReadOnly => "read-only",
        silk_core::Floor::Mutating => "mutating",
        silk_core::Floor::External => "external",
        silk_core::Floor::Process => "process",
        silk_core::Floor::Load => "load",
    }
    .to_string()
}

fn annotations_line(entry: &crate::session::ToolEntry) -> String {
    let Some(annotations) = &entry.annotations else {
        return String::new();
    };
    let mut flags = Vec::new();
    if annotations.read_only_hint == Some(true) {
        flags.push("readOnly");
    }
    if annotations.destructive_hint == Some(true) {
        flags.push("destructive");
    }
    if annotations.open_world_hint == Some(true) {
        flags.push("openWorld");
    }
    flags.join(", ")
}

/// Whether a tool's schema requires nothing, so a probe can call it with
/// `{}`.
fn takes_no_arguments(parameters: &J) -> bool {
    match parameters.get("required") {
        Some(J::Array(required)) => required.is_empty(),
        Some(J::Null) | None => true,
        _ => false,
    }
}

fn trim(text: &str, lines: usize) -> String {
    let mut out: Vec<&str> = text.lines().take(lines).collect();
    if text.lines().count() > lines {
        out.push("[...]");
    }
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report() -> CheckReport {
        CheckReport {
            spec: McpServerSpec::stdio("everything", "npx", &["-y", "server-everything"]),
            server: ServerView {
                name: "everything".into(),
                version: "1.0.0".into(),
                protocol_version: "2025-06-18".into(),
                has_tools: true,
                ..Default::default()
            },
            reach: ReachReport::new(
                "everything",
                [("write_file".to_string(), None), ("add".to_string(), None)],
            ),
            tools: vec![
                ("everything__add".to_string(), "external".to_string(), "readOnly".to_string()),
                ("everything__write_file".to_string(), "external".to_string(), String::new()),
            ],
            resources: vec![("file:///a.txt".to_string(), "a.txt".to_string())],
            resource_templates: vec![("file:///notes/{path}".to_string(), "notes".to_string())],
            prompts: vec![("greet".to_string(), "Say hello".to_string())],
            notes: vec!["Listing the prompts of this server failed: no such method".to_string()],
            probe: Some(Probe {
                tool: "everything__add".to_string(),
                args: serde_json::json!({"a": 1, "b": 2}),
                ok: true,
                text: "3".to_string(),
            }),
            stderr: vec![],
        }
    }

    #[test]
    fn the_report_names_the_floors_and_the_reach() {
        let text = render(&report());
        assert!(text.contains("MCP server 'everything' (stdio)"), "{text}");
        assert!(text.contains("everything__add — external (readOnly)"), "{text}");
        assert!(
            text.contains("everything__write_file — external\n") || text.contains("write_file — external"),
            "{text}"
        );
        assert!(text.contains("capabilities: tools"), "{text}");
        assert!(text.contains("probe: everything__add {\"a\":1,\"b\":2} → ok"), "{text}");
        assert!(text.contains("write_file"), "{text}");
        assert!(text.contains("do not apply"), "{text}");
        assert!(text.contains("resources (1)"), "{text}");
        assert!(text.contains("resource templates (1)"), "{text}");
        assert!(text.contains("notes — file:///notes/{path}"), "{text}");
        assert!(text.contains("note: Listing the prompts"), "{text}");
        assert!(text.contains("prompts (1)"), "{text}");
    }

    #[test]
    fn a_report_without_a_probe_says_why() {
        let mut report = report();
        report.probe = None;
        assert!(render(&report).contains("probe: skipped"));
        assert!(render(&report).contains("--tool"));
    }

    #[test]
    fn a_probe_tool_is_one_that_requires_nothing() {
        assert!(takes_no_arguments(&serde_json::json!({"type": "object"})));
        assert!(takes_no_arguments(&serde_json::json!({"type": "object", "required": []})));
        assert!(!takes_no_arguments(&serde_json::json!({"required": ["path"]})));
        assert_eq!(trim("a\nb\nc", 2), "a\nb\n[...]");
        assert_eq!(trim("a\nb", 5), "a\nb");
    }
}
