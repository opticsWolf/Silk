// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.acp_worker`: form **D** — a declaration and a kernel, no renderer.
//!
//! The node **runs nothing**. It describes an external coding agent — its
//! program, permissions, folder, toolset and role — as a team worker and
//! appends that descriptor to the chain arriving on `workers_in`, so a series of
//! Worker nodes is one roster an Orchestrator or a coding-agent lead can
//! delegate to. The descriptor is plain JSON: the same worker chain
//! `silk.worker` appends to, with `kind: "acp"` marking an external coding
//! agent instead of a model. It carries only names and settings — never a
//! secret, never a tool-server port, and only the names of environment
//! variables.
//!
//! Because the declaration's execution is `native`, Weave evaluates it on its
//! own; nobody has to press Run before a team sees the coding agent.

use std::path::PathBuf;

use serde_json::{json, Value};
use silk_acp::client::AgentSpec;

use crate::kernel::{kind_of, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::ports;
use crate::registry::KindEntry;
use crate::workspace::Workspace;

use super::acp_agent::{
    AGENT_CONTROL, APPROVAL_CONTROL, ARGS_CONTROL, COMMAND_CONTROL, CWD_PORT, DEFAULT_TIMEOUT_S, ENV_CONTROL,
    STATUS_CONTROL, TIMEOUT_CONTROL,
};
use super::acp_presets::{launch, Approval, Preset};
use super::acp_team::choose_workspace;
use super::controls;
use super::mount::ToolMount;

/// The kind's declaration (`declarations/silk.acp_worker.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.acp_worker.json");

/// The name the team addresses this worker by.
pub const WORKER_NAME_CONTROL: &str = "worker_name";
/// Its speciality, shown in the team roster.
pub const DESCRIPTION_CONTROL: &str = "description";
/// The worker chain arriving at this node.
pub const WORKERS_IN_PORT: &str = "workers_in";
/// The worker chain leaving this node.
pub const WORKERS_OUT_PORT: &str = "workers";
/// The descriptor's marker for a coding-agent worker.
pub const ACP_KIND: &str = "acp";

/// `silk.acp_worker`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.acp_worker", declaration: DECLARATION, make: new_kernel };

/// A new `silk.acp_worker` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(AcpWorkerKernel)
}

/// The `silk.acp_worker` kernel.
#[derive(Debug, Default)]
pub struct AcpWorkerKernel;

impl SilkKernel for AcpWorkerKernel {
    fn declaration() -> Value {
        super::parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        evaluate_as_worker(inputs, cx)
    }
}

/// The chain arriving on `workers_in`: a list of worker specs.
pub fn chain_of(inputs: &PortValues) -> Result<Vec<Value>, NodeError> {
    match inputs.get(WORKERS_IN_PORT) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => Ok(items.clone()),
        Some(other) => Err(NodeError::new(format!(
            "'{WORKERS_IN_PORT}' needs a list of worker specs, got {}; chain Worker nodes into it",
            kind_of(other)
        ))),
    }
}

/// Build the worker descriptor from an ACP worker node's inputs, controls and
/// display title.
pub fn describe_worker(inputs: &PortValues, title: Option<&str>) -> Result<Value, String> {
    let name = controls::text_trimmed(inputs, WORKER_NAME_CONTROL, "").map_err(|error| error.message)?;
    if name.is_empty() {
        return Err("it has no worker name; fill in worker_name so a team can address it".to_string());
    }
    let description = controls::text(inputs, DESCRIPTION_CONTROL, "").map_err(|error| error.message)?;
    let description = description.trim().to_string();
    let preset = parse_choice(inputs, AGENT_CONTROL, Preset::ClaudeCode, Preset::parse)?;
    let approval = parse_choice(inputs, APPROVAL_CONTROL, Approval::Ask, Approval::parse)?;
    let limit = controls::int(inputs, TIMEOUT_CONTROL, DEFAULT_TIMEOUT_S).map_err(|error| error.message)?;
    if limit < 1 {
        return Err(format!("'{TIMEOUT_CONTROL}' must be at least 1 second, got {limit}"));
    }
    let command = controls::text_trimmed(inputs, COMMAND_CONTROL, "").map_err(|error| error.message)?;
    let args = controls::text_trimmed(inputs, ARGS_CONTROL, "").map_err(|error| error.message)?;
    let env = controls::text_trimmed(inputs, ENV_CONTROL, "").map_err(|error| error.message)?;
    let names = AgentSpec::names(&env);
    let env_text = names.join(", ");
    launch(preset, approval, &command, &args, &env_text)?;

    let toolset = inputs.get("toolset").cloned().unwrap_or(Value::Null);
    if !toolset.is_null() {
        ports::validate("silk_toolset", &toolset).map_err(|error| error.message)?;
    }
    let role = inputs.get("role").cloned().unwrap_or(Value::Null);
    let permissions = inputs.get("permissions").cloned().unwrap_or(Value::Null);
    if !permissions.is_null() {
        ports::validate("file_permissions", &permissions).map_err(|error| error.message)?;
    }
    let workspace_value = inputs.get("workspace").cloned().unwrap_or(Value::Null);
    ports::validate("silk_workspace", &workspace_value).map_err(|error| error.message)?;
    let own_workspace =
        Workspace::from_value(&workspace_value).map_err(|message| format!("'workspace' {message}"))?;
    let toolset_workspace = ToolMount::from_toolset(&toolset).workspace;
    let effective = choose_workspace(own_workspace, toolset_workspace, None, "this agent")?;
    if let Some(workspace) = &effective {
        let folder = PathBuf::from(&workspace.folder);
        if !folder.is_dir() {
            return Err(format!("'workspace' folder '{}' is not a directory", folder.display()));
        }
    }
    let cwd = resolve_cwd(inputs)?;

    // The descriptor is shared and saved: env_passthrough holds names only,
    // and no session, secret or bridge port exists in it.
    let mut descriptor = json!({
        "kind": ACP_KIND,
        "name": name,
        "description": description,
        "role": role,
        "toolset": toolset,
        "permissions": permissions,
        "agent": preset.id(),
        "approval": approval.id(),
        "command": command,
        "args": args,
        "env_passthrough": names,
        "timeout_s": limit,
        "cwd": cwd.to_string_lossy(),
        "workspace": workspace_value,
    });
    if let Some(title) = title.and_then(crate::kernel::clean_title) {
        if let Some(fields) = descriptor.as_object_mut() {
            fields.insert("title".to_string(), json!(title));
        }
    }
    Ok(descriptor)
}

fn parse_choice<T>(
    inputs: &PortValues,
    name: &str,
    default: T,
    parse: fn(&str) -> Option<T>,
) -> Result<T, String> {
    let text = controls::text_trimmed(inputs, name, "").map_err(|error| error.message)?;
    if text.is_empty() {
        return Ok(default);
    }
    parse(&text).ok_or_else(|| format!("'{name}' has no choice '{text}'"))
}

/// The directory a run opens in when it has no workspace at all.
pub fn resolve_cwd(inputs: &PortValues) -> Result<PathBuf, String> {
    let named = controls::text_trimmed(inputs, CWD_PORT, "").map_err(|error| error.message)?;
    let cwd = if named.is_empty() {
        std::env::current_dir().map_err(|error| format!("this process has no directory: {error}"))?
    } else {
        PathBuf::from(&named)
    };
    if !cwd.is_dir() {
        return Err(format!("'cwd' is '{}', which is not a directory", cwd.display()));
    }
    Ok(cwd)
}

/// The effective folder of a descriptor, for a status line.
fn descriptor_folder(descriptor: &Value) -> String {
    let own = descriptor.get("workspace").and_then(|value| Workspace::from_value(value).ok().flatten());
    let toolset =
        descriptor.get("toolset").map(|toolset| ToolMount::from_toolset(toolset).workspace).unwrap_or(None);
    if let Some(workspace) = own.or(toolset) {
        return workspace.folder;
    }
    descriptor.get("cwd").and_then(Value::as_str).unwrap_or_default().to_string()
}

/// Evaluate an ACP worker node: append its descriptor to the chain, or show why
/// it cannot be a worker and pass the chain on unchanged. It never starts a
/// program or opens a tool-server port.
pub fn evaluate_as_worker(inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
    let chain = chain_of(inputs)?;
    match describe_worker(inputs, cx.title()) {
        Ok(descriptor) => {
            let name = descriptor.get("name").and_then(Value::as_str).unwrap_or_default().to_string();
            if chain.iter().any(|row| row.get("name").and_then(Value::as_str) == Some(name.as_str())) {
                let line = format!("Worker '{name}' is already in chain — this agent is not added.");
                cx.display(STATUS_CONTROL, json!(line));
                return Ok(Outputs::new().with(WORKERS_OUT_PORT, json!(chain)));
            }
            let folder = descriptor_folder(&descriptor);
            let label = descriptor
                .get("agent")
                .and_then(Value::as_str)
                .and_then(Preset::parse)
                .map(Preset::label)
                .unwrap_or("Custom");
            let mut grown = chain;
            let count = grown.len() + 1;
            grown.push(descriptor);
            cx.display(
                STATUS_CONTROL,
                json!(format!("Worker '{name}' ready (ACP: {label}, in {folder}). {count} in chain.")),
            );
            Ok(Outputs::new().with(WORKERS_OUT_PORT, json!(grown)))
        }
        Err(message) => {
            cx.display(STATUS_CONTROL, json!(format!("{message} — this agent is not added.")));
            Ok(Outputs::new().with(WORKERS_OUT_PORT, json!(chain)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    #[test]
    fn the_declaration_is_native_and_not_manual() {
        let declaration = AcpWorkerKernel::declaration();
        assert_eq!(declaration["kind"], "silk.acp_worker");
        assert_eq!(declaration["meta"]["name"], "Silk ACP Worker");
        assert_eq!(declaration["meta"]["title"], "Silk ACP Worker");
        assert_eq!(declaration["execution"], "native", "Weave must evaluate it without a Run press");
        let inputs: Vec<&str> = declaration["ports"]["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|port| port["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            inputs,
            [
                "cwd",
                "agent",
                "approval",
                "command",
                "args",
                "env_passthrough",
                "timeout_s",
                "workspace",
                "toolset",
                "role",
                "permissions",
                "description",
                "workers_in"
            ]
        );
        let outputs: Vec<&str> = declaration["ports"]["outputs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|port| port["name"].as_str().unwrap())
            .collect();
        assert_eq!(outputs, ["workers"]);
        let controls: Vec<&str> = declaration["controls"]
            .as_array()
            .unwrap()
            .iter()
            .map(|control| control["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            controls,
            [
                "worker_name",
                "description",
                "agent",
                "approval",
                "cwd",
                "section_command",
                "command",
                "args",
                "env_passthrough",
                "timeout_s",
                "status"
            ]
        );
    }

    #[test]
    fn a_plain_compute_gives_the_workers_output() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-worker", &mut sink);
        let inputs = PortValues::new()
            .with(WORKER_NAME_CONTROL, "coder")
            .with(DESCRIPTION_CONTROL, "writes code")
            .with(CWD_PORT, std::env::current_dir().unwrap().to_string_lossy().to_string());
        let outputs = AcpWorkerKernel.compute(&inputs, &mut cx).expect("the worker evaluates");
        let workers = outputs.get(WORKERS_OUT_PORT).cloned().expect("the workers output");
        let rows = workers.as_array().expect("a chain");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["kind"], "acp");
        assert_eq!(rows[0]["name"], "coder");
        assert_eq!(rows[0]["description"], "writes code");
        let line = sink.last_display(STATUS_CONTROL).and_then(Value::as_str).unwrap_or_default();
        assert!(line.contains("Worker 'coder' ready"), "{line}");
    }
}
