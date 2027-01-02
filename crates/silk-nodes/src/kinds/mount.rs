// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Mounting one toolset on a run: the one place files, knowledge, code,
//! toolchains and MCP tools are put on a `ToolBox`.
//!
//! `silk.agent`, the Orchestrator's workers and `silk.sub_agent` all call
//! [`mount`], so a tool source added here reaches every one of them. What the
//! toolset describes — selection, roots, permissions, recipe, workspace — is
//! read into a [`ToolMount`] first; the async part only talks to the runtime's
//! MCP supervisor and builds the box.
//!
//! ## MCP tools and the `mcp:*` row
//!
//! Wiring a server is the opt-in, and the Aggregator decides which of its
//! tools are allowed. A ToolBox, ToolSet or Role can carry the fixed row
//! [`MCP_STAR`] (`mcp:*`), meaning every wired MCP tool the Aggregator lets
//! through; a plain saved name such as `github__search` also counts. The
//! symbolic value travels as far as here and is replaced by the real mounted
//! names when the box is built, so `silk-core`'s role gate only ever sees real
//! names.
//!
//! A server that is still starting gets a short wait ([`MCP_START_WAIT`]). A
//! server that is missing never fails the build: the tools it would have
//! offered are simply absent, and the notes say which server is missing and
//! why.

use std::collections::{BTreeSet, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use silk_core::toolbox::{ApprovalPolicy, AutoPass, Tool, ToolBox};
use silk_core::RoleSpec;
use silk_mcp::supervisor::ServerState;
use silk_mcp::{Expose, McpBundle, McpSupervisor};
use silk_runtime::SilkRuntime;

use crate::kernel::SilkCx;
use crate::workspace::{self, Workspace};

use super::agent;
use super::toolbox;

/// The fixed tick row that lets every wired MCP tool through.
pub const MCP_STAR: &str = "mcp:*";

/// How long a starting MCP server is waited for when a run mounts its tools.
pub const MCP_START_WAIT: Duration = Duration::from_secs(2);
/// How long a node's status read waits for the supervisor to answer.
pub const MCP_STATUS_WAIT: Duration = Duration::from_secs(3);

/// What one toolset names, read from its descriptor before anything is
/// mounted.
#[derive(Clone)]
pub struct ToolMount {
    pub selection: Vec<String>,
    pub roots: Vec<String>,
    pub permissions: Value,
    pub knowledge: Option<toolbox::KnowledgeRecipe>,
    pub toolchains: Vec<silk_tools::ToolchainEnv>,
    pub mcp: McpBundle,
    pub workspace: Option<Workspace>,
    /// Up to which risk a call runs without a question, unless the role says.
    pub auto_pass: AutoPass,
    /// The conversation id the code mutations carry as their session.
    pub session: Option<String>,
    /// Kind-owned tools (the Orchestrator's delegation tools) added before
    /// MCP, so an MCP name cannot replace one of them.
    pub extras: Vec<Arc<dyn Tool>>,
}

impl ToolMount {
    /// Nothing wired: pure chat, or a kind with only its own extra tools.
    pub fn empty() -> Self {
        ToolMount {
            selection: Vec::new(),
            roots: Vec::new(),
            permissions: Value::Null,
            knowledge: None,
            toolchains: Vec::new(),
            mcp: McpBundle::default(),
            workspace: None,
            auto_pass: toolbox::DEFAULT_AUTO_PASS,
            session: None,
            extras: Vec::new(),
        }
    }

    /// What *toolset* describes, before a wired workspace or grant is applied.
    pub fn from_toolset(toolset: &Value) -> Self {
        let mut selection = toolbox::selection_of(toolset);
        if selection.is_empty() {
            selection = toolbox::offered_of(toolset);
        }
        selection.sort();
        selection.dedup();
        ToolMount {
            selection,
            roots: toolbox::sandbox_roots(toolset),
            permissions: toolset.get("permissions").cloned().unwrap_or(Value::Null),
            knowledge: toolbox::knowledge_recipe(toolset),
            toolchains: toolbox::toolchains_of(toolset),
            mcp: mcp_of(toolset),
            workspace: toolbox::workspace_of(toolset),
            auto_pass: toolbox::auto_pass_of(toolset),
            session: None,
            extras: Vec::new(),
        }
    }

    /// Replace the grant with *permissions* (a wired Permission port wins over
    /// the toolset's own).
    #[must_use]
    pub fn with_permissions(mut self, permissions: Value) -> Self {
        self.permissions = permissions;
        self
    }

    /// The session id code mutations carry.
    #[must_use]
    pub fn with_session(mut self, session: impl Into<String>) -> Self {
        self.session = Some(session.into());
        self
    }

    /// One more tool of the kind's own, added before MCP is attached.
    #[must_use]
    pub fn with_extra(mut self, tool: Arc<dyn Tool>) -> Self {
        self.extras.push(tool);
        self
    }

    /// Apply a wired workspace (if any) on top of the toolset's, move its
    /// folder to `roots[0]`, refuse a shared worktree that arrived as a bare
    /// folder, and narrow the grant to the roots that are left.
    pub fn resolve(mut self, wired: Option<Workspace>) -> Result<Self, String> {
        if wired.is_some() {
            self.workspace = wired;
        }
        if let Some(workspace) = &self.workspace {
            let folder = workspace.folder.clone();
            let key = workspace::path_key(Path::new(&folder));
            self.roots.retain(|root| workspace::path_key(Path::new(root)) != key);
            self.roots.insert(0, folder);
        } else if let Some(root) = self.roots.first() {
            if let Some(shared) = workspace::shared_worktree_hint(Path::new(root)) {
                return Err(workspace::shared_worktree_message(&shared));
            }
        }
        let (permissions, _dropped) = super::toolset::inside_ceiling(&self.permissions, &self.roots);
        self.permissions = permissions;
        Ok(self)
    }

    /// Whether the selection names a tool or the MCP row at all.
    pub fn allows_mcp(&self) -> bool {
        self.selection.iter().any(|name| name == MCP_STAR || name.contains("__"))
    }
}

/// One raw `mcp` port value as a bundle, or an empty bundle when it is not one.
pub fn parse_mcp(value: &Value) -> McpBundle {
    serde_json::from_value(value.clone()).unwrap_or_default()
}

/// The MCP bundle a toolbox or toolset carries: the top-level `mcp` value,
/// else the `mcp` entry of its recipe, else nothing.
pub fn mcp_of(value: &Value) -> McpBundle {
    if let Some(mcp) = value.get("mcp") {
        if let Ok(bundle) = serde_json::from_value::<McpBundle>(mcp.clone()) {
            if !bundle.servers.is_empty() {
                return bundle;
            }
        }
    }
    for entry in toolbox::recipe_of(value) {
        if entry.get("source").and_then(Value::as_str) != Some("mcp") {
            continue;
        }
        if let Ok(bundle) = serde_json::from_value::<McpBundle>(entry) {
            if !bundle.servers.is_empty() {
                return bundle;
            }
        }
    }
    McpBundle::default()
}

/// Whether *name* is in the namespace of one of the bundle's servers.
pub fn is_mcp_name_for_bundle(name: &str, bundle: &McpBundle) -> bool {
    bundle.servers.iter().any(|server| {
        let prefix = format!("{}__", server.server_id);
        name.strip_prefix(&prefix).is_some_and(|tool| !tool.is_empty())
    })
}

/// The ticks a ToolSet or Role selects, with the MCP row and plain MCP names
/// handled alongside the ordinary tool names.
///
/// `mcp:*` is kept only when the upstream list offers it; a plain namespaced
/// name is kept when the upstream offers it, or when `mcp:*` is on offer and
/// the name belongs to a wired server.
pub fn select_ticks(checked: &[String], available: &[String], bundle: &McpBundle) -> Vec<String> {
    let mut kept: BTreeSet<String> = super::toolset::selected(checked, available).into_iter().collect();
    if available.iter().any(|name| name == MCP_STAR) {
        for name in checked {
            if name != MCP_STAR && is_mcp_name_for_bundle(name, bundle) {
                kept.insert(name.clone());
            }
        }
    }
    kept.into_iter().collect()
}

/// The checked names the toolset can not select right now; remembered, never
/// dropped from the saved tick list.
pub fn unavailable_ticks(checked: &[String], available: &[String], bundle: &McpBundle) -> Vec<String> {
    let offered: BTreeSet<&str> = available.iter().map(String::as_str).collect();
    let star = offered.contains(MCP_STAR);
    let names: BTreeSet<String> = checked
        .iter()
        .filter(|name| !offered.contains(name.as_str()))
        .filter(|name| !(star && name.as_str() != MCP_STAR && is_mcp_name_for_bundle(name, bundle)))
        .cloned()
        .collect();
    names.into_iter().collect()
}

/// Replace `mcp:*` in a role's allow/deny lists with the real names that were
/// mounted; a denied name stays denied.
pub fn apply_mounted_role(role: &mut RoleSpec, mounted_mcp: &[String]) {
    let mut deny: Vec<String> = role.deny.iter().filter(|name| name.as_str() != MCP_STAR).cloned().collect();
    if role.deny.iter().any(|name| name == MCP_STAR) {
        for name in mounted_mcp {
            if !deny.contains(name) {
                deny.push(name.clone());
            }
        }
    }
    if let Some(allow) = &mut role.allow {
        let mut expanded = Vec::new();
        for name in allow.iter() {
            if name == MCP_STAR {
                for mounted in mounted_mcp {
                    if !deny.contains(mounted) && !expanded.contains(mounted) {
                        expanded.push(mounted.clone());
                    }
                }
            } else if !deny.contains(name) && !expanded.contains(name) {
                expanded.push(name.clone());
            }
        }
        *allow = expanded;
    }
    role.deny = deny;
}

/// What mounting a toolset produced.
pub struct Mounted {
    pub toolbox: ToolBox,
    /// The MCP tool names that were really put on the box, generated resource
    /// and prompt tools included.
    pub mcp_tools: Vec<String>,
    /// Notes a person should see: a missing server and why, a name clash, a
    /// reach notice from a server.
    pub mcp_notes: Vec<String>,
}

impl Mounted {
    pub fn mcp_count(&self) -> usize {
        self.mcp_tools.len()
    }

    /// A short one-line note with how many MCP tools were mounted, or `None`
    /// when no MCP server was wired.
    pub fn mcp_summary(&self, wired: usize) -> Option<String> {
        if wired == 0 {
            return None;
        }
        Some(mcp_count_note(self.mcp_tools.len()))
    }
}

/// `4 MCP tools mounted`.
pub fn mcp_count_note(count: usize) -> String {
    let noun = if count == 1 { "tool" } else { "tools" };
    format!("{count} MCP {noun} mounted")
}

/// `4 MCP tools not ticked`.
pub fn mcp_not_ticked_note(count: usize) -> String {
    let noun = if count == 1 { "tool" } else { "tools" };
    format!("{count} MCP {noun} not ticked")
}

/// Mount everything *plan* describes on a fresh box.
///
/// The no-runtime case still adds the kind's extras and answers an empty box:
/// a unit test with a detached context needs no runtime and a run without one
/// has no tools either way.
pub async fn mount(runtime: Option<&Arc<SilkRuntime>>, plan: &ToolMount) -> Mounted {
    let core_selection: Vec<String> =
        plan.selection.iter().filter(|name| name.as_str() != MCP_STAR).cloned().collect();
    let mut boxed = agent::toolbox_for(runtime, &core_selection, &plan.roots, &plan.permissions);
    // Asking the person needs no sandbox or root: when a toolset ticks it, it
    // is there even in a chat-only setup.
    if plan.selection.iter().any(|name| name == silk_tools::ASK_USER) {
        boxed.add(silk_tools::ask_user());
    }
    if let Some(runtime) = runtime {
        // MCP and the other mounted tools must never get a quiet pass because
        // the file selection happened to be empty or its root was gone.
        boxed.approval = ApprovalPolicy::standard().passing(plan.auto_pass);
        boxed.grants = runtime.grants.clone();
        if let Some(root) = plan.roots.first() {
            boxed.project = silk_sandbox::project_key(Some(Path::new(root)));
        }
        if let Some(recipe) = &plan.knowledge {
            for tool in agent::knowledge_tools(runtime, recipe) {
                boxed.add(tool);
            }
        }
        for tool in agent::code_tools(runtime, &plan.selection, &plan.roots, plan.session.as_deref()) {
            boxed.add(tool);
        }
        for tool in
            agent::toolchain_tools(runtime, &plan.selection, &plan.roots, &plan.permissions, &plan.toolchains)
        {
            boxed.add(tool);
        }
    }
    for tool in &plan.extras {
        boxed.add(tool.clone());
    }
    let mut mcp_tools = Vec::new();
    let mut mcp_notes = Vec::new();
    if let Some(runtime) = runtime {
        if plan.mcp.enabled().next().is_some() {
            wait_for_mcp(&runtime.mcp, &plan.mcp, MCP_START_WAIT).await;
            let all = plan.selection.iter().any(|name| name == MCP_STAR);
            let explicit: BTreeSet<&str> = plan.selection.iter().map(String::as_str).collect();
            let attached = silk_mcp::tools::attach_filtered(
                &mut boxed,
                &runtime.mcp,
                &plan.mcp,
                Expose::default(),
                |name| all || explicit.contains(name),
            )
            .await;
            mcp_tools = attached.names;
            mcp_notes = attached.notes;
        }
    }
    Mounted { toolbox: boxed, mcp_tools, mcp_notes }
}

/// Wait a short, bounded time for enabled servers whose session is still
/// connecting, so a server that is up a moment after the graph starts does not
/// lose its tools to a race.
pub async fn wait_for_mcp(supervisor: &McpSupervisor, bundle: &McpBundle, budget: Duration) {
    let started = tokio::time::Instant::now();
    loop {
        let statuses = supervisor.status(None).await;
        let mut waiting = false;
        for reference in bundle.enabled() {
            let key = (reference.node_uid.clone(), reference.server_id.clone());
            if supervisor.session(&key).await.is_some() {
                continue;
            }
            match statuses.iter().find(|status| {
                status.node_uid == reference.node_uid && status.server_id == reference.server_id
            }) {
                Some(status)
                    if matches!(status.state, ServerState::Connecting | ServerState::Reconnecting { .. }) =>
                {
                    waiting = true;
                }
                _ => {}
            }
        }
        if !waiting || started.elapsed() >= budget {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

/// The MCP tool names a bundle would mount right now, including the generated
/// resource/prompt tools `Expose::default()` exposes.
pub async fn live_mcp_names(supervisor: &McpSupervisor, bundle: &McpBundle) -> Vec<String> {
    silk_mcp::mountable_names(supervisor, bundle, Expose::default()).await
}

/// How many MCP tools the live bundle offers that *selection* does not let
/// through. `mcp:*` lets every one of them through.
pub fn blocked_mcp_count(live_names: &[String], selection: &[String]) -> usize {
    if selection.iter().any(|name| name == MCP_STAR) {
        return 0;
    }
    let chosen: HashSet<&str> = selection.iter().map(String::as_str).collect();
    live_names.iter().filter(|name| !chosen.contains(name.as_str())).count()
}

/// The live MCP tool names, read synchronously from a node's context for its
/// status line. Empty without a runtime, without a bundle or when the
/// supervisor does not answer in time.
pub fn live_mcp_names_now(cx: &SilkCx<'_>, bundle: &McpBundle) -> Vec<String> {
    if bundle.servers.is_empty() {
        return Vec::new();
    }
    let Some(runtime) = cx.runtime_arc() else {
        return Vec::new();
    };
    let supervisor = runtime.mcp.clone();
    let bundle = bundle.clone();
    cx.wait("reading MCP tools", MCP_STATUS_WAIT, async move { live_mcp_names(&supervisor, &bundle).await })
        .unwrap_or_default()
}

/// Append the blocked-MCP note to a status line when the live bundle offers
/// tools this selection does not tick.
pub fn append_blocked_note(mut line: String, live_names: &[String], selection: &[String]) -> String {
    let blocked = blocked_mcp_count(live_names, selection);
    if blocked > 0 {
        line.push_str(" · ");
        line.push_str(&mcp_not_ticked_note(blocked));
    }
    line
}

/// Add the MCP count and notes an agent or Sub Agent shows after its outcome,
/// keeping the status display within four lines.
pub fn append_mcp_status(line: String, wired: bool, mounted: usize, notes: &[String]) -> String {
    if !wired && notes.is_empty() {
        return line;
    }
    let mut lines: Vec<String> = line.lines().map(str::to_string).collect();
    if wired {
        lines.push(mcp_count_note(mounted));
    }
    if !notes.is_empty() {
        let joined = notes.join(" ").replace(['\n', '\r'], " ");
        lines.push(joined.trim().to_string());
    }
    if lines.len() > 4 {
        let tail = lines.split_off(3).join(" ");
        lines.push(tail);
    }
    lines.join("\n")
}
