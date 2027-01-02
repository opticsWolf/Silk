// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.toolbox` (§15.1 row 6): `SilkToolBoxNode`, form **C**.
//!
//! The box the rest of an agent graph is built on: the sandbox roots that are the
//! hard ceiling of everything downstream, the ticked tools, the infrastructure
//! hooks, and the four wires (toolchains, MCP sessions, a plan, an embedding
//! model) whose data the box folds into its **recipe**.
//!
//! ## What a ToolBox is on a wire
//!
//! Python's `compute` returned a live `ToolBox` — a registry of closures over one
//! `FileToolSandbox`. §5.1 says a wire carries a *description* that can be saved,
//! diffed and validated, and `ports::validate("silk_toolbox", …)` names the one
//! thing such a description must have: `"recipe"`, the build recipe every derived
//! ToolSet is rebuilt from. So this kernel emits the recipe plus the facts the
//! recipe was built from:
//!
//! | key | what it is |
//! |---|---|
//! | `recipe` | the sources whose data arrived, in the order Python appends them: `toolchains`, `mcp`, `hooks`, `auto_pass` (when it is not the default), `tool_selection` |
//! | `roots` | the sandbox roots, in order; `roots[0]` is the working root |
//! | `sandbox` | the ceiling Python handed `FileToolSandbox`: root, allowed paths, max read |
//! | `selection` | the ticked tools (`enabled_tools`) |
//! | `offered` | every tool the tree has ever offered (see [`ToolboxKernel`]) |
//! | `hooks` | `{names, configs}`, the infrastructure hooks |
//! | `placeable_nodes` | graph authoring's whitelist: the classes its tools may place |
//! | `knowledge` / `ingest_before` | the graph's access level, and the round `compact_context` asks for before a compaction |
//! | `toolchains` / `mcp` / `plan` / `embedding_model` | the wired values, carried as they arrived |
//!
//! ## The half of the recipe a wire cannot name
//!
//! Python's first recipe entries are the **group attachers** (`read`, `write`,
//! `plan`, …), chosen by `groups_for(selection)` from Weave's static tool catalog.
//! That catalog is Weave's, not Silk's (§5.1 keeps it off the wire), so this kernel
//! names the four sources whose data *is* on the wires and leaves the group half to
//! whoever holds the catalog. The consequence is said where it matters: the sandbox
//! descriptor states no `write_enabled`, because "write access is derived, not
//! declared" needed the ticking of a write tool to be readable, and a name alone is
//! not a group.
//!
//! ## `seen_tools`
//!
//! Python kept `seen_tools` — every tool the tree has shown — because it is the
//! difference between *unticked* and *never offered*: without it, a tool that
//! arrives when a toolchain is wired would be pruned on the same evaluation that
//! created it. Here it is the kernel's own state ([`SilkKernel::get_state`]), so a
//! saved graph keeps it, and a migration cannot lose it to a control it has no row
//! for. A fresh instance starts with none — Python's "offer everything fresh",
//! which is what `compute` does by ticking nothing on somebody else's behalf.

use std::collections::BTreeSet;

use serde_json::{json, Map, Value};
use silk_core::AutoPass;

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;
use crate::workspace::{self, Workspace};

use super::controls;
use super::hook_catalog;
use super::mount;
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.toolbox.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.toolbox.json");

/// The access levels the knowledge row offers, narrowest first (`OKF_LEVELS`).
pub const OKF_LEVELS: &[&str] = &["read", "write", "curate"];

/// The level a box without one keeps: the four tools a wired graph could always
/// attach (`DEFAULT_OKF_LEVEL`).
pub const DEFAULT_LEVEL: &str = "write";

/// What happens before a compaction `compact_context` asks for (`INGEST_MODES`).
pub const INGEST_MODES: &[&str] = &["off", "ask", "require"];

/// The mode an older graph keeps: one round of `okf_ingest`, then compact.
pub const DEFAULT_INGEST_BEFORE: &str = "ask";

/// What `compute` says when no sandbox root is wired, Python's own sentence.
pub const NO_ROOTS: &str = "Connect a folder (or a folder list) to sandbox_roots to build the toolbox.";

/// The wire's one required key, so a reader never spells it by hand.
pub const RECIPE: &str = "recipe";

/// `silk.toolbox`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.toolbox", declaration: DECLARATION, make: new_kernel };

/// A new `silk.toolbox` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(ToolboxKernel::default())
}

/// What the value of a group's own row starts with in a tick list. A ticked
/// group is there beside its members, and is no name itself.
pub const GROUP: &str = "group:";

/// A list control's names: the non-blank entries, trimmed (`str(n) for n in …`).
///
/// Python iterated whatever the port held (`inputs.get("enabled_tools") or ()`);
/// a wire carries a list here, so a list it is, and anything else is an empty
/// selection rather than a repr iterated character by character.
pub fn strings(value: Option<&Value>) -> Vec<String> {
    match value {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty() && !name.starts_with(GROUP))
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

/// A list control's names, in the order the wire lists them.
pub fn names(inputs: &PortValues, port: &str) -> Vec<String> {
    strings(inputs.get(port))
}

/// The knowledge level a box was told to grant, or [`DEFAULT_LEVEL`].
pub fn level(inputs: &PortValues) -> Result<String, NodeError> {
    let read = controls::text_trimmed(inputs, "knowledge_level", DEFAULT_LEVEL)?;
    Ok(if OKF_LEVELS.contains(&read.as_str()) { read } else { DEFAULT_LEVEL.to_string() })
}

/// The mode a box was told to use before a compaction, or
/// [`DEFAULT_INGEST_BEFORE`].
pub fn ingest_before(inputs: &PortValues) -> Result<String, NodeError> {
    let read = controls::text_trimmed(inputs, "context_ingest_before", DEFAULT_INGEST_BEFORE)?;
    Ok(if INGEST_MODES.contains(&read.as_str()) { read } else { DEFAULT_INGEST_BEFORE.to_string() })
}

/// The `AutoPass` level of a toolbox that states none: low-risk tools run
/// without a question, once a person confirmed it for the project.
pub const DEFAULT_AUTO_PASS: AutoPass = AutoPass::Low;

/// The level a box was told to let pass, or [`DEFAULT_AUTO_PASS`] when it says
/// nothing. A word nobody knows lets nothing pass.
pub fn auto_pass(inputs: &PortValues) -> Result<AutoPass, NodeError> {
    Ok(AutoPass::parse(&controls::text_trimmed(inputs, "auto_pass", DEFAULT_AUTO_PASS.as_str())?))
}

/// The level a toolbox or a toolset carries in its recipe.
pub fn auto_pass_of(toolset: &Value) -> AutoPass {
    recipe_of(toolset)
        .iter()
        .find(|entry| entry["source"].as_str() == Some("auto_pass"))
        .map_or(DEFAULT_AUTO_PASS, |entry| AutoPass::parse(entry["level"].as_str().unwrap_or_default()))
}

/// A hook selection: Python's `{"names": […], "configs": {…}}`.
///
/// The control is a tick list, so a list of names is what it holds; a map with
/// the names and their settings is read too, which is what older graphs saved. Any
/// other shape is an empty selection rather than a failure.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Hooks {
    /// The ticked hook names, in order.
    pub names: Vec<String>,
    /// Their per-hook settings, by name.
    pub configs: Map<String, Value>,
}

impl Hooks {
    /// The selection a `hooks_config` value describes.
    pub fn read(value: Option<&Value>) -> Self {
        let Some(map) = value.and_then(Value::as_object) else {
            return Hooks { names: strings(value), configs: Map::new() };
        };
        Hooks {
            names: strings(map.get("names")),
            configs: map.get("configs").and_then(Value::as_object).cloned().unwrap_or_default(),
        }
    }

    /// The value this selection saves as.
    pub fn value(&self) -> Value {
        json!({"names": self.names, "configs": self.configs})
    }

    /// Whether nothing is ticked.
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
}

/// The hooks a node was told to attach: the ticks of `hooks_config`, with the
/// settings the edit dialog keeps in `hook_settings`.
pub fn hooks(inputs: &PortValues) -> Hooks {
    let mut hooks = Hooks::read(inputs.get("hooks_config"));
    if let Some(settings) = inputs.get("hook_settings").and_then(Value::as_object) {
        hooks.configs.extend(settings.clone());
    }
    hooks
}

/// The sandbox descriptor Python's `FileToolSandbox` was built from.
///
/// `max_read_bytes` is the `max_read_kib` row in bytes, and the range is the
/// row's own (1..16384 KiB), so a value a hand-built wire put outside it still
/// describes a sandbox this machine can run.
pub fn sandbox(roots: &[String], max_read_kib: i64) -> Value {
    let kib = max_read_kib.clamp(1, 16_384);
    json!({
        "root_dir": roots.first().cloned().unwrap_or_default(),
        "allowed_paths": roots,
        "max_read_bytes": kib * 1024,
    })
}

/// The recipe entry for the toolchains on the wire, or `None` when none are.
pub fn toolchains_entry(value: &Value) -> Option<Value> {
    let toolchains = match value {
        Value::Array(items) if !items.is_empty() => items.clone(),
        _ => return None,
    };
    Some(json!({"source": "toolchains", "toolchains": toolchains}))
}

/// The recipe entry for the MCP servers on the wire, or `None` when none are on.
///
/// The whole bundle travels — servers and the Aggregator's exclusions — so a
/// derived ToolSet replays exactly what the box was told to leave out.
pub fn mcp_entry(value: &Value) -> Option<Value> {
    let bundle: silk_mcp::McpBundle = serde_json::from_value(value.clone()).ok()?;
    if bundle.servers.is_empty() {
        return None;
    }
    let mut entry = json!({"source": "mcp"});
    if let Ok(Value::Object(map)) = serde_json::to_value(&bundle) {
        if let Some(object) = entry.as_object_mut() {
            object.extend(map);
        }
    }
    Some(entry)
}

/// The recipe entry for the ticked hooks, or `None` when none are.
pub fn hooks_entry(hooks: &Hooks) -> Option<Value> {
    if hooks.is_empty() {
        return None;
    }
    Some(json!({"source": "hooks", "names": hooks.names, "configs": hooks.configs}))
}

/// The per-tool narrowing, last in the recipe exactly as Python appends it.
///
/// It is in the recipe rather than applied here so a derived ToolSet replays the
/// same narrowing; without any offered tool there is nothing to narrow, which is
/// Python's `if offered:`.
pub fn selection_entry(selection: &[String], offered: &BTreeSet<String>) -> Option<Value> {
    if offered.is_empty() {
        return None;
    }
    Some(json!({
        "source": "tool_selection",
        "keep": selection,
        "offered": offered.iter().collect::<Vec<&String>>(),
    }))
}

/// The `silk_toolbox` descriptor one box describes.
pub fn descriptor(inputs: &PortValues, spec: &ToolboxSpec<'_>) -> Value {
    let ToolboxSpec {
        roots,
        max_read_kib,
        selection,
        offered,
        hooks,
        level,
        ingest_before,
        auto_pass,
        workspace,
    } = *spec;
    let toolchains = inputs.get("toolchains").cloned().unwrap_or(Value::Null);
    let mcp = inputs.get("mcp").cloned().unwrap_or(Value::Null);
    let mut recipe: Vec<Value> = Vec::new();
    if let Some(entry) = toolchains_entry(&toolchains) {
        recipe.push(entry);
    }
    if let Some(entry) = mcp_entry(&mcp) {
        recipe.push(entry);
    }
    if let Some(entry) = hooks_entry(hooks) {
        recipe.push(entry);
    }
    // The default goes without saying, as it did for every box saved before.
    if auto_pass != DEFAULT_AUTO_PASS {
        recipe.push(json!({"source": "auto_pass", "level": auto_pass.as_str()}));
    }
    if let Some(entry) = selection_entry(selection, offered) {
        recipe.push(entry);
    }
    json!({
        RECIPE: recipe,
        "roots": roots,
        "sandbox": sandbox(roots, max_read_kib),
        "selection": selection,
        "offered": offered.iter().collect::<Vec<&String>>(),
        "placeable_nodes": names(inputs, "placeable_nodes"),
        "hooks": hooks.value(),
        "knowledge": {"level": level, "wired": inputs.get("knowledge").is_some_and(crate::ports::truthy)},
        "ingest_before": ingest_before,
        "toolchains": toolchains,
        "mcp": mcp,
        "plan": inputs.get("plan").cloned().unwrap_or(Value::Null),
        "embedding_model": inputs.get("embedding_model").cloned().unwrap_or(Value::Null),
        "workspace": workspace.map(Workspace::to_value).unwrap_or(Value::Null),
    })
}

/// The box's own settings a [`descriptor`] states beside what is wired.
#[derive(Debug, Clone, Copy)]
pub struct ToolboxSpec<'a> {
    pub roots: &'a [String],
    pub max_read_kib: i64,
    pub selection: &'a [String],
    pub offered: &'a BTreeSet<String>,
    pub hooks: &'a Hooks,
    pub level: &'a str,
    pub ingest_before: &'a str,
    pub auto_pass: AutoPass,
    pub workspace: Option<&'a Workspace>,
}

/// The status line: what was ticked, over how many roots, with how many hooks.
pub fn status(selection: &[String], roots: &[String], hooks: &Hooks) -> String {
    format!(
        "{} tool(s) ticked  ·  {} sandbox root(s)  ·  {} hook(s)",
        selection.len(),
        roots.len(),
        hooks.names.iter().filter(|name| hook_catalog::is_ready(name)).count(),
    )
}

/// The toolbox descriptor's `recipe`, or nothing when *toolbox* is not one.
pub fn recipe_of(toolbox: &Value) -> Vec<Value> {
    toolbox.get(RECIPE).and_then(Value::as_array).cloned().unwrap_or_default()
}

/// The knowledge-graph source a toolset descriptor names, when one is wired.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KnowledgeRecipe {
    /// The database path the Brocart tools act on.
    pub db_path: String,
    /// The tool names the descriptor offers (`okf_search`, `okf_read`, `okf_ingest`).
    pub tools: Vec<String>,
    /// The approval floor the descriptor emitted (`read` or `write`).
    pub approval_floor: String,
}

/// The knowledge-graph recipe entry in *toolset*, if it has one.
pub fn knowledge_recipe(toolset: &Value) -> Option<KnowledgeRecipe> {
    let entry = recipe_of(toolset).into_iter().find(|entry| entry["source"].as_str() == Some("knowledge"))?;
    let db_path = entry["db_path"].as_str().map(str::trim).filter(|path| !path.is_empty())?.to_string();
    let mut tools = strings(entry.get("tools"));
    if tools.is_empty() {
        tools = strings(toolset.get("tools"));
    }
    let approval_floor = entry["approval_floor"]
        .as_str()
        .map(str::trim)
        .filter(|floor| !floor.is_empty())
        .unwrap_or("read")
        .to_string();
    Some(KnowledgeRecipe { db_path, tools, approval_floor })
}

/// The toolchains a toolbox or a toolset carries.
pub fn toolchains_of(toolbox: &Value) -> Vec<silk_tools::ToolchainEnv> {
    recipe_of(toolbox)
        .iter()
        .find(|entry| entry["source"].as_str() == Some("toolchains"))
        .and_then(|entry| entry["toolchains"].as_array())
        .into_iter()
        .flatten()
        .filter_map(silk_tools::ToolchainEnv::from_value)
        .collect()
}

/// The tools a toolbox's own tree reported ticked.
pub fn selection_of(toolbox: &Value) -> Vec<String> {
    strings(toolbox.get("selection"))
}

/// Every tool a toolbox has ever offered.
pub fn offered_of(toolbox: &Value) -> Vec<String> {
    strings(toolbox.get("offered"))
}

/// The workspace a toolbox carries, when a Workspace node is wired into it.
pub fn workspace_of(toolbox: &Value) -> Option<Workspace> {
    let value = toolbox.get("workspace")?;
    workspace::Workspace::from_value(value).ok().flatten()
}

/// The sandbox roots a toolbox's `sandbox` names, or its `roots`.
///
/// The descriptor states both — `sandbox.allowed_paths` is what a sandbox was
/// built from, `roots` is what it was told — so a reader asks the sandbox first
/// and falls back to the roots, which is what a hand-built descriptor may carry.
pub fn sandbox_roots(toolbox: &Value) -> Vec<String> {
    let allowed = strings(toolbox.get("sandbox").and_then(|sandbox| sandbox.get("allowed_paths")));
    if allowed.is_empty() {
        strings(toolbox.get("roots"))
    } else {
        allowed
    }
}

/// The knowledge level a toolbox grants, or [`DEFAULT_LEVEL`].
pub fn level_of(toolbox: &Value) -> String {
    toolbox
        .get("knowledge")
        .and_then(|knowledge| knowledge.get("level"))
        .and_then(Value::as_str)
        .unwrap_or(DEFAULT_LEVEL)
        .to_string()
}

/// The recipe entry a derived ToolSet appends to the box's own.
pub fn derived_entry(selection: &[String], offered: &[String]) -> Value {
    json!({"source": "tool_selection", "keep": selection, "offered": offered})
}

/// The kernel.
#[derive(Debug, Default)]
pub struct ToolboxKernel {
    /// Every tool the tree has shown, sorted: the difference between *unticked*
    /// and *never offered*.
    seen: BTreeSet<String>,
}

impl ToolboxKernel {
    /// The tools the tree has offered so far, sorted.
    pub fn seen(&self) -> Vec<&String> {
        self.seen.iter().collect()
    }
}

impl SilkKernel for ToolboxKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let workspace_value = inputs.get("workspace").cloned().unwrap_or(Value::Null);
        let workspace = match crate::ports::validate("silk_workspace", &workspace_value) {
            Ok(()) => Workspace::from_value(&workspace_value).map_err(NodeError::new)?,
            Err(error) => {
                cx.display("status", json!(format!("Invalid workspace: {}", error.message)));
                return Ok(Outputs::new().with("toolbox", Value::Null).with("root_paths", json!([])));
            }
        };
        let mut roots = inputs.paths("sandbox_roots")?;
        if let Some(workspace) = &workspace {
            let folder = workspace.folder.trim().to_string();
            let key = workspace::path_key(std::path::Path::new(&folder));
            roots.retain(|root| workspace::path_key(std::path::Path::new(root)) != key);
            roots.insert(0, folder);
        }
        if roots.is_empty() {
            // Python's early return: no roots is a node to wire, not a failure.
            cx.display("status", json!(NO_ROOTS));
            return Ok(Outputs::new().with("toolbox", Value::Null).with("root_paths", json!([])));
        }
        let max_read_kib = controls::int(inputs, "max_read_kib", 512)?;
        let selection = names(inputs, "enabled_tools");
        let hooks = hooks(inputs);
        let level = level(inputs)?;
        let ingest_before = ingest_before(inputs)?;

        // Python's `_adopt_new_tools`: everything the tree has shown stays shown,
        // and what is ticked has been shown by definition. A tool that arrives
        // later is recorded when it is first ticked, which is the most this node
        // can honestly do without the catalog the tree lists from. The MCP row
        // is a selection token, not a tool name.
        self.seen.extend(selection.iter().filter(|name| name.as_str() != mount::MCP_STAR).cloned());

        // A wired toolchain brings its tools along: wiring it is the choice, and
        // the pencil on the Toolchain node says which of its commands count.
        // They follow the wire, so they are not remembered as seen.
        let toolchains: Vec<silk_tools::ToolchainEnv> = inputs
            .get("toolchains")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(silk_tools::ToolchainEnv::from_value)
            .collect();
        let commands = silk_tools::toolchain_tool_names(&toolchains);
        let ticked = selection.len();
        let mut selection = selection;
        selection.extend(commands.iter().cloned());
        let mut offered = self.seen.clone();
        offered.extend(commands.iter().cloned());

        let spec = ToolboxSpec {
            roots: &roots,
            max_read_kib,
            selection: &selection,
            offered: &offered,
            hooks: &hooks,
            level: &level,
            ingest_before: &ingest_before,
            auto_pass: auto_pass(inputs)?,
            workspace: workspace.as_ref(),
        };
        let toolbox = descriptor(inputs, &spec);
        let mut line = status(&selection[..ticked], &roots, &hooks);
        if !commands.is_empty() {
            line.push_str(&format!("  ·  from toolchains: {}", commands.join(", ")));
        }
        let bundle = mount::parse_mcp(&inputs.get("mcp").cloned().unwrap_or(Value::Null));
        if bundle.enabled().next().is_some() {
            let live = mount::live_mcp_names_now(cx, &bundle);
            line = mount::append_blocked_note(line, &live, &selection);
        }
        cx.display("status", json!(line));
        Ok(Outputs::new().with("toolbox", toolbox).with("root_paths", json!(roots)))
    }

    fn get_state(&self) -> Value {
        if self.seen.is_empty() {
            return Value::Null;
        }
        json!({"seen_tools": self.seen.iter().collect::<Vec<&String>>()})
    }

    fn set_state(&mut self, state: &Value) {
        self.seen = strings(state.get("seen_tools")).into_iter().collect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports;
    use crate::sinks::RecordingSink;

    /// One evaluation of *kernel*, and the status line it showed.
    fn run(kernel: &mut ToolboxKernel, inputs: PortValues) -> (Outputs, String) {
        let mut sink = RecordingSink::new();
        let outputs = {
            let mut cx = SilkCx::detached("uid-box", &mut sink);
            kernel.compute(&inputs, &mut cx).expect("a box describes itself")
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (outputs, status)
    }

    /// A fresh kernel's one evaluation.
    fn compute(inputs: PortValues) -> (ToolboxKernel, Outputs, String) {
        let mut kernel = ToolboxKernel::default();
        let (outputs, status) = run(&mut kernel, inputs);
        (kernel, outputs, status)
    }

    fn wired() -> PortValues {
        PortValues::new()
            .with("sandbox_roots", json!([" C:/work ", ""]))
            .with("enabled_tools", json!(["read_file", " ", "ripgrep_search"]))
            .with("placeable_nodes", json!(["weave.text"]))
    }

    fn seen(kernel: &ToolboxKernel) -> Vec<&str> {
        kernel.seen().into_iter().map(String::as_str).collect()
    }

    #[test]
    fn no_root_is_a_node_to_wire_and_the_wire_says_nothing() {
        let (_kernel, outputs, status) = compute(PortValues::new());
        assert!(outputs.get("toolbox").expect("toolbox").is_null());
        assert_eq!(outputs.get("root_paths"), Some(&json!([])));
        assert_eq!(status, NO_ROOTS);
    }

    #[test]
    fn a_wired_box_describes_a_recipe_its_roots_and_the_sandbox_ceiling() {
        let (_kernel, outputs, status) = compute(wired());
        let toolbox = outputs.get("toolbox").expect("toolbox");
        assert_eq!(toolbox["roots"], json!(["C:/work"]));
        assert_eq!(toolbox["sandbox"]["root_dir"], "C:/work");
        assert_eq!(toolbox["sandbox"]["allowed_paths"], json!(["C:/work"]));
        assert_eq!(toolbox["sandbox"]["max_read_bytes"], json!(512 * 1024));
        assert_eq!(toolbox["selection"], json!(["read_file", "ripgrep_search"]));
        assert_eq!(toolbox["placeable_nodes"], json!(["weave.text"]));
        assert_eq!(
            toolbox[RECIPE],
            json!([{"source": "tool_selection", "keep": ["read_file", "ripgrep_search"],
                    "offered": ["read_file", "ripgrep_search"]}]),
            "with no hooks, no toolchains and no MCP server the narrowing is the whole recipe"
        );
        assert_eq!(outputs.get("root_paths"), Some(&json!(["C:/work"])));
        assert_eq!(status, "2 tool(s) ticked  ·  1 sandbox root(s)  ·  0 hook(s)");
        ports::validate("silk_toolbox", toolbox).expect("a silk_toolbox");
    }

    #[test]
    fn a_workspace_is_the_first_root_and_travels_in_the_descriptor() {
        let workspace_value = json!({
            "project": "C:/project",
            "folder": "C:/shared-worktree",
            "branch": "feature/one",
            "shared": true
        });
        let inputs = wired().with("workspace", workspace_value.clone());
        let (_kernel, outputs, status) = compute(inputs);
        let toolbox = outputs.get("toolbox").expect("toolbox");
        assert_eq!(toolbox["roots"], json!(["C:/shared-worktree", "C:/work"]));
        assert_eq!(
            toolbox["sandbox"]["allowed_paths"],
            json!(["C:/shared-worktree", "C:/work"]),
            "the sandbox's first root is the worktree"
        );
        assert_eq!(outputs.get("root_paths"), Some(&json!(["C:/shared-worktree", "C:/work"])));
        assert_eq!(toolbox["workspace"], workspace_value);
        assert_eq!(
            workspace_of(toolbox),
            Workspace::from_value(&workspace_value).unwrap(),
            "a toolset and an agent read the same workspace back"
        );
        assert!(status.contains("2 sandbox root(s)"), "{status}");

        // A workspace alone is a root, even with no sandbox_roots wire.
        let only =
            PortValues::new().with("workspace", workspace_value.clone()).with("enabled_tools", json!([]));
        let (_kernel, outputs, _status) = compute(only);
        assert_eq!(outputs.get("root_paths"), Some(&json!(["C:/shared-worktree"])));
        assert_eq!(outputs.get("toolbox").expect("toolbox")["workspace"], workspace_value);

        let bad = PortValues::new().with("workspace", json!({"project": "C:/project"}));
        let (_kernel, outputs, status) = compute(bad);
        assert!(outputs.get("toolbox").unwrap().is_null());
        assert!(status.contains("Invalid workspace") && status.contains("folder"), "{status}");
    }

    #[test]
    fn the_wired_sources_join_the_recipe_in_pythons_order() {
        let inputs = wired()
            .with("toolchains", json!([{"id": "cargo", "executable": "C:/bin/cargo.exe"}]))
            .with("mcp", json!({"servers": [{"node_uid": "u", "server_id": "github"}]}))
            .with("hooks_config", json!({"names": ["timing", "spill"], "configs": {"timing": {"ms": 5}}}));
        let (_kernel, outputs, status) = compute(inputs);
        let toolbox = outputs.get("toolbox").expect("toolbox");
        let sources: Vec<&str> = toolbox[RECIPE]
            .as_array()
            .expect("a list")
            .iter()
            .map(|entry| entry["source"].as_str().expect("a source"))
            .collect();
        assert_eq!(sources, ["toolchains", "mcp", "hooks", "tool_selection"]);
        assert_eq!(toolbox[RECIPE][2]["names"], json!(["timing", "spill"]));
        assert_eq!(toolbox[RECIPE][2]["configs"]["timing"]["ms"], 5);
        assert_eq!(toolbox["mcp"]["servers"][0]["server_id"], "github");
        assert_eq!(
            status,
            "2 tool(s) ticked  ·  1 sandbox root(s)  ·  1 hook(s)  ·  from toolchains: cargo_check, \
             cargo_build, cargo_test, cargo_clippy, cargo_fmt",
            "spill does not run"
        );
        let offered = offered_of(toolbox);
        assert!(selection_of(toolbox).contains(&"cargo_test".to_string()), "a wired toolchain needs no tick");
        assert!(offered.contains(&"cargo_test".to_string()));
        assert_eq!(toolchains_of(toolbox)[0].id, "cargo");
        ports::validate("silk_toolbox", toolbox).expect("a silk_toolbox");
    }

    #[test]
    fn an_empty_wire_is_left_out_of_the_recipe() {
        let inputs = wired()
            .with("toolchains", json!([]))
            .with("mcp", json!({"servers": []}))
            .with("hooks_config", json!({"names": [], "configs": {}}));
        let (_kernel, outputs, _status) = compute(inputs);
        let recipe = outputs.get("toolbox").expect("toolbox")[RECIPE].as_array().expect("a list").len();
        assert_eq!(recipe, 1, "only the per-tool narrowing is left");
    }

    #[test]
    fn what_runs_without_asking_travels_through_a_toolset_to_the_agent() {
        let level = |inputs: PortValues| {
            let (_kernel, outputs, _status) = compute(inputs);
            let boxed = outputs.get("toolbox").expect("toolbox").clone();
            let mut sink = RecordingSink::new();
            let mut cx = SilkCx::detached("uid-set", &mut sink);
            let inputs = PortValues::new().with("toolbox", boxed).with("checked_tools", json!(["read_file"]));
            let outputs = super::super::toolset::ToolsetKernel.compute(&inputs, &mut cx).expect("a toolset");
            mount::ToolMount::from_toolset(outputs.get("toolset").expect("toolset")).auto_pass
        };
        assert_eq!(level(wired()), AutoPass::Low, "the default, and every graph saved before");
        for (saved, expected) in [
            ("nothing", AutoPass::Nothing),
            ("low", AutoPass::Low),
            ("medium", AutoPass::Medium),
            ("high", AutoPass::Nothing),
        ] {
            assert_eq!(level(wired().with("auto_pass", saved)), expected, "{saved}");
        }
        assert_eq!(mount::ToolMount::empty().auto_pass, AutoPass::Low, "a lead without a ToolBox");
    }

    #[test]
    fn the_max_read_row_is_bytes_and_stays_inside_its_own_range() {
        let (_kernel, outputs, _status) = compute(wired().with("max_read_kib", 1024));
        assert_eq!(outputs.get("toolbox").expect("toolbox")["sandbox"]["max_read_bytes"], json!(1024 * 1024));
        // A hand-built wire can put anything on the port: the row's range wins.
        let (_kernel, outputs, _status) = compute(wired().with("max_read_kib", 0));
        assert_eq!(outputs.get("toolbox").expect("toolbox")["sandbox"]["max_read_bytes"], json!(1024));
    }

    #[test]
    fn the_level_and_the_ingest_mode_fall_back_to_the_forms_own_values() {
        let (_kernel, outputs, _status) = compute(wired().with("knowledge_level", "telepathy"));
        let toolbox = outputs.get("toolbox").expect("toolbox");
        assert_eq!(toolbox["knowledge"]["level"], "write");
        assert_eq!(toolbox["knowledge"]["wired"], false);
        assert_eq!(toolbox["ingest_before"], "ask");

        let inputs = wired()
            .with("knowledge_level", "curate")
            .with("context_ingest_before", "require")
            .with("knowledge", json!({"db_path": "C:/graph.lbdb"}));
        let (_kernel, outputs, _status) = compute(inputs);
        let toolbox = outputs.get("toolbox").expect("toolbox");
        assert_eq!(toolbox["knowledge"]["level"], "curate");
        assert_eq!(toolbox["knowledge"]["wired"], true);
        assert_eq!(toolbox["ingest_before"], "require");
    }

    #[test]
    fn a_port_of_the_wrong_shape_names_itself() {
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-box", &mut sink);
        let error = ToolboxKernel::default()
            .compute(&PortValues::new().with("sandbox_roots", json!([1])), &mut cx)
            .unwrap_err();
        assert_eq!(error.message, "'sandbox_roots' needs folder paths, got a list holding an integer");
        let error = ToolboxKernel::default()
            .compute(
                &PortValues::new().with("sandbox_roots", json!(["r"])).with("knowledge_level", 1),
                &mut cx,
            )
            .unwrap_err();
        assert_eq!(error.message, "'knowledge_level' needs text, got an integer");
    }

    #[test]
    fn seen_tools_survive_a_save_and_grow_with_the_selection() {
        let (kernel, _outputs, _status) = compute(wired());
        assert_eq!(seen(&kernel), ["read_file", "ripgrep_search"]);
        let state = kernel.get_state();
        assert_eq!(state["seen_tools"], json!(["read_file", "ripgrep_search"]));
        // A restored kernel adds what is ticked now rather than starting again,
        // which is what keeps an unticked tool from looking never-offered.
        let mut restored = ToolboxKernel::default();
        restored.set_state(&state);
        let (outputs, _status) = run(&mut restored, wired().with("enabled_tools", json!(["write_file"])));
        assert_eq!(
            outputs.get("toolbox").expect("toolbox")["offered"],
            json!(["read_file", "ripgrep_search", "write_file"])
        );
        assert_eq!(seen(&restored), ["read_file", "ripgrep_search", "write_file"]);
    }

    #[test]
    fn a_fresh_kernel_saves_nothing_and_a_restored_one_reads_what_it_was_given() {
        assert_eq!(ToolboxKernel::default().get_state(), Value::Null);
        let mut kernel = ToolboxKernel::default();
        kernel.set_state(&json!({"seen_tools": ["a", "b"]}));
        assert_eq!(seen(&kernel), ["a", "b"]);
        // A state that is not a list, or has none, restores nothing.
        kernel.set_state(&json!({"seen_tools": "nonsense"}));
        assert!(kernel.seen().is_empty());
        kernel.set_state(&Value::Null);
        assert!(kernel.seen().is_empty());
    }

    #[test]
    fn a_knowledge_recipe_is_read_with_its_database_tools_and_floor() {
        let toolset = json!({
            "recipe": [
                {"source": "hooks", "names": [], "configs": {}},
                {"source": "knowledge", "db_path": "knowledge/db.db",
                 "tools": ["okf_search", "okf_ingest"], "approval_floor": "write"},
            ],
            "tools": ["okf_search", "okf_ingest"],
        });
        let recipe = knowledge_recipe(&toolset).expect("a knowledge recipe");
        assert_eq!(recipe.db_path, "knowledge/db.db");
        assert_eq!(recipe.tools, ["okf_search", "okf_ingest"]);
        assert_eq!(recipe.approval_floor, "write");
        assert!(knowledge_recipe(&json!({"recipe": []})).is_none());
        assert!(knowledge_recipe(&json!({"recipe": [{"source": "knowledge", "db_path": " "}]})).is_none());
        let top_level =
            json!({"recipe": [{"source": "knowledge", "db_path": "g.db"}], "tools": ["okf_read"]});
        assert_eq!(knowledge_recipe(&top_level).unwrap().tools, ["okf_read"]);
    }

    #[test]
    fn the_readers_read_what_toolset_and_role_need() {
        let (_kernel, outputs, _status) = compute(wired());
        let toolbox = outputs.get("toolbox").expect("toolbox");
        assert_eq!(selection_of(toolbox), ["read_file", "ripgrep_search"]);
        assert_eq!(offered_of(toolbox), ["read_file", "ripgrep_search"]);
        assert_eq!(level_of(toolbox), "write");
        assert_eq!(recipe_of(toolbox).len(), 1);
        // A value that is no descriptor reads as an empty one, not as a failure.
        assert!(recipe_of(&Value::Null).is_empty());
        assert!(selection_of(&json!({"selection": "x"})).is_empty());
        assert_eq!(level_of(&json!({})), DEFAULT_LEVEL);
    }

    #[test]
    fn a_tick_list_reads_its_names_without_the_ticked_groups() {
        let ticked = json!(["group:read", "read_file", " view_file "]);
        assert_eq!(strings(Some(&ticked)), ["read_file", "view_file"]);
        let hooks = Hooks::read(Some(&json!(["timing", "spill"])));
        assert_eq!(hooks.names, ["timing", "spill"]);
        assert!(hooks.configs.is_empty());
    }

    #[test]
    fn a_hook_selection_reads_a_map_and_tolerates_the_rest() {
        let hooks = Hooks::read(Some(&json!({"names": ["a", " "], "configs": {"a": {"k": 1}}})));
        assert_eq!(hooks.names, ["a"]);
        assert_eq!(hooks.configs["a"]["k"], 1);
        assert!(!hooks.is_empty());
        assert!(Hooks::read(Some(&json!({"names": [], "configs": {}}))).is_empty());
        assert!(Hooks::read(Some(&json!("nonsense"))).is_empty());
        assert!(Hooks::read(None).is_empty());
        assert_eq!(Hooks::default().value(), json!({"names": [], "configs": {}}));
        assert_eq!(strings(Some(&json!([" a ", 1, ""]))), ["a"]);
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = ToolboxKernel::declaration();
        assert_eq!(declaration["kind"], "silk.toolbox");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "SilkToolBoxNode: a v7 declaration aliases no V6 class"
        );
        assert_eq!(declaration["state"]["api"], 8);
    }
}
