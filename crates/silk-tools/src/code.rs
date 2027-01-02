// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The `code` toolbox (OKFGRAPH plan §8.2, M7 step 4): CodeRadar's code
//! intelligence as Silk tools, each one typed `craie.*` call through a
//! [`CraieClient`] — never through MCP.
//!
//! ## The contract is the schema
//!
//! Every tool's parameters are read from Craie's generated contract,
//! `contracts/craie-rpc-1.json` (vendored from
//! `weave-plugins/plugins/craie/contract/`), so a tool cannot drift from the
//! method it calls. Three parameters are Silk's to fill and never the model's:
//!
//! * `root` — the run's working sandbox root ([`CodeEnv::root`]);
//! * `session_id` — the conversation id ([`CodeEnv::session`], else the run
//!   id), on every mutation, so CodeRadar's provenance names the conversation;
//! * `dry_run` — decided by which tool was called.
//!
//! ## Dry-run first, approval before apply
//!
//! Each source mutation is two tools:
//!
//! * `code_plan_<op>` (`Floor::ReadOnly`) always sends `dry_run: true` and
//!   remembers the plan;
//! * `code_<op>` (`Floor::Mutating`) sends `dry_run: false` — so Silk's
//!   approval floor asks the person before the call exists — and only for a
//!   plan this toolbox made with the same arguments. An apply with no matching
//!   plan is refused before anything is sent.
//!
//! `code_update_file` syncs one file into the graph (its contract has no
//! `dry_run`); it is `Floor::Mutating` too and carries `session_id`.

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use serde_json::{json, Map, Value as J};
use silk_core::{Floor, FnTool, Risk, Tool, ToolCtx};

use crate::craie::{CraieClient, CraieError};
use crate::util::Args;

/// The vendored `craie-rpc-1` contract.
pub const CONTRACT: &str = include_str!("../contracts/craie-rpc-1.json");

/// The parameters Silk fills itself.
pub const RESERVED: &[&str] = &["root", "session_id", "dry_run"];

/// How long a reindex may run before the tool gives up on it (the dropped
/// call cancels it in Craie).
pub const REINDEX_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// What a `code` tool does with its call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    /// A read (`access: read`).
    Read,
    /// A reindex (`access: reindex`): rewrites the index, not the source.
    Reindex,
    /// A mutation's dry run (`dry_run: true`).
    Plan,
    /// A mutation applied (`dry_run: false`), after a matching plan.
    Apply,
    /// A graph sync with no dry run (`craie.update_file`).
    Sync,
}

impl OpKind {
    pub fn floor(self) -> Floor {
        match self {
            OpKind::Read | OpKind::Reindex | OpKind::Plan => Floor::ReadOnly,
            OpKind::Apply | OpKind::Sync => Floor::Mutating,
        }
    }
}

/// One `code` tool: its name, the method it calls and what it does.
#[derive(Clone, Copy, Debug)]
pub struct CodeOp {
    pub tool: &'static str,
    pub method: &'static str,
    pub kind: OpKind,
    /// Its own risk level when the floor's default is wrong.
    pub risk: Option<Risk>,
    /// Silk's guidance, after the contract's own summary.
    pub guide: &'static str,
}

impl CodeOp {
    /// This tool's risk: its own level, else the floor's default.
    pub fn risk(&self) -> Risk {
        self.risk.unwrap_or_else(|| Risk::from_floor(self.kind.floor()))
    }
}

const fn op(tool: &'static str, method: &'static str, kind: OpKind, guide: &'static str) -> CodeOp {
    CodeOp { tool, method, kind, risk: None, guide }
}

const fn rated(
    tool: &'static str,
    method: &'static str,
    kind: OpKind,
    risk: Risk,
    guide: &'static str,
) -> CodeOp {
    CodeOp { tool, method, kind, risk: Some(risk), guide }
}

/// Every `code` tool, in roster order.
pub const OPS: &[CodeOp] = &[
    op("code_search", "craie.search", OpKind::Read, "Find symbols by name or keyword; mode 'semantic' or 'hybrid' ranks by meaning. Start here, then pass an entity id to the other tools."),
    op("code_explore", "craie.explore", OpKind::Read, "Explore the code around a question or some symbols: the files and entities that matter, with their neighbours."),
    op("code_node", "craie.node", OpKind::Read, "Everything about one entity: signature, location, body hash, optionally its neighbours."),
    op("code_resolve", "craie.resolve", OpKind::Read, "Resolve a name (possibly partial or qualified) to entity ids."),
    op("code_callers", "craie.callers", OpKind::Read, "Who calls this entity directly."),
    op("code_callees", "craie.callees", OpKind::Read, "What this entity calls directly."),
    op("code_affected", "craie.affected", OpKind::Read, "Blast radius: every transitive caller of an entity, up to max_depth. Check it before changing a signature."),
    op("code_traverse", "craie.traverse", OpKind::Read, "Walk call and import edges breadth-first from an entity."),
    op("code_smells", "craie.smells", OpKind::Read, "Code smell findings, for the project or one entity."),
    op("code_dead_code", "craie.dead_code", OpKind::Read, "Code nothing reaches, with a confidence per finding."),
    op("code_clones", "craie.clones", OpKind::Read, "Groups of near-duplicate code."),
    op("code_cycles", "craie.cycles", OpKind::Read, "Call cycles at file, function or type level."),
    op("code_coupling", "craie.coupling", OpKind::Read, "Function hubs and per-type coupling."),
    op("code_annotations", "craie.annotations", OpKind::Read, "Annotations recorded on a concept (an entity id or a file)."),
    op("code_open_items", "craie.open_items", OpKind::Read, "Unchecked task items in annotations and comments."),
    op("code_history", "craie.history", OpKind::Read, "The Git content history of one file under the project root."),
    op("code_blame", "craie.blame", OpKind::Read, "Git blame rows ({line, count, author, commit}) for one file under the project root."),
    op("code_git_diff", "craie.diff", OpKind::Read, "Files changed between two revisions (old and new are optional)."),
    op("code_git_branches", "craie.branches", OpKind::Read, "Local and remote-tracking branches, optionally compared with a parent branch."),
    op("code_git_head", "craie.head", OpKind::Read, "The checked-out branch and commit of the working root."),
    op("code_git_is_clean", "craie.is_clean", OpKind::Read, "Whether the working tree is clean, with its changed files."),
    op("code_status", "craie.status", OpKind::Read, "Index and store status: whether the index is fresh enough to trust."),
    op("code_reindex", "craie.reindex", OpKind::Reindex, "Refresh the index after files changed outside the code tools. Changes the index only, never a source file."),
    op("code_plan_replace_body", "craie.replace_body", OpKind::Plan, "Plan replacing one function or method body. Shows the change; writes nothing. Apply it with code_replace_body and the same arguments."),
    op("code_replace_body", "craie.replace_body", OpKind::Apply, "Apply a body replacement you planned with code_plan_replace_body, with exactly the same arguments. Asks the user first."),
    op("code_plan_update_signature", "craie.update_signature", OpKind::Plan, "Plan changing one function or method signature. Shows the change; writes nothing. Apply it with code_update_signature and the same arguments."),
    op("code_update_signature", "craie.update_signature", OpKind::Apply, "Apply a signature change you planned with code_plan_update_signature, with exactly the same arguments. Asks the user first."),
    op("code_plan_rename", "craie.rename", OpKind::Plan, "Plan renaming one entity and its references. Shows the change; writes nothing. Apply it with code_rename and the same arguments."),
    op("code_rename", "craie.rename", OpKind::Apply, "Apply a rename you planned with code_plan_rename, with exactly the same arguments. Asks the user first."),
    op("code_plan_create_entity", "craie.create_entity", OpKind::Plan, "Plan creating a new entity in a file. Shows the change; writes nothing. Apply it with code_create_entity and the same arguments."),
    op("code_create_entity", "craie.create_entity", OpKind::Apply, "Apply an entity creation you planned with code_plan_create_entity, with exactly the same arguments. Asks the user first."),
    op("code_plan_branch_create", "craie.branch_create", OpKind::Plan, "Plan creating a local branch from the current commit or a start point, optionally switching to it. Shows what would be created; changes nothing. Apply it with code_branch_create and the same arguments."),
    rated("code_branch_create", "craie.branch_create", OpKind::Apply, Risk::Low, "Apply a branch creation you planned with code_plan_branch_create, with exactly the same arguments. Asks the user first."),
    op("code_plan_commit", "craie.commit", OpKind::Plan, "Plan committing the listed files or folders, or all changes when all is true. Shows what would be committed; changes nothing. Apply it with code_commit and the same arguments."),
    rated("code_commit", "craie.commit", OpKind::Apply, Risk::Low, "Apply a commit you planned with code_plan_commit, with exactly the same arguments. Asks the user first."),
    op("code_update_file", "craie.update_file", OpKind::Sync, "Sync one file into the code graph after you changed it, or drop it from the graph when it is gone. Asks the user first."),
];

/// Every `code` tool name.
pub fn tool_names() -> Vec<&'static str> {
    OPS.iter().map(|op| op.tool).collect()
}

/// Whether *name* is a `code` tool.
pub fn is_code_tool(name: &str) -> bool {
    OPS.iter().any(|op| op.tool == name)
}

/// The risk of the named `code` tool, when it is one.
pub fn risk_of(name: &str) -> Option<Risk> {
    OPS.iter().find(|op| op.tool == name).map(CodeOp::risk)
}

/// The parsed contract.
pub fn contract() -> &'static J {
    static PARSED: OnceLock<J> = OnceLock::new();
    PARSED.get_or_init(|| serde_json::from_str(CONTRACT).expect("the vendored craie-rpc-1.json parses"))
}

/// The contract's entry for *method*.
pub fn method_spec(method: &str) -> Option<&'static J> {
    contract()["methods"].as_array()?.iter().find(|entry| entry["name"].as_str() == Some(method))
}

/// The tool's parameter schema: the contract's, without [`RESERVED`].
pub fn parameters(op: &CodeOp) -> J {
    let spec = method_spec(op.method).map(|entry| &entry["params"]);
    let mut properties = Map::new();
    if let Some(props) = spec.and_then(|params| params["properties"].as_object()) {
        for (name, schema) in props {
            if !RESERVED.contains(&name.as_str()) {
                properties.insert(name.clone(), schema.clone());
            }
        }
    }
    let required: Vec<J> = spec
        .and_then(|params| params["required"].as_array())
        .into_iter()
        .flatten()
        .filter(|name| name.as_str().is_some_and(|n| !RESERVED.contains(&n)))
        .cloned()
        .collect();
    json!({"type": "object", "properties": properties, "required": required})
}

fn description(op: &CodeOp) -> String {
    let summary = method_spec(op.method).and_then(|entry| entry["summary"].as_str()).unwrap_or_default();
    format!("{summary}\n\n{}", op.guide).trim().to_string()
}

/// What one run's `code` tools act on.
#[derive(Clone, Debug)]
pub struct CodeEnv {
    /// The project directory every call names (`root`): the run's working
    /// sandbox root.
    pub root: PathBuf,
    /// The conversation id mutations carry as `session_id`; the run id when
    /// `None`.
    pub session: Option<String>,
}

impl CodeEnv {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        CodeEnv { root: root.into(), session: None }
    }

    pub fn with_session(mut self, session: impl Into<String>) -> Self {
        let session = session.into();
        self.session = (!session.trim().is_empty()).then_some(session);
        self
    }
}

/// The plans this toolbox's `code_plan_*` tools made, by method and
/// arguments, until an apply spends them.
#[derive(Clone, Default)]
struct Plans(Arc<Mutex<HashSet<String>>>);

/// Recursively copy *value* with every JSON object's keys sorted, so
/// `serde_json/preserve_order` cannot break plan-key equality on nested objects.
fn canonicalize(value: &J) -> J {
    match value {
        J::Object(map) => {
            let sorted: BTreeMap<&String, &J> = map.iter().collect();
            let mut out = Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k.clone(), canonicalize(v));
            }
            J::Object(out)
        }
        J::Array(items) => J::Array(items.iter().map(canonicalize).collect()),
        other => other.clone(),
    }
}

impl Plans {
    fn key(method: &str, args: &Map<String, J>) -> String {
        let canonical = canonicalize(&J::Object(args.clone()));
        format!("{method} {}", serde_json::to_string(&canonical).unwrap_or_default())
    }
    fn remember(&self, key: String) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).insert(key);
    }
    fn spend(&self, key: &str) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).remove(key)
    }
}

/// The arguments the model may set: the contract's properties minus
/// [`RESERVED`], with anything else dropped.
fn model_args(method: &str, args: &Args) -> Map<String, J> {
    let allowed = method_spec(method).and_then(|entry| entry["params"]["properties"].as_object());
    args.iter()
        .filter(|(name, _)| !RESERVED.contains(&name.as_str()))
        .filter(|(name, _)| allowed.is_none_or(|props| props.contains_key(name.as_str())))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

/// The params one call sends, Silk's three filled in.
pub fn call_params(op: &CodeOp, env: &CodeEnv, run_id: &str, args: &Args) -> J {
    let mut params = model_args(op.method, args);
    params.insert("root".into(), json!(env.root.to_string_lossy()));
    let session = env.session.clone().unwrap_or_else(|| run_id.to_string());
    match op.kind {
        OpKind::Plan | OpKind::Apply => {
            params.insert("dry_run".into(), json!(op.kind == OpKind::Plan));
            params.insert("session_id".into(), json!(session));
        }
        OpKind::Sync => {
            params.insert("session_id".into(), json!(session));
        }
        OpKind::Read | OpKind::Reindex => {}
    }
    J::Object(params)
}

fn refusal(op: &CodeOp, error: CraieError) -> String {
    if error.code == Some(-32601) && matches!(op.method, "craie.branch_create" | "craie.commit") {
        return format!(
            "{} needs a newer Craie: this Craie does not offer {}; update the opticswolf/craie plugin.",
            op.tool, op.method
        );
    }
    error.to_string()
}

async fn run(
    op: CodeOp,
    client: CraieClient,
    env: CodeEnv,
    plans: Plans,
    args: Args,
    ctx: ToolCtx,
) -> Result<String, String> {
    let key = Plans::key(op.method, &model_args(op.method, &args));
    if op.kind == OpKind::Apply && !plans.spend(&key) {
        let plan = OPS
            .iter()
            .find(|other| other.method == op.method && other.kind == OpKind::Plan)
            .map(|other| other.tool)
            .unwrap_or("the plan tool");
        return Err(format!(
            "No matching plan: call {plan} with exactly these arguments first, read the plan, then apply it. \
             Nothing was changed."
        ));
    }
    let params = call_params(&op, &env, &ctx.run_id, &args);
    let result = client.call(op.method, params).await.map_err(|error| refusal(&op, error))?;
    let mut reply = json!({"tool": op.tool, "method": op.method, "result": result});
    match op.kind {
        OpKind::Plan => {
            plans.remember(key);
            let apply = OPS
                .iter()
                .find(|other| other.method == op.method && other.kind == OpKind::Apply)
                .map(|other| other.tool)
                .unwrap_or_default();
            reply["dry_run"] = json!(true);
            reply["next"] = json!(format!(
                "Nothing was written. To apply this plan call {apply} with the same arguments."
            ));
        }
        OpKind::Apply => reply["dry_run"] = json!(false),
        _ => {}
    }
    Ok(reply.to_string())
}

/// The `code` tools over *client*, acting on *env*'s project.
pub fn code_tools(client: CraieClient, env: CodeEnv) -> Vec<Arc<dyn Tool>> {
    let plans = Plans::default();
    OPS.iter()
        .map(|op| {
            let op = *op;
            let (client, env, plans) = (client.clone(), env.clone(), plans.clone());
            let mut tool =
                FnTool::new(op.tool, &description(&op), parameters(&op), move |args: Args, ctx| {
                    run(op, client.clone(), env.clone(), plans.clone(), args, ctx)
                })
                .floor(op.kind.floor())
                .risk(op.risk());
            if matches!(op.kind, OpKind::Apply | OpKind::Sync | OpKind::Reindex) {
                tool = tool.sequential();
            }
            if op.kind == OpKind::Apply {
                // A commit or a new branch is low risk, and still a step the
                // person wants to see.
                tool = tool.ask_despite_low_risk();
            }
            if op.kind == OpKind::Reindex {
                tool = tool.timeout(REINDEX_TIMEOUT);
            }
            tool.arc()
        })
        .collect()
}

/// The `code` tools named in *selection*, in roster order.
pub fn code_tools_selected(client: CraieClient, env: CodeEnv, selection: &[String]) -> Vec<Arc<dyn Tool>> {
    code_tools(client, env)
        .into_iter()
        .filter(|tool| selection.iter().any(|name| name == tool.name()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_key_sorts_nested_object_keys_recursively() {
        let mut a = Map::new();
        a.insert("z".into(), json!(1));
        a.insert("a".into(), json!({"y": 2, "x": [{"b": 3, "a": 4}]}));
        let mut b = Map::new();
        b.insert("a".into(), json!({"x": [{"a": 4, "b": 3}], "y": 2}));
        b.insert("z".into(), json!(1));
        assert_eq!(Plans::key("craie.create_entity", &a), Plans::key("craie.create_entity", &b));
    }
}
