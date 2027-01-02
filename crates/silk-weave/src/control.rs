// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The `silk.*` RPC namespace (OKFGRAPH plan §8.1): what was `weave-silk`'s
//! `control.rs`, now answered over weave-node 2.0 `rpc` frames.
//!
//! | method | what it does |
//! |---|---|
//! | `silk.run_action` | send, queue, steer, interrupt, stop, clear, continue, set_mode, remove, worker |
//! | `silk.queue` | a node's queued prompts and workers |
//! | `silk.decisions.list` | the open decision requests |
//! | `silk.decisions.answer` | answer one |
//! | `silk.grants.list` | the standing grants |
//! | `silk.grants.revoke` | revoke one |
//! | `silk.pins.list` | the pinned builds |
//! | `silk.pins.revoke` | unpin one |
//! | `silk.pins.promote` | re-approve one |
//! | `silk.stop_all` | stop every run |
//! | `silk.runtime.status` | the runtime's status |
//! | `silk.transcript.list` | the open transcript ledgers |
//! | `silk.transcript.rewind` | rewind a conversation |
//! | `silk.transcript.fork` | fork one in place |
//! | `silk.transcript.export` | its messages |
//! | `silk.transcript.purge` | redact one entry |
//! | `silk.catalog.tools` | the tool catalog |
//! | `silk.catalog.hooks` | the hook events |
//!
//! The eleven weave-agent-ui methods (`silk.history.page` … `silk.grant.set`) are
//! [`crate::agent_ui`]'s.

use std::future::Future;
use std::sync::Arc;

use serde_json::{json, Value as J};
use silk_core::control::{Mode, PendingItem, RunControl};
use silk_runtime::SilkRuntime;
use silk_wire::{NodeUid, RunId};

use crate::rpc::{flag_arg, number_arg, str_arg, text_arg, wait, RpcError};

/// The namespace this plugin serves.
pub const NAMESPACE: &str = "silk";

/// The `silk.*` methods this module answers, without the namespace.
pub const METHODS: [&str; 18] = [
    "run_action",
    "queue",
    "decisions.list",
    "decisions.answer",
    "grants.list",
    "grants.revoke",
    "pins.list",
    "pins.revoke",
    "pins.promote",
    "stop_all",
    "runtime.status",
    "transcript.list",
    "transcript.rewind",
    "transcript.fork",
    "transcript.export",
    "transcript.purge",
    "catalog.tools",
    "catalog.hooks",
];

/// Answer `silk.<method>` (*method* without the namespace).
pub fn call(runtime: &Arc<SilkRuntime>, method: &str, params: &J) -> Result<J, RpcError> {
    match method {
        "run_action" => run_action(runtime, params),
        "queue" => queue(runtime, params),
        "decisions.list" => decisions_list(runtime),
        "decisions.answer" => decisions_answer(runtime, params),
        "grants.list" => grants_list(runtime),
        "grants.revoke" => grants_revoke(runtime, params),
        "pins.list" => pins_list(runtime),
        "pins.revoke" => pins_revoke(runtime, params),
        "pins.promote" => pins_promote(runtime, params),
        "stop_all" => stop_all(runtime, params),
        "runtime.status" => runtime_status(runtime),
        "transcript.list" => transcript_list(runtime),
        "transcript.rewind" => transcript_rewind(runtime, params),
        "transcript.fork" => transcript_fork(runtime, params),
        "transcript.export" => transcript_export(runtime, params),
        "transcript.purge" => transcript_purge(runtime, params),
        "catalog.tools" => catalog_tools(runtime),
        "catalog.hooks" => Ok(catalog_hooks()),
        other => Err(RpcError::new(RpcError::METHOD_NOT_FOUND, format!("unknown silk method {other:?}"))),
    }
}

// ── runs ─────────────────────────────────────────────────────────────────

fn mode_arg(name: &str) -> Result<Mode, RpcError> {
    match name {
        "queue" => Ok(Mode::Queue),
        "steer" => Ok(Mode::Steer),
        "interrupt" => Ok(Mode::Interrupt),
        other => Err(RpcError::params(format!("{other:?} is not a queue mode (queue, steer, interrupt)"))),
    }
}

fn pending_json(item: &PendingItem) -> J {
    json!({"id": item.id.to_string(), "text": item.text, "mode": item.mode.as_str()})
}

/// The control of *uid*'s live run.
pub fn control_of(runtime: &SilkRuntime, uid: &str) -> Option<RunControl> {
    let runs = runtime.runs.by_node(&NodeUid::from(uid));
    runs.first().map(|run| run.control().clone())
}

fn queue_state(control: Option<&RunControl>) -> J {
    match control {
        None => json!({"pending": [], "children": [], "running": false}),
        Some(control) => {
            let pending: Vec<J> = control.pending().iter().map(pending_json).collect();
            let children: Vec<J> = control
                .children()
                .iter()
                .map(|child| json!({"id": child.label(), "label": child.label(), "state": "running"}))
                .collect();
            json!({"pending": pending, "children": children, "running": true})
        }
    }
}

fn run_action(runtime: &Arc<SilkRuntime>, params: &J) -> Result<J, RpcError> {
    let uid = str_arg(params, "uid")?;
    let request = RunRequest::parse(params)?;
    let Some(control) = control_of(runtime, &uid) else {
        return Ok(json!({"ok": true, "pending": [], "running": false}));
    };
    let ok = request.apply(&control)?;
    let mut out = queue_state(Some(&control));
    out["ok"] = json!(ok);
    Ok(out)
}

/// One run command, read and checked before anything is looked up.
#[derive(Clone, Debug, PartialEq)]
pub enum RunRequest {
    Post { text: String, mode: Mode },
    Stop { force: bool },
    Clear,
    Continue,
    SetMode { item: u64, mode: Mode },
    Remove { item: u64 },
    Worker { worker: String, text: Option<String>, force: bool },
}

impl RunRequest {
    /// The command in *params* (`action`, `text`, `item`, `mode`, `worker`, `op`).
    pub fn parse(params: &J) -> Result<RunRequest, RpcError> {
        let action = str_arg(params, "action")?;
        let message = text_arg(params, "text").or_else(|| text_arg(params, "message"));
        let needs_text = || -> Result<String, RpcError> {
            message
                .clone()
                .filter(|text| !text.trim().is_empty())
                .ok_or_else(|| RpcError::params(format!("silk.run_action {action} needs text")))
        };
        let item = || -> Result<u64, RpcError> {
            number_arg(params, "item")
                .or_else(|_| number_arg(params, "item_id"))
                .or_else(|_| number_arg(params, "id"))
        };
        Ok(match action.as_str() {
            "send" | "queue" => RunRequest::Post { text: needs_text()?, mode: Mode::Queue },
            "steer" => RunRequest::Post { text: needs_text()?, mode: Mode::Steer },
            "interrupt" => RunRequest::Post { text: needs_text()?, mode: Mode::Interrupt },
            "soft_stop" => RunRequest::Stop { force: false },
            "force_stop" => RunRequest::Stop { force: true },
            "clear" => RunRequest::Clear,
            "continue" => RunRequest::Continue,
            "set_mode" => RunRequest::SetMode { item: item()?, mode: mode_arg(&str_arg(params, "mode")?)? },
            "remove" => RunRequest::Remove { item: item()? },
            "worker" => {
                let worker = str_arg(params, "worker")?;
                let op = text_arg(params, "op").unwrap_or_else(|| "steer".to_string());
                match op.as_str() {
                    "steer" => RunRequest::Worker { worker, text: Some(needs_text()?), force: false },
                    "stop" => RunRequest::Worker { worker, text: None, force: flag_arg(params, "force") },
                    other => {
                        return Err(RpcError::params(format!(
                            "{other:?} is not a worker operation (steer, stop)"
                        )));
                    }
                }
            }
            other => {
                return Err(RpcError::params(format!(
                    "{other:?} is not a run action (send, queue, steer, interrupt, soft_stop, \
                     force_stop, clear, continue, set_mode, remove, worker)"
                )));
            }
        })
    }

    /// Apply the command to *control*; whether it took.
    pub fn apply(&self, control: &RunControl) -> Result<bool, RpcError> {
        Ok(match self {
            RunRequest::Post { text, mode } => control.post(text, *mode).is_some(),
            RunRequest::Stop { force } => {
                control.request_stop(*force);
                true
            }
            RunRequest::Clear => {
                control.take_queued();
                true
            }
            RunRequest::Continue => {
                control.reset();
                true
            }
            RunRequest::SetMode { item, mode } => control.set_mode(*item, *mode),
            RunRequest::Remove { item } => control.remove(*item),
            RunRequest::Worker { worker, text, force } => {
                let children = control.children();
                let child = children
                    .iter()
                    .find(|child| child.label() == worker)
                    .or_else(|| worker.parse::<usize>().ok().and_then(|index| children.get(index)))
                    .ok_or_else(|| {
                        RpcError::new(RpcError::REFUSED, format!("{worker:?} is not a worker of this run"))
                    })?;
                match text {
                    Some(text) => child.post(text, Mode::Steer).is_some(),
                    None => {
                        child.request_stop(*force);
                        true
                    }
                }
            }
        })
    }
}

fn queue(runtime: &Arc<SilkRuntime>, params: &J) -> Result<J, RpcError> {
    let uid = str_arg(params, "uid")?;
    Ok(queue_state(control_of(runtime, &uid).as_ref()))
}

fn stop_all(runtime: &Arc<SilkRuntime>, params: &J) -> Result<J, RpcError> {
    let force = flag_arg(params, "force");
    let stopped: Vec<String> = runtime.runs.list().iter().map(|run| run.run_id().to_string()).collect();
    runtime.runs.stop_all(force);
    Ok(json!({"stopped": stopped, "force": force}))
}

// ── decisions ────────────────────────────────────────────────────────────

/// The node uid and agent name behind *request*.
pub fn decision_owner(runtime: &SilkRuntime, request: &silk_core::DecisionRequest) -> (String, String) {
    let agent = request.chain.first().cloned();
    run_owner(runtime, &request.run_id, agent)
}

/// The node uid and agent name behind a question. A question's chain runs
/// outermost first, so the innermost name is the one asking.
pub fn question_owner(runtime: &SilkRuntime, request: &silk_core::QuestionRequest) -> (String, String) {
    let agent = request.chain.last().cloned();
    run_owner(runtime, &request.run_id, agent)
}

fn run_owner(runtime: &SilkRuntime, run_id: &str, fallback_agent: Option<String>) -> (String, String) {
    let run = runtime.runs.get(&RunId::from(run_id.to_string()));
    let snapshot = run.as_ref().map(|run| run.snapshot());
    let mut uid = snapshot.as_ref().and_then(|run| run.node.clone());
    if uid.is_none() {
        // A delegated worker has no node of its own: its work belongs to the
        // nearest run above it that has one, so the lead shows the wait and
        // filtering the list by the lead's uid includes it.
        let mut ancestor = run.as_ref().and_then(|run| run.control().parent());
        while let Some(control) = ancestor {
            let next = control.parent();
            if let Some(owner) =
                runtime.runs.list().into_iter().find(|candidate| candidate.control().same(&control))
            {
                if let Some(node) = owner.snapshot().node {
                    uid = Some(node);
                    break;
                }
            }
            ancestor = next;
        }
    }
    let uid = uid.unwrap_or_else(|| run_id.to_string());
    let agent = snapshot
        .as_ref()
        .map(|run| run.agent.clone())
        .filter(|agent| !agent.is_empty())
        .or(fallback_agent)
        .unwrap_or_default();
    (uid, agent)
}

fn decisions_list(runtime: &Arc<SilkRuntime>) -> Result<J, RpcError> {
    let rows: Vec<J> = runtime
        .decisions
        .list()
        .into_iter()
        .map(|request| {
            let (uid, agent) = decision_owner(runtime, &request);
            json!({
                "id": request.id,
                "uid": uid,
                "agent": agent,
                "tool": request.tool,
                "args_preview": request.args_preview,
                "reason": request.reason,
                "chain": request.chain,
                "floor": floor_name(request.floor),
                "risk": request.risk.as_str(),
            })
        })
        .collect();
    Ok(J::Array(rows))
}

fn decisions_answer(runtime: &Arc<SilkRuntime>, params: &J) -> Result<J, RpcError> {
    let id = text_arg(params, "request_id")
        .or_else(|| text_arg(params, "id"))
        .ok_or_else(|| RpcError::params("request_id is required"))?;
    let decision = match str_arg(params, "decision")?.as_str() {
        "deny" => silk_core::Decision::Deny { reason: text_arg(params, "reason") },
        "allow_once" => silk_core::Decision::AllowOnce,
        "allow_run" => silk_core::Decision::AllowRun,
        "allow_always" | "always_allow" => silk_core::Decision::AllowAlways,
        other => {
            return Err(RpcError::params(format!(
                "{other:?} is not a decision (deny, allow_once, allow_run, allow_always)"
            )));
        }
    };
    if runtime.decisions.answer(&id, decision) {
        Ok(json!({"ok": true}))
    } else {
        Ok(json!({"ok": false, "reason": format!("decision {id} is no longer open")}))
    }
}

// ── grants and pins ──────────────────────────────────────────────────────

/// A grant's id: `<project>::<tool>`.
pub fn grant_id(grant: &silk_core::toolbox::Grant) -> String {
    format!("{}::{}", grant.project, grant.tool_name)
}

fn grant_json(grant: &silk_core::toolbox::Grant) -> J {
    json!({
        "id": grant_id(grant),
        "subject": if grant.project.is_empty() { "(no project)" } else { &grant.project },
        "scope": grant.tool_name,
        "node": J::Null,
        "granted_by": grant.granted_by,
        "expires": J::Null,
    })
}

fn grants_list(runtime: &Arc<SilkRuntime>) -> Result<J, RpcError> {
    Ok(J::Array(runtime.grants.all_grants().iter().map(grant_json).collect()))
}

/// Revoke grant *id* (`<project>::<tool>`).
pub fn revoke_grant(runtime: &SilkRuntime, id: &str) -> Result<bool, RpcError> {
    let (project, tool) =
        id.rsplit_once("::").ok_or_else(|| RpcError::params(format!("{id:?} is not a grant id")))?;
    runtime.grants.revoke_in(project, tool).map_err(|reason| RpcError::new(RpcError::REFUSED, reason))
}

fn grants_revoke(runtime: &Arc<SilkRuntime>, params: &J) -> Result<J, RpcError> {
    let revoked = match (text_arg(params, "project"), text_arg(params, "tool")) {
        (Some(project), Some(tool)) => runtime
            .grants
            .revoke_in(&project, &tool)
            .map_err(|reason| RpcError::new(RpcError::REFUSED, reason))?,
        _ => revoke_grant(runtime, &str_arg(params, "id")?)?,
    };
    Ok(json!({"ok": true, "revoked": revoked}))
}

fn pin_json(pin: &silk_sandbox::pins::Pin) -> J {
    json!({
        "id": pin.name,
        "label": if pin.path.is_empty() { &pin.name } else { &pin.path },
        "sha256": pin.digests.values().next().cloned().unwrap_or_default(),
        "node": J::Null,
        "pinned_at": Some(format!("{:.0}", pin.pinned_at)),
    })
}

fn pins_list(runtime: &Arc<SilkRuntime>) -> Result<J, RpcError> {
    Ok(J::Array(runtime.pins().all().iter().map(pin_json).collect()))
}

fn pins_revoke(runtime: &Arc<SilkRuntime>, params: &J) -> Result<J, RpcError> {
    let name = str_arg(params, "id").or_else(|_| str_arg(params, "name"))?;
    match runtime.pins().unpin(&name) {
        Ok(revoked) => Ok(json!({"ok": true, "revoked": revoked})),
        Err(reason) => Err(RpcError::new(RpcError::REFUSED, reason)),
    }
}

fn pins_promote(runtime: &Arc<SilkRuntime>, params: &J) -> Result<J, RpcError> {
    let uid = text_arg(params, "uid").unwrap_or_default();
    let Some(name) = text_arg(params, "id").or_else(|| text_arg(params, "name")) else {
        return Ok(json!({
            "ok": false,
            "uid": uid,
            "reason": "promoting a node's kind needs the pinned build's name (id)",
        }));
    };
    let path = text_arg(params, "path")
        .or_else(|| runtime.pins().get(&name).map(|pin| pin.path))
        .filter(|path| !path.is_empty());
    let Some(path) = path else {
        return Ok(json!({"ok": false, "uid": uid, "reason": format!("pin {name:?} names no path")}));
    };
    match runtime.pins().pin(&name, std::path::Path::new(&path), "human", "promoted from the grant manager") {
        Ok(Some(pin)) => Ok(json!({"ok": true, "uid": uid, "pin": pin_json(&pin)})),
        Ok(None) => Ok(json!({"ok": false, "uid": uid, "reason": format!("pin {name:?} was not written")})),
        Err(reason) => Ok(json!({"ok": false, "uid": uid, "reason": reason})),
    }
}

// ── status ───────────────────────────────────────────────────────────────

fn runtime_status(runtime: &Arc<SilkRuntime>) -> Result<J, RpcError> {
    let owned = runtime.clone();
    let status = wait(runtime.handle(), "the runtime's status", async move { owned.status().await })?;
    serde_json::to_value(&status)
        .map_err(|e| RpcError::internal(format!("the status does not serialize: {e}")))
}

// ── transcripts ──────────────────────────────────────────────────────────

fn transcript_list(runtime: &Arc<SilkRuntime>) -> Result<J, RpcError> {
    let owned = runtime.clone();
    let mut ledgers = wait(runtime.handle(), "the open ledgers", async move { owned.ledgers.paths().await })?;
    // All three LedgerKinds share the single workspace session database (`session.okf`).
    ledgers.retain(|path| path.ends_with(silk_ledger::registry::SESSION_FILE));
    Ok(json!({"ledgers": ledgers}))
}

/// The transcript ledger at *path*.
pub fn open_ledger(
    runtime: &Arc<SilkRuntime>,
    path: &str,
) -> Result<Arc<silk_ledger::TranscriptLedger>, RpcError> {
    let owned = runtime.clone();
    let opening = path.to_string();
    let ledger = wait(runtime.handle(), "the transcript ledger", async move {
        silk_ledger::TranscriptLedger::open_at(&owned.ledgers, opening).await
    })?
    .map_err(|error| RpcError::new(RpcError::REFUSED, format!("{path}: {error}")))?;
    Ok(Arc::new(ledger))
}

fn transcript_ledger(
    runtime: &Arc<SilkRuntime>,
    params: &J,
) -> Result<Arc<silk_ledger::TranscriptLedger>, RpcError> {
    let path = str_arg(params, "path")
        .or_else(|_| text_arg(params, "uid").ok_or_else(|| RpcError::params("path is required")))?;
    open_ledger(runtime, &path)
}

fn run_ledger_op<T, F, Fut>(runtime: &Arc<SilkRuntime>, params: &J, what: &str, op: F) -> Result<T, RpcError>
where
    F: FnOnce(Arc<silk_ledger::TranscriptLedger>) -> Fut,
    Fut: Future<Output = Result<T, silk_ledger::LedgerError>> + Send + 'static,
    T: Send + 'static,
{
    let ledger = transcript_ledger(runtime, params)?;
    wait(runtime.handle(), what, op(ledger))?
        .map_err(|error| RpcError::new(RpcError::REFUSED, error.to_string()))
}

fn transcript_rewind(runtime: &Arc<SilkRuntime>, params: &J) -> Result<J, RpcError> {
    let conv = str_arg(params, "conv_id")?;
    let at = text_arg(params, "at");
    let calling = conv.clone();
    let leaf = run_ledger_op(runtime, params, "the rewind", |ledger| async move {
        ledger.rewind(&calling, at.as_deref(), None).await
    })?;
    Ok(json!({"conv_id": conv, "leaf": leaf}))
}

fn transcript_fork(runtime: &Arc<SilkRuntime>, params: &J) -> Result<J, RpcError> {
    let conv = str_arg(params, "conv_id")?;
    let title = text_arg(params, "title").unwrap_or_else(|| format!("{conv} (fork)"));
    let at = text_arg(params, "at");
    let (naming, naming_title) = (conv.clone(), title.clone());
    let forked = run_ledger_op(runtime, params, "the fork", |ledger| async move {
        ledger.fork_in_place(&naming, at.as_deref(), &naming_title).await
    })?;
    Ok(json!({"conv_id": forked, "title": title}))
}

fn transcript_export(runtime: &Arc<SilkRuntime>, params: &J) -> Result<J, RpcError> {
    let conv = str_arg(params, "conv_id")?;
    let as_of = text_arg(params, "as_of");
    let reading = conv.clone();
    let messages = run_ledger_op(runtime, params, "the transcript", |ledger| async move {
        ledger.build_context(&reading, as_of.as_deref()).await
    })?;
    Ok(json!({"conv_id": conv, "messages": messages}))
}

fn transcript_purge(runtime: &Arc<SilkRuntime>, params: &J) -> Result<J, RpcError> {
    let entry = str_arg(params, "id")?;
    let redacting = entry.clone();
    run_ledger_op(runtime, params, "the redaction", |ledger| async move { ledger.redact(&redacting).await })?;
    Ok(json!({"ok": true, "id": entry}))
}

// ── catalogs ─────────────────────────────────────────────────────────────

fn catalog_tools(runtime: &Arc<SilkRuntime>) -> Result<J, RpcError> {
    let mut groups: Vec<J> = Vec::new();
    if let Ok(sandbox) = silk_sandbox::Sandbox::open(&runtime.config.root) {
        let tools: Vec<J> = runtime
            .tools
            .native_tools(Arc::new(sandbox))
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name(),
                    "about": tool.description(),
                    "floor": floor_name(tool.floor()),
                    "risk": tool.risk().as_str(),
                    "enabled": true,
                })
            })
            .collect();
        if !tools.is_empty() {
            groups.push(json!({"name": "native", "tools": tools}));
        }
    }
    let loaded: Vec<J> = runtime
        .tools
        .loaded()
        .into_iter()
        .map(|name| {
            json!({
                "name": name,
                "about": "a pinned WASM component",
                "floor": "exec",
                "risk": "medium",
                "enabled": true,
            })
        })
        .collect();
    if !loaded.is_empty() {
        groups.push(json!({"name": "components", "tools": loaded}));
    }
    let owned = runtime.clone();
    let servers: Vec<J> =
        wait(runtime.handle(), "the MCP sessions", async move { owned.mcp.status(None).await })?
            .into_iter()
            .map(|server| {
                json!({
                    "name": server.server_id,
                    "tools": [],
                    "node": server.node_uid,
                    "state": server.state.label(),
                    "tools_count": server.tools,
                })
            })
            .collect();
    Ok(json!({"groups": groups, "servers": servers}))
}

/// A floor's short name.
pub fn floor_name(floor: silk_core::toolbox::Floor) -> &'static str {
    match floor {
        silk_core::toolbox::Floor::ReadOnly => "read",
        silk_core::toolbox::Floor::Mutating => "write",
        silk_core::toolbox::Floor::Process => "exec",
        silk_core::toolbox::Floor::External => "net",
        silk_core::toolbox::Floor::Load => "exec",
    }
}

fn catalog_hooks() -> J {
    let rows: Vec<J> = silk_core::hooks::HookEvent::ALL
        .into_iter()
        .map(|event| {
            let id = event.as_str();
            let about = if event.is_tool_level() {
                "fires for the tools a hook is bound to"
            } else {
                "fires for every run, whatever the hook is bound to"
            };
            json!({
                "id": id,
                "name": humanize(id),
                "about": about,
                "schema": {"type": "object", "properties": {}, "description": format!("{about} ({id})")},
            })
        })
        .collect();
    J::Array(rows)
}

fn humanize(id: &str) -> String {
    let mut out = String::with_capacity(id.len());
    let mut start = true;
    for ch in id.chars() {
        if ch == '_' {
            out.push(' ');
            start = false;
            continue;
        }
        if start {
            out.extend(ch.to_uppercase());
            start = false;
        } else {
            out.push(ch);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_listed_method_is_dispatched() {
        let source = include_str!("control.rs");
        let body = source.split_once("pub fn call(").unwrap().1.split_once("other => Err(").unwrap().0;
        for method in METHODS {
            assert!(body.contains(&format!("\"{method}\" =>")), "{method} is not dispatched");
            assert!(source.contains(&format!("//! | `silk.{method}`")), "{method} is not described");
        }
    }

    #[test]
    fn a_run_request_is_checked_before_anything_runs() {
        let error = RunRequest::parse(&json!({"action": "steer"})).unwrap_err();
        assert_eq!(error.code, RpcError::INVALID_PARAMS);
        assert_eq!(
            RunRequest::parse(&json!({"action": "set_mode", "item": "3", "mode": "steer"})).unwrap(),
            RunRequest::SetMode { item: 3, mode: Mode::Steer }
        );
        assert!(RunRequest::parse(&json!({"action": "nope"})).is_err());
    }

    #[test]
    fn hook_names_read_as_words() {
        assert_eq!(humanize("pre_tool_use"), "Pre tool use");
    }
}
