// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The plan over the session database's `plan_*` / `task_*` ops (Python
//! `ledger.TaskLedger`, D63–D66).
//!
//! The server keeps one plan per workspace (`plan_id: "default"`), its tasks
//! and its revision log. Every mutation names the revision it read as
//! `expected_revision`; a stale read or a claim held by someone else comes
//! back as data (`{"status":"conflict", …}`), which this crate turns into
//! the [`Commit`] wordings callers already know. Nothing is deleted (Doctrine
//! V): a dropped task is a status, a revision is a row.
//!
//! The public [`Plan`], [`Task`], [`Goal`], [`Deviation`] and [`Conflict`]
//! shapes are unchanged, and `load(as_of)` still reads the plan as it stood.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value as J};
use silk_okf::contract::{
    GoalReviseParams, PlanGetParams, PlanRevisionsParams, PlanStartParams, TaskAddParams, TaskClaimParams,
    TaskCompleteParams, TaskRescopeParams, TaskUpdateParams,
};
use silk_okf::ops::{PlanOutcome, SessionConflict, SessionPlan, SessionRevision, SessionTask};

use crate::error::{LedgerError, Result};
use crate::registry::{LedgerHandle, LedgerKind, LedgerRegistry};
use crate::time;

pub const EDGE_HAS_TASK: &str = "HASTASK";
pub const EDGE_HAS_REVISION: &str = "HASREVISION";
pub const EDGE_SUBTASK_OF: &str = "SUBTASKOF";
pub const EDGE_CLAIMED_BY: &str = "CLAIMEDBY";
pub const EDGE_DONE_BY: &str = "DONEBY";
pub const HEAD_ID: &str = "silk:plan:head";

/// Every task status.
pub const STATUSES: [&str; 5] = ["pending", "in_progress", "blocked", "done", "dropped"];
/// What `update_task` may set; `done` and `dropped` need a rationale.
pub const UPDATE_STATUSES: [&str; 3] = ["pending", "in_progress", "blocked"];

pub const DEV_RESCOPE: &str = "rescope_task";
pub const DEV_DROP: &str = "drop_task";
pub const DEV_GOAL: &str = "revise_goal";
pub const DEV_ACCEPT: &str = "change_acceptance";

pub const OP_START: &str = "plan_start";
pub const OP_ADD: &str = "task_add";
pub const OP_UPDATE: &str = "task_update";
pub const OP_COMPLETE: &str = "task_complete";
pub const OP_RESCOPE: &str = "task_rescope";
pub const OP_GOAL: &str = "goal_revise";
pub const OP_CLAIM: &str = "task_claim";

/// How many plan revisions `load`/`history` read in one call.
const REVISION_FETCH: i64 = 1_000_000;
/// How many times a mutation retries a stale revision before giving up.
const MAX_TRIES: usize = 256;

/// A task status's glyph, as the plan's markdown shows it.
pub fn status_glyph(status: &str) -> &'static str {
    match status {
        "pending" => ":white_large_square:",
        "in_progress" => ":hourglass_flowing_sand:",
        "blocked" => ":no_entry:",
        "done" => ":white_check_mark:",
        "dropped" => ":wastebasket:",
        _ => "",
    }
}

pub fn plan_cid(pid: &str) -> String {
    format!("plan:{pid}")
}

pub fn task_cid(pid: &str, tid: &str) -> String {
    format!("task:{pid}:{tid}")
}

pub fn revision_cid(pid: &str, n: i64) -> String {
    format!("rev:{pid}:{n}")
}

pub fn agent_cid(actor: &str) -> String {
    format!("agent:{actor}")
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Goal {
    pub text: String,
    pub original_text: String,
    pub acceptance: Vec<String>,
    pub revised: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Task {
    pub id: String,
    pub title: String,
    pub status: String,
    pub parent: Option<String>,
    pub order: i64,
    pub note: String,
    pub origin: String,
    pub added_by: String,
    pub claimed_by: Option<String>,
    pub done_by: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Deviation {
    pub at: String,
    pub actor: String,
    pub kind: String,
    pub target: String,
    pub from_val: J,
    pub to_val: J,
    pub rationale: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub plan_id: String,
    pub created_at: String,
    pub updated_at: String,
    pub revision: i64,
    pub goal: Goal,
    pub tasks: Vec<Task>,
    pub deviations: Vec<Deviation>,
}

impl Plan {
    pub fn task(&self, id: &str) -> Option<&Task> {
        self.tasks.iter().find(|t| t.id == id)
    }

    /// The next `tN`: one past the highest number in use.
    fn next_task_id(&self) -> String {
        let highest = self
            .tasks
            .iter()
            .filter_map(|t| {
                t.id.strip_prefix('t').filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
            })
            .filter_map(|n| n.parse::<i64>().ok())
            .max()
            .unwrap_or(0);
        format!("t{}", highest + 1)
    }
}

/// A genuine collision. Retrying the identical op will not help.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Conflict {
    pub current_revision: i64,
    pub reason: String,
    pub target: Option<String>,
}

/// What a mutation came to.
#[derive(Clone, Debug, PartialEq)]
pub enum Commit {
    /// Written; the plan as it now stands.
    Applied(Plan),
    /// Refused; nothing was written.
    Conflict(Conflict),
    /// There is no plan to change.
    NoPlan,
}

impl Commit {
    pub fn plan(&self) -> Option<&Plan> {
        match self {
            Commit::Applied(p) => Some(p),
            _ => None,
        }
    }

    pub fn conflict(&self) -> Option<&Conflict> {
        match self {
            Commit::Conflict(c) => Some(c),
            _ => None,
        }
    }
}

/// One task of `start`'s initial decomposition.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TaskSpec {
    pub title: String,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub note: String,
}

impl TaskSpec {
    pub fn new(title: impl Into<String>) -> Self {
        TaskSpec { title: title.into(), ..Default::default() }
    }
}

pub struct TaskLedger {
    ledger: LedgerHandle,
}

fn task_from_session(t: SessionTask) -> Task {
    Task {
        id: t.id,
        title: t.title,
        status: t.status,
        parent: t.parent,
        order: t.order,
        note: t.note.unwrap_or_default(),
        origin: t.origin,
        added_by: t.added_by.unwrap_or_default(),
        claimed_by: t.claimed_by,
        done_by: t.done_by,
        created_at: t.created_at,
        updated_at: t.updated_at,
    }
}

fn deviation_from_revision(rev: SessionRevision) -> Option<Deviation> {
    let dev = rev.deviation?;
    let obj = dev.as_object()?;
    if obj.is_empty() {
        return None;
    }
    let text = |key: &str| obj.get(key).and_then(J::as_str).unwrap_or_default().to_string();
    let target = if obj.contains_key("target") {
        text("target")
    } else if obj.contains_key("task_id") {
        text("task_id")
    } else {
        "goal".to_string()
    };
    let from_val = obj
        .get("from")
        .cloned()
        .unwrap_or_else(|| obj.get("from_status").map(|status| json!({"status": status})).unwrap_or(J::Null));
    let to_val = obj.get("to").cloned().unwrap_or(J::Null);
    Some(Deviation {
        at: rev.at,
        actor: rev.actor,
        kind: text("kind"),
        target,
        from_val,
        to_val,
        rationale: rev.rationale.unwrap_or_default(),
    })
}

fn plan_from_session(plan: SessionPlan, revisions: Vec<SessionRevision>, as_of: Option<&str>) -> Plan {
    let mut tasks: Vec<Task> = plan.tasks.into_iter().map(task_from_session).collect();
    tasks.sort_by(|a, b| (a.order, &a.id).cmp(&(b.order, &b.id)));
    let mut chronological = revisions;
    chronological.reverse();
    let deviations = chronological
        .into_iter()
        .filter(|rev| as_of.is_none_or(|ts| time::at_or_before(&rev.at, ts)))
        .filter_map(deviation_from_revision)
        .collect();
    Plan {
        plan_id: plan.plan_id,
        created_at: plan.created_at,
        updated_at: plan.updated_at,
        revision: plan.revision,
        goal: Goal {
            text: plan.goal.text,
            original_text: plan.goal.original_text,
            acceptance: plan.goal.acceptance,
            revised: plan.goal.revised,
        },
        tasks,
        deviations,
    }
}

impl TaskLedger {
    /// `root`'s plan in its session database (`<root>/.silk/session.okf`).
    pub async fn open(root: impl AsRef<Path>) -> Result<Self> {
        Self::open_at(LedgerRegistry::global(), LedgerKind::Tasks.path_in(root)).await
    }

    pub async fn open_at(registry: &LedgerRegistry, path: impl AsRef<Path>) -> Result<Self> {
        let ledger = registry.acquire(path, LedgerKind::Tasks).await?;
        Ok(TaskLedger { ledger })
    }

    pub fn handle(&self) -> &LedgerHandle {
        &self.ledger
    }

    pub fn path(&self) -> &Path {
        self.ledger.path()
    }

    fn error(&self, op: &str, source: silk_okf::Error) -> LedgerError {
        self.ledger.store().error(op, source)
    }

    async fn revision_log(&self, as_of: Option<&str>) -> Result<Vec<SessionRevision>> {
        let ops = self.ledger.store().ops();
        let mut rows = ops
            .plan_revisions(&PlanRevisionsParams {
                plan_id: None,
                limit: Some(REVISION_FETCH),
                ..Default::default()
            })
            .await
            .map_err(|e| self.error("plan_revisions", e))?;
        if let Some(ts) = as_of {
            rows.retain(|rev| time::at_or_before(&rev.at, ts));
        }
        Ok(rows)
    }

    /// The plan now, or as it stood at `as_of` (a canonical timestamp).
    pub async fn load(&self, as_of: Option<&str>) -> Result<Option<Plan>> {
        let ops = self.ledger.store().ops();
        let out = ops
            .plan_get(&PlanGetParams {
                plan_id: None,
                as_of: as_of.map(|ts| json!(ts)),
                ..Default::default()
            })
            .await
            .map_err(|e| self.error("plan_get", e))?;
        let Some(plan) = out.plan else {
            return Ok(None);
        };
        let revisions = self.revision_log(as_of).await?;
        Ok(Some(plan_from_session(plan, revisions, as_of)))
    }

    /// Recent revision-log entries, newest first.
    pub async fn history(&self, limit: Option<usize>) -> Result<Vec<J>> {
        let rows: Vec<J> = self
            .revision_log(None)
            .await?
            .into_iter()
            .map(|e| {
                json!({
                    "revision": e.revision,
                    "at": e.at,
                    "actor": e.actor,
                    "op": e.op,
                    "args": if e.args.is_null() { json!({}) } else { e.args },
                    "rationale": e.rationale,
                })
            })
            .collect();
        Ok(match limit {
            Some(n) if n > 0 => rows.into_iter().take(n).collect(),
            _ => rows,
        })
    }

    /// Create the plan and its initial decomposition.
    pub async fn start(
        &self,
        goal: &str,
        acceptance: &[String],
        tasks: &[TaskSpec],
        actor: &str,
        _now: Option<&str>,
    ) -> Result<Plan> {
        let ops = self.ledger.store().ops();
        let tasks_json: Vec<J> = tasks
            .iter()
            .enumerate()
            .map(|(index, spec)| {
                let tid = format!("t{}", index + 1);
                let title = spec.title.trim();
                let title = if title.is_empty() { tid } else { title.to_string() };
                json!({"title": title, "parent": spec.parent, "note": spec.note})
            })
            .collect();
        let out = ops
            .plan_start(&PlanStartParams {
                goal: goal.to_string(),
                actor: actor.to_string(),
                acceptance: Some(acceptance.to_vec()),
                tasks: if tasks_json.is_empty() { None } else { Some(tasks_json) },
                ..Default::default()
            })
            .await
            .map_err(|e| self.error("plan_start", e))?;
        match out.status.as_str() {
            "applied" => self
                .load(None)
                .await?
                .ok_or_else(|| LedgerError::Invalid("the plan just written did not read back".into())),
            "conflict" => {
                let reason = out.conflict.map(|c| c.reason).unwrap_or_default();
                if reason == "plan_exists" {
                    Err(LedgerError::Invalid(
                        "A plan already exists; use task_add / task_update / … instead of plan_start.".into(),
                    ))
                } else {
                    Err(LedgerError::Invalid(format!("plan_start refused: {reason}")))
                }
            }
            other => Err(LedgerError::Invalid(format!("plan_start returned unexpected status '{other}'"))),
        }
    }

    fn conflict_wording(&self, op: &str, plan: &Plan, conflict: SessionConflict) -> Conflict {
        let target_value = conflict.target.as_ref();
        let target_id = target_value.and_then(|target| {
            target
                .get("task_id")
                .and_then(J::as_str)
                .or_else(|| target.get("plan_id").and_then(J::as_str))
                .map(str::to_string)
        });
        let reason = match conflict.reason.as_str() {
            "claimed" => {
                let by = target_value
                    .and_then(|target| target.get("claimed_by").and_then(J::as_str))
                    .unwrap_or("another");
                let id = target_id.clone().unwrap_or_default();
                format!("task '{id}' is claimed by {by}")
            }
            "task_closed" => {
                let id = target_id.clone().unwrap_or_default();
                let status = target_value.and_then(|target| target.get("status").and_then(J::as_str));
                let task = plan.task(&id);
                match status {
                    Some("done") => {
                        let by = task
                            .and_then(|task| task.done_by.as_deref())
                            .filter(|by| !by.is_empty())
                            .unwrap_or("unknown");
                        format!("task '{id}' is already done (by {by})")
                    }
                    Some("dropped") if op == OP_COMPLETE => {
                        format!("task '{id}' was dropped; cannot complete")
                    }
                    Some("dropped") => format!("task '{id}' is already dropped"),
                    _ => format!("task '{id}' is closed"),
                }
            }
            "plan_exists" => {
                "A plan already exists; use task_add / task_update / … instead of plan_start.".to_string()
            }
            other => other.to_string(),
        };
        Conflict {
            current_revision: conflict.current_revision,
            reason,
            target: target_id.or_else(|| (op == OP_GOAL).then(|| "goal".to_string())),
        }
    }

    /// Fold one server outcome into a [`Commit`]; `Ok(None)` asks the caller
    /// to re-read and retry because the revision moved under it.
    async fn finish_outcome(&self, op: &str, plan: &Plan, out: PlanOutcome) -> Result<Option<Commit>> {
        match out.status.as_str() {
            "applied" => {
                let plan = self.load(None).await?.ok_or_else(|| {
                    LedgerError::Invalid("the plan vanished after an applied mutation".into())
                })?;
                Ok(Some(Commit::Applied(plan)))
            }
            "no_plan" => Ok(Some(Commit::NoPlan)),
            "conflict" => {
                let conflict = out.conflict.unwrap_or_default();
                if conflict.reason == "stale_revision" {
                    return Ok(None);
                }
                Ok(Some(Commit::Conflict(self.conflict_wording(op, plan, conflict))))
            }
            other => Err(LedgerError::Invalid(format!("{op} returned an unexpected plan status '{other}'"))),
        }
    }

    pub async fn add_task(
        &self,
        title: &str,
        parent: Option<&str>,
        note: &str,
        actor: &str,
        _now: Option<&str>,
        rationale: &str,
    ) -> Result<Commit> {
        let ops = self.ledger.store().ops();
        for _ in 0..MAX_TRIES {
            let Some(plan) = self.load(None).await? else {
                return Ok(Commit::NoPlan);
            };
            if let Some(p) = parent {
                if plan.task(p).is_none() {
                    return Ok(Commit::Conflict(Conflict {
                        current_revision: plan.revision,
                        reason: format!("parent task '{p}' does not exist"),
                        target: Some(p.to_string()),
                    }));
                }
            }
            let tid = plan.next_task_id();
            let trimmed = title.trim();
            let send_title = if trimmed.is_empty() { tid.as_str() } else { trimmed };
            let out = ops
                .task_add(&TaskAddParams {
                    title: send_title.to_string(),
                    actor: actor.to_string(),
                    parent: parent.map(str::to_string),
                    note: Some(note.to_string()),
                    rationale: Some(rationale.to_string()),
                    expected_revision: Some(plan.revision),
                    ..Default::default()
                })
                .await
                .map_err(|e| self.error("task_add", e))?;
            if let Some(commit) = self.finish_outcome(OP_ADD, &plan, out).await? {
                return Ok(commit);
            }
        }
        Err(LedgerError::Invalid("the plan kept changing; try again".into()))
    }

    pub async fn update_task(
        &self,
        task_id: &str,
        status: Option<&str>,
        title: Option<&str>,
        note: Option<&str>,
        actor: &str,
        _now: Option<&str>,
    ) -> Result<Commit> {
        let ops = self.ledger.store().ops();
        for _ in 0..MAX_TRIES {
            let Some(plan) = self.load(None).await? else {
                return Ok(Commit::NoPlan);
            };
            let Some(task) = plan.task(task_id) else {
                return Ok(Commit::Conflict(Conflict {
                    current_revision: plan.revision,
                    reason: format!("task '{task_id}' does not exist"),
                    target: Some(task_id.to_string()),
                }));
            };
            if let Some(st) = status.filter(|st| !UPDATE_STATUSES.contains(st)) {
                let reason = match st {
                    "done" => "use task_complete to mark a task done (it requires a rationale)".to_string(),
                    "dropped" => "use task_rescope to drop a task (it requires a rationale)".to_string(),
                    _ => format!("invalid status '{st}'"),
                };
                return Ok(Commit::Conflict(Conflict {
                    current_revision: plan.revision,
                    reason,
                    target: Some(task_id.to_string()),
                }));
            }
            if status.is_none() && title.is_none() && note.is_none() {
                return Ok(Commit::Conflict(Conflict {
                    current_revision: plan.revision,
                    reason: "nothing to update".into(),
                    target: Some(task_id.to_string()),
                }));
            }
            if task.status == "done" {
                let by = task.done_by.as_deref().filter(|by| !by.is_empty()).unwrap_or("unknown");
                return Ok(Commit::Conflict(Conflict {
                    current_revision: plan.revision,
                    reason: format!("task '{task_id}' is already done (by {by})"),
                    target: Some(task_id.to_string()),
                }));
            }
            if task.status == "dropped" {
                return Ok(Commit::Conflict(Conflict {
                    current_revision: plan.revision,
                    reason: format!("task '{task_id}' is already dropped"),
                    target: Some(task_id.to_string()),
                }));
            }
            let out = ops
                .task_update(&TaskUpdateParams {
                    task_id: task_id.to_string(),
                    actor: actor.to_string(),
                    status: status.map(str::to_string),
                    title: title.map(str::to_string),
                    note: note.map(str::to_string),
                    expected_revision: Some(plan.revision),
                    ..Default::default()
                })
                .await
                .map_err(|e| self.error("task_update", e))?;
            if let Some(commit) = self.finish_outcome(OP_UPDATE, &plan, out).await? {
                return Ok(commit);
            }
        }
        Err(LedgerError::Invalid("the plan kept changing; try again".into()))
    }

    pub async fn complete_task(
        &self,
        task_id: &str,
        actor: &str,
        _now: Option<&str>,
        rationale: &str,
    ) -> Result<Commit> {
        let ops = self.ledger.store().ops();
        for _ in 0..MAX_TRIES {
            let Some(plan) = self.load(None).await? else {
                return Ok(Commit::NoPlan);
            };
            let Some(task) = plan.task(task_id) else {
                return Ok(Commit::Conflict(Conflict {
                    current_revision: plan.revision,
                    reason: format!("task '{task_id}' does not exist"),
                    target: Some(task_id.to_string()),
                }));
            };
            if task.status == "done" {
                let by = task.done_by.as_deref().filter(|by| !by.is_empty()).unwrap_or("unknown");
                return Ok(Commit::Conflict(Conflict {
                    current_revision: plan.revision,
                    reason: format!("task '{task_id}' is already done (by {by})"),
                    target: Some(task_id.to_string()),
                }));
            }
            if task.status == "dropped" {
                return Ok(Commit::Conflict(Conflict {
                    current_revision: plan.revision,
                    reason: format!("task '{task_id}' was dropped; cannot complete"),
                    target: Some(task_id.to_string()),
                }));
            }
            let out = ops
                .task_complete(&TaskCompleteParams {
                    task_id: task_id.to_string(),
                    actor: actor.to_string(),
                    rationale: rationale.to_string(),
                    expected_revision: Some(plan.revision),
                    ..Default::default()
                })
                .await
                .map_err(|e| self.error("task_complete", e))?;
            if let Some(commit) = self.finish_outcome(OP_COMPLETE, &plan, out).await? {
                return Ok(commit);
            }
        }
        Err(LedgerError::Invalid("the plan kept changing; try again".into()))
    }

    pub async fn rescope_task(
        &self,
        task_id: &str,
        new_title: Option<&str>,
        new_status: &str,
        actor: &str,
        _now: Option<&str>,
        rationale: &str,
    ) -> Result<Commit> {
        let ops = self.ledger.store().ops();
        for _ in 0..MAX_TRIES {
            let Some(plan) = self.load(None).await? else {
                return Ok(Commit::NoPlan);
            };
            let Some(task) = plan.task(task_id) else {
                return Ok(Commit::Conflict(Conflict {
                    current_revision: plan.revision,
                    reason: format!("task '{task_id}' does not exist"),
                    target: Some(task_id.to_string()),
                }));
            };
            if !STATUSES.contains(&new_status) {
                return Ok(Commit::Conflict(Conflict {
                    current_revision: plan.revision,
                    reason: format!("invalid status '{new_status}'"),
                    target: Some(task_id.to_string()),
                }));
            }
            if task.status == "dropped" && new_status == "dropped" {
                return Ok(Commit::Conflict(Conflict {
                    current_revision: plan.revision,
                    reason: format!("task '{task_id}' is already dropped"),
                    target: Some(task_id.to_string()),
                }));
            }
            let out = if new_status == "dropped" {
                ops.task_rescope(&TaskRescopeParams {
                    task_id: task_id.to_string(),
                    actor: actor.to_string(),
                    rationale: rationale.to_string(),
                    drop: Some(true),
                    expected_revision: Some(plan.revision),
                    ..Default::default()
                })
                .await
                .map_err(|e| self.error("task_rescope", e))?
            } else if new_status == "done" {
                ops.task_complete(&TaskCompleteParams {
                    task_id: task_id.to_string(),
                    actor: actor.to_string(),
                    rationale: rationale.to_string(),
                    expected_revision: Some(plan.revision),
                    ..Default::default()
                })
                .await
                .map_err(|e| self.error("task_complete", e))?
            } else {
                ops.task_update(&TaskUpdateParams {
                    task_id: task_id.to_string(),
                    actor: actor.to_string(),
                    status: Some(new_status.to_string()),
                    title: new_title.map(str::to_string),
                    rationale: Some(rationale.to_string()),
                    expected_revision: Some(plan.revision),
                    ..Default::default()
                })
                .await
                .map_err(|e| self.error("task_update", e))?
            };
            if let Some(commit) = self.finish_outcome(OP_RESCOPE, &plan, out).await? {
                return Ok(commit);
            }
        }
        Err(LedgerError::Invalid("the plan kept changing; try again".into()))
    }

    pub async fn revise_goal(
        &self,
        new_text: Option<&str>,
        acceptance_add: Option<&[String]>,
        acceptance_remove: Option<&[String]>,
        actor: &str,
        _now: Option<&str>,
        rationale: &str,
    ) -> Result<Commit> {
        let ops = self.ledger.store().ops();
        for _ in 0..MAX_TRIES {
            let Some(plan) = self.load(None).await? else {
                return Ok(Commit::NoPlan);
            };
            let before_acc = plan.goal.acceptance.clone();
            let mut acceptance = before_acc.clone();
            let text = new_text.unwrap_or(&plan.goal.text).to_string();
            for crit in acceptance_remove.unwrap_or(&[]) {
                if let Some(i) = acceptance.iter().position(|c| c == crit) {
                    acceptance.remove(i);
                }
            }
            for crit in acceptance_add.unwrap_or(&[]) {
                if !acceptance.contains(crit) {
                    acceptance.push(crit.clone());
                }
            }
            if text == plan.goal.text && acceptance == before_acc {
                return Ok(Commit::Conflict(Conflict {
                    current_revision: plan.revision,
                    reason: "goal_revise changed nothing".into(),
                    target: Some("goal".into()),
                }));
            }
            let text_changed = text != plan.goal.text;
            let acceptance_changed = acceptance != before_acc;
            let out = ops
                .goal_revise(&GoalReviseParams {
                    actor: actor.to_string(),
                    rationale: rationale.to_string(),
                    text: text_changed.then(|| text.clone()),
                    acceptance: acceptance_changed.then(|| acceptance.clone()),
                    expected_revision: Some(plan.revision),
                    ..Default::default()
                })
                .await
                .map_err(|e| self.error("goal_revise", e))?;
            if let Some(commit) = self.finish_outcome(OP_GOAL, &plan, out).await? {
                return Ok(commit);
            }
        }
        Err(LedgerError::Invalid("the plan kept changing; try again".into()))
    }

    /// Claim a task: a concurrent claim has exactly one winner.
    pub async fn claim_task(&self, task_id: &str, actor: &str, _now: Option<&str>) -> Result<Commit> {
        let ops = self.ledger.store().ops();
        for _ in 0..MAX_TRIES {
            let Some(plan) = self.load(None).await? else {
                return Ok(Commit::NoPlan);
            };
            let Some(task) = plan.task(task_id) else {
                return Ok(Commit::Conflict(Conflict {
                    current_revision: plan.revision,
                    reason: format!("task '{task_id}' does not exist"),
                    target: Some(task_id.to_string()),
                }));
            };
            if let Some(holder) = task.claimed_by.as_deref().filter(|h| !h.is_empty() && *h != actor) {
                return Ok(Commit::Conflict(Conflict {
                    current_revision: plan.revision,
                    reason: format!("task '{task_id}' is claimed by {holder}"),
                    target: Some(task_id.to_string()),
                }));
            }
            let out = ops
                .task_claim(&TaskClaimParams {
                    task_id: task_id.to_string(),
                    actor: actor.to_string(),
                    expected_revision: Some(plan.revision),
                    ..Default::default()
                })
                .await
                .map_err(|e| self.error("task_claim", e))?;
            if let Some(commit) = self.finish_outcome(OP_CLAIM, &plan, out).await? {
                return Ok(commit);
            }
        }
        Err(LedgerError::Invalid("the plan kept changing; try again".into()))
    }
}
