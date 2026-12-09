// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The plan as a ledger (Python `ledger.TaskLedger`, D63–D66).
//!
//! The on-disk model is Python's, concept for concept, so a plan either side
//! wrote opens on the other:
//!
//! | concept | id | payload |
//! |---|---|---|
//! | head | `silk:plan:head` | `{plan_id}` |
//! | plan | `plan:<pid>` | `{plan_id, created_at, updated_at, revision, goal}` |
//! | task | `task:<pid>:<tid>` | `{id, status, parent, order, note, origin, …}`; the title is the concept's |
//! | revision | `rev:<pid>:<n>` | `{revision, at, actor, op, args, rationale, deviation}` |
//! | agent | `agent:<actor>` | `{actor}` |
//!
//! Edges: `HASTASK`, `HASREVISION`, `SUBTASKOF`, `CLAIMEDBY`, `DONEBY`.
//!
//! Every mutation is read-check-assert under the file's decision lock, so
//! a contested claim has exactly one winner; the loser gets a
//! [`Conflict`] and nothing is written. Nothing is ever deleted (Doctrine
//! V): a dropped task is a superseded status.

use std::path::Path;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value as J};
use sha2::{Digest, Sha256};

use crate::error::{LedgerError, Result};
use crate::registry::{LedgerHandle, LedgerKind, LedgerRegistry};
use crate::store::{self, Payload};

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

/// A task status's glyph, as the plan's markdown shows it: an emoji shortcode a
/// markdown renderer expands.
///
/// One table, next to [`STATUSES`], because Python had three — `_STATUS_GLYPH`
/// in the plan store, `_LANE_GLYPH` in the Task Hub and the plan tool's own —
/// and a status that gained a glyph in one of them read differently in the
/// other two. `""` is a status this ledger does not know, which is what a
/// hand-edited plan file can carry.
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

impl Task {
    /// The payload Python's `_task_body` writes (the title is the concept's).
    fn body(&self) -> Payload {
        let J::Object(m) = json!({
            "id": self.id, "status": self.status, "parent": self.parent,
            "order": self.order, "note": self.note, "origin": self.origin,
            "added_by": self.added_by, "claimed_by": self.claimed_by,
            "done_by": self.done_by, "created_at": self.created_at,
            "updated_at": self.updated_at,
        }) else {
            unreachable!()
        };
        m
    }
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

impl Conflict {
    fn new(reason: impl Into<String>, target: impl Into<String>) -> Self {
        Conflict { current_revision: 0, reason: reason.into(), target: Some(target.into()) }
    }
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

/// A decided mutation: the writes, and what the revision log says of it.
struct Work {
    op: J,
    goal: Option<J>,
    deviation: Option<J>,
    writes: Vec<Write>,
}

enum Write {
    Put { id: String, title: String, body: Payload },
    Assert { source: String, target: String, kind: &'static str },
    Link { source: String, target: String, kind: &'static str },
    Agent(String),
}

pub struct TaskLedger {
    ledger: LedgerHandle,
    pid: Mutex<Option<String>>,
}

impl TaskLedger {
    /// `root`'s task ledger (`<root>/ledger.macrame`) in the process registry.
    pub async fn open(root: impl AsRef<Path>) -> Result<Self> {
        Self::open_at(LedgerRegistry::global(), LedgerKind::Tasks.path_in(root)).await
    }

    pub async fn open_at(registry: &LedgerRegistry, path: impl AsRef<Path>) -> Result<Self> {
        let ledger = registry.acquire(path, LedgerKind::Tasks).await?;
        Ok(TaskLedger { ledger, pid: Mutex::new(None) })
    }

    pub fn handle(&self) -> &LedgerHandle {
        &self.ledger
    }

    pub fn path(&self) -> &Path {
        self.ledger.path()
    }

    fn cached_pid(&self) -> Option<String> {
        self.pid.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn set_pid(&self, pid: Option<String>) {
        *self.pid.lock().unwrap_or_else(|e| e.into_inner()) = pid;
    }

    /// The plan id the head points at.
    async fn head(&self) -> Result<Option<String>> {
        if let Some(pid) = self.cached_pid() {
            return Ok(Some(pid));
        }
        let Some(node) = store::concept(self.ledger.db(), HEAD_ID, None).await? else {
            return Ok(None);
        };
        let pid = store::payload(&node)
            .get("plan_id")
            .and_then(J::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        self.set_pid(pid.clone());
        Ok(pid)
    }

    /// The plan now, or as it stood at `as_of` (a canonical timestamp).
    pub async fn load(&self, as_of: Option<&str>) -> Result<Option<Plan>> {
        let db = self.ledger.db();
        let Some(pid) = self.head().await? else {
            return Ok(None);
        };
        let Some(plan_node) = store::concept(db, &plan_cid(&pid), as_of).await? else {
            return Ok(None);
        };
        let head = store::payload(&plan_node);
        let goal = head.get("goal").and_then(J::as_object).cloned().unwrap_or_default();

        let mut tasks = Vec::new();
        for node in store::related(db, &plan_cid(&pid), EDGE_HAS_TASK, as_of).await? {
            let b = store::payload(&node);
            if b.is_empty() {
                continue;
            }
            tasks.push(Task {
                id: s(&b, "id", ""),
                title: node.title.clone(),
                status: s(&b, "status", "pending"),
                parent: opt(&b, "parent"),
                order: b.get("order").and_then(J::as_i64).unwrap_or(0),
                note: s(&b, "note", ""),
                origin: s(&b, "origin", "added"),
                added_by: s(&b, "added_by", "agent"),
                claimed_by: opt(&b, "claimed_by"),
                done_by: opt(&b, "done_by"),
                created_at: s(&b, "created_at", ""),
                updated_at: s(&b, "updated_at", ""),
            });
        }
        tasks.sort_by(|a, b| (a.order, &a.id).cmp(&(b.order, &b.id)));

        let mut deviations = Vec::new();
        for entry in self.revisions(&pid, as_of).await? {
            let Some(dev) = entry.get("deviation").and_then(J::as_object).filter(|d| !d.is_empty()) else {
                continue;
            };
            deviations.push(Deviation {
                at: s(&entry, "at", ""),
                actor: s(&entry, "actor", ""),
                kind: s(dev, "kind", ""),
                target: s(dev, "target", ""),
                from_val: dev.get("from").cloned().unwrap_or(J::Null),
                to_val: dev.get("to").cloned().unwrap_or(J::Null),
                rationale: s(&entry, "rationale", ""),
            });
        }

        Ok(Some(Plan {
            plan_id: pid,
            created_at: s(&head, "created_at", ""),
            updated_at: s(&head, "updated_at", ""),
            revision: head.get("revision").and_then(J::as_i64).unwrap_or(0),
            goal: Goal {
                text: s(&goal, "text", ""),
                original_text: s(&goal, "original_text", ""),
                acceptance: goal
                    .get("acceptance")
                    .and_then(J::as_array)
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                    .unwrap_or_default(),
                revised: goal.get("revised").and_then(J::as_bool).unwrap_or(false),
            },
            tasks,
            deviations,
        }))
    }

    /// The revision log, oldest first.
    async fn revisions(&self, pid: &str, as_of: Option<&str>) -> Result<Vec<Payload>> {
        let mut entries: Vec<Payload> =
            store::related(self.ledger.db(), &plan_cid(pid), EDGE_HAS_REVISION, as_of)
                .await?
                .iter()
                .map(store::payload)
                .filter(|b| !b.is_empty())
                .collect();
        entries.sort_by_key(|e| e.get("revision").and_then(J::as_i64).unwrap_or(0));
        Ok(entries)
    }

    /// Recent revision-log entries, newest first.
    pub async fn history(&self, limit: Option<usize>) -> Result<Vec<J>> {
        let Some(pid) = self.head().await? else {
            return Ok(Vec::new());
        };
        let rows: Vec<J> = self
            .revisions(&pid, None)
            .await?
            .into_iter()
            .rev()
            .map(|e| {
                json!({
                    "revision": e.get("revision").cloned().unwrap_or(json!(0)),
                    "at": e.get("at").cloned().unwrap_or(json!("")),
                    "actor": e.get("actor").cloned().unwrap_or(json!("")),
                    "op": e.get("op").cloned().unwrap_or(json!("")),
                    "args": e.get("args").filter(|a| !a.is_null()).cloned().unwrap_or(json!({})),
                    "rationale": e.get("rationale").cloned().unwrap_or(J::Null),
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
        now: Option<&str>,
    ) -> Result<Plan> {
        let now = now.map_or_else(store::now_iso, str::to_string);
        let _decision = self.ledger.decide().await;
        if self.load(None).await?.is_some() {
            return Err(LedgerError::Invalid(
                "A plan already exists; use task_add / task_update / … instead of plan_start.".into(),
            ));
        }
        let db = self.ledger.db();
        let pid = new_pid(self.ledger.path());

        store::put(
            db,
            &plan_cid(&pid),
            goal,
            &json!({
                "plan_id": pid, "created_at": now, "updated_at": now,
                "revision": tasks.len(),
                "goal": {"text": goal, "original_text": goal,
                         "acceptance": acceptance, "revised": false},
            }),
        )
        .await?;
        let mut edges = Vec::new();
        for (index, spec) in tasks.iter().enumerate() {
            let tid = format!("t{}", index + 1);
            let title = spec.title.trim();
            let title = if title.is_empty() { tid.as_str() } else { title };
            store::put(
                db,
                &task_cid(&pid, &tid),
                title,
                &json!({
                    "id": tid, "status": "pending", "parent": spec.parent,
                    "order": index, "note": spec.note,
                    "origin": "initial", "added_by": actor, "claimed_by": null,
                    "done_by": null, "created_at": now, "updated_at": now,
                }),
            )
            .await?;
            let at = store::now(db);
            edges.push(store::edge(&plan_cid(&pid), &task_cid(&pid, &tid), EDGE_HAS_TASK, &at));
            if let Some(parent) = spec.parent.as_deref().filter(|p| !p.is_empty()) {
                edges.push(store::edge(&task_cid(&pid, &tid), &task_cid(&pid, parent), EDGE_SUBTASK_OF, &at));
            }
        }
        if !edges.is_empty() {
            db.write_bulk_atomic(edges).await?;
        }
        self.set_pid(Some(pid.clone()));
        self.record(
            &pid,
            actor,
            &now,
            OP_START,
            json!({"goal": goal, "acceptance": acceptance, "tasks": tasks.len()}),
            None,
            None,
        )
        .await?;
        store::put(db, HEAD_ID, "current plan", &json!({"plan_id": pid})).await?;
        self.load(None)
            .await?
            .ok_or_else(|| LedgerError::Invalid("the plan just written did not read back".into()))
    }

    /// Append one revision-log entry, numbered by its place in the log.
    #[allow(clippy::too_many_arguments)]
    async fn record(
        &self,
        pid: &str,
        actor: &str,
        now: &str,
        op: &str,
        args: J,
        rationale: Option<&str>,
        deviation: Option<J>,
    ) -> Result<()> {
        let db = self.ledger.db();
        let n = self.revisions(pid, None).await?.len() as i64 + 1;
        let rid = revision_cid(pid, n);
        store::put(
            db,
            &rid,
            op,
            &json!({
                "revision": n, "at": now, "actor": actor, "op": op,
                "args": args, "rationale": rationale, "deviation": deviation,
            }),
        )
        .await?;
        db.assert_edge(store::edge(&plan_cid(pid), &rid, EDGE_HAS_REVISION, &store::now(db))).await?;
        Ok(())
    }

    /// Read-check-assert under the decision lock (D64).
    async fn commit(
        &self,
        actor: &str,
        now: &str,
        op: &str,
        rationale: Option<&str>,
        decide: impl FnOnce(&Plan) -> std::result::Result<Work, Conflict>,
    ) -> Result<Commit> {
        let _decision = self.ledger.decide().await;
        let Some(plan) = self.load(None).await? else {
            return Ok(Commit::NoPlan);
        };
        let work = match decide(&plan) {
            Ok(w) => w,
            Err(mut c) => {
                c.current_revision = plan.revision;
                return Ok(Commit::Conflict(c));
            }
        };
        let db = self.ledger.db();
        for w in work.writes {
            match w {
                Write::Put { id, title, body } => {
                    store::put(db, &id, &title, &J::Object(body)).await?;
                }
                Write::Assert { source, target, kind } => {
                    db.assert_edge(store::edge(&source, &target, kind, &store::now(db))).await?;
                }
                Write::Link { source, target, kind } => store::link(db, &source, &target, kind).await?,
                Write::Agent(actor) => ensure_agent(db, &actor).await?,
            }
        }
        let pc = plan_cid(&plan.plan_id);
        let mut head = match store::concept(db, &pc, None).await? {
            Some(n) => store::payload(&n),
            None => Map::new(),
        };
        head.insert("revision".into(), json!(plan.revision + 1));
        head.insert("updated_at".into(), json!(now));
        if let Some(goal) = work.goal {
            head.insert("goal".into(), goal);
        }
        let title =
            head.get("goal").and_then(|g| g.get("text")).and_then(J::as_str).unwrap_or("").to_string();
        store::put(db, &pc, &title, &J::Object(head)).await?;
        self.record(&plan.plan_id, actor, now, op, work.op, rationale, work.deviation).await?;
        Ok(match self.load(None).await? {
            Some(p) => Commit::Applied(p),
            None => Commit::NoPlan,
        })
    }

    pub async fn add_task(
        &self,
        title: &str,
        parent: Option<&str>,
        note: &str,
        actor: &str,
        now: Option<&str>,
        rationale: &str,
    ) -> Result<Commit> {
        let now = now.map_or_else(store::now_iso, str::to_string);
        let stamp = now.clone();
        self.commit(actor, &now, OP_ADD, Some(rationale), |plan| {
            if let Some(p) = parent {
                if plan.task(p).is_none() {
                    return Err(Conflict::new(format!("parent task '{p}' does not exist"), p));
                }
            }
            let tid = plan.next_task_id();
            let order = plan.tasks.iter().map(|t| t.order).max().unwrap_or(-1) + 1;
            let pid = &plan.plan_id;
            let trimmed = title.trim();
            let J::Object(body) = json!({
                "id": tid, "status": "pending", "parent": parent,
                "order": order, "note": note, "origin": "added",
                "added_by": actor, "claimed_by": null, "done_by": null,
                "created_at": stamp, "updated_at": stamp,
            }) else {
                unreachable!()
            };
            let mut writes = vec![
                Write::Put {
                    id: task_cid(pid, &tid),
                    title: if trimmed.is_empty() { tid.clone() } else { trimmed.to_string() },
                    body,
                },
                Write::Assert { source: plan_cid(pid), target: task_cid(pid, &tid), kind: EDGE_HAS_TASK },
            ];
            if let Some(p) = parent.filter(|p| !p.is_empty()) {
                writes.push(Write::Assert {
                    source: task_cid(pid, &tid),
                    target: task_cid(pid, p),
                    kind: EDGE_SUBTASK_OF,
                });
            }
            Ok(Work {
                op: json!({"id": tid, "title": title, "parent": parent}),
                goal: None,
                deviation: None,
                writes,
            })
        })
        .await
    }

    pub async fn update_task(
        &self,
        task_id: &str,
        status: Option<&str>,
        title: Option<&str>,
        note: Option<&str>,
        actor: &str,
        now: Option<&str>,
    ) -> Result<Commit> {
        let now = now.map_or_else(store::now_iso, str::to_string);
        let stamp = now.clone();
        self.commit(actor, &now, OP_UPDATE, None, |plan| {
            let Some(task) = plan.task(task_id) else {
                return Err(Conflict::new(format!("task '{task_id}' does not exist"), task_id));
            };
            if let Some(st) = status.filter(|st| !UPDATE_STATUSES.contains(st)) {
                let reason = match st {
                    "done" => "use task_complete to mark a task done (it requires a rationale)".to_string(),
                    "dropped" => "use task_rescope to drop a task (it requires a rationale)".to_string(),
                    _ => format!("invalid status '{st}'"),
                };
                return Err(Conflict::new(reason, task_id));
            }
            if status.is_none() && title.is_none() && note.is_none() {
                return Err(Conflict::new("nothing to update", task_id));
            }
            let mut body = task.body();
            if let Some(st) = status {
                body.insert("status".into(), json!(st));
            }
            if let Some(n) = note {
                body.insert("note".into(), json!(n));
            }
            body.insert("updated_at".into(), json!(stamp));
            Ok(Work {
                op: json!({"id": task_id, "status": status, "title": title, "note": note}),
                goal: None,
                deviation: None,
                writes: vec![Write::Put {
                    id: task_cid(&plan.plan_id, task_id),
                    title: title.unwrap_or(&task.title).to_string(),
                    body,
                }],
            })
        })
        .await
    }

    pub async fn complete_task(
        &self,
        task_id: &str,
        actor: &str,
        now: Option<&str>,
        rationale: &str,
    ) -> Result<Commit> {
        let now = now.map_or_else(store::now_iso, str::to_string);
        let stamp = now.clone();
        self.commit(actor, &now, OP_COMPLETE, Some(rationale), |plan| {
            let Some(task) = plan.task(task_id) else {
                return Err(Conflict::new(format!("task '{task_id}' does not exist"), task_id));
            };
            if task.status == "done" {
                let by = task.done_by.as_deref().filter(|s| !s.is_empty()).unwrap_or("unknown");
                return Err(Conflict::new(format!("task '{task_id}' is already done (by {by})"), task_id));
            }
            if task.status == "dropped" {
                return Err(Conflict::new(format!("task '{task_id}' was dropped; cannot complete"), task_id));
            }
            let mut body = task.body();
            body.insert("status".into(), json!("done"));
            body.insert("done_by".into(), json!(actor));
            body.insert("updated_at".into(), json!(stamp));
            let tc = task_cid(&plan.plan_id, task_id);
            Ok(Work {
                op: json!({"id": task_id}),
                goal: None,
                deviation: None,
                writes: vec![
                    Write::Put { id: tc.clone(), title: task.title.clone(), body },
                    Write::Agent(actor.to_string()),
                    Write::Link { source: tc, target: agent_cid(actor), kind: EDGE_DONE_BY },
                ],
            })
        })
        .await
    }

    pub async fn rescope_task(
        &self,
        task_id: &str,
        new_title: Option<&str>,
        new_status: &str,
        actor: &str,
        now: Option<&str>,
        rationale: &str,
    ) -> Result<Commit> {
        let now = now.map_or_else(store::now_iso, str::to_string);
        let stamp = now.clone();
        self.commit(actor, &now, OP_RESCOPE, Some(rationale), |plan| {
            let Some(task) = plan.task(task_id) else {
                return Err(Conflict::new(format!("task '{task_id}' does not exist"), task_id));
            };
            if !STATUSES.contains(&new_status) {
                return Err(Conflict::new(format!("invalid status '{new_status}'"), task_id));
            }
            if task.status == "dropped" && new_status == "dropped" {
                return Err(Conflict::new(format!("task '{task_id}' is already dropped"), task_id));
            }
            let before = json!({"title": task.title, "status": task.status});
            let mut body = task.body();
            body.insert("status".into(), json!(new_status));
            body.insert("updated_at".into(), json!(stamp));
            let title = new_title.unwrap_or(&task.title).to_string();
            Ok(Work {
                op: json!({"id": task_id, "new_status": new_status, "new_title": new_title}),
                goal: None,
                deviation: Some(json!({
                    "kind": if new_status == "dropped" { DEV_DROP } else { DEV_RESCOPE },
                    "target": task_id, "from": before,
                    "to": {"title": title, "status": new_status},
                })),
                writes: vec![Write::Put { id: task_cid(&plan.plan_id, task_id), title, body }],
            })
        })
        .await
    }

    pub async fn revise_goal(
        &self,
        new_text: Option<&str>,
        acceptance_add: Option<&[String]>,
        acceptance_remove: Option<&[String]>,
        actor: &str,
        now: Option<&str>,
        rationale: &str,
    ) -> Result<Commit> {
        let now = now.map_or_else(store::now_iso, str::to_string);
        self.commit(actor, &now, OP_GOAL, Some(rationale), |plan| {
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
                return Err(Conflict::new("goal_revise changed nothing", "goal"));
            }
            Ok(Work {
                op: json!({"new_text": new_text, "acceptance_add": acceptance_add,
                           "acceptance_remove": acceptance_remove}),
                goal: Some(json!({
                    "text": text, "original_text": plan.goal.original_text,
                    "acceptance": acceptance,
                    "revised": plan.goal.revised || text != plan.goal.original_text,
                })),
                deviation: Some(json!({
                    "kind": if text != plan.goal.text { DEV_GOAL } else { DEV_ACCEPT },
                    "target": "goal",
                    "from": {"text": plan.goal.text, "acceptance": before_acc},
                    "to": {"text": text, "acceptance": acceptance},
                })),
                writes: Vec::new(),
            })
        })
        .await
    }

    /// Claim a task: the compound decision the lock exists for (D64).
    pub async fn claim_task(&self, task_id: &str, actor: &str, now: Option<&str>) -> Result<Commit> {
        let now = now.map_or_else(store::now_iso, str::to_string);
        let stamp = now.clone();
        self.commit(actor, &now, OP_CLAIM, None, |plan| {
            let Some(task) = plan.task(task_id) else {
                return Err(Conflict::new(format!("task '{task_id}' does not exist"), task_id));
            };
            if let Some(holder) = task.claimed_by.as_deref().filter(|h| !h.is_empty() && *h != actor) {
                return Err(Conflict::new(format!("task '{task_id}' is claimed by {holder}"), task_id));
            }
            let mut body = task.body();
            body.insert("claimed_by".into(), json!(actor));
            body.insert("updated_at".into(), json!(stamp));
            let tc = task_cid(&plan.plan_id, task_id);
            Ok(Work {
                op: json!({"id": task_id}),
                goal: None,
                deviation: None,
                writes: vec![
                    Write::Put { id: tc.clone(), title: task.title.clone(), body },
                    Write::Agent(actor.to_string()),
                    Write::Link { source: tc, target: agent_cid(actor), kind: EDGE_CLAIMED_BY },
                ],
            })
        })
        .await
    }
}

/// An edge needs both ends, so an actor is a concept too.
pub(crate) async fn ensure_agent(db: &macrame::Database, actor: &str) -> Result<()> {
    if store::concept(db, &agent_cid(actor), None).await?.is_none() {
        store::put(db, &agent_cid(actor), actor, &json!({"actor": actor})).await?;
    }
    Ok(())
}

/// Sixteen hex digits, as Python's `secrets.token_hex(8)`. Unpredictability
/// is not the point (the id is not a secret); uniqueness is.
fn new_pid(path: &Path) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let mut h = Sha256::new();
    h.update(path.to_string_lossy().as_bytes());
    h.update(std::process::id().to_le_bytes());
    h.update(N.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    h.update(store::epoch_now().to_le_bytes());
    let digest = h.finalize();
    digest[..8].iter().map(|b| format!("{b:02x}")).collect()
}

fn s(m: &Map<String, J>, key: &str, default: &str) -> String {
    m.get(key).and_then(J::as_str).unwrap_or(default).to_string()
}

fn opt(m: &Map<String, J>, key: &str) -> Option<String> {
    m.get(key).and_then(J::as_str).map(str::to_string)
}
