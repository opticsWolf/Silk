// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The plan tools (Python `task_tracker.py`), on the Macrame task ledger.
//!
//! Four mutations (add, complete, rescope, revise-goal) take a required,
//! non-blank rationale, so the plan never changes without a reason. Every
//! reply is Python's `PlanResult`, field for field.

use std::sync::Arc;

use serde_json::{json, Value as J};
use silk_core::{FnTool, Tool};
use silk_ledger::{Commit, Plan, Task, TaskLedger, TaskSpec};

use crate::util::{self, object, string, string_or_null, strings, Args};

/// Python's `PlanResult`, all fields, nulls included.
#[derive(Default)]
pub struct PlanResult {
    pub ok: bool,
    pub revision: Option<i64>,
    pub message: Option<String>,
    pub conflict: Option<String>,
    pub plan: Option<J>,
    pub markdown: Option<String>,
    pub history: Option<Vec<J>>,
    pub error: Option<String>,
    pub retryable: bool,
}

impl PlanResult {
    pub fn to_json(&self) -> J {
        json!({
            "ok": self.ok, "revision": self.revision, "message": self.message,
            "conflict": self.conflict, "plan": self.plan, "markdown": self.markdown,
            "history": self.history, "error": self.error, "retryable": self.retryable,
        })
    }

    fn reply(self) -> Result<String, String> {
        Ok(self.to_json().to_string())
    }

    fn failed(message: impl Into<String>) -> Self {
        PlanResult { message: Some(message.into()), ..Default::default() }
    }
}

/// Normalize a ledger outcome (Python `_result`).
fn result(c: Commit, message: &str) -> PlanResult {
    match c {
        Commit::NoPlan => PlanResult::failed("No plan exists yet. Call plan_start first."),
        Commit::Conflict(k) => PlanResult {
            revision: Some(k.current_revision),
            message: Some(format!("Blocked: {}", k.reason)),
            conflict: Some(k.reason),
            ..Default::default()
        },
        Commit::Applied(p) => PlanResult {
            ok: true,
            revision: Some(p.revision),
            message: Some(message.replace("{rev}", &p.revision.to_string())),
            ..Default::default()
        },
    }
}

/// The canonical JSON snapshot (Python `plan_to_json`: deviations carry
/// `from` and `to`).
pub fn plan_to_json(plan: &Plan) -> J {
    json!({
        "plan_id": plan.plan_id,
        "created_at": plan.created_at,
        "updated_at": plan.updated_at,
        "revision": plan.revision,
        "goal": {
            "text": plan.goal.text,
            "original_text": plan.goal.original_text,
            "acceptance": plan.goal.acceptance,
            "revised": plan.goal.revised,
        },
        "tasks": plan.tasks.iter().map(|t| json!({
            "id": t.id, "title": t.title, "status": t.status,
            "parent": t.parent, "order": t.order, "note": t.note,
            "origin": t.origin, "added_by": t.added_by,
            "claimed_by": t.claimed_by, "done_by": t.done_by,
            "created_at": t.created_at, "updated_at": t.updated_at,
        })).collect::<Vec<_>>(),
        "deviations": plan.deviations.iter().map(|d| json!({
            "at": d.at, "actor": d.actor, "kind": d.kind, "target": d.target,
            "from": d.from_val, "to": d.to_val, "rationale": d.rationale,
        })).collect::<Vec<_>>(),
    })
}

fn glyph(status: &str) -> &'static str {
    match status {
        "pending" => ":white_large_square:",
        "in_progress" => ":hourglass_flowing_sand:",
        "blocked" => ":no_entry:",
        "done" => ":white_check_mark:",
        "dropped" => ":wastebasket:",
        _ => "",
    }
}

fn short(v: &J) -> String {
    let s = match v {
        J::Null => return "(none)".into(),
        J::String(s) => s.clone(),
        other => util::py_dumps(other),
    };
    if s.chars().count() <= 80 {
        s
    } else {
        format!("{}...", util::chars(&s, 77))
    }
}

fn children<'a>(tasks: &'a [Task], parent: Option<&str>) -> Vec<&'a Task> {
    let mut kids: Vec<&Task> = tasks.iter().filter(|t| t.parent.as_deref() == parent).collect();
    kids.sort_by(|a, b| (a.order, &a.id).cmp(&(b.order, &b.id)));
    kids
}

/// The glanceable view (Python `render_markdown`, line for line).
pub fn render_markdown(plan: &Plan) -> String {
    let g = &plan.goal;
    let mut lines = vec![format!("# Plan: {}", g.text), String::new(), format!("**Goal:** {}", g.text)];
    if g.revised && g.original_text != g.text {
        lines.push(format!("> _Original goal:_ {}", g.original_text));
    }
    lines.push(String::new());
    if !g.acceptance.is_empty() {
        lines.push("**Acceptance:**".into());
        for c in &g.acceptance {
            lines.push(format!("- [ ] {c}"));
        }
        lines.push(String::new());
    }
    lines.push("## Tasks".into());
    if plan.tasks.is_empty() {
        lines.push("_No tasks yet._".into());
    } else {
        fn emit(plan: &Plan, t: &Task, depth: usize, lines: &mut Vec<String>) {
            let done = t.status == "done" || t.status == "dropped";
            let title = if t.status == "dropped" { format!("~~{}~~", t.title) } else { t.title.clone() };
            let owner = t.claimed_by.as_ref().map(|c| format!(" _(@{c})_")).unwrap_or_default();
            let note = if t.note.is_empty() { String::new() } else { format!(" -- {}", t.note) };
            lines.push(format!(
                "{}- {} {} {}{} <!-- {} {} -->{}",
                "  ".repeat(depth),
                if done { "[x]" } else { "[ ]" },
                glyph(&t.status),
                title,
                owner,
                t.id,
                t.status,
                note
            ));
            for kid in children(&plan.tasks, Some(&t.id)) {
                emit(plan, kid, depth + 1, lines);
            }
        }
        for root in children(&plan.tasks, None) {
            emit(plan, root, 0, &mut lines);
        }
    }
    lines.push(String::new());
    if !plan.deviations.is_empty() {
        lines.push("## Course corrections".into());
        for d in &plan.deviations {
            lines.push(format!(
                "- **{}** `{}` ({}): {} -> {} -- _{}_",
                d.kind,
                d.target,
                d.actor,
                short(&d.from_val),
                short(&d.to_val),
                d.rationale
            ));
        }
        lines.push(String::new());
    }
    lines.push(format!("<sub>revision {} - updated {}</sub>", plan.revision, plan.updated_at));
    lines.join("\n") + "\n"
}

const BLANK: &str = "rationale must be a non-empty sentence explaining the change";

fn rationale(a: &Args) -> Result<String, String> {
    let r = util::s(a, "rationale", "");
    let r = r.trim();
    if r.is_empty() {
        Err(BLANK.into())
    } else {
        Ok(r.to_string())
    }
}

fn rationale_prop(desc: &str) -> J {
    json!({"type": "string", "minLength": 1, "description": desc})
}

/// The nine plan tools over *ledger*, acting as *actor*.
pub fn plan_tools(ledger: Arc<TaskLedger>, actor: &str) -> Vec<Arc<dyn Tool>> {
    let actor: Arc<str> = actor.into();
    let mut tools = Vec::new();

    macro_rules! tool {
        ($name:expr, $desc:expr, $schema:expr, |$a:ident, $l:ident, $who:ident| $body:expr) => {{
            let ledger = ledger.clone();
            let actor = actor.clone();
            tools.push(
                FnTool::new($name, $desc, $schema, move |$a: Args, _ctx| {
                    let $l = ledger.clone();
                    let $who = actor.clone();
                    async move { $body }
                })
                .arc(),
            );
        }};
    }

    let task_spec = json!({
        "type": "object",
        "properties": {
            "title": string("Task title."),
            "parent": string_or_null("Parent task id for a subtask."),
            "note": string("Optional progress note."),
        },
        "required": ["title"],
    });

    tool!(
        "plan_start",
        "Create a task plan: set the goal, acceptance criteria, and an initial task decomposition. Call once at the start; errors if a plan exists.",
        object(
            &[
                ("goal", json!({"type": "string", "minLength": 1, "description": "The overall goal to pursue."})),
                ("acceptance", strings("Acceptance criteria that define 'done' for the goal.")),
                ("tasks", json!({"type": "array", "items": task_spec, "description": "Initial task decomposition (order preserved)."})),
            ],
            &["goal"],
        ),
        |a, l, who| {
            let specs: Vec<TaskSpec> = a
                .get("tasks")
                .and_then(J::as_array)
                .map(|v| v.iter().filter_map(|t| serde_json::from_value(t.clone()).ok()).collect())
                .unwrap_or_default();
            match l.start(&util::s(&a, "goal", ""), &util::list(&a, "acceptance"), &specs, &who, None).await {
                Ok(p) => PlanResult {
                    ok: true,
                    revision: Some(p.revision),
                    message: Some(format!("Plan created with {} task(s).", p.tasks.len())),
                    ..Default::default()
                }
                .reply(),
                Err(e) => PlanResult::failed(e.to_string()).reply(),
            }
        }
    );

    tool!(
        "plan_view",
        "View the current plan: goal, task tree, and course corrections. Returns the JSON snapshot and rendered markdown.",
        object(&[("section", json!({"type": "string", "default": "all", "description": "Which section: 'all', 'tasks', or 'goal'."}))], &[]),
        |_a, l, _who| match l.load(None).await {
            Ok(Some(p)) => PlanResult {
                ok: true,
                revision: Some(p.revision),
                plan: Some(plan_to_json(&p)),
                markdown: Some(render_markdown(&p)),
                ..Default::default()
            }
            .reply(),
            Ok(None) => PlanResult::failed("No plan exists yet.").reply(),
            Err(e) => PlanResult { error: Some(e.to_string()), ..Default::default() }.reply(),
        }
    );

    tool!(
        "plan_history",
        "List recent plan changes (newest first): op, actor, timestamp, and rationale — the audit trail.",
        object(&[("limit", util::integer("Max recent entries.", 20, Some(1), Some(500)))], &[]),
        |a, l, _who| match l.history(Some(util::i(&a, "limit", 20).clamp(1, 500) as usize)).await {
            Ok(h) => PlanResult { ok: true, history: Some(h), ..Default::default() }.reply(),
            Err(e) => PlanResult { error: Some(e.to_string()), ..Default::default() }.reply(),
        }
    );

    tool!(
        "task_add",
        "Add a task (or subtask) to the plan. Requires a rationale.",
        object(
            &[
                ("title", json!({"type": "string", "minLength": 1, "description": "Title of the new task."})),
                ("parent", string_or_null("Parent task id (for a subtask).")),
                ("note", string("Optional progress note.")),
                ("rationale", rationale_prop("Why this work is being added.")),
            ],
            &["title", "rationale"],
        ),
        |a, l, who| {
            let why = rationale(&a)?;
            let parent = util::opt_s(&a, "parent");
            commit(
                l.add_task(
                    &util::s(&a, "title", ""),
                    parent.as_deref(),
                    &util::s(&a, "note", ""),
                    &who,
                    None,
                    &why,
                )
                .await,
                "Task added (revision {rev}).",
            )
        }
    );

    tool!(
        "task_update",
        "Update a task's progress: status (pending/in_progress/blocked), note, or a typo-level title. Refuses status='done' (use task_complete) and 'dropped' (use task_rescope). No rationale needed.",
        object(
            &[
                ("id", string("Task id, e.g. 't3'.")),
                ("status", string_or_null("New status: pending | in_progress | blocked. Use task_complete for done, task_rescope to drop.")),
                ("title", string_or_null("Corrected title (typo-level).")),
                ("note", string_or_null("Updated progress note.")),
            ],
            &["id"],
        ),
        |a, l, who| {
            let (st, ti, no) = (util::opt_s(&a, "status"), util::opt_s(&a, "title"), util::opt_s(&a, "note"));
            commit(
                l.update_task(&util::s(&a, "id", ""), st.as_deref(), ti.as_deref(), no.as_deref(), &who, None).await,
                "Task updated.",
            )
        }
    );

    tool!(
        "task_complete",
        "Mark a task done. Requires a rationale (the completion justification, e.g. what verifies it).",
        object(
            &[
                ("id", string("Task id to mark done.")),
                ("rationale", rationale_prop("Completion justification (e.g. what verifies it's done).")),
            ],
            &["id", "rationale"],
        ),
        |a, l, who| {
            let why = rationale(&a)?;
            commit(l.complete_task(&util::s(&a, "id", ""), &who, None, &why).await, "Task completed.")
        }
    );

    tool!(
        "task_rescope",
        "Drop or re-scope an existing task (a deviation). Requires a rationale; recorded in the course-corrections ledger.",
        object(
            &[
                ("id", string("Task id to re-scope or drop.")),
                ("new_title", string_or_null("New title, if re-scoping.")),
                ("new_status", json!({"type": "string", "default": "dropped", "description": "New status (usually 'dropped'; may be pending/in_progress/blocked to re-scope in place)."})),
                ("rationale", rationale_prop("Why the task is dropped / re-scoped.")),
            ],
            &["id", "rationale"],
        ),
        |a, l, who| {
            let why = rationale(&a)?;
            let title = util::opt_s(&a, "new_title");
            commit(
                l.rescope_task(&util::s(&a, "id", ""), title.as_deref(), &util::s(&a, "new_status", "dropped"), &who, None, &why)
                    .await,
                "Task re-scoped.",
            )
        }
    );

    tool!(
        "goal_revise",
        "Revise the goal or its acceptance criteria (a deviation). Requires a rationale; the original goal is preserved.",
        object(
            &[
                ("new_text", string_or_null("Revised goal text.")),
                ("acceptance_add", strings("Acceptance criteria to add.")),
                ("acceptance_remove", strings("Acceptance criteria to remove.")),
                ("rationale", rationale_prop("Why the goal / acceptance changes.")),
            ],
            &["rationale"],
        ),
        |a, l, who| {
            let why = rationale(&a)?;
            let text = util::opt_s(&a, "new_text");
            let (add, rem) = (util::list(&a, "acceptance_add"), util::list(&a, "acceptance_remove"));
            commit(l.revise_goal(text.as_deref(), Some(&add), Some(&rem), &who, None, &why).await, "Goal revised.")
        }
    );

    tool!(
        "task_claim",
        "Advisory soft-ownership: claim a task so co-working agents divide labour. Never hard-locks; no rationale needed.",
        object(&[("id", string("Task id to claim (advisory soft ownership)."))], &["id"]),
        |a, l, who| commit(l.claim_task(&util::s(&a, "id", ""), &who, None).await, "Task claimed.")
    );

    tools
}

fn commit(r: silk_ledger::Result<Commit>, message: &str) -> Result<String, String> {
    match r {
        Ok(c) => result(c, message).reply(),
        Err(e) => PlanResult::failed(e.to_string()).reply(),
    }
}
