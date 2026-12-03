// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The plan, as a node sees it: read it, write it as JSON, render it as
//! markdown (§15.1 rows 11-12, Python's `task_store.py` and `plan_discovery.py`).
//!
//! Two kinds show a plan — the Task Hub as a board over every plan under the
//! roots, the Plan Viewer as one plan — and both need the same three things, so
//! they are here once instead of twice:
//!
//! * [`load`] / [`newest_in`]: the read. A plan file is a Macrame ledger, so
//!   the read goes through `silk-ledger`'s `TaskLedger` **opened on the
//!   runtime's registry** — one handle per file per process (D62) — and never
//!   through a database of this crate's own. That is why every read here takes
//!   the node's context: a context without a runtime is the one case that
//!   answers with [`NO_RUNTIME`] instead of a plan, and a context with one
//!   waits for the actor through [`SilkCx::wait`].
//! * [`to_json`] / [`from_json`]: Python's `plan_to_json` / `plan_from_json`,
//!   which is the `plan_json` output port's shape and how a plan arrives on the
//!   `plan` input.
//! * [`render_markdown`]: Python's `render_markdown`, word for word — the
//!   glanceable view, with its status glyphs, its `<!-- t1 in_progress -->`
//!   comments (which is how a task id survives a markdown round trip) and its
//!   Course-corrections section.
//!
//! ## `plan_html` is absent, and that is Python's own answer
//!
//! Python rendered HTML with the optional `mordant` package and returned
//! `None` when it was not installed — plain markdown is the guaranteed floor
//! (its T6). No markdown renderer is linked into `silk-nodes` (a renderer is
//! `silk-gpui`'s, §16), so `plan_html` is `null` and the markdown is what a
//! display shows, exactly as V6 did without `mordant`.

use std::path::PathBuf;
use std::time::Duration;

use serde_json::{json, Value};
use silk_ledger::{Deviation, Goal, LedgerKind, Plan, Task, TaskLedger};

use crate::kernel::SilkCx;

/// What the viewer shows when there is no plan: Python's `_PLACEHOLDER`.
pub const PLACEHOLDER: &str = "_No plan yet. Wire a `root` path or a `plan` snapshot._";

/// What a read names, in [`SilkCx::wait`]'s two errors — and the sentence a
/// caller shows: "reading a plan needs Silk's runtime and this node was
/// computed without one" is exactly the boundary a plan read sits on.
pub const READING: &str = "reading a plan";

/// The one sentence a read says when there is no runtime to read through.
///
/// A plan file is a ledger, a ledger is a runtime resource (D62), and a context
/// with no runtime is a CLI or a test — not a graph. The caller decides what to
/// do with it: the Task Hub shows it as a lane's error (Python's rule for a plan
/// that will not open), the Plan Viewer shows it under the placeholder. The
/// words are [`READING`]'s, so the sentence and the bridge cannot drift.
pub const NO_RUNTIME: &str = "reading a plan needs Silk's runtime and this node was computed without one";

/// How long one ledger read gets.
///
/// The read is a local file through `silk-ledger`, so a wait longer than this
/// is a wedged actor rather than a slow disk; the bound is what keeps a node
/// from waiting forever on one.
pub const READ_TIMEOUT: Duration = Duration::from_secs(30);

/// Who a task that nobody named is by: Python's `DEFAULT_ACTOR`.
pub const DEFAULT_ACTOR: &str = "agent";

/// The statuses that are still work (Python's `_OPEN_STATUSES`, kept as an
/// allow-list): a status this build does not know is *not* open, exactly as
/// Python's `t.status in _OPEN_STATUSES` said.
const OPEN_STATUSES: [&str; 3] = ["pending", "in_progress", "blocked"];

/// The plan at *db_path*, read through the runtime's ledger registry.
///
/// `Ok(None)` is a file that holds no plan yet (the ledger opened, its head
/// names nothing) — Python's `store.load()` returning `None`, which is not an
/// error. `Err` is a file that would not open at all, or a context with no
/// runtime.
pub fn load(db_path: &str, cx: &SilkCx<'_>) -> Result<Option<Plan>, String> {
    read(PathBuf::from(db_path), cx)
}

/// The plan under *root*, which is `<root>/ledger.macrame` (§7.6: the ledger is
/// the only task store).
pub fn newest_in(root: &str, cx: &SilkCx<'_>) -> Result<Option<Plan>, String> {
    read(LedgerKind::Tasks.path_in(root), cx)
}

/// One read, from a compute thread.
///
/// Macrame's write actor is a tokio task, so opening or reading a ledger is
/// `async` and a kernel — which `weave-silk` calls on a compute thread, not from
/// inside a runtime (§15.3) — has to wait for it: [`SilkCx::wait`] is that wait,
/// and the owner of the ledger is the runtime's registry, not this crate's.
fn read(path: PathBuf, cx: &SilkCx<'_>) -> Result<Option<Plan>, String> {
    let Some(runtime) = cx.runtime_arc() else {
        return Err(NO_RUNTIME.to_string());
    };
    let owned = std::sync::Arc::clone(runtime);
    // The wait answers with the read's own result: the outer error is the
    // bridge's (no runtime, or the bound expired), the inner one the ledger's.
    let read = cx
        .wait(READING, READ_TIMEOUT, async move {
            let ledger =
                TaskLedger::open_at(&owned.ledgers, &path).await.map_err(|error| error.to_string())?;
            ledger.load(None).await.map_err(|error| error.to_string())
        })
        .map_err(|error| error.message)?;
    read
}

/// The task ids that are still open: pending, in progress or blocked.
pub fn open_task_ids(plan: &Plan) -> Vec<&str> {
    plan.tasks
        .iter()
        .filter(|task| OPEN_STATUSES.contains(&task.status.as_str()))
        .map(|task| task.id.as_str())
        .collect()
}

/// The canonical JSON snapshot: Python's `plan_to_json`.
pub fn to_json(plan: &Plan) -> Value {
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
        "tasks": plan.tasks.iter().map(task_json).collect::<Vec<_>>(),
        "deviations": plan.deviations.iter().map(deviation_json).collect::<Vec<_>>(),
    })
}

/// One task, as Python's `plan_to_json` writes it.
fn task_json(task: &Task) -> Value {
    json!({
        "id": task.id,
        "title": task.title,
        "status": task.status,
        "parent": task.parent,
        "order": task.order,
        "note": task.note,
        "origin": task.origin,
        "added_by": task.added_by,
        "claimed_by": task.claimed_by,
        "done_by": task.done_by,
        "created_at": task.created_at,
        "updated_at": task.updated_at,
    })
}

/// One course correction, under Python's keys (`from`/`to`, not the struct's
/// own `from_val`/`to_val`).
fn deviation_json(deviation: &Deviation) -> Value {
    json!({
        "at": deviation.at,
        "actor": deviation.actor,
        "kind": deviation.kind,
        "target": deviation.target,
        "from": deviation.from_val,
        "to": deviation.to_val,
        "rationale": deviation.rationale,
    })
}

/// A plan from a `plan_to_json` snapshot: Python's `plan_from_json`, so a viewer
/// can render a plan it was handed without opening the file.
pub fn from_json(data: &Value) -> Plan {
    let text = |key: &str| data.get(key).and_then(Value::as_str).unwrap_or_default().to_string();
    let goal = data.get("goal").cloned().unwrap_or_else(|| json!({}));
    let goal_text = goal.get("text").and_then(Value::as_str).unwrap_or_default().to_string();
    let acceptance = goal
        .get("acceptance")
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default();
    Plan {
        plan_id: text("plan_id"),
        created_at: text("created_at"),
        updated_at: text("updated_at"),
        revision: data.get("revision").and_then(Value::as_i64).unwrap_or(0),
        goal: Goal {
            original_text: goal
                .get("original_text")
                .and_then(Value::as_str)
                .unwrap_or(&goal_text)
                .to_string(),
            text: goal_text,
            acceptance,
            revised: goal.get("revised").and_then(Value::as_bool).unwrap_or(false),
        },
        tasks: items(data, "tasks").iter().map(task_from_json).collect(),
        deviations: items(data, "deviations").iter().map(deviation_from_json).collect(),
    }
}

fn items<'a>(data: &'a Value, key: &str) -> &'a [Value] {
    data.get(key).and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default()
}

fn task_from_json(task: &Value) -> Task {
    let text = |key: &str, default: &str| -> String {
        task.get(key).and_then(Value::as_str).unwrap_or(default).to_string()
    };
    Task {
        id: text("id", ""),
        title: text("title", ""),
        status: text("status", "pending"),
        parent: task.get("parent").and_then(Value::as_str).map(str::to_string),
        order: task.get("order").and_then(Value::as_i64).unwrap_or(0),
        note: text("note", ""),
        origin: text("origin", "added"),
        added_by: text("added_by", DEFAULT_ACTOR),
        claimed_by: task.get("claimed_by").and_then(Value::as_str).map(str::to_string),
        done_by: task.get("done_by").and_then(Value::as_str).map(str::to_string),
        created_at: text("created_at", ""),
        updated_at: text("updated_at", ""),
    }
}

fn deviation_from_json(deviation: &Value) -> Deviation {
    let text = |key: &str, default: &str| -> String {
        deviation.get(key).and_then(Value::as_str).unwrap_or(default).to_string()
    };
    Deviation {
        at: text("at", ""),
        actor: text("actor", DEFAULT_ACTOR),
        kind: text("kind", ""),
        target: text("target", ""),
        from_val: deviation.get("from").cloned().unwrap_or(Value::Null),
        to_val: deviation.get("to").cloned().unwrap_or(Value::Null),
        rationale: text("rationale", ""),
    }
}

/// A lane's glyph: Python's `_STATUS_GLYPH`, an emoji shortcode a markdown
/// renderer expands.
fn status_glyph(status: &str) -> &'static str {
    match status {
        "pending" => ":white_large_square:",
        "in_progress" => ":hourglass_flowing_sand:",
        "blocked" => ":no_entry:",
        "done" => ":white_check_mark:",
        "dropped" => ":wastebasket:",
        _ => "",
    }
}

/// The glanceable view: Python's `render_markdown`.
///
/// GFM, tuned for a markdown renderer (task-list checkboxes, emoji shortcodes, a
/// Course-corrections section) and plain text, so it is legible with nothing
/// installed — the same floor V6 promised.
pub fn render_markdown(plan: &Plan) -> String {
    let goal = &plan.goal;
    let mut lines: Vec<String> = vec![format!("# Plan: {}", goal.text), String::new()];
    lines.push(format!("**Goal:** {}", goal.text));
    if goal.revised && goal.original_text != goal.text {
        lines.push(format!("> _Original goal:_ {}", goal.original_text));
    }
    lines.push(String::new());
    if !goal.acceptance.is_empty() {
        lines.push("**Acceptance:**".to_string());
        for criterion in &goal.acceptance {
            lines.push(format!("- [ ] {criterion}"));
        }
        lines.push(String::new());
    }

    lines.push("## Tasks".to_string());
    if plan.tasks.is_empty() {
        lines.push("_No tasks yet._".to_string());
    } else {
        let mut path: Vec<String> = Vec::new();
        for task in children(&plan.tasks, None) {
            emit_task(&mut lines, &plan.tasks, task, 0, &mut path);
        }
    }
    lines.push(String::new());

    if !plan.deviations.is_empty() {
        lines.push("## Course corrections".to_string());
        for deviation in &plan.deviations {
            lines.push(format!(
                "- **{}** `{}` ({}): {} -> {} -- _{}_",
                deviation.kind,
                deviation.target,
                deviation.actor,
                short(&deviation.from_val),
                short(&deviation.to_val),
                deviation.rationale
            ));
        }
        lines.push(String::new());
    }

    lines.push(format!("<sub>revision {} - updated {}</sub>", plan.revision, plan.updated_at));
    format!("{}\n", lines.join("\n"))
}

/// One task's line, then its children one indent deeper (Python's `emit`).
///
/// `path` is the chain of ids being emitted: a snapshot whose tasks are each
/// other's parents is a loop, and Python's recursive `emit` raised
/// `RecursionError` on it. A renderer that walks it once and stops is the answer
/// a display wants — the alternative here would not be an exception, it would be
/// a stack overflow.
fn emit_task<'a>(
    lines: &mut Vec<String>,
    tasks: &'a [Task],
    task: &'a Task,
    depth: usize,
    path: &mut Vec<String>,
) {
    if path.contains(&task.id) {
        return;
    }
    let closed = !OPEN_STATUSES.contains(&task.status.as_str());
    let title = if task.status == "dropped" { format!("~~{}~~", task.title) } else { task.title.clone() };
    let owner = task
        .claimed_by
        .as_ref()
        .filter(|who| !who.is_empty())
        .map(|who| format!(" _(@{who})_"))
        .unwrap_or_default();
    let note = if task.note.is_empty() { String::new() } else { format!(" -- {}", task.note) };
    lines.push(format!(
        "{}- {} {} {}{} <!-- {} {} -->{}",
        "  ".repeat(depth),
        if closed { "[x]" } else { "[ ]" },
        status_glyph(&task.status),
        title,
        owner,
        task.id,
        task.status,
        note
    ));
    path.push(task.id.clone());
    for child in children(tasks, Some(&task.id)) {
        emit_task(lines, tasks, child, depth + 1, path);
    }
    path.pop();
}

/// A task's children, in `(order, id)` order (Python's `_children`).
fn children<'a>(tasks: &'a [Task], parent: Option<&str>) -> Vec<&'a Task> {
    let mut found: Vec<&Task> = tasks.iter().filter(|task| task.parent.as_deref() == parent).collect();
    found.sort_by(|left, right| (left.order, &left.id).cmp(&(right.order, &right.id)));
    found
}

/// A deviation value, shortened: Python's `_short` (80 characters, three dots).
fn short(value: &Value) -> String {
    let text = match value {
        Value::Null => "(none)".to_string(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    if text.chars().count() <= 80 {
        text
    } else {
        let head: String = text.chars().take(77).collect();
        format!("{head}...")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> Plan {
        from_json(&json!({
            "plan_id": "p1", "created_at": "t0", "updated_at": "t9", "revision": 3,
            "goal": {"text": "Ship the node kinds", "acceptance": ["every kind has a test"]},
            "tasks": [
                {"id": "t1", "title": "read the plan", "status": "done", "order": 1,
                 "claimed_by": "worker1", "done_by": "worker1"},
                {"id": "t2", "title": "sub task", "status": "in_progress", "order": 1, "parent": "t1"},
                {"id": "t3", "title": "dropped thing", "status": "dropped", "order": 2,
                 "note": "rescoped"},
            ],
            "deviations": [{"at": "t5", "actor": "worker1", "kind": "rescope_task", "target": "t3",
                            "from": "pending", "to": "dropped", "rationale": "superseded"}],
        }))
    }

    #[test]
    fn a_snapshot_round_trips_through_the_wire_shape() {
        let json = to_json(&plan());
        assert_eq!(json["goal"]["acceptance"][0], json!("every kind has a test"));
        assert_eq!(json["tasks"][0]["claimed_by"], json!("worker1"));
        // Python's deviation keys are "from"/"to", not the struct's field names.
        assert_eq!(json["deviations"][0]["from"], json!("pending"));
        assert_eq!(from_json(&json), plan());
    }

    #[test]
    fn an_empty_snapshot_is_a_plan_with_defaults() {
        let empty = from_json(&json!({}));
        assert_eq!(empty.revision, 0);
        assert!(empty.tasks.is_empty());
        let task = task_from_json(&json!({"id": "t1", "title": "x"}));
        assert_eq!(task.status, "pending");
        assert_eq!(task.origin, "added");
        assert_eq!(task.added_by, DEFAULT_ACTOR);
    }

    #[test]
    fn the_markdown_is_pythons_rendering() {
        let expected = [
            "# Plan: Ship the node kinds",
            "",
            "**Goal:** Ship the node kinds",
            "",
            "**Acceptance:**",
            "- [ ] every kind has a test",
            "",
            "## Tasks",
            "- [x] :white_check_mark: read the plan _(@worker1)_ <!-- t1 done -->",
            "  - [ ] :hourglass_flowing_sand: sub task <!-- t2 in_progress -->",
            "- [x] :wastebasket: ~~dropped thing~~ <!-- t3 dropped --> -- rescoped",
            "",
            "## Course corrections",
            "- **rescope_task** `t3` (worker1): pending -> dropped -- _superseded_",
            "",
            "<sub>revision 3 - updated t9</sub>",
        ]
        .join("\n")
            + "\n";
        assert_eq!(render_markdown(&plan()), expected);
    }

    #[test]
    fn a_revised_goal_keeps_the_original_under_the_new_one() {
        let revised = from_json(&json!({
            "goal": {"text": "new", "original_text": "old", "revised": true},
        }));
        let markdown = render_markdown(&revised);
        assert!(markdown.contains("**Goal:** new"), "{markdown}");
        assert!(markdown.contains("> _Original goal:_ old"), "{markdown}");
        assert!(markdown.contains("_No tasks yet._"), "{markdown}");
    }

    #[test]
    fn open_tasks_are_the_ones_still_being_worked_on() {
        assert_eq!(open_task_ids(&plan()), vec!["t2"]);
        // A status this build does not know is not open (Python's allow-list).
        let odd = from_json(&json!({"tasks": [{"id": "t1", "status": "mystery"}]}));
        assert!(open_task_ids(&odd).is_empty());
    }

    #[test]
    fn a_plan_whose_tasks_name_each_other_renders_once_and_stops() {
        // Two tasks with one id is the shape that loops: the child of `t1` is
        // itself, so Python's recursive `emit` raised RecursionError. A stack
        // overflow would take the process with it, so the walk keeps its path.
        let looped = from_json(&json!({"goal": {"text": "g"}, "tasks": [
            {"id": "t1", "title": "one", "order": 1},
            {"id": "t1", "title": "again", "parent": "t1", "order": 2},
        ]}));
        let markdown = render_markdown(&looped);
        assert_eq!(markdown.matches("<!-- t1 ").count(), 1, "{markdown}");
        // A task that is its own parent and nobody's child is not a root, so it
        // renders as no task at all — and still does not loop.
        let self_parent = from_json(&json!({"goal": {"text": "g"}, "tasks": [
            {"id": "t9", "title": "alone", "parent": "t9", "order": 1},
        ]}));
        let markdown = render_markdown(&self_parent);
        assert!(markdown.contains("## Tasks"), "{markdown}");
        assert!(!markdown.contains("<!-- t9"), "{markdown}");
    }

    #[test]
    fn a_read_without_a_runtime_says_which_service_it_needs() {
        let mut sink = crate::sinks::RecordingSink::new();
        let cx = SilkCx::detached("uid-plan", &mut sink);
        assert_eq!(load("/nowhere/ledger.macrame", &cx).unwrap_err(), NO_RUNTIME);
        assert_eq!(newest_in("/nowhere", &cx).unwrap_err(), NO_RUNTIME);
        // The sentence is the bridge's own, so the two cannot spell it
        // differently and a reader of either error sees the same boundary.
        assert_eq!(crate::kernel::detached_error(READING).message, NO_RUNTIME);
    }

    #[test]
    fn a_long_deviation_value_is_shortened() {
        let long = Value::String("x".repeat(100));
        assert_eq!(short(&long).chars().count(), 80);
        assert!(short(&long).ends_with("..."));
        assert_eq!(short(&Value::Null), "(none)");
        assert_eq!(short(&json!(7)), "7");
    }
}
