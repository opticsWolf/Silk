// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.task_hub` (§15.1 row 11): `SilkTaskHubNode`, form **D**.
//!
//! The multi-agent progress surface (D58). N independent top-level agents share
//! no event port and never will, so there is no wire that shows them all —
//! except the one place they all write to. Every agent's plan is a file under a
//! sandbox root, and the ToolBox node already aggregates the graph's roots, so
//! the whole graph's plans arrive here on **one** wire (and on `roots` rather
//! than the ToolBox's `root_paths`, because that is what its port is called).
//!
//! The board shows one section per plan, tasks grouped by lane, and `claimed_by`
//! as the per-task agent badge — the field the store has recorded since the
//! schema was written and no view had ever shown, which is why "who is doing
//! what" was unanswerable in a graph running four agents.
//!
//! ## What this kind does not do
//!
//! D58 also gave the hub Approve/Reject buttons that would write a sign-off to
//! the store. There is nothing left to approve that way: D31–D33 deleted parked
//! sign-off entirely, so a task change is decided *during* the turn on the run's
//! decision seam, not held in a row until somebody clicks. And D59 is explicit
//! that only the asking node — or its dock mirror — may answer a live request;
//! the hub may **count** them, which is what `pending` is. So the sign-off half
//! of D58 is absorbed by the inline gate instead of reimplemented here.
//!
//! ## Discovery is the Task node's, the projection is this node's
//!
//! The files are found by `kinds::task::scan` — the same two directories, the
//! same `.macrame` suffix, the same `history.macrame` exclusion, and the same
//! name order — so the two nodes cannot disagree about what a plan under a root
//! is. What this node adds is the *projection*: lanes, actors, and the board's
//! markdown.

use std::collections::BTreeSet;

use serde_json::{json, Map, Value};

use crate::kernel::{ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::parse_declaration;
use super::plan_store;
use super::task;
use super::wire_value;
use crate::migrate::task_hub as migrate;

/// The kind's declaration (`declarations/silk.task_hub.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.task_hub.json");

/// The action control that re-reads the plans.
pub const RESCAN: &str = "btn_rescan";

/// Lanes, in board order. `dropped` is deliberately last and usually empty — a
/// rescoped task is history, not work (Python's `LANES`).
pub const LANES: [&str; 5] = ["blocked", "in_progress", "pending", "done", "dropped"];

/// What a task with no `claimed_by` is shown as (Python's `UNCLAIMED`).
pub const UNCLAIMED: &str = "unclaimed";

/// `silk.task_hub`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.task_hub",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["SilkTaskHubNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.task_hub` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(TaskHubKernel::default())
}

/// §18's V6 migration for this kind, in `migrate::task_hub`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// A lane's heading glyph (Python's `_LANE_GLYPH`), an emoji shortcode.
fn lane_glyph(lane: &str) -> &'static str {
    match lane {
        "blocked" => ":no_entry:",
        "in_progress" => ":hourglass_flowing_sand:",
        "pending" => ":white_large_square:",
        "done" => ":white_check_mark:",
        "dropped" => ":wastebasket:",
        _ => "",
    }
}

/// How many agents are blocked waiting on a human, right now (D58).
///
/// D58 lets the hub **count** mid-run requests; D59 is emphatic that only the
/// asking node — or its dock mirror — may answer one. So this holds correlation
/// ids and nothing that could resolve them.
///
/// A request never answered (a timeout, a cancelled run, a closed graph) would
/// otherwise pin the count above zero forever, so a run that finishes clears
/// whatever it still had outstanding.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PendingDecisions {
    /// Correlation id → the run that asked.
    open: std::collections::BTreeMap<String, String>,
}

impl PendingDecisions {
    /// How many agents are waiting.
    pub fn count(&self) -> usize {
        self.open.len()
    }

    /// The open correlation ids — a directory, not a handle.
    pub fn waiting(&self) -> Vec<&str> {
        self.open.keys().map(String::as_str).collect()
    }

    /// Fold one event in; `true` when the count changed.
    pub fn record(&mut self, event: Option<&Value>) -> bool {
        let Some(Value::Object(event)) = event else {
            return false;
        };
        let before = self.open.len();
        let kind = event.get("type").and_then(Value::as_str).unwrap_or_default();
        match kind {
            "decision.request" => {
                if let Some(key) = correlation(event) {
                    let run = event.get("run_id").and_then(Value::as_str).unwrap_or_default();
                    self.open.insert(key, run.to_string());
                }
            }
            "decision.response" => {
                if let Some(key) = correlation(event) {
                    self.open.remove(&key);
                }
            }
            "run.finished" | "run.result" => {
                let run = event.get("run_id").and_then(Value::as_str).unwrap_or_default();
                if !run.is_empty() {
                    let mine: Vec<String> = self
                        .open
                        .iter()
                        .filter(|(_, asked)| asked.as_str() == run)
                        .map(|(key, _)| key.clone())
                        .collect();
                    for key in mine {
                        self.open.remove(&key);
                    }
                }
            }
            _ => {}
        }
        self.open.len() != before
    }
}

/// The id pairing a request with its answer; the run id when the event carries
/// no correlation, because an event without one still stands for one blocked
/// agent (Python's `_correlation`, which `str()`s whatever it finds).
fn correlation(event: &Map<String, Value>) -> Option<String> {
    for field in ["decision_id", "correlation_id", "request_id"] {
        if let Some(value) = event.get(field).filter(|value| wire_value::truthy(value)) {
            return Some(wire_value::string(value));
        }
    }
    event.get("run_id").filter(|run| wire_value::truthy(run)).map(wire_value::string)
}

/// One plan as the board holds it: the row a scan found, and what its file says.
#[derive(Clone, Debug, PartialEq)]
pub struct BoardRow {
    /// The root the plan was found under.
    pub root: String,
    /// The plan file.
    pub db_path: String,
    /// The file's stem.
    pub label: String,
    /// The plan's id inside its file; `""` until the file is read.
    pub plan_id: String,
    /// The goal, in one line.
    pub goal: String,
    /// When the plan last changed.
    pub updated_at: String,
    /// How many tasks it holds.
    pub tasks: usize,
    /// How many of them are open.
    pub open_tasks: usize,
    /// The plan's revision, when the file opened.
    pub revision: Option<i64>,
    /// Who appears on it, in first-seen order.
    pub actors: Vec<String>,
    /// Tasks by lane.
    pub lanes: Map<String, Value>,
    /// Why the file could not be read, when it could not.
    pub error: Option<String>,
}

impl BoardRow {
    /// A row for a file that was found but not read.
    fn unread(root: &str, label: &str, db_path: &str, error: String) -> Self {
        BoardRow {
            root: root.to_string(),
            db_path: db_path.to_string(),
            label: label.to_string(),
            plan_id: String::new(),
            goal: String::new(),
            updated_at: String::new(),
            tasks: 0,
            open_tasks: 0,
            revision: None,
            actors: Vec::new(),
            lanes: empty_lanes(),
            error: Some(error),
        }
    }

    /// This row as `plans_json` carries it — Python's `board()` entry.
    fn to_value(&self) -> Value {
        let mut entry = json!({
            "db_path": self.db_path,
            "root": self.root,
            "label": self.label,
            "plan_id": self.plan_id,
            "goal": self.goal,
            "updated_at": self.updated_at,
            "tasks": self.tasks,
            "open_tasks": self.open_tasks,
            "actors": self.actors,
            "lanes": self.lanes,
        });
        if let Some(revision) = self.revision {
            entry["revision"] = json!(revision);
        }
        if let Some(error) = &self.error {
            entry["error"] = json!(error);
        }
        entry
    }
}

/// The five lanes, each empty (Python's `{name: [] for name in LANES}`).
fn empty_lanes() -> Map<String, Value> {
    LANES.iter().map(|lane| ((*lane).to_string(), json!([]))).collect()
}

/// Every plan under every root, de-duplicated by file.
///
/// Two roots may overlap (a graph wiring both a project and a subdirectory of
/// it), and the same plan reached twice must be one lane, not two — which is why
/// identity is the resolved `db_path` and not the root it was found under.
pub fn scan_roots(roots: &[String]) -> Vec<(String, task::PlanRow)> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut rows: Vec<(String, task::PlanRow)> = Vec::new();
    for root in roots {
        let root = root.trim();
        if root.is_empty() {
            continue;
        }
        for row in task::scan(root) {
            if seen.insert(row.db_path.clone()) {
                rows.push((root.to_string(), row));
            }
        }
    }
    rows
}

/// The projection: rows in, the board's plain data out (Python's `board`).
///
/// A row that will not open still becomes a lane — with its error and no tasks.
/// A board that hides the plan it could not read is a board that lies about how
/// many plans there are.
pub fn board(rows: Vec<BoardRow>) -> Value {
    let plans: Vec<Value> = rows.iter().map(BoardRow::to_value).collect();
    let open_tasks: usize = rows.iter().map(|row| row.open_tasks).sum();
    let actors: Vec<String> =
        rows.iter().flat_map(|row| row.actors.iter().cloned()).collect::<BTreeSet<_>>().into_iter().collect();
    json!({
        "plans": plans,
        "plan_count": rows.len(),
        "open_tasks": open_tasks,
        "actors": actors,
    })
}

/// Tasks grouped by status, each carrying who claimed it (Python's `lane_of`).
fn lane_of(plan: &silk_ledger::Plan) -> Map<String, Value> {
    let mut lanes = empty_lanes();
    let mut tasks: Vec<&silk_ledger::Task> = plan.tasks.iter().collect();
    tasks.sort_by(|left, right| (left.order, &left.id).cmp(&(right.order, &right.id)));
    for task in tasks {
        let row = json!({
            "id": task.id,
            "title": task.title,
            "status": task.status,
            "actor": task.claimed_by.clone().or_else(|| task.done_by.clone()).unwrap_or_default(),
            "note": task.note,
        });
        let lane = lanes.entry(task.status.clone()).or_insert_with(|| json!([]));
        if let Some(items) = lane.as_array_mut() {
            items.push(row);
        }
    }
    lanes
}

/// Which agents appear on this plan, in first-seen order (Python's `actors_of`).
fn actors_of(plan: &silk_ledger::Plan) -> Vec<String> {
    let mut order: Vec<String> = Vec::new();
    let mut tasks: Vec<&silk_ledger::Task> = plan.tasks.iter().collect();
    tasks.sort_by(|left, right| (left.order, &left.id).cmp(&(right.order, &right.id)));
    for task in tasks {
        for who in [task.claimed_by.as_ref(), task.done_by.as_ref()].into_iter().flatten() {
            if !who.is_empty() && !order.contains(who) {
                order.push(who.clone());
            }
        }
    }
    order
}

/// Markdown for the board: one section per plan, one list per lane.
///
/// Python's `render_board`, and Python's fallback too: the board went through
/// its markdown-to-HTML renderer when `mordant` was installed and stayed plain
/// markdown when it was not. No renderer is linked here, so the markdown is what
/// a display gets.
pub fn render_board(data: &Value) -> String {
    let plans = data.get("plans").and_then(Value::as_array).cloned().unwrap_or_default();
    if plans.is_empty() {
        return "*No plans under these roots yet.*\n\n\
                Wire `Silk ToolBox.root_paths` here; plans appear as agents create them."
            .to_string();
    }
    let actors: Vec<String> = data
        .get("actors")
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default();
    let open = data.get("open_tasks").and_then(Value::as_u64).unwrap_or(0);
    let mut out: Vec<String> = vec![format!(
        "**{} plan(s)** · **{open} open** · {} agent(s): {}",
        plans.len(),
        actors.len(),
        if actors.is_empty() { "—".to_string() } else { actors.join(", ") }
    )];
    for plan in &plans {
        out.push(String::new());
        let label = plan.get("label").and_then(Value::as_str).unwrap_or_default();
        let goal = plan.get("goal").and_then(Value::as_str).unwrap_or_default();
        out.push(format!("### {label} — {}", if goal.is_empty() { "*no goal yet*" } else { goal }));
        // Python's `if plan.get("error")`: an empty string is no error.
        if let Some(error) = plan.get("error").filter(|error| wire_value::truthy(error)) {
            out.push(format!("> :warning: {}", wire_value::string(error)));
            continue;
        }
        let badge = match plan.get("actors").and_then(Value::as_array) {
            Some(items) if !items.is_empty() => {
                items.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", ")
            }
            _ => UNCLAIMED.to_string(),
        };
        out.push(format!(
            "`{}/{} open` · rev {} · {badge}",
            plan.get("open_tasks").and_then(Value::as_u64).unwrap_or(0),
            plan.get("tasks").and_then(Value::as_u64).unwrap_or(0),
            plan.get("revision").and_then(Value::as_i64).unwrap_or(0),
        ));
        for lane in LANES {
            let tasks = plan
                .get("lanes")
                .and_then(|lanes| lanes.get(lane))
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if tasks.is_empty() {
                continue;
            }
            out.push(String::new());
            out.push(format!("**{} {lane}** ({})", lane_glyph(lane), tasks.len()));
            for task in tasks {
                let title = task.get("title").and_then(Value::as_str).unwrap_or_default();
                let who = task.get("actor").and_then(Value::as_str).unwrap_or_default();
                let badge = if who.is_empty() { String::new() } else { format!(" — *{who}*") };
                out.push(format!("- {title}{badge}"));
            }
        }
    }
    out.join("\n")
}

/// The kernel.
#[derive(Debug, Default)]
pub struct TaskHubKernel {
    /// The roots the last scan used; a board with no roots wired keeps them,
    /// because an agent writing a plan does not re-wire the graph.
    roots: Vec<String>,
    /// The mid-run requests seen so far.
    pending: PendingDecisions,
    /// The board the summary line was written from.
    last_board: Value,
}

impl TaskHubKernel {
    /// Read every plan the roots hold, as board rows.
    fn read_rows(&self, cx: &SilkCx<'_>) -> Vec<BoardRow> {
        scan_roots(&self.roots)
            .into_iter()
            .map(|(root, row)| match plan_store::load(&row.db_path, cx.runtime()) {
                Ok(Some(plan)) => BoardRow {
                    root,
                    db_path: row.db_path,
                    label: row.label,
                    plan_id: plan.plan_id.clone(),
                    goal: plan.goal.text.clone(),
                    updated_at: plan.updated_at.clone(),
                    tasks: plan.tasks.len(),
                    open_tasks: plan_store::open_task_ids(&plan).len(),
                    revision: Some(plan.revision),
                    actors: actors_of(&plan),
                    lanes: lane_of(&plan),
                    error: None,
                },
                // The file opened and holds no plan: Python's own wording for
                // it, and still a lane — the count must not shrink.
                Ok(None) => BoardRow {
                    error: Some("the plan file did not open".to_string()),
                    ..BoardRow::unread(&root, &row.label, &row.db_path, String::new())
                },
                // Python's rule for a plan file that will not open.
                Err(error) => BoardRow::unread(&root, &row.label, &row.db_path, error),
            })
            .collect()
    }

    /// `2 plan(s) · 5 open · 3 agent(s) · 1 waiting on you`.
    fn summary_text(&self, data: &Value) -> String {
        let waiting = match self.pending.count() {
            0 => String::new(),
            count => format!(" · {count} waiting on you"),
        };
        format!(
            "{} plan(s) · {} open · {} agent(s){waiting}",
            data.get("plan_count").and_then(Value::as_u64).unwrap_or(0),
            data.get("open_tasks").and_then(Value::as_u64).unwrap_or(0),
            data.get("actors").and_then(Value::as_array).map(Vec::len).unwrap_or(0),
        )
    }
}

impl SilkKernel for TaskHubKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let roots = inputs.paths("roots")?;
        if !roots.is_empty() {
            self.roots = roots;
        }
        // A dict wired straight into `event` (rather than streamed) still
        // counts; the sink's stream path is the usual one.
        let event = inputs.get("event").cloned();
        self.pending.record(event.as_ref());

        let data = board(self.read_rows(cx));
        self.last_board = data.clone();
        cx.display("board", json!(render_board(&data)));
        cx.display("summary", json!(self.summary_text(&data)));
        Ok(Outputs::new().with("plans_json", data).with("pending", json!(self.pending.count())))
    }

    /// Rescan: plans move because *agents* write to them, not because this
    /// node's inputs changed, so a hub with no way to re-read would go stale the
    /// moment the graph settled.
    fn on_action(&mut self, action: &str, _cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        if action == RESCAN {
            return Ok(ActionOutcome::Reevaluate);
        }
        Ok(ActionOutcome::Continue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn compute(kernel: &mut TaskHubKernel, inputs: PortValues) -> (Value, i64, String, String) {
        let mut sink = RecordingSink::new();
        let (plans, pending) = {
            let mut cx = SilkCx::detached("uid-hub", &mut sink);
            let outputs = kernel.compute(&inputs, &mut cx).expect("a board never fails its node");
            (
                outputs.get("plans_json").cloned().unwrap_or(Value::Null),
                outputs.get("pending").and_then(Value::as_i64).unwrap_or(-1),
            )
        };
        let board = sink.last_display("board").and_then(Value::as_str).unwrap_or("").to_string();
        let summary = sink.last_display("summary").and_then(Value::as_str).unwrap_or("").to_string();
        (plans, pending, board, summary)
    }

    #[test]
    fn no_roots_is_an_empty_board_and_pythons_words() {
        let mut kernel = TaskHubKernel::default();
        let (plans, pending, board, summary) = compute(&mut kernel, PortValues::new());
        assert_eq!(plans["plan_count"], 0);
        assert_eq!(pending, 0);
        assert!(board.starts_with("*No plans under these roots yet.*"), "{board}");
        assert_eq!(summary, "0 plan(s) · 0 open · 0 agent(s)");
    }

    #[test]
    fn a_plan_the_runtime_could_not_read_is_a_lane_with_its_error() {
        // A temporary root with one plan file: with no runtime the read fails,
        // and Python's rule is that the lane says so rather than vanishing.
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("plan-alpha.macrame"), b"").unwrap();
        let mut kernel = TaskHubKernel::default();
        let inputs = PortValues::new().with("roots", json!([root.path().display().to_string()]));
        let (plans, _pending, board, summary) = compute(&mut kernel, inputs);
        assert_eq!(plans["plan_count"], 1);
        assert_eq!(plans["plans"][0]["label"], "plan-alpha");
        assert_eq!(plans["plans"][0]["error"], plan_store::NO_RUNTIME);
        assert!(board.contains("> :warning: "), "{board}");
        assert!(board.contains("### plan-alpha — *no goal yet*"), "{board}");
        assert_eq!(summary, "1 plan(s) · 0 open · 0 agent(s)");
    }

    #[test]
    fn the_roots_are_kept_when_nothing_is_wired_the_second_time() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("plan-alpha.macrame"), b"").unwrap();
        let mut kernel = TaskHubKernel::default();
        let _ =
            compute(&mut kernel, PortValues::new().with("roots", json!([root.path().display().to_string()])));
        let (plans, _pending, _board, _summary) = compute(&mut kernel, PortValues::new());
        assert_eq!(plans["plan_count"], 1, "the scan remembers its roots");
    }

    #[test]
    fn a_history_ledger_is_not_a_plan() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("history.macrame"), b"").unwrap();
        std::fs::write(root.path().join("notes.txt"), b"").unwrap();
        let mut kernel = TaskHubKernel::default();
        let inputs = PortValues::new().with("roots", json!([root.path().display().to_string()]));
        let (plans, _pending, _board, _summary) = compute(&mut kernel, inputs);
        assert_eq!(plans["plan_count"], 0);
    }

    #[test]
    fn two_overlapping_roots_are_one_lane_each() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("plan-a.macrame"), b"").unwrap();
        let nested = root.path().join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        let rows = scan_roots(&[
            root.path().display().to_string(),
            root.path().display().to_string(),
            nested.display().to_string(),
        ]);
        assert_eq!(rows.len(), 1, "{rows:?}");
    }

    #[test]
    fn decision_requests_are_counted_and_never_answered() {
        let mut pending = PendingDecisions::default();
        assert!(
            pending.record(Some(&json!({"type": "decision.request", "decision_id": "d1", "run_id": "r1"})))
        );
        assert!(pending
            .record(Some(&json!({"type": "decision.request", "correlation_id": "d2", "run_id": "r1"}))));
        assert!(!pending.record(Some(&json!({"type": "tool.call"}))), "not a decision");
        assert_eq!(pending.count(), 2);
        assert_eq!(pending.waiting(), vec!["d1", "d2"]);
        assert!(pending.record(Some(&json!({"type": "decision.response", "decision_id": "d1"}))));
        assert_eq!(pending.count(), 1);
        // A run that ends clears whatever it still had outstanding.
        assert!(pending.record(Some(&json!({"type": "run.finished", "run_id": "r1"}))));
        assert_eq!(pending.count(), 0);
    }

    #[test]
    fn a_request_with_no_correlation_still_counts_against_its_run() {
        let mut pending = PendingDecisions::default();
        assert!(pending.record(Some(&json!({"type": "decision.request", "run_id": "r9"}))));
        assert_eq!(pending.waiting(), vec!["r9"]);
    }

    #[test]
    fn the_summary_counts_the_agents_waiting() {
        let mut kernel = TaskHubKernel::default();
        let inputs =
            PortValues::new().with("event", json!({"type": "decision.request", "decision_id": "d1"}));
        let (_plans, pending, _board, summary) = compute(&mut kernel, inputs);
        assert_eq!(pending, 1);
        assert_eq!(summary, "0 plan(s) · 0 open · 0 agent(s) · 1 waiting on you");
    }

    #[test]
    fn the_board_renders_one_section_per_plan_and_lane() {
        let data = json!({
            "plans": [{
                "label": "plan-alpha", "goal": "ship it", "open_tasks": 1, "tasks": 2, "revision": 4,
                "actors": ["planner", "worker1"],
                "lanes": {
                    "blocked": [], "in_progress": [{"id": "t1", "title": "work", "status": "in_progress",
                                                    "actor": "worker1", "note": ""}],
                    "pending": [], "done": [], "dropped": [],
                },
            }],
            "plan_count": 1, "open_tasks": 1, "actors": ["planner", "worker1"],
        });
        assert_eq!(
            render_board(&data),
            "**1 plan(s)** · **1 open** · 2 agent(s): planner, worker1\n\
             \n\
             ### plan-alpha — ship it\n\
             `1/2 open` · rev 4 · planner, worker1\n\
             \n\
             **:hourglass_flowing_sand: in_progress** (1)\n\
             - work — *worker1*"
        );
    }

    #[test]
    fn a_plan_with_no_actor_is_shown_as_unclaimed() {
        let data = json!({"plans": [{"label": "p", "goal": "", "actors": [], "lanes": {}}],
                          "plan_count": 1, "open_tasks": 0, "actors": []});
        let board = render_board(&data);
        assert!(board.contains("`0/0 open` · rev 0 · unclaimed"), "{board}");
        assert!(board.contains("### p — *no goal yet*"), "{board}");
    }

    #[test]
    fn the_rescan_action_asks_for_another_evaluation() {
        let mut kernel = TaskHubKernel::default();
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-hub", &mut sink);
        assert_eq!(kernel.on_action(RESCAN, &mut cx).unwrap(), ActionOutcome::Reevaluate);
        assert_eq!(kernel.on_action("something-else", &mut cx).unwrap(), ActionOutcome::Continue);
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = TaskHubKernel::declaration();
        assert_eq!(declaration["kind"], "silk.task_hub");
        assert_eq!(declaration["meta"]["supersedes"][0], "SilkTaskHubNode");
    }
}
