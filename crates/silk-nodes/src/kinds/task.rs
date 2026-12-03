// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.task` (§15.1 row 10): `SilkTaskNode`, form **D** — a declaration and a
//! kernel, no renderer.
//!
//! The node names the plan agents work on instead of letting the store infer one
//! (spec D23). It emits a `PlanRef` — root, file, plan id, label — which the
//! ToolBox node hands to the task tools and the Plan Viewer reads, so two agents
//! in one directory can no longer cross-discover each other's plans by mtime.
//!
//! Wired: `plan` goes to the ToolBox's `plan` and the Plan Viewer's `plan_ref`.
//! Feed `root_paths` from the folder list that feeds the ToolBox's
//! `sandbox_roots` — *not* the ToolBox's `root_paths`: the ToolBox takes this
//! node's `plan`, so that wire closes a loop, and a loop resolves to the last
//! cached value, which on a first evaluation is no root at all.
//!
//! ## What this kernel does and does not do yet
//!
//! Python's `compute` scans the root for plan files and then opens each one to
//! read its goal and open-task count. This kernel does both — the scan (file
//! names and the `.silk/plan` fallback directory, exactly as
//! `functions/plan_discovery.py` does) and the store read, through
//! `silk-ledger` — so the status line is Python's `<label> · <goal> ·
//! <open>/<total> open`. That read needs the runtime's ledger registry (§5,
//! D62), and a context without one (a CLI, a test) keeps the line the foundation
//! shipped, `<label> · <file>`, rather than reporting `0/0 open` about a plan
//! nobody read. The port value is identical either way, which is what the wire
//! carries and what the fixture harness holds.
//!
//! Two smaller differences, both deliberate:
//!
//! * the extension is always `.macrame`. V6 chose it from the process's backend
//!   (`requested_backend()`), because a SQLite plan and a ledger plan are
//!   different files; in Rust the ledger is the only task store (§7.6, R5), so
//!   there is nothing to choose;
//! * plan files are listed in name order rather than mtime order, so the same
//!   directory gives the same status line on every run. Order only decides which
//!   label is shown first; the unnamed case still leaves the choice to the store.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::parse_declaration;
use super::plan_store;
use crate::migrate::task as migrate;

/// The kind's declaration (`declarations/silk.task.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.task.json");

/// What the plan dropdown offers when no existing plan is chosen.
pub const NEW_PLAN: &str = "(new plan)";

/// The unnamed case: the store's newest plan under the root.
pub const NEWEST: &str = "(newest under root)";

/// The file that is a root's *memory*, not one of its plans (§17).
const HISTORY_STEM: &str = "history";

/// The suffix a plan file has: the ledger is the only task store (§7.6).
const PLAN_SUFFIX: &str = "macrame";

/// `silk.task`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.task",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["SilkTaskNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.task` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(TaskKernel)
}

/// §18's V6 migration for this kind, in `migrate::task`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// One plan file found under a root.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanRow {
    /// The plan's label: the file's stem (`plan-refactor-parser`).
    pub label: String,
    /// The plan file.
    pub db_path: String,
    /// The plan's id inside the store; `""` until the store is read (M-S9b).
    pub plan_id: String,
}

/// A named plan (Python's `PlanRef`, `functions/task_store.py`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlanRef {
    /// The root the plan lives under.
    pub root: String,
    /// The plan file; `""` means "the newest plan under `root`".
    pub db_path: String,
    /// The plan's id inside its file.
    pub plan_id: String,
    /// What a person reads: a file's stem, or `NEW_PLAN`/`NEWEST`.
    pub label: String,
}

impl PlanRef {
    /// Whether this names a file, rather than "newest under the root".
    pub fn is_explicit(&self) -> bool {
        !self.db_path.is_empty()
    }

    /// The port value: Python's `PlanRef.to_dict()`.
    pub fn to_value(&self) -> Value {
        json!({
            "root": self.root,
            "db_path": self.db_path,
            "plan_id": self.plan_id,
            "label": self.label,
        })
    }
}

/// The `silk.task` kernel.
#[derive(Debug, Default)]
pub struct TaskKernel;

impl SilkKernel for TaskKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let (root, choice, name) = match read(inputs) {
            Ok(read) => read,
            Err(error) => {
                // Python's "Invalid input": a status line, not a failed node.
                cx.display("status", json!(format!("Invalid input: {error}.")));
                return Ok(Outputs::new().with("plan", Value::Null));
            }
        };
        if root.is_empty() {
            cx.display(
                "status",
                json!("Connect a root, or the folder list that feeds the ToolBox's sandbox_roots."),
            );
            return Ok(Outputs::new().with("plan", Value::Null));
        }

        let rows = scan(&root);
        let plan = plan_ref(&root, &choice, &name, &rows);
        let chosen = rows.iter().find(|row| row.db_path == plan.db_path);
        let status = match (chosen, plan.is_explicit()) {
            (Some(row), _) => {
                chosen_status(row, plan_store::load(&row.db_path, cx.runtime()).ok().flatten().as_ref())
            }
            (None, true) => format!("{} · new plan, not created yet", plan.label),
            (None, false) => format!(
                "newest of {} plan(s) under the root — shared discovery, not a named plan",
                rows.len()
            ),
        };
        cx.display("status", json!(status));
        Ok(Outputs::new().with("plan", plan.to_value()))
    }
}

/// The line a chosen plan shows.
///
/// With the file read this is Python's line — `<label> · <goal> · <open>/<total>
/// open` — which is the whole point of a Task node: which plan, what it is for,
/// how much of it is left. Without a read (no runtime attached, or a file that
/// will not open) the line names the file instead, because `0/0 open` about a
/// plan nobody could read is a number that means nothing.
fn chosen_status(row: &PlanRow, plan: Option<&silk_ledger::Plan>) -> String {
    let Some(plan) = plan else {
        return format!("{} · {}", row.label, row.db_path);
    };
    format!(
        "{} · {} · {}/{} open",
        row.label,
        if plan.goal.text.is_empty() { "no goal yet" } else { plan.goal.text.as_str() },
        plan_store::open_task_ids(plan).len(),
        plan.tasks.len()
    )
}

/// The wired inputs as `(root, choice, name)`; a non-text value is an error the
/// caller reports as a status line (Python's `text_input` raising `ValueError`).
fn read(inputs: &PortValues) -> Result<(String, String, String), NodeError> {
    let roots = inputs.paths("root_paths")?;
    let root = match roots.first() {
        Some(first) => first.clone(),
        None => inputs.text("root")?,
    };
    let choice = inputs.text("plan_choice")?;
    let name = inputs.text("plan_name")?;
    Ok((root, choice, name))
}

/// The reference these inputs name (D23).
///
/// Three cases, and the third is the one that matters: an existing plan chosen
/// by label is pinned to *its* file, so it stays the same plan when a newer one
/// appears in the same directory. The unnamed case stays unnamed — that is how
/// several agents share one plan on purpose.
pub fn plan_ref(root: &str, choice: &str, name: &str, rows: &[PlanRow]) -> PlanRef {
    let choice = if choice.is_empty() { NEW_PLAN } else { choice };
    if choice == NEWEST {
        return PlanRef { root: root.to_string(), label: NEWEST.to_string(), ..PlanRef::default() };
    }
    if let Some(row) = rows.iter().find(|row| row.label == choice || row.db_path == choice) {
        return PlanRef {
            root: root.to_string(),
            db_path: row.db_path.clone(),
            plan_id: row.plan_id.clone(),
            label: row.label.clone(),
        };
    }
    // A new plan, at a path this node names: naming it is what makes it findable
    // again after a restart, where a generated stem would not be.
    let stem = if name.is_empty() {
        "plan-graph".to_string()
    } else if name.starts_with("plan-") {
        name.to_string()
    } else {
        format!("plan-{name}")
    };
    PlanRef {
        root: root.to_string(),
        db_path: plan_path(root, &stem).display().to_string(),
        label: stem,
        ..PlanRef::default()
    }
}

/// Every plan file under *root*, in name order.
///
/// `functions/plan_discovery.py`'s two directories, and its one exclusion: the
/// root itself, then `.silk/plan`, and never `history.macrame`, which is the
/// same root's memory rather than a plan.
pub fn scan(root: &str) -> Vec<PlanRow> {
    let base = Path::new(root);
    let mut rows = Vec::new();
    for directory in [base.to_path_buf(), base.join(".silk").join("plan")] {
        if !directory.is_dir() {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&directory) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() || !has_suffix(&path, PLAN_SUFFIX) {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
                continue;
            };
            if stem.eq_ignore_ascii_case(HISTORY_STEM) {
                continue;
            }
            rows.push(PlanRow {
                label: stem.to_string(),
                db_path: path.display().to_string(),
                plan_id: String::new(),
            });
        }
    }
    rows.sort_by(|left, right| left.db_path.cmp(&right.db_path));
    rows
}

/// Where a named plan file goes: beside the root, else under `.silk/plan`.
fn plan_path(root: &str, stem: &str) -> PathBuf {
    let base = Path::new(root);
    let file = format!("{stem}.{PLAN_SUFFIX}");
    if writable_dir(base) {
        base.join(file)
    } else {
        base.join(".silk").join("plan").join(file)
    }
}

/// Whether *path* is a directory this process can write in (Python's
/// `SqliteTaskStore._writable_dir`, which creates it first).
fn writable_dir(path: &Path) -> bool {
    if std::fs::create_dir_all(path).is_err() {
        return false;
    }
    std::fs::metadata(path).map(|meta| meta.is_dir() && !meta.permissions().readonly()).unwrap_or(false)
}

/// Whether *path*'s extension is *suffix*, ignoring case (`PLAN.MACRAME`).
fn has_suffix(path: &Path, suffix: &str) -> bool {
    path.extension().and_then(|ext| ext.to_str()).is_some_and(|ext| ext.eq_ignore_ascii_case(suffix))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn compute(inputs: PortValues) -> (Value, String) {
        let mut sink = RecordingSink::new();
        let plan = {
            let mut cx = SilkCx::detached("uid-task", &mut sink);
            TaskKernel
                .compute(&inputs, &mut cx)
                .expect("a scan of a temporary root does not fail")
                .get("plan")
                .cloned()
                .unwrap_or(Value::Null)
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (plan, status)
    }

    fn root_with_plans() -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("plan-alpha.macrame"), b"").unwrap();
        std::fs::write(root.path().join("history.macrame"), b"").unwrap();
        std::fs::write(root.path().join("notes.txt"), b"").unwrap();
        let nested = root.path().join(".silk").join("plan");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("plan-beta.macrame"), b"").unwrap();
        root
    }

    #[test]
    fn no_root_shows_the_python_status_and_emits_no_plan() {
        let (plan, status) = compute(PortValues::new());
        assert!(plan.is_null());
        assert_eq!(status, "Connect a root, or the folder list that feeds the ToolBox's sandbox_roots.");
    }

    #[test]
    fn the_folder_list_wins_over_the_root_text() {
        let root = root_with_plans();
        let inputs = PortValues::new()
            .with("root", "/nowhere")
            .with("root_paths", json!([root.path().display().to_string()]));
        let (plan, status) = compute(inputs);
        assert_eq!(plan["root"], json!(root.path().display().to_string()));
        assert_eq!(plan["label"], "plan-graph");
        assert!(plan["db_path"].as_str().unwrap().ends_with("plan-graph.macrame"), "{status}");
        assert!(status.ends_with("plan-graph · new plan, not created yet"), "{status}");
    }

    #[test]
    fn a_plan_named_by_label_is_pinned_to_its_own_file() {
        let root = root_with_plans();
        let inputs = PortValues::new()
            .with("root_paths", json!([root.path().display().to_string()]))
            .with("plan_choice", "plan-alpha");
        let (plan, status) = compute(inputs);
        assert!(plan["db_path"].as_str().unwrap().ends_with("plan-alpha.macrame"));
        assert_eq!(plan["label"], "plan-alpha");
        assert_eq!(plan["plan_id"], "");
        assert!(status.starts_with("plan-alpha · "), "{status}");
    }

    #[test]
    fn a_plan_in_the_fallback_directory_is_found_too() {
        let root = root_with_plans();
        let inputs = PortValues::new()
            .with("root_paths", json!([root.path().display().to_string()]))
            .with("plan_choice", "plan-beta");
        let (plan, _status) = compute(inputs);
        assert!(plan["db_path"].as_str().unwrap().contains(".silk"), "{}", plan["db_path"]);
    }

    #[test]
    fn the_unnamed_case_stays_unnamed() {
        let root = root_with_plans();
        let inputs = PortValues::new()
            .with("root_paths", json!([root.path().display().to_string()]))
            .with("plan_choice", NEWEST);
        let (plan, status) = compute(inputs);
        assert_eq!(plan["db_path"], "");
        assert_eq!(plan["label"], NEWEST);
        assert_eq!(status, "newest of 2 plan(s) under the root — shared discovery, not a named plan");
    }

    #[test]
    fn a_named_new_plan_gets_the_plan_prefix() {
        let root = root_with_plans();
        let inputs = PortValues::new()
            .with("root_paths", json!([root.path().display().to_string()]))
            .with("plan_name", "refactor-parser");
        let (plan, _status) = compute(inputs);
        assert_eq!(plan["label"], "plan-refactor-parser");
    }

    #[test]
    fn a_value_that_is_not_text_is_a_status_line_not_a_failure() {
        let inputs = PortValues::new().with("root", json!({"a": 1}));
        let (plan, status) = compute(inputs);
        assert!(plan.is_null());
        assert_eq!(status, "Invalid input: 'root' needs text, got a map.");
    }

    #[test]
    fn the_history_ledger_is_not_a_plan() {
        let root = root_with_plans();
        let rows = scan(&root.path().display().to_string());
        assert_eq!(
            rows.iter().map(|row| row.label.as_str()).collect::<Vec<_>>(),
            vec!["plan-beta", "plan-alpha"],
            "name order, and no history.macrame: {rows:?}"
        );
    }

    #[test]
    fn a_chosen_plan_read_from_its_file_shows_pythons_line() {
        let row = PlanRow {
            label: "plan-alpha".into(),
            db_path: "/r/plan-alpha.macrame".into(),
            plan_id: String::new(),
        };
        let plan = plan_store::from_json(&serde_json::json!({
            "goal": {"text": "ship the kinds"},
            "tasks": [
                {"id": "t1", "title": "a", "status": "done", "order": 1},
                {"id": "t2", "title": "b", "status": "pending", "order": 2},
                {"id": "t3", "title": "c", "status": "blocked", "order": 3},
            ],
        }));
        assert_eq!(chosen_status(&row, Some(&plan)), "plan-alpha · ship the kinds · 2/3 open");
        // A plan with no goal says so, as Python's `or 'no goal yet'` did.
        let empty = plan_store::from_json(&serde_json::json!({}));
        assert_eq!(chosen_status(&row, Some(&empty)), "plan-alpha · no goal yet · 0/0 open");
        // And with nothing read, the line names the file rather than inventing a
        // count.
        assert_eq!(chosen_status(&row, None), "plan-alpha · /r/plan-alpha.macrame");
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = TaskKernel::declaration();
        assert_eq!(declaration["kind"], "silk.task");
        assert_eq!(declaration["meta"]["supersedes"][0], "SilkTaskNode");
    }
}
