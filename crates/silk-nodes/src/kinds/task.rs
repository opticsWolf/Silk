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
//! read its goal and open-task count. A workspace now has one session database
//! (`<root>/.silk/session.okf`, D3) holding its one plan, so this kernel
//! reads that plan through `silk-ledger` and shows the status line
//! `<label> · <goal> · <open>/<total> open`. That read needs the runtime's
//! ledger registry (§5, D62), and a context without one (a CLI, a test) keeps
//! the line the foundation shipped, `<label> · <file>`, rather than reporting
//! `0/0 open` about a plan nobody read. The port value is identical either
//! way, which is what the wire carries and what `fixtures/v7/`'s toolbox graph
//! wires.

use serde_json::{json, Value};
use silk_ledger::LedgerKind;

use crate::kernel::{NodeError, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::plan_store;

/// The kind's declaration (`declarations/silk.task.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.task.json");

/// What the plan dropdown offers when no existing plan is chosen.
pub const NEW_PLAN: &str = "(new plan)";

/// The unnamed case: the store's newest plan under the root.
pub const NEWEST: &str = "(newest under root)";

/// `silk.task`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.task", declaration: DECLARATION, make: new_kernel };

/// A new `silk.task` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(TaskKernel)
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

descriptor_node! {
    /// The `silk.task` kernel.
    TaskKernel = DECLARATION, "plan", |inputs: &PortValues, cx: &mut SilkCx<'_>| {
        let (root, choice, name) = match read(inputs) {
            Ok(read) => read,
            Err(error) => {
                // Python's "Invalid input": a status line, not a failed node.
                return Ok((format!("Invalid input: {error}."), Value::Null));
            }
        };
        if root.is_empty() {
            return Ok((
                "Connect a root, or the folder list that feeds the ToolBox's sandbox_roots."
                    .to_string(),
                Value::Null,
            ));
        }

        let rows = scan(&root);
        let plan = plan_ref(&root, &choice, &name, &rows);
        let chosen = rows.iter().find(|row| row.db_path == plan.db_path);
        let status = match (chosen, plan.is_explicit()) {
            (Some(row), _) => chosen_status(row, plan_store::load(&row.db_path, cx).ok().flatten().as_ref()),
            (None, true) => format!("{} · new plan, not created yet", plan.label),
            (None, false) => format!(
                "newest of {} plan(s) under the root — shared discovery, not a named plan",
                rows.len()
            ),
        };
        Ok((status, plan.to_value()))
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
    let choice = match choice {
        "" | "new_plan" => NEW_PLAN,
        "newest_under_root" => NEWEST,
        other => other,
    };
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
    // A new plan lives in the workspace's one session database; the label is
    // the plan's name, and naming it is what keeps it findable on the node.
    let stem = if choice == "default" {
        "default".to_string()
    } else if name.is_empty() {
        "plan-graph".to_string()
    } else if name.starts_with("plan-") {
        name.to_string()
    } else {
        format!("plan-{name}")
    };
    PlanRef {
        root: root.to_string(),
        db_path: LedgerKind::Tasks.path_in(root).display().to_string(),
        label: stem,
        ..PlanRef::default()
    }
}

/// The one plan row under *root*: its session database, when it exists.
///
/// There are no per-plan files to scan any more (D3): a workspace's plan is
/// the `default` plan inside `<root>/.silk/session.okf`.
pub fn scan(root: &str) -> Vec<PlanRow> {
    let path = LedgerKind::Tasks.path_in(root);
    if !path.is_file() {
        return Vec::new();
    }
    vec![PlanRow {
        label: "default".to_string(),
        db_path: path.display().to_string(),
        plan_id: String::new(),
    }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kinds::samples;

    fn compute(inputs: PortValues) -> (Value, String) {
        samples::described(&mut TaskKernel, inputs, "uid-task", "plan")
    }

    /// A root with a workspace session database already present.
    fn root_with_session() -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        let silk = root.path().join(".silk");
        std::fs::create_dir_all(&silk).unwrap();
        std::fs::write(silk.join("session.okf"), b"").unwrap();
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
        let root = tempfile::tempdir().unwrap();
        let inputs = PortValues::new()
            .with("root", "/nowhere")
            .with("root_paths", json!([root.path().display().to_string()]));
        let (plan, status) = compute(inputs);
        assert_eq!(plan["root"], json!(root.path().display().to_string()));
        assert_eq!(plan["label"], "plan-graph");
        let db_path = plan["db_path"].as_str().unwrap();
        assert!(db_path.contains(".silk") && db_path.ends_with("session.okf"), "{status}");
        assert!(status.ends_with("plan-graph · new plan, not created yet"), "{status}");
    }

    #[test]
    fn a_plan_named_by_label_is_pinned_to_the_session_database() {
        let root = root_with_session();
        let inputs = PortValues::new()
            .with("root_paths", json!([root.path().display().to_string()]))
            .with("plan_choice", "default");
        let (plan, status) = compute(inputs);
        assert!(plan["db_path"].as_str().unwrap().ends_with("session.okf"), "{}", plan["db_path"]);
        assert_eq!(plan["label"], "default");
        assert_eq!(plan["plan_id"], "");
        assert!(status.starts_with("default · "), "{status}");
    }

    #[test]
    fn a_root_without_a_session_database_points_at_its_session_path() {
        let root = tempfile::tempdir().unwrap();
        let inputs = PortValues::new()
            .with("root_paths", json!([root.path().display().to_string()]))
            .with("plan_choice", "default");
        let (plan, _status) = compute(inputs);
        assert!(plan["db_path"].as_str().unwrap().contains(".silk"), "{}", plan["db_path"]);
        assert_eq!(plan["label"], "default");
    }

    #[test]
    fn the_unnamed_case_stays_unnamed() {
        let root = root_with_session();
        let inputs = PortValues::new()
            .with("root_paths", json!([root.path().display().to_string()]))
            .with("plan_choice", "newest_under_root");
        let (plan, status) = compute(inputs);
        assert_eq!(plan["db_path"], "");
        assert_eq!(plan["label"], NEWEST);
        assert_eq!(status, "newest of 1 plan(s) under the root — shared discovery, not a named plan");
    }

    #[test]
    fn the_new_plan_token_is_the_unnamed_case() {
        let root = tempfile::tempdir().unwrap();
        let inputs = PortValues::new()
            .with("root_paths", json!([root.path().display().to_string()]))
            .with("plan_choice", "new_plan");
        let (plan, status) = compute(inputs);
        assert_eq!(plan["label"], "plan-graph");
        assert!(status.ends_with("plan-graph · new plan, not created yet"), "{status}");
    }

    #[test]
    fn a_named_new_plan_gets_the_plan_prefix() {
        let root = tempfile::tempdir().unwrap();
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
    fn a_root_without_a_session_database_has_no_plans() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("plan-alpha.macrame"), b"").unwrap();
        assert!(scan(&root.path().display().to_string()).is_empty());
    }

    #[test]
    fn a_session_database_is_one_plan_named_default() {
        let root = root_with_session();
        let rows = scan(&root.path().display().to_string());
        assert_eq!(rows.iter().map(|row| row.label.as_str()).collect::<Vec<_>>(), vec!["default"]);
        assert!(rows[0].db_path.ends_with("session.okf"));
    }

    #[test]
    fn a_chosen_plan_read_from_its_file_shows_pythons_line() {
        let row = PlanRow {
            label: "default".into(),
            db_path: "/r/.silk/session.okf".into(),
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
        assert_eq!(chosen_status(&row, Some(&plan)), "default · ship the kinds · 2/3 open");
        // A plan with no goal says so, as Python's `or 'no goal yet'` did.
        let empty = plan_store::from_json(&serde_json::json!({}));
        assert_eq!(chosen_status(&row, Some(&empty)), "default · no goal yet · 0/0 open");
        // And with nothing read, the line names the file rather than inventing a
        // count.
        assert_eq!(chosen_status(&row, None), "default · /r/.silk/session.okf");
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = TaskKernel::declaration();
        assert_eq!(declaration["kind"], "silk.task");
        assert!(
            declaration["meta"].get("supersedes").is_none(),
            "SilkTaskNode: a v7 declaration aliases no V6 class"
        );
    }
}
