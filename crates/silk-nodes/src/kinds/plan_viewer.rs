// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.plan_viewer` (§15.1 row 12): `SilkPlanViewerNode`, form **D**.
//!
//! The display **and** graph-composition surface for the agent task tracker: it
//! shows the current plan and exposes it as first-class graph values on three
//! output ports — `plan_json` (a snapshot), `plan_text` (markdown) and
//! `plan_html` (rendered HTML, `null` until a renderer is linked; see
//! `kinds::plan_store`). Wire any of them into a normal Write node to persist on
//! the graph's terms, or leave them unconnected: the store is the source of
//! truth and everything here is a projection.
//!
//! ## Three ways in, first that yields a plan wins
//!
//! 1. an explicit `plan` snapshot on its port (e.g. routed from a plan event);
//! 2. the `plan_ref` a Silk Plan node emits (D23) — this outranks a bare root,
//!    because that is the point of the reference: a root only says *where* to
//!    look, and looking picks the newest plan there, which is the wrong plan as
//!    soon as a second one exists;
//! 3. a `root` working directory, whose plan is `<root>/ledger.macrame`.
//!
//! ## Sign-off actions
//!
//! §15.1's row names "sign-off `Action`s" for this node. There are none to port:
//! D31–D33 deleted parked sign-off, so a task change is decided during the turn
//! on the run's decision seam, and D59 keeps live requests with the node that
//! asked. V6's only button was Refresh, and that is the action here — it asks for
//! another evaluation, which re-reads the plan out of band.
//!
//! ## What differs from V6, and why
//!
//! * **No plan means Python's placeholder**, and the three ports are `null` — the
//!   same answer Python gave for a root it could not read.
//! * **Under that placeholder, a plan that was named says why.** Python caught
//!   the store error and logged it at `debug`, which on a canvas is nowhere:
//!   `_No plan yet…_` then `> reading a plan needs Silk's runtime …`. The ports
//!   are unchanged (still `null`), so a Write node downstream sees what Python's
//!   did.
//! * **`plan_html` is `null`**: see `kinds::plan_store` — Python's own answer
//!   without `mordant`.

use serde_json::{json, Value};

use crate::kernel::{ActionOutcome, NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::parse_declaration;
use super::plan_store;
use super::task::PlanRef;
use super::wire_value;
use crate::migrate::plan_viewer as migrate;

/// The kind's declaration (`declarations/silk.plan_viewer.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.plan_viewer.json");

/// The action control that re-reads the plan.
pub const REFRESH: &str = "btn_refresh";

/// The display control the plan is shown on.
const VIEW: &str = "view";

/// `silk.plan_viewer`'s registry entry.
pub const ENTRY: KindEntry = KindEntry {
    id: "silk.plan_viewer",
    declaration: DECLARATION,
    make: new_kernel,
    migrate: migrate_state,
    supersedes: &["SilkPlanViewerNode"],
    dropped_ports: &[],
    renamed_ports: &[],
};

/// A new `silk.plan_viewer` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(PlanViewerKernel::default())
}

/// §18's V6 migration for this kind, in `migrate::plan_viewer`.
pub fn migrate_state(from_version: u32, state: Value) -> Value {
    migrate::migrate_state(from_version, &state)
}

/// A `silk_plan` value as a reference: Python's `PlanRef.coerce` for a map.
///
/// A bare string is a root (V6 accepted one), `null`/`{}`/`""` is no reference,
/// and anything else is a value this kind does not read — the port's validator
/// has already refused it, so there is nothing to report here. Nothing is
/// trimmed: Python kept the string it was given, and a path is not a place to
/// be helpful.
pub fn coerce(value: &Value) -> Option<PlanRef> {
    match value {
        Value::Null => None,
        Value::String(root) if !root.is_empty() => Some(PlanRef { root: root.clone(), ..PlanRef::default() }),
        Value::Object(map) if !map.is_empty() => {
            let text = |key: &str| map.get(key).and_then(Value::as_str).unwrap_or_default().to_string();
            Some(PlanRef {
                root: text("root"),
                db_path: text("db_path"),
                plan_id: text("plan_id"),
                label: text("label"),
            })
        }
        _ => None,
    }
}

/// A plan snapshot arriving on the `plan` port, when it is one.
///
/// Python's test, kept: something named in it — a goal, tasks, or a plan id — or
/// it is not a plan and the viewer keeps looking.
fn snapshot(value: &Value) -> Option<silk_ledger::Plan> {
    let map = value.as_object()?;
    let named = |key: &str| wire_value::truthy_field(map, key);
    if !(named("goal") || named("tasks") || named("plan_id")) {
        return None;
    }
    Some(plan_store::from_json(value))
}

/// Why a named file was not read: the one store this build has.
fn sqlite_plan(path: &str) -> String {
    format!(
        "'{path}' is a SQLite plan; this build reads the ledger store (R5: `silk-cli migrate \
         tasks` converts one)"
    )
}

/// The kernel.
#[derive(Debug, Default)]
pub struct PlanViewerKernel {
    /// The last working directory that yielded a plan: a bare `root` is a
    /// fallback, and a re-evaluation with nothing wired keeps it (Python's
    /// `_root`).
    root: Option<String>,
    /// The last reference that arrived on `plan_ref`.
    plan_ref: Option<PlanRef>,
    /// Why the last read failed, for the placeholder to say.
    note: Option<String>,
}

impl PlanViewerKernel {
    /// The first source that yields a plan wins (Python's `_resolve_plan`).
    fn resolve(
        &mut self,
        inputs: &PortValues,
        runtime: Option<&silk_runtime::SilkRuntime>,
    ) -> Option<silk_ledger::Plan> {
        if let Some(plan) = inputs.get("plan").and_then(snapshot) {
            self.note = None;
            return Some(plan);
        }
        // A reference with neither a file nor a root names nothing, so it is
        // not a source at all (Python's `is_explicit or reference.root`).
        if let Some(reference) =
            self.plan_ref.clone().filter(|ref_| ref_.is_explicit() || !ref_.root.is_empty())
        {
            if reference.is_explicit() && !reference.db_path.ends_with(".macrame") {
                // A plan file this build cannot open is not a reason to fall
                // through to a *different* plan: the reference was explicit.
                self.note = Some(sqlite_plan(&reference.db_path));
                return None;
            }
            let read = if reference.is_explicit() {
                plan_store::load(&reference.db_path, runtime)
            } else {
                // A reference with a root and no file names the root's newest
                // plan — which is also the third source, so there is nothing to
                // fall through to either.
                plan_store::newest_in(&reference.root, runtime)
            };
            return match read {
                Ok(Some(plan)) => {
                    self.note = None;
                    Some(plan)
                }
                // The file opened and holds no plan, so a *different* plan is
                // not the answer either (Python returned here too).
                Ok(None) => None,
                Err(error) => {
                    // A bad reference must not crash an evaluation, and must not
                    // silently show another plan either.
                    self.note = Some(error);
                    None
                }
            };
        }
        let root = self.root.clone()?;
        match plan_store::newest_in(&root, runtime) {
            Ok(plan) => {
                if plan.is_some() {
                    self.note = None;
                }
                plan
            }
            Err(error) => {
                self.note = Some(error);
                None
            }
        }
    }

    /// What the `view` display shows: the markdown, or the placeholder — and
    /// under the placeholder, why a plan that was named could not be read.
    fn display_text(markdown: Option<&str>, note: Option<&str>) -> String {
        match (markdown, note) {
            (Some(markdown), _) => markdown.to_string(),
            (None, Some(note)) => format!("{}\n\n> {note}", plan_store::PLACEHOLDER),
            (None, None) => plan_store::PLACEHOLDER.to_string(),
        }
    }
}

impl SilkKernel for PlanViewerKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        // A root that is not text is not a reason to lose the one we had
        // (Python logs it and keeps `_root`).
        if let Ok(root) = inputs.text("root") {
            if !root.is_empty() {
                self.root = Some(root);
            }
        }
        if let Some(reference) = inputs.get("plan_ref").and_then(coerce) {
            self.plan_ref = Some(reference);
        }

        let plan = self.resolve(inputs, cx.runtime());
        let Some(plan) = plan else {
            let shown = Self::display_text(None, self.note.as_deref());
            cx.display(VIEW, json!(shown));
            return Ok(Outputs::new()
                .with("plan_json", Value::Null)
                .with("plan_text", Value::Null)
                .with("plan_html", Value::Null));
        };

        let markdown = plan_store::render_markdown(&plan);
        cx.display(VIEW, json!(Self::display_text(Some(&markdown), None)));
        Ok(Outputs::new()
            .with("plan_json", plan_store::to_json(&plan))
            .with("plan_text", json!(markdown))
            // No renderer is linked: Python's answer without `mordant`.
            .with("plan_html", Value::Null))
    }

    /// Refresh: re-read the plan the viewer is pointing at.
    fn on_action(&mut self, action: &str, _cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        if action == REFRESH {
            return Ok(ActionOutcome::Reevaluate);
        }
        Ok(ActionOutcome::Continue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::RecordingSink;

    fn compute(kernel: &mut PlanViewerKernel, inputs: PortValues) -> (Outputs, String) {
        let mut sink = RecordingSink::new();
        let outputs = {
            let mut cx = SilkCx::detached("uid-plan", &mut sink);
            kernel.compute(&inputs, &mut cx).expect("a viewer never fails its node")
        };
        (outputs, sink.last_display(VIEW).and_then(Value::as_str).unwrap_or("").to_string())
    }

    fn snapshot_value() -> Value {
        json!({
            "plan_id": "p1", "revision": 2, "updated_at": "t9",
            "goal": {"text": "ship the viewers"},
            "tasks": [{"id": "t1", "title": "draw it", "status": "in_progress", "order": 1,
                       "claimed_by": "worker1"}],
        })
    }

    #[test]
    fn a_snapshot_on_the_port_is_shown_and_emitted() {
        let mut kernel = PlanViewerKernel::default();
        let (outputs, view) = compute(&mut kernel, PortValues::new().with("plan", snapshot_value()));
        // The port carries the plan's *canonical* snapshot, not the map that
        // arrived: Python's `plan_to_json(plan_from_json(v))` is what it did too.
        let emitted = outputs.get("plan_json").cloned().unwrap();
        assert_eq!(emitted, plan_store::to_json(&plan_store::from_json(&snapshot_value())));
        assert_eq!(emitted["plan_id"], "p1");
        assert_eq!(emitted["tasks"][0]["claimed_by"], "worker1");
        assert!(outputs
            .get("plan_text")
            .and_then(Value::as_str)
            .unwrap()
            .starts_with("# Plan: ship the viewers"));
        assert_eq!(outputs.get("plan_html"), Some(&Value::Null), "no renderer is linked");
        assert!(view.starts_with("# Plan: ship the viewers"), "{view}");
    }

    #[test]
    fn nothing_to_show_is_pythons_placeholder_and_three_nulls() {
        let mut kernel = PlanViewerKernel::default();
        let (outputs, view) = compute(&mut kernel, PortValues::new());
        assert_eq!(view, plan_store::PLACEHOLDER);
        for port in ["plan_json", "plan_text", "plan_html"] {
            assert_eq!(outputs.get(port), Some(&Value::Null), "{port}");
        }
    }

    #[test]
    fn a_root_with_no_runtime_says_what_the_read_needed() {
        let root = tempfile::tempdir().unwrap();
        let mut kernel = PlanViewerKernel::default();
        let inputs = PortValues::new().with("root", root.path().display().to_string());
        let (_outputs, view) = compute(&mut kernel, inputs);
        assert!(view.starts_with(plan_store::PLACEHOLDER), "{view}");
        assert!(view.contains(&format!("> {}", plan_store::NO_RUNTIME)), "{view}");
    }

    #[test]
    fn a_root_that_is_not_text_keeps_the_one_we_had() {
        let root = tempfile::tempdir().unwrap();
        let mut kernel = PlanViewerKernel::default();
        let _ = compute(&mut kernel, PortValues::new().with("root", root.path().display().to_string()));
        let (outputs, view) = compute(&mut kernel, PortValues::new().with("root", json!({"a": 1})));
        assert_eq!(outputs.get("plan_json"), Some(&Value::Null));
        assert!(view.contains(plan_store::NO_RUNTIME), "the kept root was still read: {view}");
    }

    #[test]
    fn an_empty_plan_dict_is_not_a_plan() {
        assert!(snapshot(&plan_placeholder()).is_none());
        let mut kernel = PlanViewerKernel::default();
        let (outputs, _view) = compute(&mut kernel, PortValues::new().with("plan", plan_placeholder()));
        assert_eq!(outputs.get("plan_json"), Some(&Value::Null));
    }

    fn plan_placeholder() -> Value {
        json!({"db_path": "x", "label": "x"})
    }

    #[test]
    fn a_reference_is_read_rather_than_the_newest_plan() {
        let mut kernel = PlanViewerKernel::default();
        // A reference with no runtime: the read fails, and the note says so
        // rather than the viewer falling back to a root.
        let inputs = PortValues::new()
            .with("root", "/somewhere")
            .with("plan_ref", json!({"root": "/somewhere", "db_path": "/somewhere/plan-a.macrame"}));
        let (_outputs, view) = compute(&mut kernel, inputs);
        assert!(view.contains(plan_store::NO_RUNTIME), "{view}");
    }

    #[test]
    fn a_named_plan_that_holds_nothing_does_not_become_another_plan() {
        // Python returned as soon as the reference was usable: a `root` is *not*
        // consulted for a plan the reference already named, whatever came back.
        // The two sources answer differently here, which is what makes the
        // difference visible.
        let mut kernel = PlanViewerKernel::default();
        let inputs = PortValues::new()
            .with("root", "/somewhere")
            .with("plan_ref", json!({"root": "/somewhere", "db_path": "/somewhere/plan-1.db"}));
        let (_outputs, view) = compute(&mut kernel, inputs);
        assert!(view.contains("is a SQLite plan"), "{view}");
        assert!(!view.contains(plan_store::NO_RUNTIME), "the root was consulted too: {view}");
    }

    #[test]
    fn a_sqlite_plan_is_named_as_one_this_build_cannot_read() {
        let mut kernel = PlanViewerKernel::default();
        let inputs = PortValues::new().with("plan_ref", json!({"root": "/r", "db_path": "/r/plan-1.db"}));
        let (_outputs, view) = compute(&mut kernel, inputs);
        assert!(view.contains("is a SQLite plan"), "{view}");
        assert!(view.contains("`silk-cli migrate tasks`"), "{view}");
    }

    #[test]
    fn a_reference_is_coerced_from_a_map_and_from_a_bare_root() {
        let from_map = coerce(&json!({"root": "/r", "db_path": "/r/plan.macrame", "label": "plan"})).unwrap();
        assert_eq!(from_map.root, "/r");
        assert!(from_map.is_explicit());
        assert_eq!(from_map.label, "plan");
        let from_root = coerce(&json!("/only-a-root")).unwrap();
        assert_eq!(from_root.root, "/only-a-root");
        assert!(!from_root.is_explicit());
        assert!(coerce(&Value::Null).is_none());
        assert!(coerce(&json!({})).is_none());
        assert!(coerce(&json!(7)).is_none());
    }

    #[test]
    fn the_refresh_action_asks_for_another_evaluation() {
        let mut kernel = PlanViewerKernel::default();
        let mut sink = RecordingSink::new();
        let mut cx = SilkCx::detached("uid-plan", &mut sink);
        assert_eq!(kernel.on_action(REFRESH, &mut cx).unwrap(), ActionOutcome::Reevaluate);
        assert_eq!(kernel.on_action("nope", &mut cx).unwrap(), ActionOutcome::Continue);
    }

    #[test]
    fn the_declaration_is_the_one_the_registry_publishes() {
        let declaration = PlanViewerKernel::declaration();
        assert_eq!(declaration["kind"], "silk.plan_viewer");
        assert_eq!(declaration["meta"]["supersedes"][0], "SilkPlanViewerNode");
        assert_eq!(declaration["outputs"].as_array().unwrap().len(), 3);
    }
}
