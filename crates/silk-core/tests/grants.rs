// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Grants (D10, D34, D35, D77): project scoping, the `Floor::Load` veto
//! from both sides, run-scoped grants dying with their run, and the
//! `project == ""` shims `silk-runtime` still calls.

use std::sync::Arc;

use serde_json::json;
use silk_core::{
    ApprovalPolicy, BatchCtx, Decision, DecisionScope, Floor, FnTool, Grant, GrantStore, MemoryGrantBackend,
    Tool, ToolBox, ToolCtx, ToolRegistry,
};
use silk_wire::{ToolCall, ToolResult};

const PROJECT: &str = r"C:\work\garden";
const OTHER: &str = r"C:\work\bank";

fn store() -> Arc<GrantStore> {
    Arc::new(GrantStore::default())
}

fn allow_always(store: &GrantStore, project: &str, tool: &str) -> Grant {
    store
        .grant_scoped(project, "run-a", tool, Floor::Mutating, &Decision::AllowAlways, "tester", "n")
        .expect("an in-memory grant cannot fail")
        .expect("AllowAlways writes a standing grant")
}

#[test]
fn a_standing_grant_is_scoped_to_its_project() {
    let store = store();
    let grant = allow_always(&store, PROJECT, "write_file");

    assert_eq!(grant.tool_name, "write_file");
    assert_eq!(grant.project, PROJECT);
    assert!(grant.granted_at > 0.0, "granted_at is stamped when the caller leaves it unset");
    assert!(grant.granted_by == "tester" && grant.note == "n");

    assert!(store.covers_scoped(PROJECT, "one-run", "write_file", Floor::Mutating));
    assert!(
        !store.covers_scoped(OTHER, "one-run", "write_file", Floor::Mutating),
        "a grant made in one project never applies to another"
    );
    assert!(!store.covers_scoped(PROJECT, "one-run", "read_file", Floor::Mutating));
    assert!(!store.covers_scoped("", "one-run", "write_file", Floor::Mutating));

    assert_eq!(store.all_grants(), vec![grant.clone()]);
    assert_eq!(store.for_project(PROJECT), vec![grant]);
    assert!(store.for_project(OTHER).is_empty());
    assert_eq!(store.projects(), vec![PROJECT.to_string()]);
    assert_eq!(store.standing(), vec!["write_file".to_string()]);

    assert!(store.revoke_in(PROJECT, "write_file").unwrap());
    assert!(!store.revoke_in(PROJECT, "write_file").unwrap(), "revocation is deletion");
    assert!(!store.covers_scoped(PROJECT, "one-run", "write_file", Floor::Mutating));
    assert!(store.all_grants().is_empty());
}

#[test]
fn every_project_can_be_revoked_at_once() {
    let store = store();
    allow_always(&store, PROJECT, "write_file");
    allow_always(&store, PROJECT, "edit_file");
    allow_always(&store, OTHER, "write_file");
    assert_eq!(store.for_project(PROJECT).len(), 2);
    assert_eq!(store.projects(), vec![OTHER.to_string(), PROJECT.to_string()]);
    assert_eq!(store.revoke_project(PROJECT).unwrap(), 2);
    assert_eq!(store.revoke_project(PROJECT).unwrap(), 0);
    assert_eq!(store.all_grants().len(), 1, "the other project keeps its grant");
    assert!(store.covers_scoped(OTHER, "run", "write_file", Floor::Mutating));
}

#[test]
fn all_grants_are_newest_first_then_project_then_tool() {
    let backend = Arc::new(MemoryGrantBackend::default());
    let store = GrantStore::with_backend(backend);
    let put = |tool: &str, project: &str, at: f64| {
        store
            .backend()
            .grant(Grant {
                tool_name: tool.into(),
                project: project.into(),
                granted_at: at,
                granted_by: String::new(),
                note: String::new(),
            })
            .unwrap();
    };
    put("b_tool", PROJECT, 10.0);
    put("a_tool", PROJECT, 10.0);
    put("z_tool", OTHER, 20.0);
    put("old", "", 1.0);
    let order: Vec<(String, String)> =
        store.all_grants().into_iter().map(|g| (g.project, g.tool_name)).collect();
    assert_eq!(
        order,
        vec![
            (OTHER.to_string(), "z_tool".to_string()),
            (PROJECT.to_string(), "a_tool".to_string()),
            (PROJECT.to_string(), "b_tool".to_string()),
            (String::new(), "old".to_string()),
        ]
    );
}

#[test]
fn allow_once_remembers_nothing_and_a_deny_grants_nothing() {
    let store = store();
    for decision in [Decision::AllowOnce, Decision::deny("no")] {
        let got =
            store.grant_scoped(PROJECT, "run-a", "write_file", Floor::Mutating, &decision, "", "").unwrap();
        assert!(got.is_none(), "{decision:?} writes no record");
    }
    assert!(store.all_grants().is_empty());
    assert_eq!(store.active_run_count(), 0);
}

// ------------------------------------------------------- Floor::Load (D77)

#[test]
fn a_load_tool_is_never_recorded() {
    let store = store();
    let refused =
        store.grant_scoped(PROJECT, "run-a", "load_wasm", Floor::Load, &Decision::AllowAlways, "tester", "");
    assert!(refused.is_err(), "Floor::Load may not be granted: {refused:?}");
    assert!(store.all_grants().is_empty(), "nothing reached the backend");
    assert_eq!(store.active_run_count(), 0, "nor the run's set");
    assert!(!store.covers_scoped(PROJECT, "run-a", "load_wasm", Floor::Load));
    assert!(
        !store.covers_scoped(PROJECT, "run-a", "load_wasm", Floor::Mutating),
        "the tool stays barred whatever floor a caller passes"
    );
}

#[test]
fn a_load_grant_written_by_hand_still_covers_nothing() {
    let store = GrantStore::with_backend(Arc::new(MemoryGrantBackend::default()));
    // Exactly what `grants.json` edited on disk looks like: the backend
    // holds the record the floor forbids.
    store
        .backend()
        .grant(Grant {
            tool_name: "load_wasm".into(),
            project: PROJECT.into(),
            granted_at: 7.0,
            granted_by: String::new(),
            note: String::new(),
        })
        .unwrap();
    assert_eq!(store.all_grants().len(), 1, "the record is there");
    assert!(
        !store.covers_scoped(PROJECT, "run-a", "load_wasm", Floor::Load),
        "a Load call is asked about however the store was written"
    );
    // Once the tool has been offered for granting at that floor the store
    // remembers it, so even a caller that misreports the floor is refused.
    assert!(store
        .grant_scoped(PROJECT, "run-a", "load_wasm", Floor::Load, &Decision::AllowAlways, "", "")
        .is_err());
    assert!(!store.covers_scoped(PROJECT, "run-a", "load_wasm", Floor::Mutating));
}

// ------------------------------------------------------- always-ask tools

#[tokio::test]
async fn a_saved_grant_still_does_not_cover_an_always_ask_tool() {
    let store = store();
    allow_always(&store, PROJECT, "git_push");
    let (box_, ctx) =
        toolbox(Arc::clone(&store), always_ask_echo("git_push", Floor::External), DecisionScope::none());
    let results = box_.execute_batch(vec![call("git_push")], &ctx).await;
    assert!(results[0].error, "{:?}", results[0]);
    assert!(
        results[0].error_message.as_deref().is_some_and(|m| m.contains("not approved")),
        "a saved grant did not skip the ask: {:?}",
        results[0]
    );
    assert_eq!(store.all_grants().len(), 1, "the hand-written record is left as it was");
    assert!(
        !store.covers_scoped(PROJECT, "run-a", "git_push", Floor::External),
        "once seen, the tool is barred from grants"
    );
}

#[tokio::test]
async fn an_always_ask_tool_with_no_answerer_is_refused() {
    let store = store();
    let (box_, ctx) =
        toolbox(Arc::clone(&store), always_ask_echo("git_push", Floor::External), DecisionScope::none());
    let results = box_.execute_batch(vec![call("git_push")], &ctx).await;
    assert!(results[0].error);
    assert!(
        results[0].error_message.as_deref().is_some_and(|m| m.contains("not approved")),
        "{:?}",
        results[0]
    );
    assert!(store.all_grants().is_empty());
}

#[tokio::test]
async fn allow_always_and_allow_run_store_nothing_for_an_always_ask_tool() {
    let store = store();
    let (box_, ctx) = toolbox(
        Arc::clone(&store),
        always_ask_echo("git_push", Floor::External),
        DecisionScope::new(Arc::new(AlwaysAllow)),
    );
    let results = box_.execute_batch(vec![call("git_push")], &ctx).await;
    assert!(!results[0].error, "the approved call still goes through: {:?}", results[0]);
    assert_eq!(results[0].result, "git_push ok");
    assert!(store.all_grants().is_empty(), "AllowAlways stored no standing grant");
    assert_eq!(store.active_run_count(), 0, "and no run grant");
    assert!(!store.covers_scoped(PROJECT, "run-a", "git_push", Floor::External));

    let answer = DecisionScope::new(Arc::new(AlwaysRun));
    let (box_, ctx) = toolbox(Arc::clone(&store), always_ask_echo("git_push", Floor::External), answer);
    let results = box_.execute_batch(vec![call("git_push")], &ctx).await;
    assert!(!results[0].error, "{:?}", results[0]);
    assert_eq!(store.active_run_count(), 0, "AllowRun stored no run grant either");
    assert!(!store.covers_scoped(PROJECT, "run-a", "git_push", Floor::External));
}

#[tokio::test]
async fn an_always_ask_tool_asks_every_call_and_other_tools_keep_normal_grants() {
    let store = store();
    let asked = Arc::new(Counted::default());
    let answer = DecisionScope::new(Arc::new(CountedAnswer(asked.clone())));
    let (box_, ctx) = toolbox(Arc::clone(&store), always_ask_echo("git_push", Floor::External), answer);
    for _ in 0..2 {
        let results = box_.execute_batch(vec![call("git_push")], &ctx).await;
        assert!(!results[0].error, "{:?}", results[0]);
    }
    assert_eq!(asked.count(), 2, "every call is asked about");
    assert!(store.all_grants().is_empty());

    let (box_, ctx) = toolbox(
        Arc::clone(&store),
        echo("write_file", Floor::Mutating),
        DecisionScope::new(Arc::new(AlwaysAllow)),
    );
    let results = box_.execute_batch(vec![call("write_file")], &ctx).await;
    assert!(!results[0].error, "{:?}", results[0]);
    assert_eq!(store.all_grants().len(), 1, "normal mutating tools still store grants");
}

// --------------------------------------------- run-scoped grants and guards

#[test]
fn a_run_grant_lives_exactly_as_long_as_its_run() {
    let store = store();
    let got = store
        .grant_scoped(PROJECT, "run-a", "write_file", Floor::Mutating, &Decision::AllowRun, "", "")
        .unwrap();
    assert!(got.is_none(), "a run grant is not a standing grant");
    assert!(store.all_grants().is_empty());
    assert!(store.covers_scoped(PROJECT, "run-a", "write_file", Floor::Mutating));
    assert!(!store.covers_scoped(PROJECT, "run-b", "write_file", Floor::Mutating));
    assert_eq!(store.active_run_count(), 1);

    store.clear_run("run-a");
    assert_eq!(store.active_run_count(), 0);
    assert!(!store.covers_scoped(PROJECT, "run-a", "write_file", Floor::Mutating));
}

#[test]
fn the_guard_forgets_the_run_on_drop() {
    let store = store();
    let guard = store.run_guard("run-a");
    store.grant_scoped(PROJECT, "run-a", "write_file", Floor::Mutating, &Decision::AllowRun, "", "").unwrap();
    assert_eq!(store.active_run_count(), 1);
    drop(guard);
    assert_eq!(store.active_run_count(), 0, "a finished run leaves no authority");
    assert!(!store.covers_scoped(PROJECT, "run-a", "write_file", Floor::Mutating));
}

#[test]
fn the_guard_forgets_the_run_while_a_panic_unwinds() {
    let store = store();
    let panicking = {
        let store = Arc::clone(&store);
        std::thread::spawn(move || {
            let _guard = store.run_guard("run-panic");
            store
                .grant_scoped(
                    PROJECT,
                    "run-panic",
                    "write_file",
                    Floor::Mutating,
                    &Decision::AllowRun,
                    "",
                    "",
                )
                .unwrap();
            assert_eq!(store.active_run_count(), 1);
            panic!("the run was cancelled");
        })
    };
    assert!(panicking.join().is_err(), "the panic came through");
    assert_eq!(store.active_run_count(), 0, "the unwind ran the guard's Drop");
    assert!(!store.covers_scoped(PROJECT, "run-panic", "write_file", Floor::Mutating));
}

#[test]
fn two_guards_for_one_run_share_the_entry() {
    let store = store();
    let first = store.run_guard("run-a");
    let second = store.run_guard("run-a");
    store.grant_scoped(PROJECT, "run-a", "write_file", Floor::Mutating, &Decision::AllowRun, "", "").unwrap();
    drop(first);
    assert_eq!(store.active_run_count(), 0, "dropping either one ends the run's set");
    drop(second);
    assert_eq!(store.active_run_count(), 0);
}

// --------------------------------------------- the silk-runtime shims ("")

#[test]
fn the_unnamed_project_shims_keep_working() {
    let store = store();
    store.grant("run-a", "write_file", &Decision::AllowAlways);
    assert!(store.covers("any-run", "write_file"), "a standing grant covers every run");
    assert_eq!(store.standing(), vec!["write_file".to_string()]);
    assert_eq!(store.projects(), vec![String::new()], "the unnamed project is a key of its own");
    assert!(store.revoke("write_file"));
    assert!(!store.covers("any-run", "write_file"));
    assert!(!store.revoke("write_file"));

    store.grant("run-a", "read_file", &Decision::AllowRun);
    assert!(store.covers("run-a", "read_file"));
    assert!(!store.covers("run-b", "read_file"));

    store.grant("run-a", "edit_file", &Decision::AllowOnce);
    assert!(!store.covers("run-a", "edit_file"));
}

#[test]
fn standing_grants_are_unique_and_sorted_across_projects() {
    let store = store();
    allow_always(&store, PROJECT, "write_file");
    allow_always(&store, OTHER, "write_file");
    allow_always(&store, OTHER, "edit_file");
    assert_eq!(store.standing(), vec!["edit_file".to_string(), "write_file".to_string()]);
}

// ------------------------------------------------------- the ToolBox wiring

fn echo(name: &str, floor: Floor) -> Arc<dyn Tool> {
    let n = name.to_string();
    FnTool::new(name, "echo", json!({"type": "object"}), move |_, _: ToolCtx| {
        let n = n.clone();
        async move { Ok(format!("{n} ok")) }
    })
    .floor(floor)
    .arc()
}

fn always_ask_echo(name: &str, floor: Floor) -> Arc<dyn Tool> {
    let n = name.to_string();
    FnTool::new(name, "echo", json!({"type": "object"}), move |_, _: ToolCtx| {
        let n = n.clone();
        async move { Ok(format!("{n} ok")) }
    })
    .floor(floor)
    .always_ask()
    .arc()
}

fn call(name: &str) -> ToolCall {
    ToolCall { call_id: format!("c-{name}"), tool_name: name.into(), tool_args: Default::default() }
}

/// A box whose approval policy asks about mutating calls and whose
/// decisions, when asked, come from `answer`.
fn toolbox(store: Arc<GrantStore>, tool: Arc<dyn Tool>, answer: DecisionScope) -> (ToolBox, BatchCtx) {
    let box_ = ToolBox::new().with(tool).with_project(PROJECT);
    let mut box_ = box_;
    box_.approval = ApprovalPolicy::standard();
    box_.grants = store;
    let (mut ctx, rx) = BatchCtx::detached();
    ctx.run_id = "run-a".into();
    ctx.decisions = answer;
    drop(rx);
    (box_, ctx)
}

#[tokio::test]
async fn a_granted_tool_runs_without_asking() {
    let store = store();
    allow_always(&store, PROJECT, "write_file");
    let (box_, ctx) = toolbox(Arc::clone(&store), echo("write_file", Floor::Mutating), DecisionScope::none());
    let results: Vec<ToolResult> = box_.execute_batch(vec![call("write_file")], &ctx).await;
    assert_eq!(results.len(), 1);
    assert!(!results[0].error, "{:?}", results[0]);
    assert_eq!(results[0].result, "write_file ok");
}

#[tokio::test]
async fn an_ungranted_tool_is_asked_about_and_a_silence_denies() {
    let store = store();
    let (box_, ctx) = toolbox(Arc::clone(&store), echo("write_file", Floor::Mutating), DecisionScope::none());
    let results = box_.execute_batch(vec![call("write_file")], &ctx).await;
    assert!(results[0].error);
    assert!(
        results[0].error_message.as_deref().is_some_and(|m| m.contains("not approved")),
        "{:?}",
        results[0]
    );
    assert!(store.all_grants().is_empty(), "a deny writes nothing");
}

#[tokio::test]
async fn a_load_tool_is_asked_about_even_when_the_store_holds_a_grant() {
    let store = store();
    store
        .backend()
        .grant(Grant {
            tool_name: "load_wasm".into(),
            project: PROJECT.into(),
            granted_at: 1.0,
            granted_by: String::new(),
            note: String::new(),
        })
        .unwrap();
    let (box_, ctx) = toolbox(Arc::clone(&store), echo("load_wasm", Floor::Load), DecisionScope::none());
    let results = box_.execute_batch(vec![call("load_wasm")], &ctx).await;
    assert!(results[0].error);
    assert!(
        results[0].error_message.as_deref().is_some_and(|m| m.contains("not approved")),
        "the store's hand-written record did not cover a Load call: {:?}",
        results[0]
    );
    assert_eq!(store.all_grants().len(), 1, "and nothing was added to it");
}

#[tokio::test]
async fn an_approved_mutating_tool_becomes_a_grant_in_the_project() {
    let store = store();
    let answer = DecisionScope::new(Arc::new(AlwaysAllow));
    let (box_, ctx) = toolbox(Arc::clone(&store), echo("write_file", Floor::Mutating), answer);
    let results = box_.execute_batch(vec![call("write_file")], &ctx).await;
    assert!(!results[0].error, "{:?}", results[0]);
    let grants = store.all_grants();
    assert_eq!(grants.len(), 1, "AllowAlways is recorded");
    assert_eq!(grants[0].project, PROJECT, "keyed by the box's project");
    assert_eq!(grants[0].granted_by, "user", "the answerer's actor");
    assert!(store.covers_scoped(PROJECT, "run-b", "write_file", Floor::Mutating));
}

struct AlwaysAllow;

#[async_trait::async_trait]
impl silk_core::Answerer for AlwaysAllow {
    async fn answer(&self, _r: &silk_core::DecisionRequest) -> Decision {
        Decision::AllowAlways
    }
}

struct AlwaysRun;

#[async_trait::async_trait]
impl silk_core::Answerer for AlwaysRun {
    async fn answer(&self, _r: &silk_core::DecisionRequest) -> Decision {
        Decision::AllowRun
    }
}

#[derive(Default)]
struct Counted(std::sync::atomic::AtomicUsize);

impl Counted {
    fn count(&self) -> usize {
        self.0.load(std::sync::atomic::Ordering::SeqCst)
    }
}

struct CountedAnswer(Arc<Counted>);

#[async_trait::async_trait]
impl silk_core::Answerer for CountedAnswer {
    async fn answer(&self, _r: &silk_core::DecisionRequest) -> Decision {
        self.0 .0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Decision::AllowOnce
    }
}
