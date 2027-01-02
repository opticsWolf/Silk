// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Risk levels and a role's Highest risk ceiling.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::json;
use silk_core::{
    Answerer, ApprovalPolicy, AutoPass, BatchCtx, Decision, DecisionRequest, DecisionScope, Floor, FnTool,
    Risk, RoleGate, RoleSpec, Tool, ToolBox, ToolRegistry,
};
use silk_wire::ToolCall;

fn tool(name: &str, floor: Floor, risk: Option<Risk>) -> Arc<dyn Tool> {
    let tool = FnTool::new(name, name, json!({"type": "object"}), |_, _| async { Ok("ok".to_string()) })
        .floor(floor);
    let tool = match risk {
        Some(risk) => tool.risk(risk),
        None => tool,
    };
    tool.arc()
}

struct Answered(AtomicUsize);

#[async_trait]
impl Answerer for Answered {
    async fn answer(&self, _request: &DecisionRequest) -> Decision {
        self.0.fetch_add(1, Ordering::SeqCst);
        Decision::AllowOnce
    }
}

#[test]
fn default_risk_follows_the_floor() {
    for (floor, expected) in [
        (Floor::ReadOnly, Risk::Low),
        (Floor::Mutating, Risk::Medium),
        (Floor::External, Risk::Medium),
        (Floor::Process, Risk::High),
        (Floor::Load, Risk::High),
    ] {
        assert_eq!(Risk::from_floor(floor), expected, "{floor:?}");
        assert_eq!(tool("t", floor, None).risk(), expected, "{floor:?}");
    }
    assert!(Risk::Low < Risk::Medium);
    assert!(Risk::Medium < Risk::High);
}

#[test]
fn fntool_can_set_its_own_risk() {
    assert_eq!(tool("commit", Floor::Mutating, Some(Risk::Low)).risk(), Risk::Low);
    assert_eq!(tool("danger", Floor::ReadOnly, Some(Risk::High)).risk(), Risk::High);
    assert_eq!(tool("cargo", Floor::Process, Some(Risk::Medium)).risk(), Risk::Medium);
}

#[test]
fn risk_names_and_an_unknown_saved_ceiling_fail_closed() {
    assert_eq!(Risk::Low.as_str(), "low");
    assert_eq!(Risk::Medium.to_string(), "medium");
    assert_eq!(Risk::parse("high"), Some(Risk::High));
    assert_eq!(Risk::parse("unknown"), None);
    assert_eq!(Risk::ceiling(""), None);
    assert_eq!(Risk::ceiling("no_ceiling"), None);
    assert_eq!(Risk::ceiling("medium"), Some(Risk::Medium));
    assert_eq!(Risk::ceiling("almost-certainly"), Some(Risk::Low));
    assert_eq!(serde_json::to_value(Risk::High).unwrap(), json!("high"));
}

#[tokio::test]
async fn a_ceiling_filters_the_offered_tools_and_refuses_above_it_without_asking() {
    let ran = Arc::new(AtomicUsize::new(0));
    let ran2 = ran.clone();
    let medium = FnTool::new("medium_tool", "medium", json!({"type": "object"}), move |_, _| {
        ran2.fetch_add(1, Ordering::SeqCst);
        async { Ok("ran".to_string()) }
    })
    .floor(Floor::Mutating)
    .arc();
    let mut toolbox = ToolBox::new()
        .with(tool("low_tool", Floor::ReadOnly, None))
        .with(tool("own_low", Floor::Mutating, Some(Risk::Low)))
        .with(medium)
        .with(tool("high_tool", Floor::Process, None));
    toolbox.approval = ApprovalPolicy::standard();
    let answerer = Arc::new(Answered(AtomicUsize::new(0)));
    let gate = RoleSpec { max_risk: Some(Risk::Low), ..Default::default() }.gate();
    assert_eq!(gate.max_risk, Some(Risk::Low));

    let schemas = toolbox.schemas(&gate);
    let offered: Vec<&str> = schemas.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(offered, ["low_tool", "own_low"]);

    let (mut ctx, mut events) = BatchCtx::detached();
    ctx.role = gate.clone();
    ctx.decisions = DecisionScope::new(answerer.clone());
    let result = toolbox
        .execute_batch(
            vec![ToolCall {
                call_id: "c1".into(),
                tool_name: "medium_tool".into(),
                tool_args: Default::default(),
            }],
            &ctx,
        )
        .await;
    assert_eq!(
        result[0].error_message.as_deref(),
        Some("Tool 'medium_tool' has risk medium, above the active role's ceiling of low.")
    );
    assert!(result[0].result.contains("\"error_type\":\"role_denied\""));
    assert_eq!(answerer.0.load(Ordering::SeqCst), 0, "no question above the ceiling");
    assert_eq!(ran.load(Ordering::SeqCst), 0, "the call above the ceiling never ran");
    assert!(events.try_recv().is_err(), "no decision event above the ceiling");

    // A low-risk mutating tool is allowed by a low ceiling and still asks as before.
    let (mut ctx, _events) = BatchCtx::detached();
    ctx.role = gate;
    ctx.decisions = DecisionScope::new(answerer.clone());
    let result = toolbox
        .execute_batch(
            vec![ToolCall {
                call_id: "c2".into(),
                tool_name: "own_low".into(),
                tool_args: Default::default(),
            }],
            &ctx,
        )
        .await;
    assert_eq!(result[0].result, "ok");
    assert_eq!(answerer.0.load(Ordering::SeqCst), 1, "a low mutating tool still asks");
}

/// Answers every question with one decision and keeps what was asked about.
struct Scripted(Decision, std::sync::Mutex<Vec<String>>);

#[async_trait]
impl Answerer for Scripted {
    async fn answer(&self, request: &DecisionRequest) -> Decision {
        self.1.lock().unwrap().push(request.tool.clone());
        // A single tool's own question is always allowed.
        if request.tool.starts_with("all ") {
            self.0.clone()
        } else {
            Decision::AllowOnce
        }
    }
}

/// Call the tools *names* one after another in run *run*; what was asked.
async fn asked(
    toolbox: &ToolBox,
    role: RoleGate,
    run: &str,
    answer: Decision,
    names: &[&str],
) -> Vec<String> {
    let answerer = Arc::new(Scripted(answer, Default::default()));
    for name in names {
        let (mut ctx, _events) = BatchCtx::detached();
        ctx.run_id = run.to_string();
        ctx.role = role.clone();
        ctx.decisions = DecisionScope::new(answerer.clone());
        let call =
            ToolCall { call_id: "c1".into(), tool_name: name.to_string(), tool_args: Default::default() };
        assert_eq!(toolbox.execute_batch(vec![call], &ctx).await[0].result, "ok", "{name}");
    }
    let asked = answerer.1.lock().unwrap().clone();
    asked
}

fn every_risk(level: AutoPass) -> ToolBox {
    let mut toolbox = ToolBox::new()
        .with(tool("read", Floor::ReadOnly, None))
        .with(tool("delegate", Floor::Mutating, Some(Risk::Low)))
        .with(tool("format", Floor::Process, Some(Risk::Low)))
        .with(tool("write", Floor::Mutating, None))
        .with(tool("python", Floor::Process, None))
        .with(tool("component", Floor::Load, Some(Risk::Low)));
    toolbox.approval = ApprovalPolicy::standard().passing(level);
    toolbox
}

const LOW: &str = "all low-risk tools";
const MEDIUM: &str = "all low and medium-risk tools";
const EVERY: [&str; 6] = ["read", "delegate", "format", "write", "python", "component"];

#[tokio::test]
async fn a_level_is_confirmed_once_and_then_passes_what_it_covers() {
    let nothing = every_risk(AutoPass::Nothing);
    assert_eq!(
        asked(&nothing, RoleGate::open(), "r", Decision::AllowAlways, &EVERY).await,
        ["delegate", "format", "write", "python", "component"]
    );
    let low = every_risk(AutoPass::Low);
    let first = asked(&low, RoleGate::open(), "r", Decision::AllowAlways, &EVERY).await;
    assert_eq!(first, [LOW, "write", "python", "component"]);
    let next_run = asked(&low, RoleGate::open(), "r2", Decision::AllowAlways, &EVERY).await;
    assert_eq!(next_run, ["write", "python", "component"], "the project's confirmation stays");
    let medium = every_risk(AutoPass::Medium);
    let first = asked(&medium, RoleGate::open(), "r", Decision::AllowAlways, &EVERY).await;
    assert_eq!(first, [MEDIUM, "python", "component"], "medium includes low; high and loading code ask");
}

#[tokio::test]
async fn a_confirmed_level_can_be_withdrawn_and_never_lends_to_a_higher_one() {
    let low = every_risk(AutoPass::Low);
    asked(&low, RoleGate::open(), "r", Decision::AllowAlways, &["delegate"]).await;
    let medium = RoleGate { auto_pass: Some(AutoPass::Medium), ..RoleGate::open() };
    assert_eq!(
        asked(&low, medium, "r2", Decision::AllowOnce, &["delegate", "write"]).await,
        [MEDIUM],
        "low is confirmed, medium is not"
    );
    assert!(low.grants.revoke_in("", LOW).unwrap());
    assert_eq!(asked(&low, RoleGate::open(), "r3", Decision::AllowOnce, &["delegate"]).await, [LOW]);
}

#[tokio::test]
async fn a_refused_level_asks_about_each_call_for_the_rest_of_the_run() {
    let low = every_risk(AutoPass::Low);
    let names = ["delegate", "format", "delegate"];
    assert_eq!(
        asked(&low, RoleGate::open(), "r", Decision::deny("no"), &names).await,
        [LOW, "delegate", "format", "delegate"]
    );
    // Allowed for a run: that run only.
    assert_eq!(asked(&low, RoleGate::open(), "r2", Decision::AllowRun, &names).await, [LOW]);
    assert_eq!(asked(&low, RoleGate::open(), "r3", Decision::AllowRun, &names).await, [LOW]);
}

#[tokio::test]
async fn a_role_overrides_the_toolbox_both_ways() {
    let role = |level| RoleGate { auto_pass: Some(level), ..RoleGate::open() };
    let calls = ["delegate", "write"];
    let low = every_risk(AutoPass::Low);
    assert_eq!(asked(&low, role(AutoPass::Nothing), "r", Decision::AllowAlways, &calls).await, calls);
    assert_eq!(asked(&low, role(AutoPass::Medium), "r", Decision::AllowAlways, &calls).await, [MEDIUM]);
    assert_eq!(AutoPass::parse("high"), AutoPass::Nothing, "there is no such level");
    assert_eq!(AutoPass::parse("anything"), AutoPass::Nothing);
}

#[tokio::test]
async fn a_tool_named_like_a_level_gives_it_nothing() {
    let mut toolbox = every_risk(AutoPass::Low).with(tool(LOW, Floor::Mutating, None));
    toolbox.approval = ApprovalPolicy::standard();
    asked(&toolbox, RoleGate::open(), "r", Decision::AllowAlways, &[LOW]).await;
    assert!(toolbox.grants.all_grants().is_empty(), "no grant under the level's name");
}

#[tokio::test]
async fn allow_all_and_ticks_do_not_lift_the_ceiling() {
    let toolbox = ToolBox::new()
        .with(tool("read", Floor::ReadOnly, None))
        .with(tool("write", Floor::Mutating, None))
        .with(tool("push", Floor::External, Some(Risk::High)));
    let gate = RoleGate { max_risk: Some(Risk::Medium), ..RoleGate::open() };
    assert_eq!(toolbox.schemas(&gate).iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["read", "write"]);
    let ticked = RoleGate {
        allow: Some(["read".to_string(), "write".to_string(), "push".to_string()].into_iter().collect()),
        max_risk: Some(Risk::Low),
        ..RoleGate::open()
    };
    assert_eq!(toolbox.schemas(&ticked).iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["read"]);

    let (mut ctx, mut events) = BatchCtx::detached();
    ctx.role = ticked;
    let result = toolbox
        .execute_batch(
            vec![ToolCall { call_id: "c1".into(), tool_name: "write".into(), tool_args: Default::default() }],
            &ctx,
        )
        .await;
    assert!(result[0].result.contains("\"error_type\":\"role_denied\""));
    assert!(events.try_recv().is_err());
}

#[tokio::test]
async fn a_role_gate_keeps_deny_and_allow_behaviour() {
    let gate = RoleSpec {
        allow: Some(vec!["write".to_string()]),
        deny: vec!["write".to_string()],
        max_risk: Some(Risk::High),
        ..Default::default()
    }
    .gate();
    assert!(!gate.permits("write"));
    assert!(gate.permits_risk(Risk::Low));
    let empty = RoleSpec::default().gate();
    assert_eq!(empty.max_risk, None);
    assert!(empty.permits_risk(Risk::High), "empty means no ceiling");
}
