// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Risk levels and a role's Highest risk ceiling.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::json;
use silk_core::{
    Answerer, ApprovalPolicy, BatchCtx, Decision, DecisionRequest, DecisionScope, Floor, FnTool, Risk,
    RoleGate, RoleSpec, Tool, ToolBox, ToolRegistry,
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

    // A low-risk mutating tool is allowed by a low ceiling and asks nothing.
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
    assert_eq!(answerer.0.load(Ordering::SeqCst), 0, "a low-risk tool is not asked about");
}

/// How many questions one call of *tool* asks.
async fn questions(tool: Arc<dyn Tool>) -> usize {
    let name = tool.name().to_string();
    let mut toolbox = ToolBox::new().with(tool);
    toolbox.approval = ApprovalPolicy::standard();
    let answerer = Arc::new(Answered(AtomicUsize::new(0)));
    let (mut ctx, _events) = BatchCtx::detached();
    ctx.decisions = DecisionScope::new(answerer.clone());
    let call = ToolCall { call_id: "c1".into(), tool_name: name, tool_args: Default::default() };
    assert_eq!(toolbox.execute_batch(vec![call], &ctx).await[0].result, "ok");
    answerer.0.load(Ordering::SeqCst)
}

#[tokio::test]
async fn low_risk_passes_and_everything_else_asks() {
    let own = |floor: Floor, risk: Risk| {
        FnTool::new("t", "t", json!({"type": "object"}), |_, _| async { Ok("ok".to_string()) })
            .floor(floor)
            .risk(risk)
    };
    for floor in [Floor::ReadOnly, Floor::Mutating, Floor::External, Floor::Process] {
        assert_eq!(questions(own(floor, Risk::Low).arc()).await, 0, "{floor:?}");
    }
    for floor in [Floor::Mutating, Floor::External, Floor::Process] {
        for risk in [Risk::Medium, Risk::High] {
            assert_eq!(questions(own(floor, risk).arc()).await, 1, "{floor:?} {risk}");
        }
    }
    assert_eq!(questions(own(Floor::Load, Risk::Low).arc()).await, 1, "loading code always asks");
    assert_eq!(questions(own(Floor::External, Risk::Low).always_ask().arc()).await, 1);
    assert_eq!(questions(own(Floor::Mutating, Risk::Low).ask_despite_low_risk().arc()).await, 1);
}

#[tokio::test]
async fn allow_all_and_ticks_do_not_lift_the_ceiling() {
    let toolbox = ToolBox::new()
        .with(tool("read", Floor::ReadOnly, None))
        .with(tool("write", Floor::Mutating, None))
        .with(tool("push", Floor::External, Some(Risk::High)));
    let gate = RoleGate { allow: None, deny: Default::default(), max_risk: Some(Risk::Medium) };
    assert_eq!(toolbox.schemas(&gate).iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["read", "write"]);
    let ticked = RoleGate {
        allow: Some(["read".to_string(), "write".to_string(), "push".to_string()].into_iter().collect()),
        deny: Default::default(),
        max_risk: Some(Risk::Low),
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
