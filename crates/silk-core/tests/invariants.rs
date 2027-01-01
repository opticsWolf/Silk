// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The §19.1 invariant suite: I1, I2, I3, I4, I9, I11, G13, G22, D36.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{json, Value as J};
use silk_core::compaction::{plan_cut, round_boundaries};
use silk_core::fake::{Behaviour, FakeEngine, FakeTools, Reply};
use silk_core::reflection::error_type;
use silk_core::{
    AgentLoop, Answerer, ApprovalPolicy, BatchCtx, Caps, Compactor, Decision, DecisionRequest, DecisionScope,
    Floor, FnTool, HookChain, HookEvent, Message, OutputValidator, Role, RoleGate, RoleSpec, RunControl,
    RunEvent, RunInput, RunOutcome, StopLevel, ToolBox, ToolRegistry, ToolSchema, UsageLimits,
};
use silk_wire::{Outcome, StreamEvent, ToolCall, ToolResult};

use common::*;

// ---------------------------------------------------------------- helpers

fn echo(name: &str) -> Arc<dyn silk_core::Tool> {
    let n = name.to_string();
    FnTool::new(name, "echo", json!({"type": "object"}), move |_, _| {
        let n = n.clone();
        async move { Ok(format!("{n} ok")) }
    })
    .arc()
}

fn tool_call(name: &str, i: usize) -> ToolCall {
    ToolCall { call_id: format!("c{i}"), tool_name: name.into(), tool_args: Default::default() }
}

/// Denies every other request.
struct Alternate(AtomicUsize);

#[async_trait]
impl Answerer for Alternate {
    async fn answer(&self, _r: &DecisionRequest) -> Decision {
        if self.0.fetch_add(1, Ordering::SeqCst).is_multiple_of(2) {
            Decision::AllowOnce
        } else {
            Decision::deny("no")
        }
    }
}

fn after_run_once(rec: &common::Recorder) {
    assert_eq!(rec.times(HookEvent::AfterRun), 1, "after_run must fire exactly once");
}

fn closed(events: &[RunEvent]) {
    let k = kinds(events);
    assert_eq!(k.first(), Some(&"run.start"));
    assert_eq!(k.last(), Some(&"run.finished"));
    assert_eq!(count(events, "run.result"), 1);
    assert_eq!(count(events, "run.start"), 1);
    // seq is gapless from 0.
    for (i, e) in events.iter().enumerate() {
        assert_eq!(e.seq, i as u64);
    }
}

fn run_result(events: &[RunEvent]) -> Outcome {
    events
        .iter()
        .find_map(|e| match &e.event {
            StreamEvent::RunResult { outcome, .. } => Some(*outcome),
            _ => None,
        })
        .expect("run.result")
}

// ---------------------------------------------------------------- I1

/// Random batches through the production ToolBox: unknown, role-denied,
/// invalid, slow, panicking, sequential, approval-denied and cancelled
/// calls. Every batch gets exactly one result per call, in call order.
#[tokio::test(start_paused = true)]
async fn i1_one_result_per_call_property() {
    let strict = FnTool::new(
        "strict",
        "needs x",
        json!({"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}),
        |_, _| async { Ok("strict ok".to_string()) },
    )
    .arc();
    let slow = FnTool::new("slow", "slow", json!({"type": "object"}), |_, _| async {
        tokio::time::sleep(Duration::from_millis(20)).await;
        Ok("slow ok".to_string())
    })
    .arc();
    let boom = FnTool::new("boom", "panics", json!({"type": "object"}), |_, _| async {
        panic!("tool panic");
    })
    .arc();
    let hung = FnTool::new("hung", "times out", json!({"type": "object"}), |_, _| async {
        tokio::time::sleep(Duration::from_secs(3600)).await;
        Ok(String::new())
    })
    .timeout(Duration::from_millis(50))
    .arc();
    let seq =
        FnTool::new("seq", "sequential", json!({"type": "object"}), |_, _| async { Ok("seq ok".into()) })
            .sequential()
            .arc();
    let write =
        FnTool::new("write", "mutating", json!({"type": "object"}), |_, _| async { Ok("write ok".into()) })
            .floor(Floor::Mutating)
            .arc();
    let mut tb = ToolBox::new()
        .with(echo("ok"))
        .with(echo("secret"))
        .with(strict)
        .with(slow)
        .with(boom)
        .with(hung)
        .with(seq)
        .with(write);
    tb.approval = ApprovalPolicy::standard();
    let names = ["ok", "secret", "strict", "slow", "boom", "hung", "seq", "write", "nope"];

    let mut rng = Rng(0x5eed_1234_abcd_ef01);
    for round in 0..300 {
        let (mut ctx, _rx) = BatchCtx::detached();
        ctx.role =
            RoleGate { allow: None, deny: ["secret".to_string()].into_iter().collect(), max_risk: None };
        ctx.decisions = DecisionScope::new(Arc::new(Alternate(AtomicUsize::new(round))));
        let control = RunControl::new("p");
        if rng.below(10) == 0 {
            control.request_stop(false);
        }
        ctx.control = control;
        let n = 1 + rng.below(8);
        let calls: Vec<ToolCall> = (0..n)
            .map(|i| {
                let mut c = tool_call(names[rng.below(names.len())], i);
                if c.tool_name == "strict" && rng.below(2) == 0 {
                    c.tool_args.insert("x".into(), J::String("v".into()));
                }
                c
            })
            .collect();
        let results = tb.execute_batch(calls.clone(), &ctx).await;
        assert_eq!(results.len(), calls.len(), "batch {round}");
        for (c, r) in calls.iter().zip(&results) {
            assert_eq!(c.call_id, r.call_id, "batch {round}: order");
            assert_eq!(c.tool_name, r.tool_name);
            if c.tool_name == "secret" {
                assert_eq!(error_type(&r.result).as_deref(), Some("role_denied"));
            }
            if c.tool_name == "nope" {
                assert_eq!(error_type(&r.result).as_deref(), Some("unknown_tool"));
            }
        }
    }
}

/// A registry that breaks I1 itself (drops, duplicates, panics) is held to
/// it by the loop.
struct Broken(&'static str);

#[async_trait]
impl ToolRegistry for Broken {
    fn schemas(&self, _r: &RoleGate) -> Vec<ToolSchema> {
        Vec::new()
    }
    async fn execute_batch(&self, calls: Vec<ToolCall>, _ctx: &BatchCtx) -> Vec<ToolResult> {
        match self.0 {
            "short" => calls.iter().take(1).map(|c| ToolResult::ok(c, "one")).collect(),
            "extra" => {
                let mut v: Vec<_> = calls.iter().map(|c| ToolResult::ok(c, "r")).collect();
                v.push(ToolResult::ok(&tool_call("ghost", 99), "ghost"));
                v.reverse();
                v
            }
            _ => panic!("registry panic"),
        }
    }
}

#[tokio::test]
async fn i1_loop_aligns_a_broken_registry() {
    for mode in ["short", "extra", "panic"] {
        let model = format!("{}\n{}\n{}", call0("a"), call0("b"), call0("c"));
        let mut lp = AgentLoop::new(FakeEngine::answers([model.as_str(), "done"]).boxed())
            .tools(Arc::new(Broken(mode)));
        let (outcome, events) = run(&mut lp, "go").await;
        assert!(outcome.is_final(), "{mode}: {outcome:?}");
        assert_eq!(count(&events, "tool.call"), 3, "{mode}");
        assert_eq!(count(&events, "tool.result"), 3, "{mode}");
        let call_ids: Vec<_> = events
            .iter()
            .filter_map(|e| match &e.event {
                StreamEvent::ToolCall { call_id, .. } => Some(call_id.clone()),
                _ => None,
            })
            .collect();
        let result_ids: Vec<_> = events
            .iter()
            .filter_map(|e| match &e.event {
                StreamEvent::ToolResult { call_id, .. } => Some(call_id.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(call_ids, result_ids, "{mode}");
        closed(&events);
    }
}

// ---------------------------------------------------------------- I2

fn hooked(rec: &Arc<common::Recorder>) -> HookChain {
    let mut h = HookChain::new();
    h.add(rec.clone());
    h
}

#[tokio::test]
async fn i2_after_run_once_on_final() {
    let rec = Recorder::all("r");
    let mut lp = AgentLoop::new(FakeEngine::answers(["hello there"]).boxed()).hooks(hooked(&rec));
    let (outcome, events) = run(&mut lp, "hi").await;
    assert_eq!(outcome, RunOutcome::Final { text: "hello there ".into() });
    after_run_once(&rec);
    closed(&events);
    assert_eq!(rec.times(HookEvent::BeforeRun), 1);
}

#[tokio::test]
async fn i2_after_run_once_on_soft_stop() {
    let rec = Recorder::all("r");
    let control = RunControl::new("run");
    control.request_stop(false);
    let tools = Arc::new(FakeTools::new([("ok", "fine")]));
    let mut lp = AgentLoop::new(FakeEngine::answers([call0("ok"), "done".into()]).boxed())
        .tools(tools.clone())
        .control(control)
        .hooks(hooked(&rec));
    let (outcome, events) = run(&mut lp, "hi").await;
    assert!(matches!(outcome, RunOutcome::Stopped { soft: true, .. }), "{outcome:?}");
    assert!(tools.executed().is_empty(), "a stopped run starts no calls");
    after_run_once(&rec);
    closed(&events);
    assert_eq!(run_result(&events), Outcome::Stopped);
}

#[tokio::test]
async fn i2_after_run_once_on_force_stop_mid_stream() {
    let rec = Recorder::all("r");
    let control = RunControl::new("run");
    let lp = AgentLoop::new(FakeEngine::new([Reply::Hang("thinking hard".into())]).boxed())
        .control(control.clone())
        .hooks(hooked(&rec));
    let (handle, mut rx) = lp.spawn(RunInput::text("hi"));
    while let Some(ev) = rx.recv().await {
        if ev.kind() == "model.delta" {
            break;
        }
    }
    control.request_stop(true);
    let (_lp, outcome) =
        tokio::time::timeout(Duration::from_secs(5), handle).await.expect("run ends").unwrap();
    assert!(matches!(outcome, RunOutcome::Stopped { soft: false, .. }), "{outcome:?}");
    assert_eq!(control.stop_level(), StopLevel::Force);
    after_run_once(&rec);
}

#[tokio::test]
async fn i2_after_run_once_on_usage_limit() {
    let rec = Recorder::all("r");
    let limits = Arc::new(UsageLimits::new(Caps { output_tokens: Some(2), ..Default::default() }));
    let mut lp = AgentLoop::new(FakeEngine::answers(["one two three four"]).boxed())
        .limits(limits)
        .hooks(hooked(&rec));
    let (outcome, events) = run(&mut lp, "hi").await;
    assert!(matches!(outcome, RunOutcome::UsageLimit { .. }), "{outcome:?}");
    after_run_once(&rec);
    closed(&events);
    assert_eq!(run_result(&events), Outcome::UsageLimited);
}

#[tokio::test]
async fn i2_after_run_once_on_model_error() {
    let rec = Recorder::all("r");
    let mut lp =
        AgentLoop::new(FakeEngine::new([Reply::Fail("401 Unauthorized: invalid api key".into())]).boxed())
            .retry(no_retry())
            .hooks(hooked(&rec));
    let (outcome, events) = run(&mut lp, "hi").await;
    assert!(matches!(outcome, RunOutcome::ModelError { .. }), "{outcome:?}");
    after_run_once(&rec);
    closed(&events);
    assert_eq!(run_result(&events), Outcome::Error);
    assert_eq!(rec.times(HookEvent::OnModelRequestError), 1);
}

#[tokio::test]
async fn i2_after_run_once_on_output_invalid() {
    let rec = Recorder::all("r");
    let mut lp = AgentLoop::new(FakeEngine::answers(["nope", "still nope", "never json"]).boxed())
        .validator(OutputValidator::new(json!({"type": "object"})))
        .hooks(hooked(&rec));
    let (outcome, events) = run(&mut lp, "hi").await;
    assert!(matches!(outcome, RunOutcome::OutputInvalid { attempts: 3, .. }), "{outcome:?}");
    assert_eq!(count(&events, "reflection"), 2);
    after_run_once(&rec);
    closed(&events);
}

#[tokio::test]
async fn i2_after_run_once_on_dropped_receiver() {
    let rec = Recorder::all("r");
    let lp = AgentLoop::new(FakeEngine::new([Reply::Hang("a b c".into())]).boxed()).hooks(hooked(&rec));
    let (handle, rx) = lp.spawn(RunInput::text("hi"));
    drop(rx);
    let (_lp, outcome) =
        tokio::time::timeout(Duration::from_secs(5), handle).await.expect("run ends").unwrap();
    assert!(matches!(outcome, RunOutcome::Stopped { soft: false, .. }), "{outcome:?}");
    after_run_once(&rec);
}

#[tokio::test]
async fn i2_after_run_once_when_the_future_is_dropped() {
    let rec = Recorder::all("r");
    let mut lp = AgentLoop::new(FakeEngine::new([Reply::Hang("a b c".into())]).boxed()).hooks(hooked(&rec));
    let mut events: Vec<RunEvent> = Vec::new();
    let r = tokio::time::timeout(Duration::from_millis(50), lp.run(RunInput::text("hi"), &mut events)).await;
    assert!(r.is_err(), "the hung request never ends by itself");
    after_run_once(&rec);
}

#[tokio::test]
async fn i2_after_run_once_with_a_panicking_hook() {
    let rec = Recorder::panicking("p", HookEvent::BeforeRun);
    let mut lp = AgentLoop::new(FakeEngine::answers(["fine"]).boxed()).hooks(hooked(&rec));
    let (outcome, events) = run(&mut lp, "hi").await;
    assert!(outcome.is_final());
    after_run_once(&rec);
    closed(&events);
}

#[tokio::test]
async fn i2_after_run_once_on_unpriceable_cost_cap() {
    let rec = Recorder::all("r");
    let limits = Arc::new(UsageLimits::new(Caps { cost: Some(1.0), ..Default::default() }));
    let engine = FakeEngine::answers(["never asked"]);
    let requests = engine.requests.clone();
    let mut lp = AgentLoop::new(engine.boxed()).limits(limits).hooks(hooked(&rec));
    let (outcome, events) = run(&mut lp, "hi").await;
    assert_eq!(outcome, RunOutcome::UsageLimit { limit: silk_core::LimitKind::Cost });
    assert_eq!(requests.load(Ordering::SeqCst), 0, "refused before anything is spent");
    after_run_once(&rec);
    closed(&events);
}

// ---------------------------------------------------------------- I3, G13

/// The loop runs nothing itself: without a registry a fenced call is text.
#[tokio::test]
async fn i3_no_registry_no_execution() {
    let text = call0("ok");
    let mut lp = AgentLoop::new(FakeEngine::answers([text.as_str()]).boxed());
    let (outcome, events) = run(&mut lp, "hi").await;
    assert!(outcome.is_final());
    assert_eq!(count(&events, "tool.call"), 0);
}

/// Every call the loop reports went through the registry, once.
#[tokio::test]
async fn i3_calls_go_through_the_registry() {
    let tools = Arc::new(FakeTools::new([("a", "A"), ("b", "B")]));
    let model = format!("{}\n{}", call0("a"), call0("b"));
    let mut lp = AgentLoop::new(FakeEngine::answers([model.as_str(), "done"]).boxed()).tools(tools.clone());
    let (_, events) = run(&mut lp, "hi").await;
    assert_eq!(tools.executed(), vec!["a", "b"]);
    assert_eq!(count(&events, "tool.call"), 2);
}

#[tokio::test]
async fn g13_rounds_exhausted_is_said_outright() {
    let rec = Recorder::all("r");
    let tools = Arc::new(FakeTools::new([("ok", "fine")]));
    let mut lp = AgentLoop::new(FakeEngine::answers(vec![call0("ok"); 5]).boxed())
        .tools(tools)
        .max_rounds(3)
        .hooks(hooked(&rec));
    let (outcome, events) = run(&mut lp, "hi").await;
    assert!(matches!(outcome, RunOutcome::RoundsExhausted { rounds: 3, .. }), "{outcome:?}");
    assert_eq!(run_result(&events), Outcome::Error);
    assert_eq!(count(&events, "model.request"), 3);
    after_run_once(&rec);
    closed(&events);
}

// ---------------------------------------------------------------- I4

#[tokio::test]
async fn i4_denied_tool_is_invisible_and_final() {
    let ran = Arc::new(AtomicUsize::new(0));
    let r2 = ran.clone();
    let write = FnTool::new("write", "w", json!({"type": "object"}), move |_, _| {
        r2.fetch_add(1, Ordering::SeqCst);
        async { Ok("written".to_string()) }
    })
    .arc();
    let tb = Arc::new(ToolBox::new().with(echo("read")).with(write));
    let role = RoleSpec { name: "reader".into(), deny: vec!["write".into()], ..Default::default() };
    assert_eq!(
        tb.schemas(&role.gate()).iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
        vec!["read"],
        "a denied tool is never advertised"
    );
    let rec = Recorder::all("r");
    let mut lp = AgentLoop::new(FakeEngine::answers([call0("write"), "ok then".into()]).boxed())
        .tools(tb)
        .role(role)
        .hooks(hooked(&rec));
    let (outcome, events) = run(&mut lp, "hi").await;
    assert!(outcome.is_final());
    assert_eq!(ran.load(Ordering::SeqCst), 0);
    assert_eq!(count(&events, "tool.denied"), 1);
    assert_eq!(count(&events, "reflection"), 0, "a role denial is final, not retried");
    assert_eq!(rec.times(HookEvent::ToolDenied), 1);
}

// ---------------------------------------------------------------- D36

#[tokio::test]
async fn d36_no_answerer_means_deny() {
    let write =
        FnTool::new("write", "w", json!({"type": "object"}), |_, _| async { Ok("written".to_string()) })
            .floor(Floor::Mutating)
            .arc();
    let mut tb = ToolBox::new().with(write);
    tb.approval = ApprovalPolicy::standard();
    let mut lp =
        AgentLoop::new(FakeEngine::answers([call0("write"), "fine".into()]).boxed()).tools(Arc::new(tb));
    let (_, events) = run(&mut lp, "hi").await;
    let k = kinds(&events);
    let req = k.iter().position(|x| *x == "decision.request").expect("asked");
    let resp = k.iter().position(|x| *x == "decision.response").expect("answered");
    let res = k.iter().position(|x| *x == "tool.result").expect("result");
    assert!(req < resp && resp < res);
    let approved = events.iter().find_map(|e| match &e.event {
        StreamEvent::DecisionResponse { approved, .. } => Some(*approved),
        _ => None,
    });
    assert_eq!(approved, Some(false));
    let body = events
        .iter()
        .find_map(|e| match &e.event {
            StreamEvent::ToolResult { result, .. } => Some(result.clone()),
            _ => None,
        })
        .unwrap();
    assert_eq!(error_type(&body).as_deref(), Some("approval_denied"));
}

/// One mutating call answered by `answerer`: whether it was approved, and
/// whether the tool ran.
async fn one_decision(answerer: Arc<dyn Answerer>, timeout: Option<Duration>) -> (Option<bool>, usize) {
    let ran = Arc::new(AtomicUsize::new(0));
    let r = ran.clone();
    let write = FnTool::new("write", "w", json!({"type": "object"}), move |_, _| {
        r.fetch_add(1, Ordering::SeqCst);
        async { Ok("written".to_string()) }
    })
    .floor(Floor::Mutating)
    .arc();
    let mut tb = ToolBox::new().with(write);
    tb.approval = ApprovalPolicy::standard();
    let mut scope = DecisionScope::new(answerer);
    if let Some(t) = timeout {
        scope = scope.with_timeout(t);
    }
    let mut lp = AgentLoop::new(FakeEngine::answers([call0("write"), "fine".into()]).boxed())
        .tools(Arc::new(tb))
        .decisions(scope);
    let (_, events) = run(&mut lp, "hi").await;
    let approved = events.iter().find_map(|e| match &e.event {
        StreamEvent::DecisionResponse { approved, .. } => Some(*approved),
        _ => None,
    });
    (approved, ran.load(Ordering::SeqCst))
}

struct Says(Decision);
#[async_trait]
impl Answerer for Says {
    async fn answer(&self, _r: &DecisionRequest) -> Decision {
        self.0.clone()
    }
}

struct Never;
#[async_trait]
impl Answerer for Never {
    async fn answer(&self, _r: &DecisionRequest) -> Decision {
        std::future::pending().await
    }
}

#[tokio::test]
async fn d36_allow_deny_and_timeout() {
    assert_eq!(one_decision(Arc::new(Says(Decision::AllowOnce)), None).await, (Some(true), 1));
    assert_eq!(one_decision(Arc::new(Says(Decision::deny("no"))), None).await, (Some(false), 0));
    let late = one_decision(Arc::new(Never), Some(Duration::from_millis(20))).await;
    assert_eq!(late, (Some(false), 0), "no answer in time is a deny");
}

#[tokio::test]
async fn d35_allow_run_is_asked_once() {
    struct Count(AtomicUsize);
    #[async_trait]
    impl Answerer for Count {
        async fn answer(&self, _r: &DecisionRequest) -> Decision {
            self.0.fetch_add(1, Ordering::SeqCst);
            Decision::AllowRun
        }
    }
    let answerer = Arc::new(Count(AtomicUsize::new(0)));
    let write =
        FnTool::new("write", "w", json!({"type": "object"}), |_, _| async { Ok("written".to_string()) })
            .floor(Floor::Mutating)
            .arc();
    let mut tb = ToolBox::new().with(write);
    tb.approval = ApprovalPolicy::standard();
    let mut lp = AgentLoop::new(FakeEngine::answers([call0("write"), call0("write"), "done".into()]).boxed())
        .tools(Arc::new(tb))
        .decisions(DecisionScope::new(answerer.clone()));
    let (_, events) = run(&mut lp, "hi").await;
    assert_eq!(answerer.0.load(Ordering::SeqCst), 1);
    assert_eq!(count(&events, "tool.result"), 2);
}

// ---------------------------------------------------------------- I9

fn random_history(rng: &mut Rng) -> Vec<Message> {
    let mut h = vec![Message::user("task")];
    for _ in 0..rng.below(30) {
        match rng.below(3) {
            0 => h.push(Message::user("more")),
            1 => h.push(Message::assistant("thinking about it")),
            _ => {
                h.push(Message::assistant(call0("t")));
                for _ in 0..1 + rng.below(3) {
                    h.push(Message::tool("t", "c", "result body"));
                }
            }
        }
    }
    h
}

#[test]
fn i9_cuts_never_split_a_round() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for _ in 0..2000 {
        let h = random_history(&mut rng);
        assert!(round_boundaries(&h).iter().all(|&i| h[i].role != Role::Tool));
        let keep = rng.below(10);
        let min = rng.below(6);
        let budget = (rng.below(2) == 0).then(|| rng.below(200) as u64);
        if let Some(cut) = plan_cut(&h, keep, min, budget) {
            assert!(cut > 0 && cut < h.len(), "cut {cut} of {}", h.len());
            assert_ne!(h[cut].role, Role::Tool, "a result would lose its call");
            assert!(cut >= min);
        }
    }
}

#[tokio::test]
async fn i9_loop_compaction_keeps_rounds_whole() {
    let mut rng = Rng(42);
    let mut history = random_history(&mut rng);
    while history.len() < 30 {
        history.extend(random_history(&mut rng));
    }
    let mut engine = FakeEngine::answers(["answer"]).with_history(history);
    engine.window = Some(2000);
    engine.prompt_tokens = Some(1500);
    engine.summary = Some("what happened".into());
    let seen = engine.seen.clone();
    // A turn count, not the token share: the scripted turns are tiny.
    let mut compactor = Compactor::default();
    compactor.keep_recent = Some(4);
    let mut lp = AgentLoop::new(engine.boxed()).compactor(compactor);
    let (outcome, events) = run(&mut lp, "next").await;
    assert!(outcome.is_final());
    assert_eq!(count(&events, "compaction"), 1);
    let seen = seen.lock().unwrap();
    let h = &seen[0];
    assert!(silk_core::compaction::is_summary(&h[0]));
    assert_ne!(h[1].role, Role::Tool);
    // The deliberate prefix change is not reported as a break (I11).
    assert_eq!(count(&events, "prefix.changed"), 0);
}

// ---------------------------------------------------------------- I11

/// Advertises one more tool after its first batch: a capability loaded
/// mid-run changes the tool block of the prefix.
struct Growing(FakeTools);

#[async_trait]
impl ToolRegistry for Growing {
    fn schemas(&self, r: &RoleGate) -> Vec<ToolSchema> {
        self.0.schemas(r)
    }
    async fn execute_batch(&self, calls: Vec<ToolCall>, ctx: &BatchCtx) -> Vec<ToolResult> {
        let out = self.0.execute_batch(calls, ctx).await;
        self.0.add_schema("extra");
        out
    }
}

#[tokio::test]
async fn i11_prefix_change_is_reported() {
    let tools = Arc::new(Growing(FakeTools::new([("load", "loaded")])));
    let mut lp = AgentLoop::new(FakeEngine::answers([call0("load"), "done".into()]).boxed()).tools(tools);
    let (_, events) = run(&mut lp, "hi").await;
    let kind = events.iter().find_map(|e| match &e.event {
        StreamEvent::PrefixChanged { kind, request_index, .. } => Some((kind.clone(), *request_index)),
        _ => None,
    });
    assert_eq!(kind.map(|k| k.0), Some("tools".to_string()));
}

#[tokio::test]
async fn i11_a_stable_run_has_a_clean_prefix() {
    let tools = Arc::new(FakeTools::new([("ok", "fine")]));
    let mut lp =
        AgentLoop::new(FakeEngine::answers([call0("ok"), call0("ok"), "done".into()]).boxed()).tools(tools);
    let (_, events) = run(&mut lp, "hi").await;
    assert_eq!(count(&events, "prefix.changed"), 0);
}

// ---------------------------------------------------------------- hook notes

/// Masks what a tool said, error or not, and notes what it saw.
struct Mask(&'static str);

impl silk_core::Hook for Mask {
    fn id(&self) -> &str {
        self.0
    }
    fn events(&self) -> &[HookEvent] {
        &[HookEvent::AfterToolExecute, HookEvent::OnToolExecuteError, HookEvent::AfterRun]
    }
    fn on(&self, ctx: &mut silk_core::HookCtx) -> silk_core::HookFlow {
        let key = match ctx.event {
            HookEvent::AfterToolExecute => "result",
            HookEvent::OnToolExecuteError => "error",
            _ => {
                ctx.note("over");
                return silk_core::HookFlow::Continue;
            }
        };
        let text = ctx.text(key).unwrap_or_default().to_string();
        ctx.note(format!("{} {text}", ctx.call_id().is_some()));
        silk_core::HookFlow::Replace(json!(format!("{}({text})", self.0)))
    }
}

/// Replacements chain, reach an error's text too, and the notes are on the
/// stream, inside the run.
#[tokio::test]
async fn hooks_chain_their_replacements_and_their_notes_are_events() {
    let fails =
        FnTool::new("fails", "f", json!({"type": "object"}), |_, _| async { Err("secret".to_string()) })
            .arc();
    let mut hooks = HookChain::new();
    hooks.add(Arc::new(Mask("x"))).add(Arc::new(Mask("y")));
    let model = [call("echo", json!({"text": "secret"})), call0("fails"), "done".into()];
    let mut lp = AgentLoop::new(FakeEngine::answers(model).boxed())
        .tools(Arc::new(ToolBox::new().with(echo("echo")).with(fails)))
        .hooks(hooks);
    let (_, events) = run(&mut lp, "hi").await;
    let results: Vec<String> = events
        .iter()
        .filter_map(|e| match &e.event {
            StreamEvent::ToolResult { result, .. } => Some(result.clone()),
            _ => None,
        })
        .collect();
    assert!(results[0].starts_with("y(x("), "{results:?}");
    assert!(results[1].contains("y(x(secret))"), "{results:?}");
    let notes: Vec<(String, String)> = events
        .iter()
        .filter_map(|e| match &e.event {
            StreamEvent::HookNote { hook, text } => Some((hook.clone(), text.clone())),
            _ => None,
        })
        .collect();
    assert!(notes.contains(&("y".into(), "true x(secret)".into())), "{notes:?}");
    assert_eq!(notes[notes.len() - 2..], [("x".into(), "over".into()), ("y".into(), "over".into())]);
    closed(&events);
}

// ---------------------------------------------------------------- G22

#[tokio::test]
async fn g22_a_binding_narrows_only_tool_level_events() {
    let rec = Recorder::all("bound");
    let mut hooks = HookChain::new();
    hooks.add_bound(rec.clone(), ["a".to_string()]);
    let tb = Arc::new(ToolBox::new().with(echo("a")).with(echo("b")));
    let model = format!("{}\n{}", call0("b"), call0("a"));
    let mut lp = AgentLoop::new(FakeEngine::answers([model.as_str(), "done"]).boxed()).tools(tb).hooks(hooks);
    run(&mut lp, "hi").await;
    assert_eq!(rec.times(HookEvent::BeforeRun), 1);
    assert_eq!(rec.times(HookEvent::AfterRun), 1);
    assert_eq!(rec.times(HookEvent::BeforeModelRequest), 2);
    assert_eq!(rec.tools_at(HookEvent::BeforeToolExecute), vec!["a"]);
    assert_eq!(rec.tools_at(HookEvent::AfterToolExecute), vec!["a"]);
}

// ---------------------------------------------------------------- order

#[tokio::test]
async fn event_order_of_a_plain_answer() {
    let mut lp = AgentLoop::new(FakeEngine::answers(["hi there"]).boxed());
    let (_, events) = run(&mut lp, "hello").await;
    assert_eq!(
        kinds(&events),
        vec![
            "run.start",
            "model.request",
            "model.delta",
            "model.delta",
            "model.response",
            "final_result",
            "run.result",
            "run.finished"
        ]
    );
}

#[tokio::test]
async fn event_order_of_a_tool_round() {
    let tools = Arc::new(FakeTools::new([("ok", "fine")]));
    let mut lp = AgentLoop::new(FakeEngine::answers([call0("ok"), "done".into()]).boxed()).tools(tools);
    let (_, events) = run(&mut lp, "hello").await;
    let k: Vec<_> = kinds(&events).into_iter().filter(|k| *k != "model.delta").collect();
    assert_eq!(
        k,
        vec![
            "run.start",
            "model.request",
            "model.response",
            "tool.call",
            "tool.result",
            "model.request",
            "model.response",
            "final_result",
            "run.result",
            "run.finished"
        ]
    );
}

#[tokio::test]
async fn behaviour_panic_in_fake_tools_is_contained() {
    let tools = Arc::new(FakeTools::default());
    tools.set("boom", Behaviour::Panic);
    let mut lp = AgentLoop::new(FakeEngine::answers([call0("boom"), "done".into()]).boxed()).tools(tools);
    let (outcome, events) = run(&mut lp, "hi").await;
    assert!(outcome.is_final());
    assert_eq!(count(&events, "tool.result"), 1);
}
