// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The views, under GPUI's test platform and through [`FakeBackend`]: what a
//! human's button, check or key sends, and what the stream leaves on screen.
//!
//! The bodies are called the way a host calls them (`entity.update(cx, …)`),
//! and what is asserted is the backend's recorded [`Call`]s -- the wire -- not
//! a widget's private state, so a test says "Allow once was answered", which is
//! what `weave-silk` will actually send.

use std::rc::Rc;
use std::time::{Duration, Instant};

use gpui_kit::{AppContext as _, Render, TestAppContext, VisualTestContext};
use serde_json::json;
use silk_gpui::DecisionStrip;
use silk_gpui::agent_body::AgentBodyView;
use silk_gpui::backend::{
    Call, Decision, DecisionId, DecisionRequest, FakeBackend, GrantId, GrantRow, PendingItem, PinId, PinRow,
    QueueMode, RunAction, RunOutcome, SubmitMode, WorkerItem, WorkerOp, WorkerState,
};
use silk_gpui::docks::{DecisionInboxDock, GrantManagerDock};
use silk_gpui::prompt_composer::PromptComposer;
use silk_gpui::run_queue::RunQueueView;
use silk_gpui::stop_escalation::{STOP_WINDOW, StopEscalation, StopKind};
use silk_wire::StreamEvent;

/// An empty backend, ready for a view.
fn backend(cx: &mut TestAppContext) -> Rc<FakeBackend> {
    cx.update(|cx| Rc::new(FakeBackend::new(cx)))
}

fn decision(id: &str, uid: &str, tool: &str) -> DecisionRequest {
    let mut request = DecisionRequest::new(id, uid, tool);
    request.agent = "Planner".into();
    request.args_preview = "path: src/main.rs".into();
    request.reason = "writing outside the run's sandbox".into();
    request.chain = vec!["orchestrator".into(), uid.to_string()];
    request
}

fn delta(text: &str, tokens: u64) -> StreamEvent {
    StreamEvent::Delta {
        delta: text.to_string(),
        total_tokens: tokens,
        cumulative_text: text.to_string(),
        tps: 12.0,
    }
}

fn run_start() -> StreamEvent {
    StreamEvent::RunStart {
        model: Some("mistral/large".into()),
        settings: Default::default(),
        input_tokens: Some(9),
        system_prompt: None,
        context_length: None,
    }
}

fn run_finished(ending: serde_json::Value) -> StreamEvent {
    StreamEvent::RunFinished { rounds: 4, elapsed_s: 2.5, chars: 12, ending }
}

#[gpui_kit::test]
fn the_stream_fills_the_transcript_and_its_badge(cx: &mut TestAppContext) {
    let backend = backend(cx);
    let body = cx.update({
        let backend = backend.clone();
        |cx| cx.new(|cx| AgentBodyView::new(backend, "agent-1", cx))
    });
    body.update(cx, |body, cx| body.apply(&run_start(), cx));
    body.update(cx, |body, cx| body.apply(&delta("Hello", 3), cx));
    body.update(cx, |body, cx| body.apply(&delta("Hello, **world**", 7), cx));
    body.update(cx, |body, cx| {
        body.apply(&StreamEvent::CostUpdate { cost: 0.0125, currency: "USD".into() }, cx)
    });
    body.update(cx, |body, _| {
        assert_eq!(body.transcript(), "Hello, **world**", "the cumulative text is the transcript");
        assert_eq!(body.tokens(), 7);
        assert_eq!(body.cost(), 0.0125);
        assert_eq!(body.model(), Some("mistral/large"));
        assert_eq!(body.badge(), "7 out · 9 in · 0.0125 USD");
    });
}

#[gpui_kit::test]
fn a_finished_run_says_how_it_ended(cx: &mut TestAppContext) {
    let backend = backend(cx);
    let body = cx.update({
        let backend = backend.clone();
        |cx| cx.new(|cx| AgentBodyView::new(backend, "agent-1", cx))
    });
    body.update(cx, |body, cx| {
        body.apply(&run_start(), cx);
        body.apply(&run_finished(json!({"kind": "completed"})), cx);
    });
    body.update(cx, |body, cx| {
        assert_eq!(body.outcome(), Some(&RunOutcome::Completed));
        assert_eq!(body.rounds(), 4);
        assert!(!body.outcome().unwrap().continuable(), "only an exhausted budget offers Continue");
        // ... and the stop button knows the run ended.
        let stop = body.stop();
        stop.update(cx, |stop, _| assert!(!stop.running()));
    });
}

#[gpui_kit::test]
fn an_exhausted_budget_continues_where_it_stopped(cx: &mut TestAppContext) {
    let backend = backend(cx);
    let body = cx.update({
        let backend = backend.clone();
        move |cx| cx.new(move |cx| AgentBodyView::new(backend, "agent-1", cx))
    });
    body.update(cx, |body, cx| {
        body.apply(&run_start(), cx);
        body.apply(&run_finished(json!({"kind": "rounds_exhausted", "rounds": 12})), cx);
    });
    body.update(cx, |body, _| {
        assert_eq!(body.outcome(), Some(&RunOutcome::RoundsExhausted { rounds: 12 }));
        assert!(body.outcome().unwrap().continuable());
    });
    body.update(cx, |body, cx| body.continue_run(cx)).expect("continue");
    assert_eq!(backend.actions("agent-1"), vec![RunAction::Continue]);
}

#[gpui_kit::test]
fn the_stop_button_is_soft_then_force(cx: &mut TestAppContext) {
    let backend = backend(cx);
    let stop = cx.update({
        let backend = backend.clone();
        |cx| cx.new(|_cx| StopEscalation::new(backend, "agent-1"))
    });
    stop.update(cx, |stop, _| {
        stop.set_running(true);
        assert_eq!(stop.label(), "Stop");
    });
    let start = Instant::now();
    let first = stop.update(cx, |stop, cx| stop.press_at(start, cx)).expect("soft stop");
    assert_eq!(first, StopKind::Soft);
    assert_eq!(backend.actions("agent-1"), vec![RunAction::SoftStop]);
    // Still running, and pressed again: the operator means it.
    stop.update(cx, |stop, _| assert_eq!(stop.label(), "Force stop"));
    let second =
        stop.update(cx, |stop, cx| stop.press_at(start + Duration::from_millis(500), cx)).expect("force");
    assert_eq!(second, StopKind::Force);
    assert_eq!(backend.actions("agent-1"), vec![RunAction::SoftStop, RunAction::ForceStop]);
    stop.update(cx, |stop, _| {
        assert!(!stop.running(), "a force stop ends the run it stopped");
        assert_eq!(stop.next_kind(), StopKind::Soft, "the next run starts gently");
    });
}

#[gpui_kit::test]
fn a_soft_stop_inside_the_window_escalates_even_when_the_run_ended(cx: &mut TestAppContext) {
    let backend = backend(cx);
    let stop = cx.update({
        let backend = backend.clone();
        |cx| cx.new(|_cx| StopEscalation::new(backend, "agent-1"))
    });
    let start = Instant::now();
    stop.update(cx, |stop, _| stop.set_running(true));
    stop.update(cx, |stop, cx| stop.press_at(start, cx)).expect("soft");
    // The run ended, but the second press is inside the three seconds.
    stop.update(cx, |stop, _| stop.set_running(false));
    let kind = stop
        .update(cx, |stop, cx| stop.press_at(start + STOP_WINDOW - Duration::from_millis(1), cx))
        .expect("force");
    assert_eq!(kind, StopKind::Force);
    // Past the window and not running: gentle again.
    stop.update(cx, |stop, cx| stop.press_at(start + STOP_WINDOW, cx)).expect("soft");
    stop.update(cx, |stop, cx| stop.press_at(start + STOP_WINDOW * 2, cx)).expect("soft");
    assert_eq!(
        backend.actions("agent-1"),
        vec![RunAction::SoftStop, RunAction::ForceStop, RunAction::SoftStop, RunAction::ForceStop],
        "the third press is inside the window of the soft stop it followed"
    );
}

#[gpui_kit::test]
fn the_strip_answers_each_of_its_four_buttons(cx: &mut TestAppContext) {
    for answer in Decision::ALL {
        let backend = cx.update(|cx| {
            Rc::new(FakeBackend::new(cx).with_decision(decision("d1", "agent-1", "write_file")))
        });
        let strip = cx.update({
            let backend = backend.clone();
            |cx| cx.new(|cx| DecisionStrip::new(backend, Some("agent-1".into()), cx))
        });
        strip.update(cx, |strip, _| assert_eq!(strip.decisions().len(), 1, "the backend's one decision"));
        strip.update(cx, |strip, cx| strip.answer(answer, cx)).expect("answer");
        assert_eq!(backend.answers(), vec![(DecisionId::from("d1"), answer)]);
        strip.update(cx, |strip, _| assert!(strip.is_empty(), "an answered decision leaves the strip"));
    }
}

#[gpui_kit::test]
fn the_strip_reads_the_1_to_4_keys(cx: &mut TestAppContext) {
    let backend =
        cx.update(|cx| Rc::new(FakeBackend::new(cx).with_decision(decision("d1", "agent-1", "write_file"))));
    let strip = cx.update({
        let backend = backend.clone();
        |cx| cx.new(|cx| DecisionStrip::new(backend, None, cx))
    });
    for (key, expected) in [
        ('1', Decision::Deny),
        ('2', Decision::AllowOnce),
        ('3', Decision::AllowRun),
        ('4', Decision::AlwaysAllow),
    ] {
        assert_eq!(Decision::from_digit(key), Some(expected));
    }
    strip.update(cx, |strip, cx| assert!(!strip.shortcut('9', cx), "9 is not an answer"));
    strip.update(cx, |strip, cx| assert!(strip.shortcut('3', cx)));
    assert_eq!(backend.answers(), vec![(DecisionId::from("d1"), Decision::AllowRun)]);
}

#[gpui_kit::test]
fn the_composer_submits_in_the_mode_it_shows(cx: &mut TestAppContext) {
    let backend = backend(cx);
    let composer = cx.update({
        let backend = backend.clone();
        |cx| cx.new(|cx| PromptComposer::new(backend, "prompt-1", cx))
    });
    for mode in SubmitMode::ALL {
        let text = format!("run {}", mode.label());
        composer
            .update(cx, |composer, cx| {
                composer.set_mode(mode, cx);
                composer.set_draft(text.clone(), cx);
                composer.submit(cx)
            })
            .expect("submit");
        assert_eq!(backend.actions("prompt-1").last(), Some(&mode.action(text.clone())));
        composer.update(cx, |composer, _| {
            assert_eq!(composer.draft(), "", "a submit empties the box");
            assert_eq!(composer.history().last().map(String::as_str), Some(text.as_str()));
        });
    }
    assert_eq!(backend.actions("prompt-1").len(), 4);
}

#[gpui_kit::test]
fn the_composer_walks_its_history_and_forgets_it_at_the_bottom(cx: &mut TestAppContext) {
    let backend = backend(cx);
    let composer = cx.update({
        let backend = backend.clone();
        |cx| cx.new(|cx| PromptComposer::new(backend, "prompt-1", cx))
    });
    for text in ["first", "second"] {
        composer
            .update(cx, |composer, cx| {
                composer.set_draft(text, cx);
                composer.submit(cx)
            })
            .expect("submit");
    }
    composer.update(cx, |composer, cx| composer.recall_previous(cx));
    composer.update(cx, |composer, _| assert_eq!(composer.draft(), "second"));
    composer.update(cx, |composer, cx| composer.recall_previous(cx));
    composer.update(cx, |composer, _| assert_eq!(composer.draft(), "first"));
    composer.update(cx, |composer, cx| composer.recall_previous(cx));
    composer.update(cx, |composer, _| {
        assert_eq!(composer.draft(), "first", "the oldest prompt is the end of the walk")
    });
    composer.update(cx, |composer, cx| composer.recall_next(cx));
    composer.update(cx, |composer, _| assert_eq!(composer.draft(), "second"));
    composer.update(cx, |composer, cx| composer.recall_next(cx));
    composer.update(cx, |composer, _| assert_eq!(composer.draft(), "", "past the newest is the draft"));
}

#[gpui_kit::test]
fn the_composer_stops_gently_and_clears(cx: &mut TestAppContext) {
    let backend = backend(cx);
    let composer = cx.update({
        let backend = backend.clone();
        |cx| cx.new(|cx| PromptComposer::new(backend, "prompt-1", cx))
    });
    let stop = composer.update(cx, |composer, _| composer.stop_button());
    stop.update(cx, |stop, _| stop.set_running(true));
    composer.update(cx, |composer, cx| composer.stop(cx)).expect("stop");
    composer.update(cx, |composer, cx| composer.set_draft("half typed", cx));
    composer.update(cx, |composer, cx| composer.clear(cx)).expect("clear");
    assert_eq!(
        backend.actions("prompt-1"),
        vec![RunAction::SoftStop, RunAction::Clear],
        "Stop is the gentle one; Clear empties the queue"
    );
    composer.update(cx, |composer, _| assert_eq!(composer.draft(), ""));
}

#[gpui_kit::test]
fn the_queue_cycles_a_mode_removes_an_item_and_stops_a_worker(cx: &mut TestAppContext) {
    let backend = cx.update(|cx| {
        Rc::new(
            FakeBackend::new(cx)
                .with_queue(
                    "orch-1",
                    vec![
                        PendingItem::new("q1", "then this", QueueMode::Queue),
                        PendingItem::new("q2", "and this", QueueMode::Steer),
                    ],
                )
                .with_workers(
                    "orch-1",
                    vec![
                        WorkerItem::new("w1", "worker one", WorkerState::Running),
                        WorkerItem::new("w2", "worker two", WorkerState::Stopped),
                    ],
                ),
        )
    });
    let view = cx.update({
        let backend = backend.clone();
        |cx| cx.new(|cx| RunQueueView::new(backend, "orch-1", cx))
    });
    view.update(cx, |view, _| {
        assert_eq!(view.pending().len(), 2);
        assert_eq!(view.workers().len(), 2);
    });
    view.update(cx, |view, cx| view.cycle_mode("q1", cx)).expect("mode");
    view.update(cx, |view, cx| view.remove("q2", cx)).expect("remove");
    view.update(cx, |view, cx| view.stop_worker("w1", cx)).expect("stop");
    assert_eq!(
        backend.actions("orch-1"),
        vec![
            RunAction::SetMode { item: "q1".into(), mode: QueueMode::Steer },
            RunAction::Remove { item: "q2".into() },
            RunAction::Worker { worker: "w1".into(), op: WorkerOp::Stop },
        ]
    );
    // The queue the backend serves followed the commands, as a host's would.
    view.update(cx, |view, _| {
        assert_eq!(view.pending().len(), 1);
        assert_eq!(view.pending()[0].mode, QueueMode::Steer);
    });
}

#[gpui_kit::test]
fn the_inbox_answers_focuses_and_stops_everything(cx: &mut TestAppContext) {
    let backend = cx.update(|cx| {
        Rc::new(
            FakeBackend::new(cx)
                .with_decision(decision("d1", "agent-1", "write_file"))
                .with_decision(decision("d2", "agent-2", "run_command")),
        )
    });
    let dock = cx.update({
        let backend = backend.clone();
        |cx| cx.new(|cx| DecisionInboxDock::new(backend, cx))
    });
    dock.update(cx, |dock, cx| assert_eq!(dock.count(cx), 2, "every graph's decisions"));
    dock.update(cx, |dock, cx| dock.answer(DecisionId::from("d2"), Decision::AllowRun, cx)).expect("answer");
    dock.update(cx, |dock, cx| dock.focus("agent-1", cx));
    dock.update(cx, |dock, cx| dock.stop_all(cx)).expect("stop all");
    assert_eq!(
        backend.calls(),
        vec![
            Call::Answered { id: DecisionId::from("d2"), decision: Decision::AllowRun },
            Call::Focused("agent-1".into()),
            Call::StopAll,
        ]
    );
    dock.update(cx, |dock, cx| assert_eq!(dock.count(cx), 1, "an answered decision leaves the inbox"));
}

#[gpui_kit::test]
fn the_grant_manager_revokes_a_grant_and_a_pin_and_promotes(cx: &mut TestAppContext) {
    let backend = cx.update(|cx| {
        Rc::new(
            FakeBackend::new(cx)
                .with_grant(GrantRow::new("g1", "agent-1", "read+write"))
                .with_pin(PinRow::new("p1", "build/pkg.wasm", "9f86d081884c7d659a2feaa0c55ad015")),
        )
    });
    let dock = cx.update({
        let backend = backend.clone();
        |cx| cx.new(|cx| GrantManagerDock::new(backend, cx))
    });
    dock.update(cx, |dock, cx| {
        assert_eq!(dock.grants(cx).len(), 1);
        assert_eq!(dock.pins(cx).len(), 1);
        assert_eq!(dock.pins(cx)[0].short_hash(), "9f86d081", "the row shows the first eight digits");
    });
    dock.update(cx, |dock, cx| dock.revoke(GrantId::from("g1"), cx));
    dock.update(cx, |dock, cx| dock.revoke_pin(PinId::from("p1"), cx));
    dock.update(cx, |dock, cx| dock.set_target("dev-node-7", cx));
    dock.update(cx, |dock, cx| dock.promote(cx)).expect("promote");
    assert_eq!(
        backend.calls(),
        vec![
            Call::Revoked(GrantId::from("g1")),
            Call::RevokedPin(PinId::from("p1")),
            Call::Promoted("dev-node-7".into()),
        ]
    );
    dock.update(cx, |dock, cx| {
        assert!(dock.grants(cx).is_empty(), "a revoked grant leaves");
        assert!(dock.pins(cx).is_empty(), "a revoked pin leaves");
    });
}

#[gpui_kit::test]
fn a_refused_write_keeps_its_error_on_the_view(cx: &mut TestAppContext) {
    use silk_gpui::UiError;
    let backend = cx.update(|cx| {
        Rc::new(
            FakeBackend::new(cx)
                .with_decision(decision("d1", "agent-1", "write_file"))
                .refusing(UiError::Refused("the run ended".into())),
        )
    });
    let strip = cx.update({
        let backend = backend.clone();
        |cx| cx.new(|cx| DecisionStrip::new(backend, None, cx))
    });
    strip.update(cx, |strip, cx| {
        let error = strip.answer(Decision::AllowOnce, cx).expect_err("refused");
        assert_eq!(error, UiError::Refused("the run ended".into()));
        assert!(strip.error().is_some(), "the strip says why");
        assert_eq!(strip.decisions().len(), 1, "and keeps the decision open");
    });
    assert_eq!(backend.answers(), vec![], "a refused answer was not recorded");
}

/// A window holding any view, so what it draws is laid out and can be found.
struct Host<V> {
    view: gpui_kit::Entity<V>,
}

impl<V: Render> Render for Host<V> {
    fn render(
        &mut self,
        _window: &mut gpui_kit::Window,
        _cx: &mut gpui_kit::Context<Self>,
    ) -> impl gpui_kit::IntoElement {
        self.view.clone()
    }
}

#[gpui_kit::test]
fn the_agent_body_draws_its_transcript_strip_and_stop(cx: &mut TestAppContext) {
    let backend =
        cx.update(|cx| Rc::new(FakeBackend::new(cx).with_decision(decision("d1", "agent-1", "write_file"))));
    let win = cx.add_window({
        let backend = backend.clone();
        move |_window, cx| Host { view: cx.new(|cx| AgentBodyView::new(backend, "agent-1", cx)) }
    });
    let mut vcx = VisualTestContext::from_window(win.into(), cx);
    vcx.run_until_parked();
    assert!(vcx.debug_bounds("silk.agent_body").is_some(), "the body draws");
    assert!(vcx.debug_bounds("silk.stop").is_some(), "with its stop button");
    assert!(vcx.debug_bounds("silk.decision_strip").is_some(), "and its decision strip");
}

#[gpui_kit::test]
fn the_inbox_and_grant_manager_draw(cx: &mut TestAppContext) {
    let backend = cx.update(|cx| {
        Rc::new(
            FakeBackend::new(cx)
                .with_decision(decision("d1", "agent-1", "write_file"))
                .with_grant(GrantRow::new("g1", "agent-1", "read"))
                .with_pin(PinRow::new("p1", "build/pkg.wasm", "9f86d081884c7d659a2feaa0c55ad015")),
        )
    });
    let inbox = {
        let backend = backend.clone();
        cx.add_window(move |_window, cx| Host { view: cx.new(|cx| DecisionInboxDock::new(backend, cx)) })
    };
    let mut vcx = VisualTestContext::from_window(inbox.into(), cx);
    vcx.run_until_parked();
    assert!(vcx.debug_bounds("silk.decision_inbox").is_some(), "the inbox draws");
    assert!(vcx.debug_bounds("silk.inbox.stop_all").is_some(), "with the emergency stop");
    assert!(vcx.debug_bounds("silk.inbox.d1.focus").is_some(), "and a row to focus");
    let grants = {
        let backend = backend.clone();
        cx.add_window(move |_window, cx| Host { view: cx.new(|cx| GrantManagerDock::new(backend, cx)) })
    };
    let mut vcx = VisualTestContext::from_window(grants.into(), cx);
    vcx.run_until_parked();
    assert!(vcx.debug_bounds("silk.grant_manager").is_some(), "the grant manager draws");
    assert!(vcx.debug_bounds("silk.grant.g1.revoke").is_some(), "with a revoke per grant");
    assert!(vcx.debug_bounds("silk.pin.p1.hash").is_some(), "and a pin's hash");
    assert!(vcx.debug_bounds("silk.promote").is_some(), "and the human-only promote");
}

#[test]
fn an_unknown_ending_is_a_failure_not_a_silence() {
    assert_eq!(
        RunOutcome::from_ending(&json!({"kind": "melted", "message": "the model vanished"})),
        Some(RunOutcome::Failed { message: "the model vanished".into() })
    );
    assert_eq!(
        RunOutcome::from_ending(&json!("rounds_exhausted")),
        Some(RunOutcome::RoundsExhausted { rounds: 0 })
    );
    assert_eq!(RunOutcome::from_ending(&json!(null)), None);
    assert_eq!(
        RunOutcome::from_ending(&json!({"kind": "rounds_exhausted", "rounds": 7})),
        Some(RunOutcome::RoundsExhausted { rounds: 7 })
    );
}

#[test]
fn a_relay_chain_reads_innermost_first() {
    let request = decision("d1", "worker-2", "write_file");
    assert_eq!(request.chain_label(), "worker-2 → orchestrator");
    assert_eq!(request.node_label(), "worker-2");
    let direct = DecisionRequest::new("d2", "agent-9", "read_file");
    assert_eq!(direct.chain_label(), "direct");
}
