// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! §16.2's `AgentBodyView`: an agent node's streamed conversation, its spend,
//! its ending, and the three views it embeds -- `RunQueueView`,
//! `DecisionStrip` and `StopEscalation` (`nodes/agent.py`'s Qt half).
//!
//! The body is a *fold* of the stream: `silk-core` emits [`StreamEvent`]s and
//! this view keeps the four things a human reads -- the text so far, the token
//! and cost badge, the model that produced it and, when the run ends, its
//! [`RunOutcome`]. Nothing here re-renders the run; a host that replays a
//! session's events through [`AgentBodyView::apply`] gets the same body a live
//! run leaves.
//!
//! The transcript is GPUI Kit's Markdown widget, which is the plan's one use of
//! a Markdown *renderer* in a Silk view: streaming text arrives in deltas that
//! split a heading or a fence anywhere, so the widget is fed the whole text
//! each time rather than the delta.

use std::rc::Rc;

use gpui_kit::component::ActiveTheme as _;
use gpui_kit::component::text::TextView;
use gpui_kit::prelude::*;
use gpui_kit::{AnyElement, Context, Entity, IntoElement, Render, SharedString, Subscription, Window};
use gpui_kit::{div, px};
use lace_widgets::controls::{PushButton, Tag, Tone};
use silk_wire::StreamEvent;

use crate::backend::{RunAction, RunOutcome, SilkUiBackend, UiError};
use crate::decision_strip::DecisionStrip;
use crate::layout;
use crate::run_queue::RunQueueView;
use crate::stop_escalation::StopEscalation;
use crate::style;

/// An agent's body: the conversation, the spend, the queue, the decisions and
/// the stop button.
pub struct AgentBodyView {
    backend: Rc<dyn SilkUiBackend>,
    uid: String,
    /// The streamed text, as Markdown.
    transcript: String,
    /// The tokens the run has used.
    tokens: u64,
    /// The prompt tokens the run started with.
    input_tokens: u64,
    /// The spend so far, and its currency (D90).
    cost: f64,
    currency: String,
    /// The model that produced the text.
    model: Option<String>,
    /// The ending, when the run has one.
    outcome: Option<RunOutcome>,
    /// The rounds the run took, when it said.
    rounds: u32,
    /// The last error the view itself has to report.
    error: Option<UiError>,
    queue: Entity<RunQueueView>,
    strip: Entity<DecisionStrip>,
    stop: Entity<StopEscalation>,
    _changed: Option<Subscription>,
}

impl AgentBodyView {
    /// What the body asks to be drawn at: a header, a bounded transcript, a
    /// decision strip with one decision open and the run queue, all inside one
    /// node.
    pub const PREFERRED_WIDTH: f64 = 460.0;

    /// Its rendered height, with [`crate::layout::HEADROOM`] over the box
    /// below. The body is drawn capped at [`crate::layout::AGENT_BODY_HEIGHT`],
    /// so a longer stream scrolls inside the transcript's place instead of
    /// growing the node past its border.
    pub const PREFERRED_HEIGHT: f64 = crate::layout::AGENT_BODY_HEIGHT + crate::layout::HEADROOM;

    /// The body of node *uid*.
    pub fn new(backend: Rc<dyn SilkUiBackend>, uid: impl Into<String>, cx: &mut Context<Self>) -> Self {
        let uid = uid.into();
        let queue = cx.new({
            let backend = backend.clone();
            let uid = uid.clone();
            move |cx| RunQueueView::new(backend, uid, cx)
        });
        let strip = cx.new({
            let backend = backend.clone();
            let uid = uid.clone();
            move |cx| DecisionStrip::new(backend, Some(uid), cx)
        });
        let stop = cx.new({
            let backend = backend.clone();
            let uid = uid.clone();
            move |_cx| StopEscalation::new(backend, uid)
        });
        let mut body = Self {
            backend,
            uid,
            transcript: String::new(),
            tokens: 0,
            input_tokens: 0,
            cost: 0.0,
            currency: String::new(),
            model: None,
            outcome: None,
            rounds: 0,
            error: None,
            queue,
            strip,
            stop,
            _changed: None,
        };
        body.subscribe(cx);
        body
    }

    /// Follow the backend: a decision answered in the inbox leaves this body's
    /// strip too.
    fn subscribe(&mut self, cx: &mut Context<Self>) {
        let this = cx.entity().downgrade();
        self._changed = Some(self.backend.subscribe(
            cx,
            Box::new(move |cx| {
                let _ = this.update(cx, |body, cx| {
                    body.queue.update(cx, |queue, cx| queue.refresh(cx));
                    body.strip.update(cx, |strip, cx| strip.refresh(cx));
                    cx.notify();
                });
            }),
        ));
    }

    /// The node it draws.
    pub fn uid(&self) -> &str {
        &self.uid
    }

    /// The text so far.
    pub fn transcript(&self) -> &str {
        &self.transcript
    }

    /// The tokens the run has used.
    pub fn tokens(&self) -> u64 {
        self.tokens
    }

    /// The spend so far.
    pub fn cost(&self) -> f64 {
        self.cost
    }

    /// The model that produced the text.
    pub fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    /// The run's ending, once it has one.
    pub fn outcome(&self) -> Option<&RunOutcome> {
        self.outcome.as_ref()
    }

    /// The rounds the run took.
    pub fn rounds(&self) -> u32 {
        self.rounds
    }

    /// Why the last write failed.
    pub fn error(&self) -> Option<&UiError> {
        self.error.as_ref()
    }

    /// The embedded views, for a test that drives one of them directly.
    pub fn queue(&self) -> Entity<RunQueueView> {
        self.queue.clone()
    }

    /// The embedded decision strip.
    pub fn strip(&self) -> Entity<DecisionStrip> {
        self.strip.clone()
    }

    /// The embedded stop button.
    pub fn stop(&self) -> Entity<StopEscalation> {
        self.stop.clone()
    }

    /// The badge's text: tokens in and out, and the spend.
    pub fn badge(&self) -> String {
        let mut text = format!("{} out · {} in", self.tokens, self.input_tokens);
        if self.cost > 0.0 && !self.currency.is_empty() {
            text.push_str(&format!(" · {:.4} {}", self.cost, self.currency));
        }
        text
    }

    /// Fold one stream event into the body (§6.6).
    pub fn apply(&mut self, event: &StreamEvent, cx: &mut Context<Self>) {
        match event {
            StreamEvent::RunStart { model, input_tokens, .. } => {
                self.transcript.clear();
                self.tokens = 0;
                self.input_tokens = input_tokens.unwrap_or_default();
                self.model = model.clone();
                self.outcome = None;
                self.rounds = 0;
                self.stop.update(cx, |stop, _| stop.set_running(true));
            }
            // A cumulative text is the truth where the run sends one; a host
            // that only sends deltas is followed delta by delta.
            StreamEvent::Delta { delta, cumulative_text, total_tokens, .. } => {
                if cumulative_text.is_empty() {
                    self.transcript.push_str(delta);
                } else {
                    self.transcript = cumulative_text.clone();
                }
                self.tokens = *total_tokens;
            }
            StreamEvent::RunResult { tokens, input_tokens, .. } => {
                self.tokens = *tokens;
                self.input_tokens = *input_tokens;
            }
            StreamEvent::FinalResult { tokens, input_tokens, .. } => {
                self.tokens = *tokens;
                self.input_tokens = *input_tokens;
            }
            StreamEvent::CostUpdate { cost, currency } => {
                self.cost = *cost;
                self.currency = currency.clone();
            }
            StreamEvent::RunFinished { rounds, ending, .. } => {
                self.rounds = *rounds;
                self.outcome = RunOutcome::from_ending(ending);
                self.stop.update(cx, |stop, _| stop.set_running(false));
            }
            StreamEvent::Error { error, .. } => {
                // A failed run's error is part of what a human reads: keep it
                // in the transcript rather than in a banner that hides the
                // text above it.
                if !self.transcript.is_empty() {
                    self.transcript.push_str("\n\n");
                }
                self.transcript.push_str(&format!("**error:** {error}"));
                self.outcome = Some(RunOutcome::Failed { message: error.clone() });
            }
            _ => {}
        }
        cx.notify();
    }

    /// Fold a whole session's events, in order.
    pub fn apply_all<'a>(
        &mut self,
        events: impl IntoIterator<Item = &'a StreamEvent>,
        cx: &mut Context<Self>,
    ) {
        for event in events {
            self.apply(event, cx);
        }
    }

    /// Start over: the body the next run begins from.
    pub fn reset(&mut self, cx: &mut Context<Self>) {
        self.transcript.clear();
        self.tokens = 0;
        self.input_tokens = 0;
        self.cost = 0.0;
        self.currency.clear();
        self.model = None;
        self.outcome = None;
        self.rounds = 0;
        self.error = None;
        cx.notify();
    }

    /// Send one action to the node.
    pub fn run_action(&mut self, action: RunAction, cx: &mut Context<Self>) -> Result<(), UiError> {
        match self.backend.run_action(&self.uid, action, cx) {
            Ok(()) => {
                self.error = None;
                cx.notify();
                Ok(())
            }
            Err(error) => {
                self.error = Some(error.clone());
                cx.notify();
                Err(error)
            }
        }
    }

    /// The banner's *Continue*: run again where the round budget ran out.
    pub fn continue_run(&mut self, cx: &mut Context<Self>) -> Result<(), UiError> {
        self.run_action(RunAction::Continue, cx)
    }

    /// Drop the transcript and the queue.
    pub fn clear(&mut self, cx: &mut Context<Self>) -> Result<(), UiError> {
        let result = self.run_action(RunAction::Clear, cx);
        if result.is_ok() {
            self.reset(cx);
        }
        result
    }

    /// The ending banner, when there is one: its sentence and, for a run that
    /// ran out of rounds, *Continue*.
    fn banner(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let outcome = self.outcome.clone()?;
        let this = cx.entity();
        let tone = match &outcome {
            RunOutcome::Completed => Tone::Success,
            RunOutcome::Stopped => Tone::Neutral,
            RunOutcome::Failed { .. } => Tone::Danger,
            RunOutcome::RoundsExhausted { .. } => Tone::Warning,
        };
        let mut banner = div()
            .flex()
            .min_w_0()
            .items_center()
            .gap_2()
            .debug_selector(crate::sel("silk.agent.banner"))
            .child(div().flex_none().child(Tag::new(outcome.banner()).tone(tone).outline()));
        if outcome.continuable() {
            banner = banner.child(div().debug_selector(crate::sel("silk.agent.continue")).child(
                PushButton::new("silk.agent.continue", "Continue").on_click(move |_, cx| {
                    this.update(cx, |body, cx| {
                        let _ = body.continue_run(cx);
                    });
                }),
            ));
        }
        Some(banner.into_any_element())
    }
}

impl Render for AgentBodyView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        style::ensure(cx);
        let muted = cx.theme().muted_foreground;
        let badge = self.badge();
        let model = self.model.clone().unwrap_or_else(|| "no model yet".to_string());
        // The header is one row of three parts: the model, which yields (it
        // ellipsises rather than pushing the others out); the badge and the
        // stop button, which keep their own width.
        let mut header = div()
            .flex()
            .w_full()
            .min_w_0()
            .items_center()
            .justify_between()
            .gap_2()
            .debug_selector(crate::sel("silk.agent.header"))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_w_0()
                    .items_center()
                    .gap_2()
                    .child(div().flex_1().min_w_0().text_sm().truncate().child(SharedString::from(model)))
                    .child(
                        div()
                            .flex_none()
                            .debug_selector(crate::sel("silk.agent.badge"))
                            .child(Tag::new(badge).tone(Tone::Info).outline()),
                    ),
            )
            .child(div().flex_none().child(self.stop.clone()));
        if let Some(element) = self.banner(cx) {
            header = header.child(element);
        }
        // The body is a box, not a column that keeps growing: a streamed
        // transcript scrolls inside it and never pushes the strip or the
        // queue past the node's border.
        let mut body = div()
            .id("silk.agent_body")
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .max_h(px(layout::AGENT_BODY_HEIGHT as f32))
            .overflow_hidden()
            .gap_2()
            .p_2()
            .debug_selector(crate::sel("silk.agent_body"))
            .child(header);
        if self.transcript.is_empty() {
            body = body.child(
                div().text_xs().text_color(muted).child(SharedString::from("Nothing has been streamed yet.")),
            );
        } else {
            body = body.child(
                div()
                    .id("silk.agent.transcript")
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .min_w_0()
                    .max_h(px(layout::TRANSCRIPT_HEIGHT as f32))
                    .overflow_y_scroll()
                    .debug_selector(crate::sel("silk.agent.transcript"))
                    .child(TextView::markdown("silk.agent.transcript", self.transcript.clone())),
            );
        }
        body = body.child(self.strip.clone()).child(self.queue.clone());
        if let Some(error) = &self.error {
            body = body.child(div().min_w_0().text_xs().child(SharedString::from(error.to_string())));
        }
        body
    }
}
