// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! §16.2's `DecisionStrip`: a tool call waiting for a human, and the four
//! answers.
//!
//! Python's `widgets/decision_strip.py` draws one decision inside an agent's
//! body; this is the same strip, and the Decision Inbox dock (D59) is the same
//! four answers over every graph's decisions at once. The keys are the design
//! choice §16.2 asks to be reported:
//!
//! * `1` Deny, `2` Allow once, `3` Allow this run, `4` Always allow -- in the
//!   buttons' own left-to-right order, so the digits are the muscle memory
//!   Python's strip never had and every confirmation dialog has. The digit is
//!   drawn on the button ("Deny (1)"), so it is discoverable rather than a
//!   secret.
//! * The keys are read by the strip itself, which is why it tracks a focus
//!   handle: with two decisions open in one body, `1`-`4` answer the one the
//!   strip has selected, never both.

use std::rc::Rc;

use gpui_kit::component::ActiveTheme as _;
use gpui_kit::div;
use gpui_kit::prelude::*;
use gpui_kit::{
    AnyElement, App, Context, ElementId, Entity, FocusHandle, Focusable, IntoElement, Render, SharedString,
    Subscription, Window,
};
use lace_widgets::controls::{Badge, PushButton, Tone};

use crate::backend::{Decision, DecisionId, DecisionRequest, SilkUiBackend, UiError};
use crate::style;

/// The strip inside an `AgentBodyView`, and the four answers an inbox row
/// offers.
pub struct DecisionStrip {
    backend: Rc<dyn SilkUiBackend>,
    /// The node whose decisions it answers; `None` answers whatever the
    /// backend has, which is the inbox's mode.
    uid: Option<String>,
    /// The open decisions, as of the last refresh.
    decisions: Vec<DecisionRequest>,
    /// Which one `1`-`4` answers when several are open.
    selected: usize,
    focus: FocusHandle,
    /// Why the last answer failed.
    error: Option<UiError>,
    /// Kept alive for as long as the strip lives: dropping it stops the
    /// refreshes.
    _changed: Option<Subscription>,
}

impl DecisionStrip {
    /// A strip over *uid*'s decisions, or over every graph's when *uid* is
    /// `None`.
    pub fn new(backend: Rc<dyn SilkUiBackend>, uid: Option<String>, cx: &mut Context<Self>) -> Self {
        let mut strip = Self {
            backend,
            uid,
            decisions: Vec::new(),
            selected: 0,
            focus: cx.focus_handle(),
            error: None,
            _changed: None,
        };
        strip.refresh(cx);
        strip.subscribe(cx);
        strip
    }

    /// Follow the backend: a decision that arrives redraws the strip, one
    /// answered elsewhere leaves it.
    fn subscribe(&mut self, cx: &mut Context<Self>) {
        let this = cx.entity().downgrade();
        self._changed = Some(self.backend.subscribe(
            cx,
            Box::new(move |cx| {
                let _ = this.update(cx, |strip, cx| {
                    strip.refresh(cx);
                    cx.notify();
                });
            }),
        ));
    }

    /// Re-read the decisions from the backend, keeping the selection when it
    /// can.
    pub fn refresh(&mut self, cx: &App) {
        let current = self.current().map(|d| d.id.clone());
        let mut decisions = self.backend.decisions(cx);
        if let Some(uid) = &self.uid {
            decisions.retain(|d| d.uid.as_str() == uid);
        }
        self.decisions = decisions;
        self.selected = current
            .and_then(|id| self.decisions.iter().position(|d| d.id == id))
            .unwrap_or(0)
            .min(self.decisions.len().saturating_sub(1));
    }

    /// Move the strip to another node.
    pub fn set_uid(&mut self, uid: Option<String>, cx: &mut App) {
        self.uid = uid;
        self.refresh(cx);
    }

    /// The decisions shown.
    pub fn decisions(&self) -> &[DecisionRequest] {
        &self.decisions
    }

    /// The one the keys answer.
    pub fn current(&self) -> Option<&DecisionRequest> {
        self.decisions.get(self.selected)
    }

    /// Which one is selected.
    pub fn selected(&self) -> usize {
        self.selected
    }

    /// Why the last answer failed.
    pub fn error(&self) -> Option<&UiError> {
        self.error.as_ref()
    }

    /// Whether the strip has anything to answer.
    pub fn is_empty(&self) -> bool {
        self.decisions.is_empty()
    }

    /// Select the decision at *index* (Tab between two in one body, a click in
    /// the inbox).
    pub fn select(&mut self, index: usize, cx: &mut Context<Self>) {
        if index < self.decisions.len() {
            self.selected = index;
            cx.notify();
        }
    }

    /// Answer the selected decision.
    pub fn answer(&mut self, decision: Decision, cx: &mut Context<Self>) -> Result<(), UiError> {
        match self.current() {
            Some(request) => {
                let id = request.id.clone();
                self.answer_id(id, decision, cx)
            }
            None => {
                let error = UiError::gone("decision", "none");
                self.error = Some(error.clone());
                cx.notify();
                Err(error)
            }
        }
    }

    /// Answer the decision at *index*, which is what a click on the strip's
    /// buttons does after selecting its row.
    pub fn answer_at(
        &mut self,
        index: usize,
        decision: Decision,
        cx: &mut Context<Self>,
    ) -> Result<(), UiError> {
        self.select(index, cx);
        self.answer(decision, cx)
    }

    /// Answer one decision by id: the row a human clicked in the inbox may not
    /// be the one the strip had selected.
    pub fn answer_id(
        &mut self,
        id: DecisionId,
        decision: Decision,
        cx: &mut Context<Self>,
    ) -> Result<(), UiError> {
        match self.backend.answer(id, decision, cx) {
            Ok(()) => {
                self.error = None;
                self.refresh(cx);
                cx.notify();
                Ok(())
            }
            Err(error) => {
                self.error = Some(error.clone());
                self.refresh(cx);
                cx.notify();
                Err(error)
            }
        }
    }

    /// What a `1`-`4` key does: answer the selected decision, and say whether
    /// the key was one of ours.
    pub fn shortcut(&mut self, digit: char, cx: &mut Context<Self>) -> bool {
        match Decision::from_digit(digit) {
            Some(decision) => {
                let _ = self.answer(decision, cx);
                true
            }
            None => false,
        }
    }

    /// The four answer buttons of one decision, keyed and selected through
    /// *this*, so the strip and an inbox row draw the same buttons and answer
    /// the same way.
    pub fn answer_buttons(this: Entity<Self>, id: &DecisionId) -> Vec<AnyElement> {
        Decision::ALL
            .iter()
            .map(|decision| {
                let decision = *decision;
                let id = id.clone();
                let this = this.clone();
                let tone = match decision {
                    Decision::Deny => Tone::Danger,
                    Decision::AlwaysAllow => Tone::Success,
                    _ => Tone::Neutral,
                };
                div()
                    .debug_selector(crate::sel(format!("silk.decision.{}", decision.kind())))
                    .child(
                        PushButton::new(
                            ElementId::Name(SharedString::from(format!("silk.decision.{}", decision.kind()))),
                            format!("{} ({})", decision.label(), decision.digit()),
                        )
                        .tone(tone)
                        .on_click(move |_, cx| {
                            this.update(cx, |strip, cx| {
                                let _ = strip.answer_id(id.clone(), decision, cx);
                            });
                        }),
                    )
                    .into_any_element()
            })
            .collect()
    }
}

impl Focusable for DecisionStrip {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for DecisionStrip {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        style::ensure(cx);
        let muted = cx.theme().muted_foreground;
        let warning = cx.theme().warning;
        let error = self.error.clone().map(|e| e.to_string());
        let this = cx.entity();
        let keyboard = this.clone();
        let mut strip = div()
            .id("silk.decision_strip")
            .debug_selector(crate::sel("silk.decision_strip"))
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .overflow_hidden()
            .gap_2()
            .p_2()
            .rounded_md()
            .when(!self.is_empty(), |el| el.border_1().border_color(warning))
            .track_focus(&self.focus)
            .on_key_down(move |event, _, cx| {
                let mut digits = event.keystroke.key.chars();
                if let (Some(digit), None) = (digits.next(), digits.next()) {
                    keyboard.update(cx, |strip, cx| {
                        strip.shortcut(digit, cx);
                    });
                }
            });
        if self.is_empty() {
            strip = strip
                .child(div().min_w_0().text_color(muted).child(SharedString::from("No open decisions.")));
            return strip;
        }
        let count = self.decisions.len();
        if count > 1 {
            strip = strip.child(
                div()
                    .flex()
                    .w_full()
                    .min_w_0()
                    .items_center()
                    .gap_2()
                    .child(div().flex_none().child(Badge::count(count)))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .child(SharedString::from(format!("decision {} of {count}", self.selected + 1))),
                    ),
            );
        }
        let Some(request) = self.current().cloned() else {
            return strip;
        };
        // The tool, its arguments and why it asked: the three lines a human
        // decides on.
        strip = strip
            .child(
                div()
                    .flex()
                    .w_full()
                    .min_w_0()
                    .items_center()
                    .gap_2()
                    .child(
                        div().flex_1().min_w_0().truncate().child(SharedString::from(request.tool.clone())),
                    )
                    .when(!request.agent.is_empty(), |el| {
                        el.child(
                            div()
                                .flex_none()
                                .text_xs()
                                .text_color(muted)
                                .child(SharedString::from(format!("by {}", request.agent))),
                        )
                    })
                    .child(
                        div()
                            .flex_none()
                            .text_xs()
                            .text_color(muted)
                            .child(SharedString::from(format!("relay: {}", request.chain_label()))),
                    ),
            )
            .child(
                div()
                    .min_w_0()
                    .text_xs()
                    .text_color(muted)
                    .child(SharedString::from(request.args_preview.clone())),
            )
            .when(!request.reason.is_empty(), |el| {
                el.child(div().min_w_0().text_sm().child(SharedString::from(request.reason.clone())))
            })
            // The four answers wrap instead of running past the strip's right
            // border: `Deny (1)` and `Always allow (4)` on two lines in a
            // narrow node, never four buttons half outside the box.
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .w_full()
                    .min_w_0()
                    .gap_2()
                    .debug_selector(crate::sel("silk.decision.answers"))
                    .children(Self::answer_buttons(this.clone(), &request.id)),
            );
        if let Some(message) = error {
            strip = strip.child(div().text_xs().child(SharedString::from(message)));
        }
        strip
    }
}
