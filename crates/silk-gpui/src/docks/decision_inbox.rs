// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.decision_inbox` (§16.2, D59): every open decision across every graph,
//! in one panel.
//!
//! A row is one question: the node that asked, its agent, the tool, the
//! arguments preview and the relay chain the question came up through, with the
//! same four answers the strip offers. Two things it has that a single node's
//! strip cannot:
//!
//! * **click-to-focus** -- the row's label is a button that calls
//!   [`SilkUiBackend::focus_node`],
//!   which brings the asking node into view. That is the design choice §16.2
//!   asks to be reported: Python's inbox switched to the graph's window; a
//!   dock in a shared window moves the canvas instead of the window.
//! * **Stop all agents** -- one header action over every run, which is the
//!   emergency stop an inbox is for; it calls
//!   [`SilkUiBackend::stop_all`].
//!
//! The four answers are the strip's own buttons
//! ([`DecisionStrip::answer_buttons`](crate::decision_strip::DecisionStrip::answer_buttons)),
//! so a change to what "Always allow" means cannot reach one and miss the other.

use std::rc::Rc;

use gpui_kit::component::ActiveTheme as _;
use gpui_kit::div;
use gpui_kit::prelude::*;
use gpui_kit::{AnyElement, App, Context, Entity, IntoElement, Render, SharedString, Subscription, Window};
use lace_widgets::controls::{Badge, PushButton, Tag, Tone};

use crate::backend::{Decision, DecisionId, DecisionRequest, SilkUiBackend, UiError};
use crate::decision_strip::DecisionStrip;
use crate::style;

/// The decision inbox.
pub struct DecisionInboxDock {
    backend: Rc<dyn SilkUiBackend>,
    /// The list and the selection behind it; the four buttons are its own.
    strip: Entity<DecisionStrip>,
    /// Why the last write failed.
    error: Option<UiError>,
    _changed: Option<Subscription>,
}

impl DecisionInboxDock {
    /// The inbox over every graph's decisions.
    pub fn new(backend: Rc<dyn SilkUiBackend>, cx: &mut Context<Self>) -> Self {
        let strip = cx.new({
            let backend = backend.clone();
            move |cx| DecisionStrip::new(backend, None, cx)
        });
        let mut dock = Self { backend, strip, error: None, _changed: None };
        dock.subscribe(cx);
        dock
    }

    /// Repaint when the backend changes: a decision arriving here is what the
    /// dock exists for.
    fn subscribe(&mut self, cx: &mut Context<Self>) {
        let this = cx.entity().downgrade();
        self._changed = Some(self.backend.subscribe(
            cx,
            Box::new(move |cx| {
                let _ = this.update(cx, |dock, cx| {
                    dock.strip.update(cx, |strip, cx| strip.refresh(cx));
                    cx.notify();
                });
            }),
        ));
    }

    /// Every open decision.
    pub fn decisions(&self, cx: &App) -> Vec<DecisionRequest> {
        self.backend.decisions(cx)
    }

    /// How many are open.
    pub fn count(&self, cx: &App) -> usize {
        self.backend.decisions(cx).len()
    }

    /// Why the last write failed.
    pub fn error(&self) -> Option<&UiError> {
        self.error.as_ref()
    }

    /// Answer one decision from its row.
    pub fn answer(
        &mut self,
        id: DecisionId,
        decision: Decision,
        cx: &mut Context<Self>,
    ) -> Result<(), UiError> {
        match self.backend.answer(id, decision, cx) {
            Ok(()) => {
                self.error = None;
                self.strip.update(cx, |strip, cx| strip.refresh(cx));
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

    /// Bring the asking node into view.
    pub fn focus(&mut self, uid: &str, cx: &mut Context<Self>) {
        self.backend.focus_node(uid, cx);
        cx.notify();
    }

    /// Stop every running agent.
    pub fn stop_all(&mut self, cx: &mut Context<Self>) -> Result<(), UiError> {
        match self.backend.stop_all(cx) {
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

    /// One row: what asked, what for, and the four answers.
    fn row(
        &self,
        request: &DecisionRequest,
        strip: Entity<DecisionStrip>,
        this: Entity<Self>,
        border: gpui_kit::Hsla,
    ) -> AnyElement {
        let muted_owner = this.clone();
        let uid = request.uid.as_str().to_string();
        let label = format!("{} · {}", request.node_label(), request.agent);
        div()
            .flex()
            .flex_col()
            .gap_1()
            .p_2()
            .rounded_md()
            .border_1()
            .border_color(border)
            .debug_selector(crate::sel(format!("silk.inbox.{}", request.id)))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div().debug_selector(crate::sel(format!("silk.inbox.{}.focus", request.id))).child(
                            PushButton::new(
                                gpui_kit::ElementId::Name(SharedString::from(format!(
                                    "silk.inbox.{}.focus",
                                    request.id
                                ))),
                                label,
                            )
                            .flat()
                            .on_click(move |_, cx| {
                                let uid = uid.clone();
                                muted_owner.update(cx, |dock, cx| dock.focus(&uid, cx));
                            }),
                        ),
                    )
                    .child(Tag::new(request.tool.clone()).tone(Tone::Warning).outline())
                    .child(
                        div()
                            .text_xs()
                            .child(SharedString::from(format!("relay: {}", request.chain_label()))),
                    ),
            )
            .child(div().text_xs().child(SharedString::from(request.args_preview.clone())))
            .child(div().flex().gap_2().children(DecisionStrip::answer_buttons(strip, &request.id)))
            .into_any_element()
    }

    /// The header: how many are open and the emergency stop.
    fn header_row(&self, cx: &mut Context<Self>) -> AnyElement {
        let this = cx.entity();
        let count = self.backend.decisions(cx).len();
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(div().text_sm().child(SharedString::from("Decisions")))
                    .child(Badge::count(count)),
            )
            .child(
                div().debug_selector(crate::sel("silk.inbox.stop_all")).child(
                    PushButton::new("silk.inbox.stop_all", "Stop all agents")
                        .tone(Tone::Danger)
                        .disabled(count == 0)
                        .on_click(move |_, cx| {
                            this.update(cx, |dock, cx| {
                                let _ = dock.stop_all(cx);
                            });
                        }),
                ),
            )
            .into_any_element()
    }
}

impl Render for DecisionInboxDock {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        style::ensure(cx);
        let muted = cx.theme().muted_foreground;
        let border = cx.theme().border;
        let strip = self.strip.clone();
        let decisions = self.backend.decisions(cx);
        let this = cx.entity();
        let mut rows: Vec<AnyElement> = vec![self.header_row(cx)];
        if decisions.is_empty() {
            rows.push(
                div()
                    .text_xs()
                    .text_color(muted)
                    .child(SharedString::from("No open decisions."))
                    .into_any_element(),
            );
        }
        rows.extend(decisions.iter().map(|request| self.row(request, strip.clone(), this.clone(), border)));
        if let Some(error) = &self.error {
            rows.push(div().text_xs().child(SharedString::from(error.to_string())).into_any_element());
        }
        div()
            .id("silk.decision_inbox")
            .flex()
            .flex_col()
            .gap_2()
            .p_2()
            .debug_selector(crate::sel("silk.decision_inbox"))
            .children(rows)
    }
}
