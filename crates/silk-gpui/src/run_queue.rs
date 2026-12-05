// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! §16.2's `RunQueueView`: what is waiting, and, for an orchestrator, what its
//! workers are doing (`widgets/run_queue.py`).
//!
//! Two lists in one box:
//!
//! * **pending items** -- the text's first line, a mode badge a click cycles
//!   Queue → Steer → Interrupt → Queue, and a remove button. Changing a mode or
//!   removing an item is a `run_action` on the node (`SetMode`, `Remove`), so a
//!   host applies it to the same queue its own agent reads; nothing here edits
//!   a local copy and hopes.
//! * **the worker tree** -- an orchestrator's workers, each with a steer button
//!   (which sends the item text to that worker, not to the orchestrator) and a
//!   stop. That distinction is the point of the tree in Python too.

use std::rc::Rc;

use gpui_kit::component::ActiveTheme as _;
use gpui_kit::prelude::*;
use gpui_kit::{AnyElement, App, Context, IntoElement, Render, SharedString, Subscription, Window};
use gpui_kit::{div, px};
use lace_widgets::controls::{Badge, PushButton, Tag, Tone, ToolButton};

use crate::backend::{
    PendingItem, QueueMode, RunAction, SilkUiBackend, UiError, WorkerItem, WorkerOp, WorkerState,
};
use crate::style;

/// The pending queue and the worker tree of one node.
pub struct RunQueueView {
    backend: Rc<dyn SilkUiBackend>,
    uid: String,
    items: Vec<PendingItem>,
    workers: Vec<WorkerItem>,
    /// Why the last write failed.
    error: Option<UiError>,
    _changed: Option<Subscription>,
}

impl RunQueueView {
    /// The view of node *uid*'s queue.
    pub fn new(backend: Rc<dyn SilkUiBackend>, uid: impl Into<String>, cx: &mut Context<Self>) -> Self {
        let uid = uid.into();
        let mut view =
            Self { backend, uid, items: Vec::new(), workers: Vec::new(), error: None, _changed: None };
        view.refresh(cx);
        view.subscribe(cx);
        view
    }

    /// Follow the backend, so an item queued by a run appears as it lands.
    fn subscribe(&mut self, cx: &mut Context<Self>) {
        let this = cx.entity().downgrade();
        self._changed = Some(self.backend.subscribe(
            cx,
            Box::new(move |cx| {
                let _ = this.update(cx, |view, cx| {
                    view.refresh(cx);
                    cx.notify();
                });
            }),
        ));
    }

    /// Re-read the queue and the workers.
    pub fn refresh(&mut self, cx: &App) {
        self.items = self.backend.queue(&self.uid, cx);
        self.workers = self.backend.workers(&self.uid, cx);
    }

    /// Move to another node.
    pub fn set_uid(&mut self, uid: impl Into<String>, cx: &mut Context<Self>) {
        self.uid = uid.into();
        self.refresh(cx);
        cx.notify();
    }

    /// The node it shows.
    pub fn uid(&self) -> &str {
        &self.uid
    }

    /// What is waiting.
    pub fn pending(&self) -> &[PendingItem] {
        &self.items
    }

    /// The orchestrator's workers.
    pub fn workers(&self) -> &[WorkerItem] {
        &self.workers
    }

    /// Why the last write failed.
    pub fn error(&self) -> Option<&UiError> {
        self.error.as_ref()
    }

    /// Change one item's mode.
    pub fn set_mode(&mut self, item: &str, mode: QueueMode, cx: &mut Context<Self>) -> Result<(), UiError> {
        self.send(RunAction::SetMode { item: item.to_string(), mode }, cx)
    }

    /// Move one item to the next mode: what a click on its badge does.
    pub fn cycle_mode(&mut self, item: &str, cx: &mut Context<Self>) -> Result<(), UiError> {
        let Some(current) = self.items.iter().find(|i| i.id == item) else {
            return Err(UiError::gone("queue item", item));
        };
        self.set_mode(item, current.mode.next(), cx)
    }

    /// Drop one item.
    pub fn remove(&mut self, item: &str, cx: &mut Context<Self>) -> Result<(), UiError> {
        self.send(RunAction::Remove { item: item.to_string() }, cx)
    }

    /// Send *text* to one worker.
    pub fn steer_worker(
        &mut self,
        worker: &str,
        text: impl Into<String>,
        cx: &mut Context<Self>,
    ) -> Result<(), UiError> {
        let op = WorkerOp::Steer { text: text.into() };
        self.send(RunAction::Worker { worker: worker.to_string(), op }, cx)
    }

    /// Stop one worker.
    pub fn stop_worker(&mut self, worker: &str, cx: &mut Context<Self>) -> Result<(), UiError> {
        let op = WorkerOp::Stop;
        self.send(RunAction::Worker { worker: worker.to_string(), op }, cx)
    }

    /// Queue a steer for the whole node (the composer's Steer mode does this
    /// through its own action; the queue view has no input of its own).
    pub fn queue_text(&mut self, text: impl Into<String>, cx: &mut Context<Self>) -> Result<(), UiError> {
        self.send(RunAction::Queue { text: text.into() }, cx)
    }

    /// One command, with the bookkeeping every write shares.
    fn send(&mut self, action: RunAction, cx: &mut Context<Self>) -> Result<(), UiError> {
        match self.backend.run_action(&self.uid, action, cx) {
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

    /// One pending row: its preview, its mode badge and its remove button.
    fn item_row(&self, item: &PendingItem, this: &gpui_kit::Entity<Self>) -> AnyElement {
        let id = item.id.clone();
        let mode = this.clone();
        let badge_id = item.id.clone();
        let remove = this.clone();
        let tone = match item.mode {
            QueueMode::Queue => Tone::Neutral,
            QueueMode::Steer => Tone::Info,
            QueueMode::Interrupt => Tone::Warning,
        };
        div()
            .flex()
            .w_full()
            .min_w_0()
            .items_center()
            .gap_2()
            .debug_selector(crate::sel(format!("silk.queue.{}", item.id)))
            .child(
                div()
                    .id(gpui_kit::ElementId::Name(SharedString::from(format!("silk.queue.{}.mode", item.id))))
                    .debug_selector(crate::sel(format!("silk.queue.{}.mode", item.id)))
                    .child(Tag::new(item.mode.label()).tone(tone).outline())
                    .on_click(move |_, _window, cx| {
                        let badge_id = badge_id.clone();
                        mode.update(cx, |view, cx| {
                            let _ = view.cycle_mode(&badge_id, cx);
                        });
                    }),
            )
            .child(div().flex_1().min_w_0().text_sm().child(SharedString::from(item.preview(80))))
            .child(div().debug_selector(crate::sel(format!("silk.queue.{}.remove", item.id))).child(
                ToolButton::new("silk.queue.remove", "✕").on_click(move |_, cx| {
                    let id = id.clone();
                    remove.update(cx, |view, cx| {
                        let _ = view.remove(&id, cx);
                    });
                }),
            ))
            .into_any_element()
    }

    /// One worker row: its name, its state and its two actions.
    fn worker_row(&self, worker: &WorkerItem, this: &gpui_kit::Entity<Self>) -> AnyElement {
        let stop = this.clone();
        let steer = this.clone();
        let stop_id = worker.id.clone();
        let steer_id = worker.id.clone();
        let state_tone = match worker.state {
            WorkerState::Running => Tone::Success,
            WorkerState::Idle => Tone::Neutral,
            WorkerState::Stopped => Tone::Danger,
        };
        let mut row = div()
            .flex()
            .w_full()
            .min_w_0()
            .items_center()
            .gap_2()
            .pl(px(12.0))
            .debug_selector(crate::sel(format!("silk.worker.{}", worker.id)))
            .child(
                div().flex_1().min_w_0().truncate().text_sm().child(SharedString::from(worker.label.clone())),
            )
            .child(div().flex_none().child(Tag::new(worker.state.label()).tone(state_tone).outline()))
            .child(
                div()
                    .flex_none()
                    .debug_selector(crate::sel(format!("silk.worker.{}.steer", worker.id)))
                    .child(PushButton::new("silk.worker.steer", "Steer").on_click(move |_, cx| {
                        let id = steer_id.clone();
                        steer.update(cx, |view, cx| {
                            let _ = view.steer_worker(&id, "keep going", cx);
                        });
                    })),
            );
        if worker.state.stoppable() {
            row = row.child(
                div()
                    .flex_none()
                    .debug_selector(crate::sel(format!("silk.worker.{}.stop", worker.id)))
                    .child(PushButton::new("silk.worker.stop", "Stop").tone(Tone::Danger).on_click(
                        move |_, cx| {
                            let id = stop_id.clone();
                            stop.update(cx, |view, cx| {
                                let _ = view.stop_worker(&id, cx);
                            });
                        },
                    )),
            );
        }
        row.into_any_element()
    }
}

impl Render for RunQueueView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        style::ensure(cx);
        let muted = cx.theme().muted_foreground;
        let this = cx.entity();
        let mut rows: Vec<AnyElement> = Vec::new();
        if !self.items.is_empty() {
            rows.push(
                div()
                    .flex()
                    .min_w_0()
                    .items_center()
                    .gap_2()
                    .child(div().flex_none().child(Badge::count(self.items.len())))
                    .child(div().flex_1().min_w_0().truncate().text_sm().child(SharedString::from("Queued")))
                    .into_any_element(),
            );
            rows.extend(self.items.iter().map(|item| self.item_row(item, &this)));
        }
        if !self.workers.is_empty() {
            rows.push(
                div()
                    .flex()
                    .min_w_0()
                    .items_center()
                    .gap_2()
                    .child(div().flex_none().child(Badge::count(self.workers.len())))
                    .child(div().flex_1().min_w_0().truncate().text_sm().child(SharedString::from("Workers")))
                    .into_any_element(),
            );
            rows.extend(self.workers.iter().map(|worker| self.worker_row(worker, &this)));
        }
        if rows.is_empty() {
            rows.push(
                div()
                    .text_xs()
                    .text_color(muted)
                    .child(SharedString::from("Nothing queued."))
                    .into_any_element(),
            );
        }
        if let Some(error) = &self.error {
            rows.push(div().text_xs().child(SharedString::from(error.to_string())).into_any_element());
        }
        div()
            .id("silk.run_queue")
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .overflow_hidden()
            .gap_1()
            .debug_selector(crate::sel("silk.run_queue"))
            .children(rows)
    }
}
