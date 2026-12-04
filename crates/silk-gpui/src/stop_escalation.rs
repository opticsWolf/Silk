// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! §16.2's `StopEscalation`: one button that stops gently first and hard
//! second.
//!
//! `nodes/agent.py` has a stop button and a separate force stop; the Rust view
//! has the one, and the label says which it will do. The rule, and it is the
//! design choice §16.2 asks to be reported:
//!
//! * the first press is a **soft stop** -- the run finishes the tool call it
//!   is in and then ends;
//! * the next press is a **force stop** when it comes within three seconds of
//!   the soft stop, **or** while the run is still running. The three seconds
//!   are new: Python's second button was always immediate, and an operator
//!   who presses twice in a row means it.
//!
//! The window is measured from the soft press, not from the last press: a
//! third press three seconds after the second is gentle again, so a button
//! that has been sitting pressed does not stay a force stop forever. Only the
//! clock ends the window -- a run that finished by itself still escalates if
//! the operator presses again at once, which is what "within three seconds"
//! means and is the case where they most likely want the next run ended too.

use std::rc::Rc;
use std::time::{Duration, Instant};

use gpui_kit::div;
use gpui_kit::prelude::*;
use gpui_kit::{Context, IntoElement, Render, Window};
use lace_widgets::controls::{PushButton, Tone};

use crate::backend::{SilkUiBackend, UiError};
use crate::style;

/// How long a soft stop stays "recent" for the force stop that follows it.
pub const STOP_WINDOW: Duration = Duration::from_secs(3);

/// What a press of the stop button sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopKind {
    /// First press: finish what you are doing, then end.
    Soft,
    /// Second press: end now.
    Force,
}

impl StopKind {
    /// The command this press sends.
    pub fn action(self) -> crate::backend::RunAction {
        match self {
            StopKind::Soft => crate::backend::RunAction::SoftStop,
            StopKind::Force => crate::backend::RunAction::ForceStop,
        }
    }

    /// The button's label for the press it is about to make.
    pub fn label(self) -> &'static str {
        match self {
            StopKind::Soft => "Stop",
            StopKind::Force => "Force stop",
        }
    }
}

/// The stop button, with the escalation it owns.
pub struct StopEscalation {
    backend: Rc<dyn SilkUiBackend>,
    uid: String,
    /// Whether the run is still going, as the last stream event said.
    running: bool,
    /// When the soft stop was sent, while it still counts.
    soft_at: Option<Instant>,
    /// The last press's kind, for the label and for a test.
    last: Option<StopKind>,
    /// Why the last press failed, if it did.
    error: Option<UiError>,
}

impl StopEscalation {
    /// A stop button for node *uid*'s run.
    pub fn new(backend: Rc<dyn SilkUiBackend>, uid: impl Into<String>) -> Self {
        Self { backend, uid: uid.into(), running: false, soft_at: None, last: None, error: None }
    }

    /// Rebuild for another node (the body view is reused across nodes).
    pub fn set_uid(&mut self, uid: impl Into<String>) {
        self.uid = uid.into();
        self.reset();
    }

    /// The run started or ended. The soft stop's three seconds are the clock's
    /// to end, not a run's: an operator pressing twice has meant it whatever
    /// the stream says in between.
    pub fn set_running(&mut self, running: bool) {
        self.running = running;
    }

    /// Whether a run is going.
    pub fn running(&self) -> bool {
        self.running
    }

    /// The kind the next press sends, which is what the label says. A run that
    /// is still going after a soft stop escalates; one that has ended starts
    /// over.
    pub fn next_kind(&self) -> StopKind {
        match self.soft_at {
            Some(_) if self.running => StopKind::Force,
            _ => StopKind::Soft,
        }
    }

    /// The button's label.
    pub fn label(&self) -> &'static str {
        self.next_kind().label()
    }

    /// The last press's kind.
    pub fn last(&self) -> Option<StopKind> {
        self.last
    }

    /// The last press's error.
    pub fn error(&self) -> Option<&UiError> {
        self.error.as_ref()
    }

    /// Forget the escalation: a new run, or another node.
    pub fn reset(&mut self) {
        self.soft_at = None;
        self.last = None;
        self.error = None;
    }

    /// Press it now.
    pub fn press(&mut self, cx: &mut Context<Self>) -> Result<StopKind, UiError> {
        self.press_at(Instant::now(), cx)
    }

    /// Press it at *now*: what [`StopEscalation::press`] does, with the clock
    /// handed in so a test does not sleep.
    pub fn press_at(&mut self, now: Instant, cx: &mut Context<Self>) -> Result<StopKind, UiError> {
        let kind = self.decide(now);
        match self.backend.run_action(&self.uid, kind.action(), cx) {
            Ok(()) => {
                self.last = Some(kind);
                self.error = None;
                match kind {
                    StopKind::Soft => self.soft_at = Some(now),
                    // A force stop ends it; the next press is gentle again.
                    StopKind::Force => {
                        self.soft_at = None;
                        self.running = false;
                    }
                }
                cx.notify();
                Ok(kind)
            }
            Err(error) => {
                // A refused stop keeps the escalation as it was, so the button
                // still says what it will try next.
                self.error = Some(error.clone());
                cx.notify();
                Err(error)
            }
        }
    }

    /// Which press *now* is, by the rule in this module's docs.
    pub fn decide(&self, now: Instant) -> StopKind {
        match self.soft_at {
            // Still going: the operator pressing again wants it gone now.
            Some(_) if self.running => StopKind::Force,
            Some(at) if now.duration_since(at) <= STOP_WINDOW => StopKind::Force,
            _ => StopKind::Soft,
        }
    }
}

impl Render for StopEscalation {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        style::ensure(cx);
        let this = cx.entity();
        let label = self.label();
        let error = self.error.clone().map(|e| e.to_string());
        let tone = if self.next_kind() == StopKind::Force { Tone::Danger } else { Tone::Neutral };
        let idle = !self.running && self.soft_at.is_none();
        let mut row = div().id("silk.stop_escalation").flex().items_center().gap_2().child(
            div().debug_selector(crate::sel("silk.stop")).child(
                PushButton::new("silk.stop", label).tone(tone).disabled(idle).on_click(move |_, cx| {
                    // A press has nowhere to report an error but the
                    // view: keep it for the label and the tests.
                    this.update(cx, |this, cx| {
                        let _ = this.press(cx);
                    });
                }),
            ),
        );
        if let Some(message) = error {
            row = row.child(div().text_xs().child(gpui_kit::SharedString::from(message)));
        }
        row
    }
}
