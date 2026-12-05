// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! §16.2's `PromptComposer`: the prompt node's whole body (`nodes/prompt.py`).
//!
//! * a multi-line composer -- GPUI Kit's text engine in LaceStyle's field, with
//!   no code editor: a prompt is prose, so no highlighter, no folding, no
//!   gutter;
//! * a mode segmented control, `Send` / `Queue` / `Steer` / `Interrupt`, which
//!   is what Enter sends;
//! * `Stop` and `Clear`.
//!
//! The keyboard is the design choice §16.2 asks to be reported, and it matches
//! Python where Python had it:
//!
//! | key | does |
//! | --- | --- |
//! | `Enter` | submit in the selected mode, and empty the box |
//! | `Shift+Enter` | a newline, never a submit |
//! | `↑` | the previous prompt, `↓` the next, and past the newest the draft |
//!
//! Enter is the composer's, so the textarea is built with `submit_on_enter`:
//! GPUI Kit then emits `InputEvent::PressEnter` instead of inserting a newline,
//! and Shift+Enter still inserts one. The Stop button is the same
//! [`StopEscalation`] the agent's body has, so both stop buttons escalate
//! identically instead of learning two rules.

use std::rc::Rc;

use gpui_kit::component::ActiveTheme as _;
use gpui_kit::component::input::{InputEvent, TextareaState};
use gpui_kit::prelude::*;
use gpui_kit::{
    AnyElement, App, Context, Entity, Focusable as _, IntoElement, Render, SharedString, Subscription, Window,
};
use gpui_kit::{div, px};
use lace_widgets::controls::{PushButton, Segmented, TextEdit, Tone};

use crate::backend::{RunAction, SilkUiBackend, SubmitMode, UiError};
use crate::layout;
use crate::stop_escalation::{StopEscalation, StopKind};
use crate::style;

/// The prompt composer.
pub struct PromptComposer {
    backend: Rc<dyn SilkUiBackend>,
    uid: String,
    mode: SubmitMode,
    /// What the box holds: the truth, and what a test (and `submit`) reads.
    draft: String,
    /// The prompts sent from here, oldest first.
    history: Vec<String>,
    /// Where `↑`/`↓` are in the history: `None` is the draft, past the newest
    /// prompt.
    at: Option<usize>,
    /// The text engine's state, made the first time the composer is drawn (it
    /// needs a window).
    input: Option<Entity<TextareaState>>,
    /// The key listener on the box, kept so Enter keeps working.
    input_sub: Option<Subscription>,
    /// The stop button, shared with the agent body's view so the escalation
    /// rule is one rule.
    stop: Entity<StopEscalation>,
    /// Why the last write failed.
    error: Option<UiError>,
}

impl PromptComposer {
    /// What the composer asks to be drawn at: as wide as a node body gets.
    pub const PREFERRED_WIDTH: f64 = layout::PROMPT_COMPOSER_WIDTH;

    /// Its rendered height: the textarea, the mode control, the button row and
    /// the hint under them, plus [`layout::HEADROOM`].
    pub const PREFERRED_HEIGHT: f64 = layout::PROMPT_COMPOSER_HEIGHT;

    /// The composer for node *uid*.
    pub fn new(backend: Rc<dyn SilkUiBackend>, uid: impl Into<String>, cx: &mut Context<Self>) -> Self {
        let uid = uid.into();
        let stop = cx.new({
            let backend = backend.clone();
            let uid = uid.clone();
            move |_cx| StopEscalation::new(backend, uid)
        });
        Self {
            backend,
            uid,
            mode: SubmitMode::Send,
            draft: String::new(),
            history: Vec::new(),
            at: None,
            input: None,
            input_sub: None,
            stop,
            error: None,
        }
    }

    /// The node it submits to.
    pub fn uid(&self) -> &str {
        &self.uid
    }

    /// The mode Enter sends in.
    pub fn mode(&self) -> SubmitMode {
        self.mode
    }

    /// Choose the mode (the segmented control's click, or a test).
    pub fn set_mode(&mut self, mode: SubmitMode, cx: &mut Context<Self>) {
        self.mode = mode;
        cx.notify();
    }

    /// What the box holds.
    pub fn draft(&self) -> &str {
        &self.draft
    }

    /// Put text in the box: what typing does, and what a history recall puts
    /// back.
    pub fn set_draft(&mut self, text: impl Into<String>, cx: &mut Context<Self>) {
        self.draft = text.into();
        self.at = None;
        cx.notify();
    }

    /// The prompts sent from here.
    pub fn history(&self) -> &[String] {
        &self.history
    }

    /// Why the last write failed.
    pub fn error(&self) -> Option<&UiError> {
        self.error.as_ref()
    }

    /// The stop button it shares.
    pub fn stop_button(&self) -> Entity<StopEscalation> {
        self.stop.clone()
    }

    /// The text engine's state, once the composer has been drawn.
    pub fn input_state(&self) -> Option<Entity<TextareaState>> {
        self.input.clone()
    }

    /// Submit the box's text in the selected mode, then empty the box. An
    /// empty box (or one holding only whitespace) sends nothing.
    pub fn submit(&mut self, cx: &mut Context<Self>) -> Result<(), UiError> {
        let text = self.draft.trim().to_string();
        if text.is_empty() {
            return Ok(());
        }
        match self.backend.run_action(&self.uid, self.mode.action(text.clone()), cx) {
            Ok(()) => {
                self.history.push(text);
                self.at = None;
                self.clear_draft(cx);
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

    /// What Enter does: submit, which is what `InputEvent::PressEnter` from
    /// the box calls.
    pub fn enter(&mut self, shift: bool, cx: &mut Context<Self>) -> Result<(), UiError> {
        if shift {
            // Shift+Enter is the text engine's own newline: nothing to do.
            return Ok(());
        }
        self.submit(cx)
    }

    /// `↑`: the previous prompt, and at the oldest one it stays there.
    pub fn recall_previous(&mut self, cx: &mut Context<Self>) {
        if self.history.is_empty() {
            return;
        }
        let next = match self.at {
            None => self.history.len() - 1,
            Some(0) => 0,
            Some(index) => index - 1,
        };
        self.at = Some(next);
        self.draft = self.history[next].clone();
        cx.notify();
    }

    /// `↓`: the next prompt, and past the newest one an empty box.
    pub fn recall_next(&mut self, cx: &mut Context<Self>) {
        let Some(index) = self.at else { return };
        if index + 1 < self.history.len() {
            self.at = Some(index + 1);
            self.draft = self.history[index + 1].clone();
        } else {
            self.at = None;
            self.draft.clear();
        }
        cx.notify();
    }

    /// `Stop`: the shared button's press, which is a soft stop first and a
    /// force stop on the second press.
    pub fn stop(&mut self, cx: &mut Context<Self>) -> Result<StopKind, UiError> {
        let this = self.stop.clone();
        let result = this.update(cx, |stop, cx| stop.press(cx));
        cx.notify();
        result
    }

    /// `Clear`: empty the box, and clear the run's queue.
    pub fn clear(&mut self, cx: &mut Context<Self>) -> Result<(), UiError> {
        self.clear_draft(cx);
        match self.backend.run_action(&self.uid, RunAction::Clear, cx) {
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

    /// Empty the box's own state. The text engine is written when the
    /// composer is next drawn (see `render`), because replacing its value
    /// needs a window and a write from a test has none.
    fn clear_draft(&mut self, cx: &mut Context<Self>) {
        self.draft.clear();
        self.at = None;
        cx.notify();
    }

    /// Put the draft into the text engine when the two have drifted apart --
    /// a recalled prompt, a cleared box -- but never while a human is typing
    /// in it.
    fn sync_input(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(input) = self.input.clone() else { return };
        let shown = input.read(cx).value().to_string();
        if shown == self.draft {
            return;
        }
        if input.read(cx).focus_handle(cx).is_focused(window) {
            return;
        }
        let draft = self.draft.clone();
        input.update(cx, |state, cx| {
            state.set_value(SharedString::from(draft), window, cx);
        });
    }

    /// The mode control's index and its labels.
    fn mode_labels() -> Vec<String> {
        SubmitMode::ALL.iter().map(|m| m.label().to_string()).collect()
    }
}

impl Render for PromptComposer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        style::ensure(cx);
        let this = cx.entity();
        let muted = cx.theme().muted_foreground;
        // The box: made once, then kept, so the caret and the selection
        // survive a redraw.
        if self.input.is_none() {
            let created = cx.new(|cx| {
                TextareaState::new(window, cx)
                    .placeholder(SharedString::from("Prompt…"))
                    .submit_on_enter(true)
                    .default_value(SharedString::from(self.draft.clone()))
            });
            let composer = this.downgrade();
            let sub = App::subscribe(cx, &created, move |state, event: &InputEvent, cx| match event {
                InputEvent::Change => {
                    let text = state.read(cx).value().to_string();
                    let _ = composer.update(cx, |composer, cx| {
                        composer.draft = text;
                        cx.notify();
                    });
                }
                InputEvent::PressEnter { shift, .. } => {
                    let shift = *shift;
                    let _ = composer.update(cx, |composer, cx| {
                        let _ = composer.enter(shift, cx);
                    });
                }
                _ => {}
            });
            self.input_sub = Some(sub);
            self.input = Some(created);
        }
        self.sync_input(window, cx);
        let input = self.input.clone().expect("made above");
        let mut elements: Vec<AnyElement> = Vec::new();
        elements.push(
            div()
                .debug_selector(crate::sel("silk.prompt.input"))
                .w_full()
                .min_w_0()
                .min_h(px(layout::PROMPT_TEXTAREA as f32))
                .max_h(px(layout::PROMPT_TEXTAREA_MAX as f32))
                .overflow_hidden()
                .child(TextEdit::new("silk.prompt.input", &input))
                .into_any_element(),
        );
        // The segmented control: which mode Enter sends in.
        let modes = this.clone();
        elements.push(
            div()
                .flex()
                .w_full()
                .min_w_0()
                .items_center()
                .gap_2()
                .debug_selector(crate::sel("silk.prompt.modes"))
                .child(
                    div().flex_1().min_w_0().child(
                        Segmented::new("silk.prompt.modes", Self::mode_labels())
                            .selected(SubmitMode::ALL.iter().position(|m| *m == self.mode))
                            .on_select(move |index, _, cx| {
                                let mode = SubmitMode::ALL.get(index).copied().unwrap_or_default();
                                modes.update(cx, |composer, cx| composer.set_mode(mode, cx));
                            }),
                    ),
                )
                .into_any_element(),
        );
        // `[Send (Enter)] [Stop] [Clear]`: the send button takes what is left
        // and ellipsises ("Interrupt (Enter)" on a narrow node), the other two
        // keep their own width, and the row wraps rather than overflowing.
        let send = this.clone();
        let clear = this.clone();
        elements.push(
            div()
                .flex()
                .flex_wrap()
                .w_full()
                .min_w_0()
                .items_center()
                .gap_2()
                .debug_selector(crate::sel("silk.prompt.actions"))
                .child(div().flex_1().min_w_0().debug_selector(crate::sel("silk.prompt.send")).child(
                    PushButton::new("silk.prompt.send", format!("{} (Enter)", self.mode.label())).on_click(
                        move |_, cx| {
                            send.update(cx, |composer, cx| {
                                let _ = composer.submit(cx);
                            });
                        },
                    ),
                ))
                .child(div().flex_none().child(self.stop.clone()))
                .child(div().flex_none().debug_selector(crate::sel("silk.prompt.clear")).child(
                    PushButton::new("silk.prompt.clear", "Clear").tone(Tone::Neutral).on_click(
                        move |_, cx| {
                            clear.update(cx, |composer, cx| {
                                let _ = composer.clear(cx);
                            });
                        },
                    ),
                ))
                .into_any_element(),
        );
        if let Some(error) = &self.error {
            elements.push(
                div().min_w_0().text_xs().child(SharedString::from(error.to_string())).into_any_element(),
            );
        }
        elements.push(
            div()
                .min_w_0()
                .text_xs()
                .text_color(muted)
                .child(SharedString::from(
                    "Enter submits in the chosen mode; Shift+Enter is a newline; ↑ and ↓ walk the history.",
                ))
                .into_any_element(),
        );
        div()
            .id("silk.prompt_composer")
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .overflow_hidden()
            .gap_2()
            .p_2()
            .debug_selector(crate::sel("silk.prompt_composer"))
            .children(elements)
    }
}
