// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.grant_manager` (§16.2): project grants, build pins and node-dev
//! promotions, in one panel (`widgets/grant_manager.py`).
//!
//! Three sections, three different powers:
//!
//! * **grants** -- who may do what, revoked from here. A revoke calls
//!   [`SilkUiBackend::revoke`] and the
//!   row leaves when the host says it has.
//! * **build pins** -- a pinned artifact's SHA-256, short in the row and whole
//!   in its tooltip, revoked from here too. Showing the hash is the point: a
//!   pin exists so a human can compare it with the build they trust.
//! * **promote** -- *Promote to native*, the human-only action (D71). A dev
//!   node becomes its native implementation; no agent may do it, which is why
//!   it is a button a human presses and not a control a node defines. The node
//!   it promotes is the row's own node when the pin or grant has one, else the
//!   uid typed into the box.

use std::rc::Rc;

use gpui_kit::component::ActiveTheme as _;
use gpui_kit::component::input::InputState;
use gpui_kit::prelude::*;
use gpui_kit::{AnyElement, App, Context, Entity, IntoElement, Render, SharedString, Subscription, Window};
use gpui_kit::{div, px};
use lace_widgets::controls::{LineEdit, PushButton, Tag, Tone};

use crate::backend::{GrantId, GrantRow, PinId, PinRow, SilkUiBackend, UiError};
use crate::style;

/// The grant manager.
pub struct GrantManagerDock {
    backend: Rc<dyn SilkUiBackend>,
    /// The node to promote, when the box names one.
    target: String,
    /// The box's own state, made the first time it is drawn.
    target_input: Option<Entity<InputState>>,
    /// The box's key listener, kept so typing keeps working.
    target_sub: Option<Subscription>,
    /// Why the last write failed.
    error: Option<UiError>,
    _changed: Option<Subscription>,
}

impl GrantManagerDock {
    /// The dock over the workspace's grants and pins.
    pub fn new(backend: Rc<dyn SilkUiBackend>, cx: &mut Context<Self>) -> Self {
        let mut dock = Self {
            backend,
            target: String::new(),
            target_input: None,
            target_sub: None,
            error: None,
            _changed: None,
        };
        dock.subscribe(cx);
        dock
    }

    /// Repaint when the backend changes: a grant an agent took shows up here.
    fn subscribe(&mut self, cx: &mut Context<Self>) {
        let this = cx.entity().downgrade();
        self._changed = Some(self.backend.subscribe(
            cx,
            Box::new(move |cx| {
                let _ = this.update(cx, |_, cx| cx.notify());
            }),
        ));
    }

    /// Every project grant.
    pub fn grants(&self, cx: &App) -> Vec<GrantRow> {
        self.backend.grants(cx)
    }

    /// Every build pin.
    pub fn pins(&self, cx: &App) -> Vec<PinRow> {
        self.backend.pins(cx)
    }

    /// The node the promote button acts on.
    pub fn target(&self) -> &str {
        &self.target
    }

    /// Why the last write failed.
    pub fn error(&self) -> Option<&UiError> {
        self.error.as_ref()
    }

    /// Name the node to promote (what the box's key listener does).
    pub fn set_target(&mut self, uid: impl Into<String>, cx: &mut Context<Self>) {
        self.target = uid.into();
        cx.notify();
    }

    /// Revoke one grant.
    pub fn revoke(&mut self, id: GrantId, cx: &mut Context<Self>) {
        self.backend.revoke(id, cx);
        cx.notify();
    }

    /// Revoke one build pin.
    pub fn revoke_pin(&mut self, id: PinId, cx: &mut Context<Self>) {
        self.backend.revoke_pin(id, cx);
        cx.notify();
    }

    /// Promote a node to its native implementation: the human-only action,
    /// over [`GrantManagerDock::target`].
    pub fn promote(&mut self, cx: &mut Context<Self>) -> Result<(), UiError> {
        let uid = self.target.trim().to_string();
        if uid.is_empty() {
            let error = UiError::Refused("name a node to promote".to_string());
            self.error = Some(error.clone());
            cx.notify();
            return Err(error);
        }
        match self.backend.promote_node(&uid, cx) {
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

    /// One grant row.
    fn grant_row(&self, grant: &GrantRow, this: Entity<Self>, muted: gpui_kit::Hsla) -> AnyElement {
        let revoke = this.clone();
        let id = grant.id.clone();
        let node = grant.node.as_ref().map(|uid| uid.to_string()).unwrap_or_default();
        div()
            .flex()
            .items_center()
            .gap_2()
            .debug_selector(crate::sel(format!("silk.grant.{}", grant.id)))
            .child(div().text_sm().child(SharedString::from(grant.subject.clone())))
            .child(Tag::new(grant.scope.clone()).tone(Tone::Info).outline())
            .when(!node.is_empty(), |el| {
                el.child(div().text_xs().text_color(muted).child(SharedString::from(node.clone())))
            })
            .child(
                div()
                    .flex_1()
                    .text_xs()
                    .text_color(muted)
                    .child(SharedString::from(format!("by {}", grant.granted_by))),
            )
            .child(
                div().text_xs().text_color(muted).child(SharedString::from(
                    grant.expires.clone().unwrap_or_else(|| "no expiry".to_string()),
                )),
            )
            .child(div().debug_selector(crate::sel(format!("silk.grant.{}.revoke", grant.id))).child(
                PushButton::new("silk.grant.revoke", "Revoke").tone(Tone::Danger).on_click(move |_, cx| {
                    let id = id.clone();
                    revoke.update(cx, |dock, cx| dock.revoke(id.clone(), cx));
                }),
            ))
            .into_any_element()
    }

    /// One pin row: its short hash, the whole one in the tooltip.
    fn pin_row(&self, pin: &PinRow, this: Entity<Self>, muted: gpui_kit::Hsla) -> AnyElement {
        let revoke = this.clone();
        let id = pin.id.clone();
        div()
            .flex()
            .items_center()
            .gap_2()
            .debug_selector(crate::sel(format!("silk.pin.{}", pin.id)))
            .child(div().text_sm().child(SharedString::from(pin.label.clone())))
            .child(
                div()
                    .text_xs()
                    .text_color(muted)
                    .debug_selector(crate::sel(format!("silk.pin.{}.hash", pin.id)))
                    .child(SharedString::from(pin.short_hash())),
            )
            .child(div().flex_1().text_xs().text_color(muted).child(SharedString::from(pin.sha256.clone())))
            .child(div().debug_selector(crate::sel(format!("silk.pin.{}.revoke", pin.id))).child(
                PushButton::new("silk.pin.revoke", "Revoke").tone(Tone::Danger).on_click(move |_, cx| {
                    let id = id.clone();
                    revoke.update(cx, |dock, cx| dock.revoke_pin(id.clone(), cx));
                }),
            ))
            .into_any_element()
    }
}

impl Render for GrantManagerDock {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        style::ensure(cx);
        let muted = cx.theme().muted_foreground;
        let this = cx.entity();
        let grants = self.backend.grants(cx);
        let pins = self.backend.pins(cx);
        // The promote box: made once, then kept.
        if self.target_input.is_none() {
            let created = cx.new(|cx| {
                InputState::new(window, cx)
                    .placeholder(SharedString::from("node to promote"))
                    .default_value(SharedString::from(self.target.clone()))
            });
            let dock = this.downgrade();
            let sub = App::subscribe(
                cx,
                &created,
                move |state, event: &gpui_kit::component::input::InputEvent, cx| {
                    if matches!(event, gpui_kit::component::input::InputEvent::Change) {
                        let value = state.read(cx).value().to_string();
                        let _ = dock.update(cx, |dock, cx| dock.set_target(value, cx));
                    }
                },
            );
            self.target_sub = Some(sub);
            self.target_input = Some(created);
        }
        let target_input = self.target_input.clone().expect("made above");
        let mut rows: Vec<AnyElement> = Vec::new();
        rows.push(
            div()
                .text_sm()
                .child(SharedString::from(format!("Grants ({})", grants.len())))
                .into_any_element(),
        );
        if grants.is_empty() {
            rows.push(
                div().text_xs().text_color(muted).child(SharedString::from("No grants.")).into_any_element(),
            );
        }
        rows.extend(grants.iter().map(|grant| self.grant_row(grant, this.clone(), muted)));
        rows.push(
            div()
                .text_sm()
                .child(SharedString::from(format!("Build pins ({})", pins.len())))
                .into_any_element(),
        );
        if pins.is_empty() {
            rows.push(
                div().text_xs().text_color(muted).child(SharedString::from("No pins.")).into_any_element(),
            );
        }
        rows.extend(pins.iter().map(|pin| self.pin_row(pin, this.clone(), muted)));
        rows.push(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(div().w(px(240.0)).child(LineEdit::new("silk.promote.node", &target_input)))
                .child(div().debug_selector(crate::sel("silk.promote")).child(
                    PushButton::new("silk.promote", "Promote to native").tone(Tone::Warning).on_click({
                        let this = this.clone();
                        move |_, cx| {
                            this.update(cx, |dock, cx| {
                                let _ = dock.promote(cx);
                            });
                        }
                    }),
                ))
                .into_any_element(),
        );
        if let Some(error) = &self.error {
            rows.push(div().text_xs().child(SharedString::from(error.to_string())).into_any_element());
        }
        div()
            .id("silk.grant_manager")
            .flex()
            .flex_col()
            .gap_2()
            .p_2()
            .debug_selector(crate::sel("silk.grant_manager"))
            .children(rows)
    }
}
