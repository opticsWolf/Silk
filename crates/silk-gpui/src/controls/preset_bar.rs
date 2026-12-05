// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `x-silk.preset` (§16.2): a preset choice with Save, Rename and Delete
//! (`widgets/preset_bar.py`).
//!
//! The value is `{"preset": name, "action": "select"}`; a Save, Rename or
//! Delete says so in `"action"` and carries the name it acted on, so a host
//! can tell "the human chose b" from "the human saved b over a". Saving a name
//! that is already in the list overwrites it -- the Qt bar asks before it does,
//! and a host that wants to ask checks `action == "save"` and the list.

use gpui_kit::prelude::*;
use gpui_kit::{AnyElement, App, Context, IntoElement, Render, Window};
use gpui_kit::{div, px};
use lace_widgets::controls::{ComboBox, PushButton, Tag, Tone};
use serde_json::{Value as J, json};

use crate::backend::ParamCallback;
use crate::layout;
use crate::style;

use super::{SearchField, frame, header};

/// What the bar last did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresetAction {
    /// The human chose a preset.
    Select,
    /// Saved the name in the box as a preset.
    Save,
    /// Renamed the chosen preset to the name in the box.
    Rename,
    /// Deleted the chosen preset.
    Delete,
}

impl PresetAction {
    /// The `"action"` string on the wire.
    pub fn as_str(self) -> &'static str {
        match self {
            PresetAction::Select => "select",
            PresetAction::Save => "save",
            PresetAction::Rename => "rename",
            PresetAction::Delete => "delete",
        }
    }

    /// The action a `"action"` string names.
    pub fn parse(text: &str) -> Option<PresetAction> {
        Some(match text {
            "select" => PresetAction::Select,
            "save" => PresetAction::Save,
            "rename" => PresetAction::Rename,
            "delete" => PresetAction::Delete,
            _ => return None,
        })
    }
}

/// The preset bar.
pub struct PresetBar {
    /// The presets the node has.
    presets: Vec<String>,
    /// The one chosen.
    current: Option<String>,
    /// The name box's text, for Save and Rename.
    name: String,
    /// What it last did.
    action: PresetAction,
    on_change: ParamCallback,
    /// The name box: Save and Rename take the name typed here.
    field: SearchField,
}

impl PresetBar {
    /// What the bar asks to be drawn at: the narrowest node a control is drawn
    /// in ([`crate::layout::NARROW_WIDTH`]), which its `[ComboBox] [Save]
    /// [Rename] [Delete]` row now fits inside.
    pub const PREFERRED_WIDTH: f64 = crate::layout::NARROW_WIDTH;

    /// Its rendered height -- padding, header, the choice row, the name box and
    /// the gaps between them -- plus [`crate::layout::HEADROOM`].
    pub const PREFERRED_HEIGHT: f64 = 2.0 * crate::layout::FRAME_PADDING
        + crate::layout::HEADER_HEIGHT
        + 2.0 * crate::layout::GAP
        + 2.0 * crate::layout::CONTROL_HEIGHT
        + crate::layout::HEADROOM;

    /// A bar over *presets*, its value read from *value*.
    pub fn new(presets: Vec<String>, value: J, on_change: ParamCallback, _cx: &mut Context<Self>) -> Self {
        let current = value.get("preset").and_then(J::as_str).map(str::to_string);
        let action = value
            .get("action")
            .and_then(J::as_str)
            .and_then(PresetAction::parse)
            .unwrap_or(PresetAction::Select);
        Self {
            name: current.clone().unwrap_or_default(),
            presets,
            current,
            action,
            on_change,
            field: SearchField::new("Preset name…"),
        }
    }

    /// The presets it offers.
    pub fn presets(&self) -> &[String] {
        &self.presets
    }

    /// The one chosen.
    pub fn current(&self) -> Option<&str> {
        self.current.as_deref()
    }

    /// The name box's text.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// What the bar last did.
    pub fn action(&self) -> PresetAction {
        self.action
    }

    /// The control's value as the parameter's JSON.
    pub fn value(&self) -> J {
        json!({"preset": self.current, "action": self.action.as_str(), "name": self.name})
    }

    /// Choose a preset.
    pub fn select(&mut self, name: &str, cx: &mut Context<Self>) {
        self.current = Some(name.to_string());
        self.name = name.to_string();
        self.action = PresetAction::Select;
        self.emit(cx);
        cx.notify();
    }

    /// Save the name box's text as the current preset, adding it when it is
    /// new.
    pub fn save(&mut self, cx: &mut Context<Self>) {
        let name = self.name.trim().to_string();
        if name.is_empty() {
            return;
        }
        if !self.presets.iter().any(|p| p == &name) {
            self.presets.push(name.clone());
            self.presets.sort();
        }
        self.current = Some(name);
        self.action = PresetAction::Save;
        self.emit(cx);
        cx.notify();
    }

    /// Rename the chosen preset to the name box's text.
    pub fn rename(&mut self, cx: &mut Context<Self>) {
        let to = self.name.trim().to_string();
        let Some(from) = self.current.clone() else { return };
        if to.is_empty() || to == from {
            return;
        }
        if let Some(slot) = self.presets.iter_mut().find(|p| **p == from) {
            *slot = to.clone();
        }
        self.presets.sort();
        self.presets.dedup();
        self.current = Some(to);
        self.action = PresetAction::Rename;
        self.emit(cx);
        cx.notify();
    }

    /// Delete the chosen preset.
    pub fn delete(&mut self, cx: &mut Context<Self>) {
        let Some(name) = self.current.clone() else { return };
        self.presets.retain(|p| p != &name);
        self.current = self.presets.first().cloned();
        self.name = self.current.clone().unwrap_or_default();
        self.action = PresetAction::Delete;
        self.emit(cx);
        cx.notify();
    }

    /// Type in the name box (what a LineEdit's change event does).
    pub fn set_name(&mut self, name: impl Into<String>, cx: &mut Context<Self>) {
        self.name = name.into();
        cx.notify();
    }

    /// Replace the whole value, as a host does when the parameter changes
    /// elsewhere. Does not call back.
    pub fn set_value(&mut self, value: J, cx: &mut Context<Self>) {
        if let Some(preset) = value.get("preset").and_then(J::as_str) {
            self.current = Some(preset.to_string());
            self.name = preset.to_string();
        }
        if let Some(action) = value.get("action").and_then(J::as_str).and_then(PresetAction::parse) {
            self.action = action;
        }
        cx.notify();
    }

    /// Send the whole value.
    fn emit(&self, cx: &mut App) {
        (self.on_change)(self.value(), cx);
    }
}

impl Render for PresetBar {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        style::ensure(cx);
        let this = cx.entity();
        let selected = self.current.as_ref().and_then(|c| self.presets.iter().position(|p| p == c));
        let presets = self.presets.clone();
        let choices = presets.clone();
        let mut elements: Vec<AnyElement> = Vec::new();
        elements.push(header(
            "Preset",
            [Tag::new(self.action.as_str()).tone(Tone::Info).outline().into_any_element()],
        ));
        let chooser = this.clone();
        elements.push(
            // The combo takes whatever the three buttons leave (`flex_1()`
            // with `min_w_0()`, so its label ellipsises instead of widening the
            // row) and each button keeps its own width, so the whole row fits
            // inside a 320px node's border.
            div()
                .flex()
                .w_full()
                .min_w_0()
                .items_center()
                .gap_1()
                .debug_selector(crate::sel("silk.preset.choice"))
                .child(div().flex_1().min_w_0().h(px(layout::CONTROL_HEIGHT as f32)).child(
                    ComboBox::new("silk.preset.choice", presets).selected(selected).fill().on_select(
                        move |ix, _, cx| {
                            let Some(name) = choices.get(ix).cloned() else { return };
                            chooser.update(cx, |bar, cx| bar.select(&name, cx));
                        },
                    ),
                ))
                .child(div().flex_none().child(PushButton::new("silk.preset.save", "Save").on_click({
                    let this = this.clone();
                    move |_, cx| this.update(cx, |bar, cx| bar.save(cx))
                })))
                .child(div().flex_none().child(PushButton::new("silk.preset.rename", "Rename").on_click({
                    let this = this.clone();
                    move |_, cx| this.update(cx, |bar, cx| bar.rename(cx))
                })))
                .child(div().flex_none().child(
                    PushButton::new("silk.preset.delete", "Delete").tone(Tone::Danger).on_click({
                        let this = this.clone();
                        move |_, cx| this.update(cx, |bar, cx| bar.delete(cx))
                    }),
                ))
                .into_any_element(),
        );
        // The name box, which Save and Rename read.
        let name = self.name.clone();
        let boxed = this.downgrade();
        elements.push(self.field.element("preset_name", &name, window, cx, move |text, cx| {
            let _ = boxed.update(cx, |bar, cx| bar.set_name(text, cx));
        }));
        frame("preset_bar", elements)
    }
}
