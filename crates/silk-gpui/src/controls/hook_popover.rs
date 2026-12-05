// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `x-silk.hooks` (§16.2): the hook list and the form its JSON Schema
//! generates (`widgets/hook_select.py`).
//!
//! The value is `{"hook": id, "config": {…}}`: which hook the node uses and
//! what it was configured with. The form is the hook's own `schema`, so a hook
//! that grows a field needs no change here:
//!
//! | `type` | the Lace widget |
//! | --- | --- |
//! | `boolean` | `CheckBox` |
//! | `number`, `integer` | `SpinBox` |
//! | `string` with `enum` | `ComboBox` (Lace's, not editable) |
//! | `string` | `LineEdit` |
//!
//! Anything else shows its current value as text and is edited by the hook's
//! own dialog: an array or an object in a popover's row is a worse editor than
//! none.

use std::collections::BTreeMap;

use gpui_kit::component::ActiveTheme as _;
use gpui_kit::component::input::InputState;
use gpui_kit::prelude::*;
use gpui_kit::{
    AnyElement, App, Context, ElementId, Entity, IntoElement, Render, SharedString, Subscription, Window,
};
use gpui_kit::{div, px};
use lace_widgets::controls::{CheckBox, ComboBox, LineEdit, SpinBox};
use lace_widgets::views::{Mode, ModelEvent};
use serde_json::{Map, Value as J, json};

use crate::backend::{HookCatalogEntry, ParamCallback};
use crate::items::{ItemRows, Row};
use crate::layout;
use crate::style;

use super::{frame, header, item_box};

/// The hook picker and its generated form.
pub struct HookPopover {
    hooks: Vec<HookCatalogEntry>,
    /// The hook chosen, by id.
    selected: Option<String>,
    /// Its configuration, as the form has it.
    config: Map<String, J>,
    on_change: ParamCallback,
    rows: ItemRows,
    /// `NodeId` to hook id, in the list's order.
    ids: Vec<String>,
    /// One line edit per string field, made the first time the form is drawn.
    fields: BTreeMap<String, Entity<InputState>>,
    _sub: Option<Subscription>,
}

impl HookPopover {
    /// What the popover asks to be drawn at: a title, the hook list and the
    /// form the chosen hook's schema generates.
    pub const PREFERRED_WIDTH: f64 = crate::layout::PREFERRED_WIDTH;

    /// Its rendered height with no hook chosen -- padding, header, the list and
    /// the line that asks for a hook -- plus [`crate::layout::HEADROOM`].
    pub const PREFERRED_HEIGHT: f64 = 2.0 * crate::layout::FRAME_PADDING
        + crate::layout::HEADER_HEIGHT
        + 2.0 * crate::layout::GAP
        + crate::layout::HOOK_POPOVER_ITEMS
        + crate::layout::HINT_HEIGHT
        + crate::layout::HEADROOM;

    /// Its rendered height with *fields* rows of generated form: each row is a
    /// title and its editor, so the box grows by
    /// [`crate::layout::HOOK_ROW_HEIGHT`] and one gap per field. A host that
    /// asks before it draws gets the box the form actually needs.
    pub fn preferred_height(fields: usize) -> f64 {
        Self::PREFERRED_HEIGHT + fields as f64 * (crate::layout::HOOK_ROW_HEIGHT + crate::layout::GAP)
    }

    /// A picker over *hooks*, its value read from *value*.
    pub fn new(
        hooks: Vec<HookCatalogEntry>,
        value: J,
        on_change: ParamCallback,
        cx: &mut Context<Self>,
    ) -> Self {
        let selected = value.get("hook").and_then(J::as_str).map(str::to_string);
        let config = value.get("config").and_then(J::as_object).cloned().unwrap_or_default();
        let rows = ItemRows::new(&["Hook"], Mode::List, &[], cx);
        let mut popover = Self {
            hooks,
            selected,
            config,
            on_change,
            rows,
            ids: Vec::new(),
            fields: BTreeMap::new(),
            _sub: None,
        };
        popover.refill(cx);
        popover.subscribe(cx);
        popover
    }

    /// A click on the list chooses its hook.
    fn subscribe(&mut self, cx: &mut Context<Self>) {
        let this = cx.entity().downgrade();
        let sub = self.rows.subscribe(cx, move |event, cx| {
            let ModelEvent::Checked { node, state } = event else { return };
            let _ = state;
            let _ = this.update(cx, |popover, cx| {
                if let Some(id) = popover.ids.get(*node).cloned() {
                    popover.select(&id, cx);
                }
            });
        });
        self._sub = Some(sub);
    }

    /// The hooks it lists.
    pub fn hooks(&self) -> &[HookCatalogEntry] {
        &self.hooks
    }

    /// The hook chosen.
    pub fn selected(&self) -> Option<&str> {
        self.selected.as_deref()
    }

    /// The configuration as it stands.
    pub fn config(&self) -> &Map<String, J> {
        &self.config
    }

    /// The control's value as the parameter's JSON.
    pub fn value(&self) -> J {
        json!({"hook": self.selected, "config": J::Object(self.config.clone())})
    }

    /// The hook chosen, with its schema.
    pub fn current(&self) -> Option<&HookCatalogEntry> {
        let id = self.selected.as_deref()?;
        self.hooks.iter().find(|h| h.id == id)
    }

    /// The form's rows: `(field, title, type)`, in the schema's order.
    pub fn fields(&self) -> Vec<(String, String, String)> {
        self.current()
            .map(|hook| {
                hook.properties()
                    .into_iter()
                    .map(|(name, property)| {
                        let title = HookCatalogEntry::title_of(&name, &property);
                        let kind = field_type(&property).to_string();
                        (name, title, kind)
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Choose a hook, filling the form with its defaults (or with the value
    /// the host already holds for it), and send the new value.
    pub fn select(&mut self, id: &str, cx: &mut Context<Self>) {
        let Some(hook) = self.hooks.iter().find(|h| h.id == id).cloned() else { return };
        let keep = self.selected.as_deref() == Some(id);
        self.selected = Some(hook.id.clone());
        if !keep {
            self.config = hook
                .properties()
                .into_iter()
                .map(|(name, property)| {
                    let value = HookCatalogEntry::default_of(&property);
                    (name, value)
                })
                .collect();
        }
        self.fields.clear();
        self.refill(cx);
        self.emit(cx);
        cx.notify();
    }

    /// Set one field of the form and send the new value.
    pub fn set_field(&mut self, name: &str, value: J, cx: &mut Context<Self>) {
        self.config.insert(name.to_string(), value);
        self.emit(cx);
        cx.notify();
    }

    /// Replace the whole value, as a host does when the parameter changes
    /// elsewhere. Does not call back.
    pub fn set_value(&mut self, value: J, cx: &mut Context<Self>) {
        if let Some(hook) = value.get("hook").and_then(J::as_str) {
            self.selected = Some(hook.to_string());
        }
        if let Some(config) = value.get("config").and_then(J::as_object) {
            self.config = config.clone();
        }
        self.refill(cx);
        cx.notify();
    }

    /// Send the whole value.
    fn emit(&self, cx: &mut App) {
        (self.on_change)(self.value(), cx);
    }

    /// Rebuild the list: every hook, its own row, the chosen one ticked.
    fn refill(&mut self, cx: &mut App) {
        self.ids = self.hooks.iter().map(|h| h.id.clone()).collect();
        let rows: Vec<Row> = self
            .hooks
            .iter()
            .map(|hook| {
                let on = self.selected.as_deref() == Some(hook.id.as_str());
                Row::text(hook.name.clone()).check(on)
            })
            .collect();
        self.rows.fill(&rows, cx);
    }
}

impl Render for HookPopover {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        style::ensure(cx);
        let muted = cx.theme().muted_foreground;
        let mut elements: Vec<AnyElement> = Vec::new();
        elements.push(header(
            "Hook",
            [div()
                .text_xs()
                .text_color(muted)
                .child(SharedString::from(format!("{} available", self.hooks.len())))
                .into_any_element()],
        ));
        elements.push(item_box("hook_popover", layout::HOOK_POPOVER_ITEMS, self.rows.view()));
        // The form the hook's schema generates.
        let Some(hook) = self.current().cloned() else {
            elements.push(
                div()
                    .text_xs()
                    .text_color(muted)
                    .child(SharedString::from("Choose a hook to configure it."))
                    .into_any_element(),
            );
            return frame("hook_popover", elements);
        };
        if !hook.about.is_empty() {
            elements.push(
                div()
                    .text_xs()
                    .text_color(muted)
                    .child(SharedString::from(hook.about.clone()))
                    .into_any_element(),
            );
        }
        for (name, property) in hook.properties() {
            let title = HookCatalogEntry::title_of(&name, &property);
            let value =
                self.config.get(&name).cloned().unwrap_or_else(|| HookCatalogEntry::default_of(&property));
            let editor = self.editor(&name, &title, &property, value, window, cx);
            // The title keeps a compact fixed width and ellipsises; the editor
            // takes what is left (`flex_1().min_w_0()`), so a long field name
            // never pushes its line edit past the popover's right border.
            elements.push(
                div()
                    .flex()
                    .w_full()
                    .min_w_0()
                    .items_center()
                    .gap_2()
                    .debug_selector(crate::sel(format!("silk.hook.{name}.row")))
                    .child(
                        div()
                            .w(px(layout::HOOK_TITLE_WIDTH as f32))
                            .flex_none()
                            .text_xs()
                            .truncate()
                            .child(SharedString::from(title)),
                    )
                    .child(div().flex_1().min_w_0().h(px(layout::CONTROL_HEIGHT as f32)).child(editor))
                    .into_any_element(),
            );
        }
        frame("hook_popover", elements)
    }
}

impl HookPopover {
    /// One field's editor, made from the property's schema.
    fn editor(
        &mut self,
        name: &str,
        title: &str,
        property: &J,
        value: J,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let this = cx.entity();
        let id = ElementId::Name(SharedString::from(format!("silk.hook.{name}")));
        match field_type(property) {
            "boolean" => {
                let on = value.as_bool().unwrap_or(false);
                let field = name.to_string();
                div()
                    .debug_selector(crate::sel(format!("silk.hook.{name}")))
                    .child(CheckBox::new(id).label(title).checked(on).on_change(move |state, _, cx| {
                        let on = matches!(state, lace_widgets::controls::CheckState::Checked);
                        let field = field.clone();
                        this.update(cx, |popover, cx| {
                            popover.set_field(&field, J::Bool(on), cx);
                        });
                    }))
                    .into_any_element()
            }
            "number" | "integer" => {
                let number = value.as_f64().unwrap_or_default();
                let field = name.to_string();
                let integer = property.get("type").and_then(J::as_str) == Some("integer");
                div()
                    .debug_selector(crate::sel(format!("silk.hook.{name}")))
                    .child(SpinBox::new(id, number).range(-1e9, 1e9).on_change(move |value, _, cx| {
                        let field = field.clone();
                        let value = if integer { J::from(value as i64) } else { J::from(value) };
                        this.update(cx, |popover, cx| {
                            popover.set_field(&field, value, cx);
                        });
                    }))
                    .into_any_element()
            }
            "enum" => {
                let options: Vec<String> = property
                    .get("enum")
                    .and_then(J::as_array)
                    .map(|values| values.iter().map(|v| v.as_str().unwrap_or_default().to_string()).collect())
                    .unwrap_or_default();
                let selected = value.as_str().and_then(|chosen| options.iter().position(|o| o == chosen));
                let field = name.to_string();
                let choices = options.clone();
                div()
                    .debug_selector(crate::sel(format!("silk.hook.{name}")))
                    .child(ComboBox::new(id, options).selected(selected).on_select(move |ix, _, cx| {
                        let chosen = choices.get(ix).cloned().unwrap_or_default();
                        let field = field.clone();
                        this.update(cx, |popover, cx| {
                            popover.set_field(&field, J::String(chosen), cx);
                        });
                    }))
                    .into_any_element()
            }
            "string" => {
                let text = value.as_str().unwrap_or_default().to_string();
                let state = match self.fields.get(name) {
                    Some(state) => state.clone(),
                    None => {
                        let created = cx.new(|cx| {
                            InputState::new(window, cx)
                                .placeholder(SharedString::from(text.clone()))
                                .default_value(SharedString::from(text.clone()))
                        });
                        let field = name.to_string();
                        let this = this.downgrade();
                        App::subscribe(
                            &mut *cx,
                            &created,
                            move |state, event: &gpui_kit::component::input::InputEvent, cx| {
                                if matches!(event, gpui_kit::component::input::InputEvent::Change) {
                                    let value = state.read(cx).value().to_string();
                                    let field = field.clone();
                                    let _ = this.update(cx, |popover, cx| {
                                        popover.set_field(&field, J::String(value), cx);
                                    });
                                }
                            },
                        )
                        .detach();
                        self.fields.insert(name.to_string(), created.clone());
                        created
                    }
                };
                div()
                    .w_full()
                    .min_w_0()
                    .debug_selector(crate::sel(format!("silk.hook.{name}")))
                    .child(LineEdit::new(id, &state).fill())
                    .into_any_element()
            }
            // An array, an object or anything unknown: shown, not edited here.
            _ => div()
                .min_w_0()
                .truncate()
                .text_xs()
                .child(SharedString::from(value.to_string()))
                .into_any_element(),
        }
    }
}

/// The form widget a property's schema asks for.
fn field_type(property: &J) -> &'static str {
    match property.get("type").and_then(J::as_str) {
        Some("boolean") => "boolean",
        Some("number") => "number",
        Some("integer") => "integer",
        Some("string") => {
            if property.get("enum").is_some() {
                "enum"
            } else {
                "string"
            }
        }
        _ => "other",
    }
}
