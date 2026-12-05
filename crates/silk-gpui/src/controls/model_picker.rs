// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `x-silk.model_picker` (§16.2): the searchable model list with the context
//! window and the price beside each model (`nodes/model_picker.py`).
//!
//! The value is `{"model": provider/model, "search": ""}`. The models are the
//! host's list, as `ModelRow`s: this control knows no provider, no endpoint and
//! no catalog -- it draws what it was given and says which one was chosen.

use gpui_kit::div;
use gpui_kit::prelude::*;
use gpui_kit::{AnyElement, App, Context, IntoElement, Render, SharedString, Subscription, Window};
use lace_widgets::views::{Mode, ModelEvent};
use serde_json::{Value as J, json};

use crate::backend::ParamCallback;
use crate::items::{ItemRows, Row};
use crate::layout;
use crate::style;

use super::{SearchField, frame, header, item_box};

/// One model in the picker's list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelRow {
    /// Its id, as a `model` parameter wants it ("provider/model").
    pub id: String,
    /// Its context window, in tokens.
    pub context: u64,
    /// Its input price, in the currency the list was built in, per million
    /// tokens.
    pub price_in: f64,
    /// Its output price, on the same terms.
    pub price_out: f64,
}

impl ModelRow {
    /// A model.
    pub fn new(id: impl Into<String>, context: u64, price_in: f64, price_out: f64) -> Self {
        Self { id: id.into(), context, price_in, price_out }
    }

    /// The context window as a human reads it: "128k", "1.0M".
    pub fn context_label(&self) -> String {
        if self.context >= 1_000_000 {
            format!("{:.1}M", self.context as f64 / 1_000_000.0)
        } else if self.context >= 1_000 {
            format!("{}k", self.context / 1_000)
        } else {
            self.context.to_string()
        }
    }

    /// The two prices as one cell: "$3 / $15".
    pub fn price_label(&self) -> String {
        format!("${:.2} / ${:.2}", self.price_in, self.price_out)
    }
}

/// The model picker.
pub struct ModelPicker {
    models: Vec<ModelRow>,
    /// The model chosen.
    selected: Option<String>,
    /// The search box's text.
    search: String,
    on_change: ParamCallback,
    rows: ItemRows,
    /// `NodeId` to model id, in the list's order.
    ids: Vec<String>,
    field: SearchField,
    _sub: Option<Subscription>,
}

impl ModelPicker {
    /// What the picker asks to be drawn at: a title, a search box, the model
    /// list and the count under it.
    pub const PREFERRED_WIDTH: f64 = crate::layout::PREFERRED_WIDTH;

    /// Its rendered height -- padding, header, search box, item box, the count
    /// under it and the gaps between them -- plus
    /// [`crate::layout::HEADROOM`].
    pub const PREFERRED_HEIGHT: f64 = 2.0 * crate::layout::FRAME_PADDING
        + crate::layout::HEADER_HEIGHT
        + 3.0 * crate::layout::GAP
        + crate::layout::CONTROL_HEIGHT
        + crate::layout::MODEL_PICKER_ITEMS
        + crate::layout::HINT_HEIGHT
        + crate::layout::HEADROOM;

    /// A picker over *models*, its value read from *value*.
    pub fn new(models: Vec<ModelRow>, value: J, on_change: ParamCallback, cx: &mut Context<Self>) -> Self {
        let selected = value.get("model").and_then(J::as_str).map(str::to_string);
        let search = value.get("search").and_then(J::as_str).unwrap_or_default().to_string();
        let rows =
            ItemRows::new(&["Model", "Context", "Price"], Mode::Table, &layout::model_picker_columns(), cx);
        let mut picker = Self {
            models,
            selected,
            search,
            on_change,
            rows,
            ids: Vec::new(),
            field: SearchField::new("Search models…"),
            _sub: None,
        };
        picker.refill(cx);
        picker.subscribe(cx);
        picker
    }

    /// A click on a row chooses its model.
    fn subscribe(&mut self, cx: &mut Context<Self>) {
        let this = cx.entity().downgrade();
        let sub = self.rows.subscribe(cx, move |event, cx| {
            let ModelEvent::Checked { node, state } = event else { return };
            let _ = state;
            let _ = this.update(cx, |picker, cx| {
                if let Some(id) = picker.ids.get(*node).cloned() {
                    picker.select(&id, cx);
                }
            });
        });
        self._sub = Some(sub);
    }

    /// The models it offers.
    pub fn models(&self) -> &[ModelRow] {
        &self.models
    }

    /// The model chosen.
    pub fn selected(&self) -> Option<&str> {
        self.selected.as_deref()
    }

    /// The search box's text.
    pub fn search(&self) -> &str {
        &self.search
    }

    /// The control's value as the parameter's JSON.
    pub fn value(&self) -> J {
        json!({"model": self.selected, "search": self.search})
    }

    /// The rows the list shows now, for a test that asks what the search
    /// filtered.
    pub fn visible(&self) -> Vec<String> {
        self.ids.clone()
    }

    /// Set the search box, filter, and send the new value.
    pub fn set_search(&mut self, text: impl Into<String>, cx: &mut Context<Self>) {
        self.search = text.into();
        self.refill(cx);
        (self.on_change)(self.value(), cx);
        cx.notify();
    }

    /// Choose a model, and send the new value.
    pub fn select(&mut self, id: &str, cx: &mut Context<Self>) {
        self.selected = Some(id.to_string());
        self.refill(cx);
        (self.on_change)(self.value(), cx);
        cx.notify();
    }

    /// Choose the model in row *row* of the filtered list.
    pub fn select_row(&mut self, row: usize, cx: &mut Context<Self>) {
        if let Some(id) = self.ids.get(row).cloned() {
            self.select(&id, cx);
        }
    }

    /// Replace the whole value, as a host does when the parameter changes
    /// elsewhere. Does not call back.
    pub fn set_value(&mut self, value: J, cx: &mut Context<Self>) {
        if let Some(model) = value.get("model").and_then(J::as_str) {
            self.selected = Some(model.to_string());
        }
        if let Some(search) = value.get("search").and_then(J::as_str) {
            self.search = search.to_string();
        }
        self.refill(cx);
        cx.notify();
    }

    /// Replace the model list (a catalog reloaded).
    pub fn set_models(&mut self, models: Vec<ModelRow>, cx: &mut Context<Self>) {
        self.models = models;
        self.refill(cx);
        cx.notify();
    }

    /// Rebuild the list from the models the search keeps, ticking the chosen
    /// one.
    fn refill(&mut self, cx: &mut App) {
        let needle = self.search.to_lowercase();
        let kept: Vec<&ModelRow> = self
            .models
            .iter()
            .filter(|model| needle.is_empty() || model.id.to_lowercase().contains(&needle))
            .collect();
        self.ids = kept.iter().map(|m| m.id.clone()).collect();
        let rows: Vec<Row> = kept
            .iter()
            .map(|model| {
                let on = self.selected.as_deref() == Some(model.id.as_str());
                Row::new([model.id.clone(), model.context_label(), model.price_label()]).check(on)
            })
            .collect();
        self.rows.fill(&rows, cx);
    }
}

impl Render for ModelPicker {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        style::ensure(cx);
        let this = cx.entity();
        let search = self.search.clone();
        let chosen = self.selected.clone().unwrap_or_else(|| "none".to_string());
        let elements: Vec<AnyElement> = vec![
            header(
                "Model",
                [div().text_xs().child(SharedString::from(format!("chosen: {chosen}"))).into_any_element()],
            ),
            self.field.element("model_picker", &search, window, cx, {
                let this = this.downgrade();
                move |text, cx| {
                    let _ = this.update(cx, |picker, cx| picker.set_search(text, cx));
                }
            }),
            item_box("model_picker", layout::MODEL_PICKER_ITEMS, self.rows.view()),
            div()
                .min_w_0()
                .truncate()
                .debug_selector(crate::sel("silk.control.model_picker.count"))
                .text_xs()
                .child(SharedString::from(format!("{} of {} models", self.ids.len(), self.models.len())))
                .into_any_element(),
        ];
        frame("model_picker", elements)
    }
}
