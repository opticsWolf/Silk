// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `x-silk.bands` (§16.2): the editable bands table (`widgets/bands_table.py`).
//!
//! The value is `{"bands": [{"name": "low", "low": 0.0, "high": 0.3}]}`: each
//! band is a threshold range with a name a human gave it. Cells are edited in
//! place in the Lace table, and a number cell that will not parse keeps its
//! old value -- a table silently writing `NaN` into a threshold is worse than
//! one that ignores a typo.

use gpui_kit::div;
use gpui_kit::prelude::*;
use gpui_kit::{AnyElement, App, Context, IntoElement, Render, SharedString, Window};
use lace_widgets::controls::PushButton;
use lace_widgets::views::{Mode, ModelEvent};
use serde_json::{Value as J, json};

use crate::backend::ParamCallback;
use crate::items::{ItemRows, Row};
use crate::layout;
use crate::style;

use super::{frame, header, item_box};

/// One band.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Band {
    /// Its name.
    pub name: String,
    /// Its lower threshold.
    pub low: f64,
    /// Its upper threshold.
    pub high: f64,
}

impl Band {
    /// A band.
    pub fn new(name: impl Into<String>, low: f64, high: f64) -> Self {
        Self { name: name.into(), low, high }
    }

    /// Read one band out of the parameter's JSON.
    pub fn from_json(value: &J) -> Self {
        Self {
            name: value.get("name").and_then(J::as_str).unwrap_or_default().to_string(),
            low: value.get("low").and_then(J::as_f64).unwrap_or_default(),
            high: value.get("high").and_then(J::as_f64).unwrap_or_default(),
        }
    }

    /// The band as the parameter's JSON.
    pub fn to_json(&self) -> J {
        json!({"name": self.name, "low": self.low, "high": self.high})
    }
}

/// The bands table.
pub struct BandsTable {
    bands: Vec<Band>,
    on_change: ParamCallback,
    rows: ItemRows,
    _sub: Option<gpui_kit::Subscription>,
}

impl BandsTable {
    /// What the table asks to be drawn at: a title, an `Add band` button and
    /// three columns of thresholds.
    pub const PREFERRED_WIDTH: f64 = crate::layout::PREFERRED_WIDTH;

    /// Its rendered height -- padding, header, the item box, the hint under it
    /// (two lines at a node's width) and the gaps between them -- plus
    /// [`crate::layout::HEADROOM`].
    pub const PREFERRED_HEIGHT: f64 = 2.0 * crate::layout::FRAME_PADDING
        + crate::layout::HEADER_HEIGHT
        + 2.0 * crate::layout::GAP
        + crate::layout::BANDS_TABLE_ITEMS
        + 2.0 * crate::layout::HINT_HEIGHT
        + crate::layout::HEADROOM;

    /// A table over the value's `"bands"`.
    pub fn new(value: J, on_change: ParamCallback, cx: &mut Context<Self>) -> Self {
        let bands = value
            .get("bands")
            .and_then(J::as_array)
            .map(|rows| rows.iter().map(Band::from_json).collect())
            .unwrap_or_default();
        let rows = ItemRows::new(&["Name", "Low", "High"], Mode::Table, &layout::bands_table_columns(), cx);
        let mut table = Self { bands, on_change, rows, _sub: None };
        table.refill(cx);
        table.subscribe(cx);
        table
    }

    /// An edit in the table is one changed cell.
    fn subscribe(&mut self, cx: &mut Context<Self>) {
        let this = cx.entity().downgrade();
        let sub = self.rows.subscribe(cx, move |event, cx| {
            let ModelEvent::Edited { node, column } = event else { return };
            let (node, column) = (*node, *column);
            let _ = this.update(cx, |table, cx| {
                let cell = table.rows.cell(node, column, cx);
                table.set_cell(node, column, cell, cx);
            });
        });
        self._sub = Some(sub);
    }

    /// The bands as they stand.
    pub fn bands(&self) -> &[Band] {
        &self.bands
    }

    /// The control's value as the parameter's JSON.
    pub fn value(&self) -> J {
        json!({"bands": self.bands.iter().map(Band::to_json).collect::<Vec<_>>()})
    }

    /// Write one cell and send the new value. Column 0 is the name; 1 and 2
    /// are the thresholds, and text that is not a number leaves the cell as it
    /// was.
    pub fn set_cell(&mut self, row: usize, column: usize, text: impl Into<String>, cx: &mut Context<Self>) {
        let text = text.into();
        let Some(band) = self.bands.get_mut(row) else { return };
        match column {
            0 => band.name = text,
            1 => match text.trim().parse::<f64>() {
                Ok(value) => band.low = value,
                Err(_) => return,
            },
            2 => match text.trim().parse::<f64>() {
                Ok(value) => band.high = value,
                Err(_) => return,
            },
            _ => return,
        }
        self.refill(cx);
        (self.on_change)(self.value(), cx);
        cx.notify();
    }

    /// Add a band at the top of the range: just above the last one.
    pub fn add_band(&mut self, cx: &mut Context<Self>) {
        let low = self.bands.last().map(|b| b.high).unwrap_or_default();
        self.bands.push(Band::new(format!("band-{}", self.bands.len() + 1), low, low + 1.0));
        self.refill(cx);
        (self.on_change)(self.value(), cx);
        cx.notify();
    }

    /// Drop one band.
    pub fn remove_band(&mut self, row: usize, cx: &mut Context<Self>) {
        if row < self.bands.len() {
            self.bands.remove(row);
            self.refill(cx);
            (self.on_change)(self.value(), cx);
            cx.notify();
        }
    }

    /// Replace the whole value, as a host does when the parameter changes
    /// elsewhere. Does not call back.
    pub fn set_value(&mut self, value: J, cx: &mut Context<Self>) {
        self.bands = value
            .get("bands")
            .and_then(J::as_array)
            .map(|rows| rows.iter().map(Band::from_json).collect())
            .unwrap_or_default();
        self.refill(cx);
        cx.notify();
    }

    /// Rebuild the table's cells; the thresholds are drawn to two decimals.
    fn refill(&mut self, cx: &mut App) {
        let rows: Vec<Row> = self
            .bands
            .iter()
            .map(|band| {
                Row::new([band.name.clone(), format!("{:.2}", band.low), format!("{:.2}", band.high)])
                    .editable()
            })
            .collect();
        self.rows.fill(&rows, cx);
    }
}

impl Render for BandsTable {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        style::ensure(cx);
        let this = cx.entity();
        let elements: Vec<AnyElement> = vec![
            header(
                "Bands",
                [PushButton::new("silk.bands.add", "Add band")
                    .on_click(move |_, cx| {
                        this.update(cx, |table, cx| table.add_band(cx));
                    })
                    .into_any_element()],
            ),
            item_box("bands_table", layout::BANDS_TABLE_ITEMS, self.rows.view()),
            div()
                .text_xs()
                .child(SharedString::from(
                    "Double-click a cell to edit it; a bad number keeps the old value.",
                ))
                .into_any_element(),
        ];
        frame("bands_table", elements)
    }
}
