// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `x-silk.toolchains` (§16.2): the editable toolchain table, with the probe's
//! verdict beside each row (`widgets/toolchain_list.py`).
//!
//! The value is `{"toolchains": [{"name":…, "command":…, "probe":…}]}`. The
//! first two columns are edited in place in the Lace table (double-click or
//! F2, as every table there); the third is the host's answer to its own probe
//! and is never edited -- a human cannot type "ok".

use gpui_kit::div;
use gpui_kit::prelude::*;
use gpui_kit::{AnyElement, App, Context, IntoElement, Render, Window};
use lace_widgets::controls::{PushButton, Tag, Tone};
use lace_widgets::views::{Mode, ModelEvent};
use serde_json::{Value as J, json};

use crate::backend::ParamCallback;
use crate::items::{ItemRows, Row};
use crate::layout;
use crate::style;

use super::{frame, header, item_box};

/// One row of the toolchain table.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Toolchain {
    /// Its name ("nightly").
    pub name: String,
    /// The command it runs.
    pub command: String,
    /// The probe's verdict: `ok`, `missing`, `failed` or `untested`.
    pub probe: String,
}

impl Toolchain {
    /// A row.
    pub fn new(name: impl Into<String>, command: impl Into<String>) -> Self {
        Self { name: name.into(), command: command.into(), probe: "untested".to_string() }
    }

    /// Read one row out of the parameter's JSON.
    pub fn from_json(value: &J) -> Self {
        Self {
            name: value.get("name").and_then(J::as_str).unwrap_or_default().to_string(),
            command: value.get("command").and_then(J::as_str).unwrap_or_default().to_string(),
            probe: value.get("probe").and_then(J::as_str).unwrap_or("untested").to_string(),
        }
    }

    /// The row as the parameter's JSON.
    pub fn to_json(&self) -> J {
        json!({"name": self.name, "command": self.command, "probe": self.probe})
    }

    /// The probe's tag colour.
    pub fn tone(&self) -> Tone {
        match self.probe.as_str() {
            "ok" => Tone::Success,
            "failed" => Tone::Danger,
            "missing" => Tone::Warning,
            _ => Tone::Neutral,
        }
    }
}

/// The toolchain table.
pub struct ToolchainList {
    rows_data: Vec<Toolchain>,
    on_change: ParamCallback,
    rows: ItemRows,
    _sub: Option<gpui_kit::Subscription>,
}

impl ToolchainList {
    /// What the table asks to be drawn at: a title, an `Add` button and the
    /// probe tags beside it, over three columns.
    pub const PREFERRED_WIDTH: f64 = crate::layout::PREFERRED_WIDTH;

    /// Its rendered height -- padding, header, the item box and the gaps
    /// between them -- plus [`crate::layout::HEADROOM`].
    pub const PREFERRED_HEIGHT: f64 = 2.0 * crate::layout::FRAME_PADDING
        + crate::layout::HEADER_HEIGHT
        + 2.0 * crate::layout::GAP
        + crate::layout::TOOLCHAIN_LIST_ITEMS
        + crate::layout::HEADROOM;

    /// A table over the value's `"toolchains"`.
    pub fn new(value: J, on_change: ParamCallback, cx: &mut Context<Self>) -> Self {
        let rows_data = value
            .get("toolchains")
            .and_then(J::as_array)
            .map(|rows| rows.iter().map(Toolchain::from_json).collect())
            .unwrap_or_default();
        let rows =
            ItemRows::new(&["Name", "Command", "Probe"], Mode::Table, &layout::toolchain_list_columns(), cx);
        let mut list = Self { rows_data, on_change, rows, _sub: None };
        list.refill(cx);
        list.subscribe(cx);
        list
    }

    /// An edit in the table is one changed cell.
    fn subscribe(&mut self, cx: &mut Context<Self>) {
        let this = cx.entity().downgrade();
        let sub = self.rows.subscribe(cx, move |event, cx| {
            let ModelEvent::Edited { node, column } = event else { return };
            let (node, column) = (*node, *column);
            let _ = this.update(cx, |list, cx| {
                let cell = list.rows.cell(node, column, cx);
                list.set_cell(node, column, cell, cx);
            });
        });
        self._sub = Some(sub);
    }

    /// The rows as they stand.
    pub fn toolchains(&self) -> &[Toolchain] {
        &self.rows_data
    }

    /// The control's value as the parameter's JSON.
    pub fn value(&self) -> J {
        json!({"toolchains": self.rows_data.iter().map(Toolchain::to_json).collect::<Vec<_>>()})
    }

    /// Write one cell and send the new value. Column 0 is the name, 1 the
    /// command; the probe column is the host's and a write to it is ignored.
    pub fn set_cell(&mut self, row: usize, column: usize, text: impl Into<String>, cx: &mut Context<Self>) {
        let text = text.into();
        let Some(entry) = self.rows_data.get_mut(row) else { return };
        match column {
            0 => entry.name = text,
            1 => entry.command = text,
            _ => return,
        }
        self.refill(cx);
        (self.on_change)(self.value(), cx);
        cx.notify();
    }

    /// Add an empty row.
    pub fn add_row(&mut self, cx: &mut Context<Self>) {
        self.rows_data.push(Toolchain::new("", ""));
        self.refill(cx);
        cx.notify();
    }

    /// Drop one row.
    pub fn remove_row(&mut self, row: usize, cx: &mut Context<Self>) {
        if row < self.rows_data.len() {
            self.rows_data.remove(row);
            self.refill(cx);
            (self.on_change)(self.value(), cx);
            cx.notify();
        }
    }

    /// The probe's verdict for one row.
    pub fn probe(&self, row: usize) -> Option<&str> {
        self.rows_data.get(row).map(|t| t.probe.as_str())
    }

    /// Replace the whole value, as a host does when the parameter changes
    /// elsewhere. Does not call back.
    pub fn set_value(&mut self, value: J, cx: &mut Context<Self>) {
        self.rows_data = value
            .get("toolchains")
            .and_then(J::as_array)
            .map(|rows| rows.iter().map(Toolchain::from_json).collect())
            .unwrap_or_default();
        self.refill(cx);
        cx.notify();
    }

    /// Rebuild the table's cells from the rows' own data.
    fn refill(&mut self, cx: &mut App) {
        let rows: Vec<Row> = self
            .rows_data
            .iter()
            .map(|toolchain| {
                Row::new([toolchain.name.clone(), toolchain.command.clone(), toolchain.probe.clone()])
                    .editable()
            })
            .collect();
        self.rows.fill(&rows, cx);
    }
}

impl Render for ToolchainList {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        style::ensure(cx);
        let this = cx.entity();
        let probes: Vec<AnyElement> = self
            .rows_data
            .iter()
            .map(|toolchain| Tag::new(toolchain.probe.clone()).tone(toolchain.tone()).into_any_element())
            .collect();
        let elements: Vec<AnyElement> = vec![
            header(
                "Toolchains",
                [div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(PushButton::new("silk.toolchains.add", "Add").on_click({
                        let this = this.clone();
                        move |_, cx| this.update(cx, |list, cx| list.add_row(cx))
                    }))
                    .child(div().flex().gap_1().children(probes))
                    .into_any_element()],
            ),
            item_box("toolchain_list", layout::TOOLCHAIN_LIST_ITEMS, self.rows.view()),
        ];
        frame("toolchain_list", elements)
    }
}

/// Keep the table's own row count and the JSON's in step, for a test that
/// reads a cell back.
pub fn table_rows(list: &ToolchainList) -> usize {
    list.rows_data.len()
}
