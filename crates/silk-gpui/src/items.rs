// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The one place a `lace_widgets` item view is built, so every control in
//! [`crate::controls`] is the same Lace tree, table or list with different
//! rows.
//!
//! A control owns an [`ItemRows`]: a [`ItemModel`] and the [`ItemView`] that
//! draws it, both entities, created once when the control is created and
//! refilled whenever the control's JSON value changes. `NodeId`s are
//! positional, so a control that fills rows in a fixed order can keep a
//! parallel `Vec` of the thing each row stands for (a tool's path, a column's
//! name) and read it back from a [`ModelEvent`].

use gpui_kit::{App, AppContext as _, Entity, Subscription};
use lace_widgets::controls::CheckState;
use lace_widgets::views::{Column, ItemModel, ItemView, Mode, ModelEvent, Value};

/// One row of a control's tree, table or list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Row {
    /// The row's cells, by column.
    pub cells: Vec<String>,
    /// Drawn with a check box, checked or not; `None` for a plain row.
    pub checked: Option<bool>,
    /// Cells may be edited in place.
    pub editable: bool,
    /// Child rows, for a tree; empty for a table or a list.
    pub children: Vec<Row>,
}

impl Row {
    /// A row of *cells*.
    pub fn new(cells: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self { cells: cells.into_iter().map(Into::into).collect(), ..Default::default() }
    }

    /// A one-cell row.
    pub fn text(text: impl Into<String>) -> Self {
        Self::new([text.into()])
    }

    /// With a check box, in this state.
    pub fn check(mut self, on: bool) -> Self {
        self.checked = Some(on);
        self
    }

    /// With editable cells.
    pub fn editable(mut self) -> Self {
        self.editable = true;
        self
    }

    /// With *child* below it.
    pub fn child(mut self, child: Row) -> Self {
        self.children.push(child);
        self
    }

    /// The row's first cell.
    pub fn label(&self) -> &str {
        self.cells.first().map(String::as_str).unwrap_or_default()
    }
}

/// A filled item view: what a control draws and listens to.
pub struct ItemRows {
    model: Entity<ItemModel>,
    view: Entity<ItemView>,
    mode: Mode,
    /// The columns this control sized itself: `(index, rule)`, in the order it
    /// declared them. Kept beside the view, which sizes itself from a private
    /// table, so a host can still ask what the control asked for.
    columns: Vec<(usize, Column)>,
}

impl ItemRows {
    /// An empty view of *mode* with *headers*, ready to [`ItemRows::fill`].
    ///
    /// *columns* is what the control wants its columns to do -- `(index,
    /// Column)` from [`crate::layout`] -- laid over Lace's own rules: a table
    /// shares its spare width with its last column and a tree with its first,
    /// unless the control says which column is the readable one.
    pub fn new(headers: &[&str], mode: Mode, columns: &[(usize, Column)], cx: &mut App) -> Self {
        let headers: Vec<String> = headers.iter().map(|h| (*h).to_string()).collect();
        let model = cx.new(|_| ItemModel::new(headers));
        let view_model = model.clone();
        let declared: Vec<(usize, Column)> = columns.to_vec();
        let view = cx.new(|cx| {
            let mut view = ItemView::new(&view_model, mode, cx);
            // A table shows its header and shares what is left to its last
            // column; a tree's one column is the box's width.
            if mode == Mode::Table {
                let last = headers_len(&view_model, cx).saturating_sub(1);
                view = view.header(true).column(last, Column::stretch());
            } else if mode == Mode::Tree {
                view = view.column(0, Column::stretch());
            }
            // The control's own rules win: a compact column is fixed where
            // Lace would have shared the spare width with it.
            for (index, column) in declared.iter() {
                view = view.column(*index, column.clone());
            }
            view
        });
        Self { model, view, mode, columns: declared }
    }

    /// The model, for a control that edits it directly.
    pub fn model(&self) -> &Entity<ItemModel> {
        &self.model
    }

    /// The element a control draws.
    pub fn view(&self) -> Entity<ItemView> {
        self.view.clone()
    }

    /// The mode it was built in.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// What the control asked its columns to do: `(index, rule)`, as passed to
    /// [`ItemRows::new`].
    pub fn columns(&self) -> &[(usize, Column)] {
        &self.columns
    }

    /// Replace every row with *rows*.
    ///
    /// Rebuilt rather than patched: a control's JSON value is the truth and a
    /// model diff would be a second one. A tree keeps its expansion -- every
    /// row open, as a filtered tree should be -- and a row's check state comes
    /// from the row.
    pub fn fill(&self, rows: &[Row], cx: &mut App) {
        let tree = self.mode == Mode::Tree;
        self.model.update(cx, |model, cx| {
            model.clear();
            add(model, None, rows);
            if tree {
                model.expand_all();
            }
            cx.notify();
        });
    }

    /// Call *f* whenever the model reports an edit or a check, and whenever
    /// the view reports an activation (what a double-click or Enter is).
    pub fn subscribe(
        &self,
        cx: &mut App,
        mut f: impl FnMut(&ModelEvent, &mut App) + 'static,
    ) -> Subscription {
        cx.subscribe(&self.model, move |_, event: &ModelEvent, cx| f(event, cx))
    }

    /// The cell at *row*, *column*, as it stands in the model.
    pub fn cell(&self, row: usize, column: usize, cx: &App) -> String {
        match self.model.read(cx).node(row) {
            Some(node) => {
                node.cells.get(column).map(|v| v.display(None)).map(|s| s.to_string()).unwrap_or_default()
            }
            None => String::new(),
        }
    }
}

/// `<Entity<ItemModel>>`'s column count, without borrowing the model twice in
/// the constructor above.
fn headers_len(model: &Entity<ItemModel>, cx: &App) -> usize {
    model.read(cx).column_count()
}

/// Add *rows* under *parent*, depth first, so a row's `NodeId` is its place in
/// the same traversal a control uses to build its path list.
fn add(model: &mut ItemModel, parent: Option<usize>, rows: &[Row]) {
    for row in rows {
        let id = model.add_row(parent, row.cells.iter().map(|c| Value::from(c.as_str())).collect());
        model.set_editable(id, row.editable);
        if let Some(on) = row.checked {
            let state = if on { CheckState::Checked } else { CheckState::Unchecked };
            model.set_checkable(id, Some(state));
        }
        add(model, Some(id), &row.children);
    }
}
