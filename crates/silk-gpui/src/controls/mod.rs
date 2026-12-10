// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The six `x-silk.*` custom controls, on `lace_widgets`' LaceStyle controls
//! and item views (`widgets/tool_tree.py`, `hook_select.py`, `preset_bar.py`,
//! `toolchain_list.py`, `bands_table.py`, `nodes/model_picker.py`).
//!
//! Each control is an entity a `ControlRenderer` creates once per field and
//! keeps, then hands back an element every frame:
//!
//! ```ignore
//! let control = cx.new(|cx| ToolTree::new(catalog, value.clone(), callback, cx));
//! // ... and later, when the host's value changes for another reason:
//! control.update(cx, |c, cx| c.set_value(value.clone(), cx));
//! ```
//!
//! Every edit ends as one [`ParamCallback`](crate::backend::ParamCallback)
//! call carrying the control's whole new value -- the parameter's JSON, as
//! `ExtensionHost::set_param` takes it -- so `silk-gpui` never learns what an
//! extension host is and `weave-silk` wires six controls with one expression
//! each.

pub mod bands_table;
pub mod hook_popover;
pub mod model_picker;
pub mod preset_bar;
pub mod tool_tree;
pub mod toolchain_list;

pub use bands_table::BandsTable;
pub use hook_popover::HookPopover;
pub use model_picker::ModelPicker;
pub use preset_bar::PresetBar;
pub use tool_tree::ToolTree;
pub use toolchain_list::ToolchainList;

use std::collections::BTreeSet;

use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::prelude::*;
use gpui_kit::{AnyElement, App, Context, ElementId, Entity, SharedString, Subscription, Window};
use gpui_kit::{div, px};
use lace_widgets::controls::LineEdit;
use lace_widgets::views::ModelEvent;
use serde_json::Value as J;

use crate::items::{ItemRows, Row};
use crate::layout;
use crate::style;

/// A control's search box: a LaceStyle line edit over GPUI Kit's text engine,
/// created the first time the control is drawn (an `InputState` needs a
/// window) and kept afterwards, so the caret and the selection survive a
/// redraw.
#[derive(Default)]
pub(crate) struct SearchField {
    state: Option<Entity<InputState>>,
    placeholder: String,
    /// The change listener, kept so the box keeps answering.
    _sub: Option<gpui_kit::Subscription>,
}

impl SearchField {
    /// A search box with *placeholder*.
    pub fn new(placeholder: impl Into<String>) -> Self {
        Self { state: None, placeholder: placeholder.into(), _sub: None }
    }

    /// The line edit, with *text* in it.
    ///
    /// *on_change* is called with every new text: the control keeps the
    /// search itself as a plain field, so a test (and a host) can set it
    /// without a window, and this box is only its front end.
    ///
    /// The box fills the frame's width (`w_full().min_w_0()`) instead of a
    /// fixed 220px, so a narrow node's search box stays inside its border
    /// rather than poking out of the right side of it.
    pub(crate) fn element(
        &mut self,
        id: &'static str,
        text: &str,
        window: &mut Window,
        cx: &mut App,
        on_change: impl Fn(&str, &mut App) + 'static,
    ) -> AnyElement {
        style::ensure(cx);
        let state = match &self.state {
            Some(state) => state.clone(),
            None => {
                let placeholder = self.placeholder.clone();
                let created = cx.new(|cx| {
                    InputState::new(window, cx)
                        .placeholder(SharedString::from(placeholder))
                        .default_value(SharedString::from(text))
                        .context_menu(true)
                });
                let sub = cx.subscribe(&created, move |state, event: &InputEvent, cx| {
                    if matches!(event, InputEvent::Change) {
                        let value = state.read(cx).value().to_string();
                        on_change(&value, cx);
                    }
                });
                self._sub = Some(sub);
                self.state = Some(created.clone());
                created
            }
        };
        div()
            .w_full()
            .min_w_0()
            .h(px(layout::CONTROL_HEIGHT as f32))
            .debug_selector(crate::sel(format!("silk.control.{id}.search")))
            .child(
                LineEdit::new(
                    ElementId::Name(SharedString::from(format!("silk.control.{id}.search"))),
                    &state,
                )
                .fill(),
            )
            .into_any_element()
    }
}

/// A header row of a control: its title on the left, *actions* on the right.
///
/// The title yields first: it is the flexible part, ellipsised rather than
/// pushed out, and the actions keep their own width.
pub(crate) fn header(title: &str, actions: impl IntoIterator<Item = AnyElement>) -> AnyElement {
    div()
        .flex()
        .w_full()
        .min_w_0()
        .items_center()
        .justify_between()
        .gap_2()
        .child(div().flex_1().min_w_0().text_sm().truncate().child(SharedString::from(title.to_string())))
        .child(div().flex().flex_none().items_center().min_w_0().gap_2().children(actions))
        .into_any_element()
}

/// The frame every control sits in: a titled box with its rows.
///
/// `w_full().min_w_0().overflow_hidden()` holds the box to the width its host
/// gives it: a row that wants more is clipped at the border instead of drawn
/// past it.
pub(crate) fn frame(id: &'static str, children: impl IntoIterator<Item = AnyElement>) -> AnyElement {
    div()
        .id(id)
        .flex()
        .flex_col()
        .w_full()
        .min_w_0()
        .overflow_hidden()
        .gap_2()
        .p_2()
        .debug_selector(crate::sel(format!("silk.control.{id}")))
        .children(children)
        .into_any_element()
}

/// The item view a control draws, in a box tall enough for a few rows and
/// short enough to leave the form around it visible. *height* is one of
/// [`crate::layout`]'s item-box heights, so the number a host reads and the
/// number drawn here are the same one.
pub(crate) fn item_box(
    id: &'static str,
    height: f64,
    view: Entity<lace_widgets::views::ItemView>,
) -> AnyElement {
    div()
        .w_full()
        .min_w_0()
        .h(px(height as f32))
        .overflow_hidden()
        .debug_selector(crate::sel(format!("silk.control.{id}.items")))
        .child(view)
        .into_any_element()
}

/// The rows a table's value names: the entries under *key*, each read by *row*.
///
/// A control whose value is `{"<key>": [ … ]}` reads it here, so a missing key
/// and a value that is not a list are the same empty table in every one.
pub(crate) fn rows_from<R>(value: &J, key: &str, row: fn(&J) -> R) -> Vec<R> {
    value.get(key).and_then(J::as_array).map(|entries| entries.iter().map(row).collect()).unwrap_or_default()
}

/// The text a control's value carries under *key*: `None` when the key is
/// absent, when it carries something other than text, and when the value is not
/// a map at all.
///
/// The reader a control's `set_value` takes its own rows back with, so a host
/// value that names nothing leaves the control's choice alone rather than
/// clearing it.
pub(crate) fn field_text(value: &J, key: &str) -> Option<String> {
    value.get(key).and_then(J::as_str).map(str::to_string)
}

/// Check or uncheck *name* in a checkable tree's set of checked names.
///
/// One tick is one name in or out of the set the parameter's list is read from,
/// which is the whole of what either tree's `set_*` does to its own state.
pub(crate) fn set_checked(set: &mut BTreeSet<String>, name: &str, on: bool) {
    if on {
        set.insert(name.to_string());
    } else {
        set.remove(name);
    }
}

/// The listener an editable table keeps: an edit in the Lace table is one
/// changed cell, and *edited* is handed its row and column so the control can
/// read the cell back and write it.
pub(crate) fn subscribe_edits<T>(
    rows: &ItemRows,
    cx: &mut Context<T>,
    mut edited: impl FnMut(&mut T, usize, usize, &mut Context<T>) + 'static,
) -> Subscription
where
    T: 'static,
{
    let this = cx.entity().downgrade();
    rows.subscribe(cx, move |event, cx| {
        let ModelEvent::Edited { node, column } = event else { return };
        let (node, column) = (*node, *column);
        let _ = this.update(cx, |control, cx| edited(control, node, column, cx));
    })
}

/// The rows of a control that chooses one entry from a list: one row per
/// entry, the chosen one ticked.
///
/// *id* says which id a row stands for — the control maps a click's `NodeId`
/// back to it — and *row* draws one entry, given whether it is the chosen one.
/// The ids come back in the rows' own order.
pub(crate) fn choice_rows<T>(
    entries: &[&T],
    selected: Option<&str>,
    id: fn(&T) -> &str,
    row: impl Fn(&T, bool) -> Row,
) -> (Vec<String>, Vec<Row>) {
    let ids: Vec<String> = entries.iter().map(|entry| id(entry).to_string()).collect();
    let rows = entries.iter().map(|entry| row(entry, selected == Some(id(entry)))).collect();
    (ids, rows)
}

/// The listener a single-choice list keeps: the row a click landed on chooses
/// the entry it stands for.
pub(crate) fn subscribe_choice<T>(
    rows: &ItemRows,
    cx: &mut Context<T>,
    mut choose: impl FnMut(&mut T, usize, &mut Context<T>) + 'static,
) -> Subscription
where
    T: 'static,
{
    let this = cx.entity().downgrade();
    rows.subscribe(cx, move |event, cx| {
        let ModelEvent::Checked { node, .. } = event else { return };
        let node = *node;
        let _ = this.update(cx, |control, cx| choose(control, node, cx));
    })
}
