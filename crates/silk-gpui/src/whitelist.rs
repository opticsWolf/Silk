// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `NodeWhitelist` (§16.2, D71): the checkable tree of node kinds a graph may
//! be authored with, opened from the ToolBox node (`widgets/node_whitelist.py`).
//!
//! The value is `{"kinds": ["silk.agent", "weave.core.constant"]}`; a check
//! sends the whole list through the control's
//! [`ParamCallback`]. A tri-state group follows
//! its children: checking every kind in a category ticks the category, and
//! ticking a category checks its kinds -- the Lace tree's own
//! `ItemModel::sync_tristate` does that, so this view does not re-implement it.

use std::collections::BTreeSet;

use gpui_kit::div;
use gpui_kit::prelude::*;
use gpui_kit::{AnyElement, App, Context, IntoElement, Render, SharedString, Subscription, Window};
use lace_widgets::controls::{Badge, CheckState};
use lace_widgets::views::{Mode, ModelEvent};
use serde_json::{Value as J, json};

use crate::backend::ParamCallback;
use crate::items::{ItemRows, Row};
use crate::style;

use crate::controls::{SearchField, frame, header, item_box};

/// The node whitelist dialog's tree.
pub struct NodeWhitelist {
    /// The categories and the kinds in each, in the catalog's order.
    groups: Vec<(String, Vec<String>)>,
    /// The kinds checked.
    allowed: BTreeSet<String>,
    /// The search box's text.
    search: String,
    on_change: ParamCallback,
    rows: ItemRows,
    /// `NodeId` to kind; `None` for a category's row.
    paths: Vec<Option<String>>,
    field: SearchField,
    _sub: Option<Subscription>,
}

impl NodeWhitelist {
    /// A whitelist over *groups*, its value read from *value*.
    pub fn new(
        groups: Vec<(String, Vec<String>)>,
        value: J,
        on_change: ParamCallback,
        cx: &mut Context<Self>,
    ) -> Self {
        let allowed: BTreeSet<String> = value
            .get("kinds")
            .and_then(J::as_array)
            .map(|kinds| kinds.iter().filter_map(|k| k.as_str().map(str::to_string)).collect())
            .unwrap_or_else(|| groups.iter().flat_map(|(_, kinds)| kinds.iter().cloned()).collect());
        let rows = ItemRows::new(&["Kind"], Mode::Tree, &[], cx);
        let mut list = Self {
            groups,
            allowed,
            search: String::new(),
            on_change,
            rows,
            paths: Vec::new(),
            field: SearchField::new("Search kinds…"),
            _sub: None,
        };
        list.refill(cx);
        list.subscribe(cx);
        list
    }

    /// A check in the tree is one kind, or one category.
    fn subscribe(&mut self, cx: &mut Context<Self>) {
        let this = cx.entity().downgrade();
        let sub = self.rows.subscribe(cx, move |event, cx| {
            let ModelEvent::Checked { node, state } = event else { return };
            let on = matches!(state, CheckState::Checked);
            let _ = this.update(cx, |list, cx| list.on_checked(*node, on, cx));
        });
        self._sub = Some(sub);
    }

    /// One row toggled: a kind, or a category that sets all of its kinds.
    fn on_checked(&mut self, node: usize, on: bool, cx: &mut Context<Self>) {
        let Some(path) = self.paths.get(node).cloned() else { return };
        match path {
            Some(kind) => self.set_kind(&kind, on, cx),
            None => {
                // A category: the rows below its own, up to the next category.
                let kinds: Vec<String> = self
                    .paths
                    .iter()
                    .skip(node + 1)
                    .take_while(|entry| entry.is_some())
                    .filter_map(|entry| entry.clone())
                    .collect();
                for kind in kinds {
                    if on {
                        self.allowed.insert(kind);
                    } else {
                        self.allowed.remove(&kind);
                    }
                }
                self.refill(cx);
                self.emit(cx);
                cx.notify();
            }
        }
    }

    /// Every kind checked.
    pub fn allowed(&self) -> Vec<String> {
        self.allowed.iter().cloned().collect()
    }

    /// Whether one kind is checked.
    pub fn is_allowed(&self, kind: &str) -> bool {
        self.allowed.contains(kind)
    }

    /// The search box's text.
    pub fn search(&self) -> &str {
        &self.search
    }

    /// The control's value as the parameter's JSON.
    pub fn value(&self) -> J {
        json!({"kinds": self.allowed()})
    }

    /// The kinds the search keeps, for a test that asks what it filtered.
    pub fn visible(&self) -> Vec<String> {
        self.paths.iter().flatten().cloned().collect()
    }

    /// Set the search box, filter, and send the new value.
    pub fn set_search(&mut self, text: impl Into<String>, cx: &mut Context<Self>) {
        self.search = text.into();
        self.refill(cx);
        self.emit(cx);
        cx.notify();
    }

    /// Check or uncheck one kind, and send the new value.
    pub fn set_kind(&mut self, kind: &str, on: bool, cx: &mut Context<Self>) {
        if on {
            self.allowed.insert(kind.to_string());
        } else {
            self.allowed.remove(kind);
        }
        self.refill(cx);
        self.emit(cx);
        cx.notify();
    }

    /// Flip one kind.
    pub fn toggle(&mut self, kind: &str, cx: &mut Context<Self>) {
        let on = !self.is_allowed(kind);
        self.set_kind(kind, on, cx);
    }

    /// Check or uncheck a whole category.
    pub fn set_group(&mut self, group: &str, on: bool, cx: &mut Context<Self>) {
        let Some((_, kinds)) = self.groups.iter().find(|(name, _)| name == group) else { return };
        for kind in kinds.clone() {
            if on {
                self.allowed.insert(kind);
            } else {
                self.allowed.remove(&kind);
            }
        }
        self.refill(cx);
        self.emit(cx);
        cx.notify();
    }

    /// Replace the whole value, as a host does when the parameter changes
    /// elsewhere. Does not call back.
    pub fn set_value(&mut self, value: J, cx: &mut Context<Self>) {
        if let Some(kinds) = value.get("kinds").and_then(J::as_array) {
            self.allowed = kinds.iter().filter_map(|k| k.as_str().map(str::to_string)).collect();
        }
        self.refill(cx);
        cx.notify();
    }

    /// Send the whole value.
    fn emit(&self, cx: &mut App) {
        (self.on_change)(self.value(), cx);
    }

    /// Rebuild the tree for the search: a category stays when any of its kinds
    /// does.
    fn refill(&mut self, cx: &mut App) {
        let needle = self.search.to_lowercase();
        let mut rows: Vec<Row> = Vec::new();
        self.paths.clear();
        for (group, kinds) in &self.groups {
            let kept: Vec<&String> = kinds
                .iter()
                .filter(|kind| needle.is_empty() || kind.to_lowercase().contains(&needle))
                .collect();
            if kept.is_empty() {
                continue;
            }
            let ticked = kinds.iter().all(|kind| self.allowed.contains(kind));
            let mut row = Row::new([group.clone()]).check(ticked);
            self.paths.push(None);
            for kind in kept {
                row.children.push(Row::text(kind.clone()).check(self.allowed.contains(kind)));
                self.paths.push(Some(kind.clone()));
            }
            rows.push(row);
        }
        self.rows.fill(&rows, cx);
    }
}

impl Render for NodeWhitelist {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        style::ensure(cx);
        let this = cx.entity();
        let search = self.search.clone();
        let count = self.allowed.len();
        let elements: Vec<AnyElement> = vec![
            header(
                "Placeable kinds",
                [div().flex().items_center().gap_2().child(Badge::count(count)).into_any_element()],
            ),
            self.field.element("whitelist", &search, window, cx, {
                let this = this.downgrade();
                move |text, cx| {
                    let _ = this.update(cx, |list, cx| list.set_search(text, cx));
                }
            }),
            item_box("node_whitelist", 320.0, self.rows.view()),
            div()
                .text_xs()
                .child(SharedString::from("Unchecked kinds cannot be placed on a canvas."))
                .into_any_element(),
        ];
        frame("node_whitelist", elements)
    }
}
