// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `x-silk.tool_tree` (§16.2): an agent's tools, grouped, checkable, badged
//! with their floor, filtered by a search box, with its MCP servers as
//! subtrees (`widgets/tool_tree.py`, 650 lines of Qt tree).
//!
//! The value is the parameter's JSON:
//!
//! ```json
//! {"enabled": ["read_file", "list_dir"], "search": ""}
//! ```
//!
//! and every check, and every keystroke in the search box, sends the whole of
//! it again through the control's [`ParamCallback`]. Which tools exist, their
//! groups and their floors come from the [`ToolCatalogView`] the host passes
//! in -- the tree is the catalog, the value is only what the human chose.

use std::collections::BTreeSet;

use gpui_kit::div;
use gpui_kit::prelude::*;
use gpui_kit::{AnyElement, App, Context, IntoElement, Render, SharedString, Subscription, Window};
use lace_widgets::controls::{Badge, Tag, Tone};
use lace_widgets::views::{Mode, ModelEvent, NodeId};
use serde_json::{Value as J, json};

use crate::backend::{ParamCallback, ToolCatalogView};
use crate::items::{ItemRows, Row};
use crate::layout;
use crate::style;

use super::{SearchField, frame, header, item_box};

/// The agent's tool tree.
pub struct ToolTree {
    catalog: ToolCatalogView,
    /// The tools the human left checked.
    enabled: BTreeSet<String>,
    /// The search box's text.
    search: String,
    on_change: ParamCallback,
    rows: ItemRows,
    /// `NodeId` to tool name; `None` for a group's or a server's own row.
    paths: Vec<Option<String>>,
    field: SearchField,
    _sub: Option<Subscription>,
}

impl ToolTree {
    /// What the tree asks to be drawn at: a title, a search box and a tree of
    /// grouped tools, as wide as a field gets.
    pub const PREFERRED_WIDTH: f64 = crate::layout::PREFERRED_WIDTH;

    /// Its rendered height -- padding, header, search box, item box and the
    /// gaps between them -- plus [`crate::layout::HEADROOM`], so nothing clips.
    pub const PREFERRED_HEIGHT: f64 = 2.0 * crate::layout::FRAME_PADDING
        + crate::layout::HEADER_HEIGHT
        + 2.0 * crate::layout::GAP
        + crate::layout::CONTROL_HEIGHT
        + crate::layout::TOOL_TREE_ITEMS
        + crate::layout::HEADROOM;

    /// A tree over *catalog*, its value read from *value* (a box without
    /// `"enabled"` starts with the catalog's own enabled set).
    pub fn new(catalog: ToolCatalogView, value: J, on_change: ParamCallback, cx: &mut Context<Self>) -> Self {
        let enabled: BTreeSet<String> = match value.get("enabled").and_then(J::as_array) {
            Some(names) => names.iter().filter_map(|n| n.as_str().map(str::to_string)).collect(),
            None => catalog.enabled().into_iter().map(str::to_string).collect(),
        };
        let search = value.get("search").and_then(J::as_str).unwrap_or_default().to_string();
        let rows = ItemRows::new(&["Tool", "Floor"], Mode::Tree, &layout::tool_tree_columns(), cx);
        let mut tree = Self {
            catalog,
            enabled,
            search,
            on_change,
            rows,
            paths: Vec::new(),
            field: SearchField::new("Search tools…"),
            _sub: None,
        };
        tree.refill(cx);
        tree.subscribe(cx);
        tree
    }

    /// React to the tree's own checks: a row toggles its tool.
    fn subscribe(&mut self, cx: &mut Context<Self>) {
        let this = cx.entity().downgrade();
        let sub = self.rows.subscribe(cx, move |event, cx| {
            let ModelEvent::Checked { node, state } = event else { return };
            let on = matches!(state, lace_widgets::controls::CheckState::Checked);
            let _ = this.update(cx, |tree, cx| tree.on_checked(*node, on, cx));
        });
        self._sub = Some(sub);
    }

    /// One row was checked or unchecked in the tree.
    fn on_checked(&mut self, node: NodeId, on: bool, cx: &mut Context<Self>) {
        let Some(Some(tool)) = self.paths.get(node).cloned() else { return };
        // A tri-state group follows its children instead of driving them, so
        // only a tool's own row is a choice.
        self.set_enabled(&tool, on, cx);
    }

    /// The catalog it draws.
    pub fn catalog(&self) -> &ToolCatalogView {
        &self.catalog
    }

    /// The search box's text.
    pub fn search(&self) -> &str {
        &self.search
    }

    /// The checked tools, in name order.
    pub fn enabled(&self) -> Vec<String> {
        self.enabled.iter().cloned().collect()
    }

    /// Whether *tool* is checked.
    pub fn is_enabled(&self, tool: &str) -> bool {
        self.enabled.contains(tool)
    }

    /// The control's value as the parameter's JSON.
    pub fn value(&self) -> J {
        json!({"enabled": self.enabled(), "search": self.search})
    }

    /// The rows the tree shows now: `(label, floor, is a tool)`, for a test
    /// that asks what the search filtered.
    pub fn visible(&self) -> Vec<(String, String, bool)> {
        self.row_list()
            .iter()
            .map(|(label, floor, tool)| (label.clone(), floor.clone(), tool.is_some()))
            .collect()
    }

    /// Replace the whole value, as a host does when the parameter changes
    /// elsewhere. Does not call back: this is the host talking.
    pub fn set_value(&mut self, value: J, cx: &mut Context<Self>) {
        if let Some(names) = value.get("enabled").and_then(J::as_array) {
            self.enabled = names.iter().filter_map(|n| n.as_str().map(str::to_string)).collect();
        }
        if let Some(search) = value.get("search").and_then(J::as_str) {
            self.search = search.to_string();
        }
        self.refill(cx);
        cx.notify();
    }

    /// Replace the catalog (an agent's tools changed under the view).
    pub fn set_catalog(&mut self, catalog: ToolCatalogView, cx: &mut Context<Self>) {
        self.catalog = catalog;
        self.refill(cx);
        cx.notify();
    }

    /// Set the search box, filter, and send the new value.
    pub fn set_search(&mut self, text: impl Into<String>, cx: &mut Context<Self>) {
        self.search = text.into();
        self.refill(cx);
        self.emit(cx);
        cx.notify();
    }

    /// Check or uncheck one tool, and send the new value.
    pub fn set_enabled(&mut self, tool: &str, on: bool, cx: &mut Context<Self>) {
        if on {
            self.enabled.insert(tool.to_string());
        } else {
            self.enabled.remove(tool);
        }
        self.refill(cx);
        self.emit(cx);
        cx.notify();
    }

    /// Flip one tool: what a click on its row does.
    pub fn toggle(&mut self, tool: &str, cx: &mut Context<Self>) {
        let on = !self.is_enabled(tool);
        self.set_enabled(tool, on, cx);
    }

    /// Send the whole value.
    fn emit(&self, cx: &mut App) {
        (self.on_change)(self.value(), cx);
    }

    /// The rows the tree shows for the current search, depth first, as
    /// `(label, floor, tool name)`.
    fn row_list(&self) -> Vec<(String, String, Option<String>)> {
        let needle = self.search.to_lowercase();
        let matches = |name: &str, about: &str| {
            needle.is_empty()
                || name.to_lowercase().contains(&needle)
                || about.to_lowercase().contains(&needle)
        };
        let mut out = Vec::new();
        for group in &self.catalog.groups {
            let tools: Vec<_> = group.tools.iter().filter(|t| matches(&t.name, &t.about)).collect();
            if tools.is_empty() {
                continue;
            }
            out.push((group.name.clone(), String::new(), None));
            for tool in tools {
                out.push((tool.name.clone(), tool.floor.label().to_string(), Some(tool.name.clone())));
            }
        }
        for server in &self.catalog.servers {
            let tools: Vec<_> = server.tools.iter().filter(|t| matches(&t.name, &t.about)).collect();
            if tools.is_empty() {
                continue;
            }
            out.push((server.name.clone(), "mcp".to_string(), None));
            for tool in tools {
                out.push((tool.name.clone(), tool.floor.label().to_string(), Some(tool.name.clone())));
            }
        }
        out
    }

    /// Rebuild the tree's rows from the catalog and the search, keeping
    /// `paths` in step so a check maps back to its tool.
    fn refill(&mut self, cx: &mut App) {
        let listed = self.row_list();
        let mut rows: Vec<Row> = Vec::new();
        self.paths.clear();
        let mut i = 0;
        while i < listed.len() {
            let (label, floor, tool) = &listed[i];
            match tool {
                // A group's row, with its tools below it.
                None => {
                    let mut row = Row::new([label.clone(), floor.clone()]);
                    self.paths.push(None);
                    i += 1;
                    while i < listed.len() && listed[i].2.is_some() {
                        let (name, floor, tool) = &listed[i];
                        let on = self.enabled.contains(name);
                        row.children.push(Row::new([name.clone(), floor.clone()]).check(on));
                        self.paths.push(tool.clone());
                        i += 1;
                    }
                    rows.push(row);
                }
                // A tool with nothing above it: the search hid its group.
                Some(name) => {
                    let on = self.enabled.contains(name);
                    rows.push(Row::new([label.clone(), floor.clone()]).check(on));
                    self.paths.push(Some(name.clone()));
                    i += 1;
                }
            }
        }
        self.rows.fill(&rows, cx);
    }

    /// How many tools are checked.
    fn checked_count(&self) -> usize {
        self.enabled.len()
    }
}

impl Render for ToolTree {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        style::ensure(cx);
        let this = cx.entity();
        let mut elements: Vec<AnyElement> = Vec::new();
        let search = self.search.clone();
        elements.push(header(
            "Tools",
            [div()
                .flex()
                .items_center()
                .gap_2()
                .child(Badge::count(self.checked_count()))
                .child(Tag::new("floor").tone(Tone::Info).outline())
                .into_any_element()],
        ));
        let field = self.field.element("tool_tree", &search, window, cx, {
            let this = this.downgrade();
            move |text, cx| {
                let _ = this.update(cx, |tree, cx| tree.set_search(text, cx));
            }
        });
        elements.push(field);
        elements.push(item_box("tool_tree", layout::TOOL_TREE_ITEMS, self.rows.view()));
        let empty = self.paths.is_empty();
        frame(
            "tool_tree",
            elements.into_iter().chain(empty.then(|| {
                div().text_xs().child(SharedString::from("No tool matches the search.")).into_any_element()
            })),
        )
    }
}
