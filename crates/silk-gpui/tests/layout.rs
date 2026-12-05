// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What each control and body asks to be drawn at, and that it stays inside
//! that box.
//!
//! A canvas node's border is the hard edge here: the defects this suite holds
//! down were all the same one -- a row that wanted more width than its node
//! had, drawn straight through the right border (`Delete` past `Silk Role`'s
//! edge, the `[0 out · 0 in]` badge past `Silk Agent`'s). Every test therefore
//! renders the view in a container of exactly its published
//! `(PREFERRED_WIDTH, PREFERRED_HEIGHT)` and asserts, from GPUI's own rendered
//! frame, that each row's right and bottom edge is inside that container.
//!
//! The narrowest node a control is asked to survive is
//! [`layout::NARROW_WIDTH`] (320px), which `Silk Role` and `Silk ToolSet` ask
//! for; several tests draw every control there too.

use std::rc::Rc;
use std::sync::Arc;

use gpui_kit::prelude::*;
use gpui_kit::{Bounds, Context, Entity, Pixels, Render, TestAppContext, VisualTestContext, Window, div, px};
use serde_json::json;
use silk_gpui::DecisionStrip;
use silk_gpui::agent_body::AgentBodyView;
use silk_gpui::backend::{
    FakeBackend, HookCatalogEntry, McpServerView, ParamCallback, ToolCatalogView, ToolEntry, ToolGroup,
};
use silk_gpui::controls::{
    BandsTable, HookPopover, ModelPicker, PresetBar, ToolTree, ToolchainList, model_picker::ModelRow,
    toolchain_list::Toolchain,
};
use silk_gpui::layout;
use silk_gpui::prompt_composer::PromptComposer;

/// A window root that gives its view exactly `width` by `height`, and nothing
/// more: the node border a canvas draws around a body or a control.
struct Boxed<V> {
    view: Entity<V>,
    width: f64,
    height: f64,
}

impl<V: Render> Render for Boxed<V> {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .w(px(self.width as f32))
            .h(px(self.height as f32))
            .overflow_hidden()
            .debug_selector(box_selector)
            .child(self.view.clone())
    }
}

/// The container's debug selector: quiet because every test draws one
/// container.
fn box_selector() -> String {
    "silk.test.box".to_string()
}

/// `debug_bounds` for a selector that must have been drawn.
///
/// Reads GPUI's rendered frame, not the element tree: this is where the control
/// actually landed after layout, which is the only thing a node's border cares
/// about.
fn bounds(vcx: &mut VisualTestContext, selector: &'static str) -> Bounds<Pixels> {
    vcx.debug_bounds(selector).unwrap_or_else(|| panic!("{selector} never drew: check its debug_selector"))
}

/// Assert that *child* is drawn inside *parent*, to within half a pixel.
///
/// A row wider than the box it sits in is not resized by the box in GPUI's flex
/// layout -- it is laid out past the border and only clipped when it paints --
/// so comparing the two bounds is what catches an overflowing row.
fn inside(vcx: &mut VisualTestContext, parent: &'static str, child: &'static str) {
    let outer = bounds(vcx, parent);
    let inner = bounds(vcx, child);
    let slack = px(0.5);
    assert!(inner.left() >= outer.left() - slack, "{child} starts left of {parent}: {inner:?} vs {outer:?}");
    assert!(
        inner.right() <= outer.right() + slack,
        "{child} overflows {parent} on the right: {inner:?} vs {outer:?}"
    );
    assert!(inner.top() >= outer.top() - slack, "{child} starts above {parent}: {inner:?} vs {outer:?}");
    assert!(
        inner.bottom() <= outer.bottom() + slack,
        "{child} overflows {parent} below: {inner:?} vs {outer:?}"
    );
}

/// Draw *view* in a container of `width` x `height`, and say that the container
/// is that size -- the box the view was asked to fit.
fn drawn<V: Render + 'static>(
    cx: &mut TestAppContext,
    view: Entity<V>,
    width: f64,
    height: f64,
) -> VisualTestContext {
    let window = cx.add_window(move |_window, _cx| Boxed { view, width, height });
    let mut vcx = VisualTestContext::from_window(window.into(), cx);
    vcx.run_until_parked();
    let boxed = bounds(&mut vcx, "silk.test.box");
    assert!(
        (f64::from(boxed.size.width) - width).abs() <= 1.0,
        "the container is {} wide, not {width}",
        f64::from(boxed.size.width)
    );
    assert!(
        (f64::from(boxed.size.height) - height).abs() <= 1.0,
        "the container is {} tall, not {height}",
        f64::from(boxed.size.height)
    );
    vcx
}

/// What every control sends when it is edited; none of these tests edit one.
#[allow(clippy::arc_with_non_send_sync)]
fn callback() -> ParamCallback {
    Arc::new(|_value, _cx| {})
}

/// A catalog of two groups and one MCP server, so the tool tree has rows of
/// both kinds.
fn catalog() -> ToolCatalogView {
    ToolCatalogView {
        groups: vec![
            ToolGroup::new(
                "Files",
                vec![
                    ToolEntry::new("read_file", "reads a file", silk_gpui::Floor::Read),
                    ToolEntry::new("write_file", "writes a file", silk_gpui::Floor::Write),
                ],
            ),
            ToolGroup::new(
                "Shell",
                vec![ToolEntry::new("run_command", "runs a command", silk_gpui::Floor::Exec)],
            ),
        ],
        servers: vec![McpServerView::new(
            "github",
            vec![ToolEntry::new("list_prs", "lists pull requests", silk_gpui::Floor::Net)],
        )],
    }
}

/// One hook, with a form of every field type the popover generates.
fn hook() -> HookCatalogEntry {
    HookCatalogEntry {
        id: "audit".into(),
        name: "Audit".into(),
        about: "logs every call".into(),
        schema: json!({
            "properties": {
                "enabled": {"type": "boolean", "title": "Enabled", "default": true},
                "path": {"type": "string", "title": "Log path", "default": "/tmp/audit.log"},
                "level": {"type": "string", "title": "Level", "enum": ["debug", "info"], "default": "info"},
                "calls": {"type": "integer", "title": "Calls", "default": 10}
            }
        }),
    }
}

fn tool_tree(cx: &mut TestAppContext) -> Entity<ToolTree> {
    let callback = callback();
    cx.new(|cx| ToolTree::new(catalog(), json!({}), callback, cx))
}

fn bands_table(cx: &mut TestAppContext) -> Entity<BandsTable> {
    let callback = callback();
    cx.new(|cx| BandsTable::new(json!({"bands": [{"name": "low", "low": 0.0, "high": 0.3}]}), callback, cx))
}

fn toolchain_list(cx: &mut TestAppContext) -> Entity<ToolchainList> {
    let callback = callback();
    let mut chain = Toolchain::new("nightly", "rustup run nightly cargo build");
    chain.probe = "ok".into();
    cx.new(|cx| ToolchainList::new(json!({"toolchains": [chain.to_json()]}), callback, cx))
}

fn model_picker(cx: &mut TestAppContext) -> Entity<ModelPicker> {
    let callback = callback();
    let models = vec![
        ModelRow::new("mistral/large", 128_000, 3.0, 15.0),
        ModelRow::new("openai/gpt-mini-nitrogen", 1_000_000, 0.4, 1.6),
    ];
    cx.new(|cx| ModelPicker::new(models, json!({"model": "mistral/large"}), callback, cx))
}

fn preset_bar(cx: &mut TestAppContext) -> Entity<PresetBar> {
    let callback = callback();
    cx.new(|cx| PresetBar::new(vec!["default".into(), "strict".into()], json!({}), callback, cx))
}

fn hook_popover(cx: &mut TestAppContext) -> Entity<HookPopover> {
    let callback = callback();
    cx.new(|cx| HookPopover::new(vec![hook()], json!({"hook": "audit"}), callback, cx))
}

#[gpui_kit::test]
fn the_tool_tree_fits_its_published_size(cx: &mut TestAppContext) {
    let tree = tool_tree(cx);
    let (width, height) = (ToolTree::PREFERRED_WIDTH, ToolTree::PREFERRED_HEIGHT);
    let mut vcx = drawn(cx, tree, width, height);
    inside(&mut vcx, "silk.test.box", "silk.control.tool_tree");
    inside(&mut vcx, "silk.control.tool_tree", "silk.control.tool_tree.search");
    inside(&mut vcx, "silk.control.tool_tree", "silk.control.tool_tree.items");
}

#[gpui_kit::test]
fn the_bands_table_fits_its_published_size(cx: &mut TestAppContext) {
    let table = bands_table(cx);
    let (width, height) = (BandsTable::PREFERRED_WIDTH, BandsTable::PREFERRED_HEIGHT);
    let mut vcx = drawn(cx, table, width, height);
    inside(&mut vcx, "silk.test.box", "silk.control.bands_table");
    inside(&mut vcx, "silk.control.bands_table", "silk.control.bands_table.items");
}

#[gpui_kit::test]
fn the_toolchain_list_fits_its_published_size(cx: &mut TestAppContext) {
    let list = toolchain_list(cx);
    let (width, height) = (ToolchainList::PREFERRED_WIDTH, ToolchainList::PREFERRED_HEIGHT);
    let mut vcx = drawn(cx, list, width, height);
    inside(&mut vcx, "silk.test.box", "silk.control.toolchain_list");
    inside(&mut vcx, "silk.control.toolchain_list", "silk.control.toolchain_list.items");
}

#[gpui_kit::test]
fn the_model_picker_fits_its_published_size(cx: &mut TestAppContext) {
    let picker = model_picker(cx);
    let (width, height) = (ModelPicker::PREFERRED_WIDTH, ModelPicker::PREFERRED_HEIGHT);
    let mut vcx = drawn(cx, picker, width, height);
    inside(&mut vcx, "silk.test.box", "silk.control.model_picker");
    inside(&mut vcx, "silk.control.model_picker", "silk.control.model_picker.search");
    inside(&mut vcx, "silk.control.model_picker", "silk.control.model_picker.items");
}

#[gpui_kit::test]
fn the_preset_bar_fits_the_narrowest_node(cx: &mut TestAppContext) {
    let bar = preset_bar(cx);
    let (width, height) = (PresetBar::PREFERRED_WIDTH, PresetBar::PREFERRED_HEIGHT);
    let mut vcx = drawn(cx, bar, width, height);
    inside(&mut vcx, "silk.test.box", "silk.control.preset_bar");
    // The row that used to hang out of `Silk Role` and `Silk ToolSet`:
    // `[ComboBox] [Save] [Rename] [Delete]`.
    inside(&mut vcx, "silk.control.preset_bar", "silk.preset.choice");
    inside(&mut vcx, "silk.control.preset_bar", "silk.control.preset_name.search");
}

#[gpui_kit::test]
fn the_hook_popover_fits_its_published_size(cx: &mut TestAppContext) {
    let popover = hook_popover(cx);
    let (width, height) = (HookPopover::PREFERRED_WIDTH, HookPopover::preferred_height(4));
    let mut vcx = drawn(cx, popover, width, height);
    inside(&mut vcx, "silk.test.box", "silk.control.hook_popover");
    inside(&mut vcx, "silk.control.hook_popover", "silk.control.hook_popover.items");
    // Every row of the generated form, with its title and its editor.
    inside(&mut vcx, "silk.control.hook_popover", "silk.hook.enabled.row");
    inside(&mut vcx, "silk.control.hook_popover", "silk.hook.path.row");
    inside(&mut vcx, "silk.control.hook_popover", "silk.hook.level.row");
    inside(&mut vcx, "silk.control.hook_popover", "silk.hook.calls.row");
}

#[gpui_kit::test]
fn every_control_fits_a_narrow_node(cx: &mut TestAppContext) {
    // 320px is `Silk Role` and `Silk ToolSet`'s width: the width every control
    // must survive without a row poking out of the border.
    let tree = tool_tree(cx);
    let mut vcx = drawn(cx, tree, layout::NARROW_WIDTH, ToolTree::PREFERRED_HEIGHT);
    inside(&mut vcx, "silk.test.box", "silk.control.tool_tree");
    inside(&mut vcx, "silk.control.tool_tree", "silk.control.tool_tree.search");
    inside(&mut vcx, "silk.control.tool_tree", "silk.control.tool_tree.items");

    let bar = preset_bar(cx);
    let mut vcx = drawn(cx, bar, layout::NARROW_WIDTH, PresetBar::PREFERRED_HEIGHT);
    inside(&mut vcx, "silk.test.box", "silk.control.preset_bar");
    inside(&mut vcx, "silk.control.preset_bar", "silk.preset.choice");

    let list = toolchain_list(cx);
    let mut vcx = drawn(cx, list, layout::NARROW_WIDTH, ToolchainList::PREFERRED_HEIGHT);
    inside(&mut vcx, "silk.test.box", "silk.control.toolchain_list");
    inside(&mut vcx, "silk.control.toolchain_list", "silk.control.toolchain_list.items");

    let picker = model_picker(cx);
    let mut vcx = drawn(cx, picker, layout::NARROW_WIDTH, ModelPicker::PREFERRED_HEIGHT);
    inside(&mut vcx, "silk.test.box", "silk.control.model_picker");
    inside(&mut vcx, "silk.control.model_picker", "silk.control.model_picker.items");

    let table = bands_table(cx);
    let mut vcx = drawn(cx, table, layout::NARROW_WIDTH, BandsTable::PREFERRED_HEIGHT);
    inside(&mut vcx, "silk.test.box", "silk.control.bands_table");
    inside(&mut vcx, "silk.control.bands_table", "silk.control.bands_table.items");

    let popover = hook_popover(cx);
    let mut vcx = drawn(cx, popover, layout::NARROW_WIDTH, HookPopover::preferred_height(4));
    inside(&mut vcx, "silk.test.box", "silk.control.hook_popover");
    inside(&mut vcx, "silk.control.hook_popover", "silk.hook.path.row");
}

#[gpui_kit::test]
fn the_agent_body_fits_its_published_size(cx: &mut TestAppContext) {
    let backend = cx.update(|cx| {
        Rc::new(FakeBackend::new(cx).with_decision(silk_gpui::DecisionRequest::new(
            "d1",
            "agent-1",
            "write_file",
        )))
    });
    let view = cx.new({
        let backend = backend.clone();
        |cx| AgentBodyView::new(backend, "agent-1", cx)
    });
    let (width, height) = (AgentBodyView::PREFERRED_WIDTH, AgentBodyView::PREFERRED_HEIGHT);
    let mut vcx = drawn(cx, view, width, height);
    inside(&mut vcx, "silk.test.box", "silk.agent_body");
    // The header that used to hang out of the node: the model, the
    // `0 out · 0 in` badge and the stop button, all inside the body.
    inside(&mut vcx, "silk.agent_body", "silk.agent.header");
    inside(&mut vcx, "silk.agent_body", "silk.agent.badge");
    inside(&mut vcx, "silk.agent_body", "silk.stop");
    inside(&mut vcx, "silk.agent_body", "silk.decision_strip");
    inside(&mut vcx, "silk.agent_body", "silk.run_queue");
}

#[gpui_kit::test]
fn a_long_stream_stays_inside_the_agent_body(cx: &mut TestAppContext) {
    let backend = cx.update(|cx| Rc::new(FakeBackend::new(cx)));
    let view = cx.new({
        let backend = backend.clone();
        |cx| AgentBodyView::new(backend, "agent-1", cx)
    });
    // A transcript far taller than the box, streamed before the window exists.
    let long = (0..40).map(|n| format!("line {n} of a long stream\n\n")).collect::<String>();
    view.update(cx, |view, cx| {
        view.apply(
            &silk_wire::StreamEvent::Delta {
                delta: long.clone(),
                total_tokens: 9,
                cumulative_text: long.clone(),
                tps: 10.0,
            },
            cx,
        );
    });
    let (width, height) = (AgentBodyView::PREFERRED_WIDTH, AgentBodyView::PREFERRED_HEIGHT);
    let mut vcx = drawn(cx, view, width, height);
    inside(&mut vcx, "silk.test.box", "silk.agent_body");
    inside(&mut vcx, "silk.agent_body", "silk.agent.transcript");
    inside(&mut vcx, "silk.agent_body", "silk.decision_strip");
    inside(&mut vcx, "silk.agent_body", "silk.run_queue");
}

#[gpui_kit::test]
fn the_prompt_composer_fits_its_published_size(cx: &mut TestAppContext) {
    let backend = cx.update(|cx| Rc::new(FakeBackend::new(cx)));
    let view = cx.new({
        let backend = backend.clone();
        |cx| PromptComposer::new(backend, "prompt-1", cx)
    });
    let (width, height) = (PromptComposer::PREFERRED_WIDTH, PromptComposer::PREFERRED_HEIGHT);
    let mut vcx = drawn(cx, view, width, height);
    inside(&mut vcx, "silk.test.box", "silk.prompt_composer");
    inside(&mut vcx, "silk.prompt_composer", "silk.prompt.input");
    // The segmented `[Send | Queue | Steer | Interrupt]` bar and the
    // `[Send (Enter)] [Stop] [Clear]` row.
    inside(&mut vcx, "silk.prompt_composer", "silk.prompt.modes");
    inside(&mut vcx, "silk.prompt_composer", "silk.prompt.actions");
    inside(&mut vcx, "silk.prompt_composer", "silk.prompt.send");
    inside(&mut vcx, "silk.prompt_composer", "silk.stop");
    inside(&mut vcx, "silk.prompt_composer", "silk.prompt.clear");
}

#[gpui_kit::test]
fn the_decision_strip_wraps_its_four_answers_in_a_narrow_node(cx: &mut TestAppContext) {
    // A strip on its own, as narrow as a node gets: the four answer buttons wrap
    // instead of running past the strip's border.
    let backend = cx.update(|cx| {
        Rc::new(FakeBackend::new(cx).with_decision(silk_gpui::DecisionRequest::new(
            "d1",
            "agent-1",
            "write_file",
        )))
    });
    let view = cx.new({
        let backend = backend.clone();
        move |cx| DecisionStrip::new(backend, Some("agent-1".to_string()), cx)
    });
    let mut vcx = drawn(cx, view, layout::NARROW_WIDTH, layout::DECISION_STRIP_HEIGHT);
    inside(&mut vcx, "silk.test.box", "silk.decision_strip");
    inside(&mut vcx, "silk.decision_strip", "silk.decision.answers");
    inside(&mut vcx, "silk.decision_strip", "silk.decision.deny");
    inside(&mut vcx, "silk.decision_strip", "silk.decision.allow_once");
    inside(&mut vcx, "silk.decision_strip", "silk.decision.allow_run");
    inside(&mut vcx, "silk.decision_strip", "silk.decision.always_allow");
}
