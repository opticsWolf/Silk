// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The controls' views, under GPUI's test platform and through
//! [`FakeBackend`]'s recording: what a human's click, check or keystroke sends.
//!
//! Every control's own value is JSON and every edit is one `ParamCallback`
//! call, so a test asserts the *emitted parameter*, not a widget's field: the
//! same thing `ExtensionHost::set_param` would receive.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use gpui_kit::{AppContext as _, Render, TestAppContext};
use serde_json::{Value as J, json};
use silk_gpui::backend::{
    HookCatalogEntry, McpServerView, ParamCallback, ToolCatalogView, ToolEntry, ToolGroup,
};
use silk_gpui::controls::{
    BandsTable, bands_table::Band, hook_popover::HookPopover, model_picker::ModelPicker,
    model_picker::ModelRow, preset_bar::PresetBar, tool_tree::ToolTree, toolchain_list::Toolchain,
    toolchain_list::ToolchainList,
};
use silk_gpui::whitelist::NodeWhitelist;

/// What a control sent: the whole parameter value, in order.
#[derive(Clone, Default)]
struct Sink(Rc<RefCell<Vec<J>>>);

impl Sink {
    // `ParamCallback` is an `Arc` because that is the seam §16.1 asks for,
    // and GPUI's `&mut App` is single-threaded, so the callback is not `Send`:
    // the test builds it exactly as a host does.
    #[allow(clippy::arc_with_non_send_sync)]
    fn callback(&self) -> ParamCallback {
        let sink = self.0.clone();
        Arc::new(move |value, _cx| sink.borrow_mut().push(value))
    }

    fn values(&self) -> Vec<J> {
        self.0.borrow().clone()
    }

    fn last(&self) -> J {
        self.0.borrow().last().cloned().expect("the control sent nothing")
    }
}

/// A catalog of two groups and one MCP server.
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

#[gpui_kit::test]
fn tool_tree_toggles_and_searches(cx: &mut TestAppContext) {
    let sink = Sink::default();
    let tree = cx.update(|cx| {
        let sink = sink.callback();
        cx.new(|cx| ToolTree::new(catalog(), json!({}), sink, cx))
    });
    // The catalog's own defaults: every tool the agent may call now.
    tree.update(cx, |tree, _| {
        assert!(tree.is_enabled("read_file"), "a fresh tree starts with the catalog's enabled set");
        assert_eq!(tree.enabled().len(), 4);
    });
    tree.update(cx, |tree, cx| tree.toggle("read_file", cx));
    assert_eq!(sink.last()["enabled"], json!(["list_prs", "run_command", "write_file"]));
    tree.update(cx, |tree, cx| tree.set_search("list", cx));
    assert_eq!(sink.last()["search"], json!("list"));
    tree.update(cx, |tree, _| {
        let visible = tree.visible();
        // The MCP server keeps its subtree; the groups the search emptied are gone.
        assert_eq!(
            visible.iter().map(|(label, _, tool)| (label.as_str(), *tool)).collect::<Vec<_>>(),
            vec![("github", false), ("list_prs", true)]
        );
    });
    assert_eq!(sink.values().len(), 2, "two edits, two parameter writes");
}

#[gpui_kit::test]
fn hook_popover_generates_a_form_and_edits_it(cx: &mut TestAppContext) {
    let sink = Sink::default();
    let hook = HookCatalogEntry {
        id: "audit".into(),
        name: "Audit".into(),
        about: "logs every call".into(),
        schema: json!({
            "properties": {
                "enabled": {"type": "boolean", "title": "Enabled", "default": true},
                "path": {"type": "string", "title": "Log path", "default": "/tmp/audit.log"},
                "level": {"type": "string", "title": "Level", "enum": ["debug", "info"], "default": "info"}
            }
        }),
    };
    let popover = cx.update(|cx| {
        let sink = sink.callback();
        cx.new(|cx| HookPopover::new(vec![hook], json!({}), sink, cx))
    });
    popover.update(cx, |popover, cx| popover.select("audit", cx));
    assert_eq!(sink.last()["hook"], json!("audit"));
    // The form is the hook's schema, in its own order.
    popover.update(cx, |popover, _| {
        let fields: Vec<(String, String, String)> = popover.fields();
        assert_eq!(
            fields.iter().map(|(name, _, kind)| (name.as_str(), kind.as_str())).collect::<Vec<_>>(),
            vec![("enabled", "boolean"), ("path", "string"), ("level", "enum")]
        );
    });
    popover.update(cx, |popover, cx| popover.set_field("enabled", json!(false), cx));
    let last = sink.last();
    assert_eq!(last["config"]["enabled"], json!(false));
    assert_eq!(last["config"]["path"], json!("/tmp/audit.log"), "the schema's default survives an edit");
    assert_eq!(last["config"]["level"], json!("info"));
}

#[gpui_kit::test]
fn preset_bar_selects_saves_and_deletes(cx: &mut TestAppContext) {
    let sink = Sink::default();
    let bar = cx.update(|cx| {
        let sink = sink.callback();
        cx.new(|cx| {
            PresetBar::new(
                vec!["loose".into(), "tight".into()],
                json!({"preset": "loose", "action": "select"}),
                sink,
                cx,
            )
        })
    });
    bar.update(cx, |bar, cx| bar.select("tight", cx));
    assert_eq!(sink.last(), json!({"preset": "tight", "action": "select", "name": "tight"}));
    bar.update(cx, |bar, cx| {
        bar.set_name("tighter", cx);
        bar.save(cx);
    });
    assert_eq!(sink.last()["action"], json!("save"));
    assert_eq!(sink.last()["preset"], json!("tighter"));
    bar.update(cx, |bar, _| {
        assert_eq!(bar.presets(), ["loose", "tight", "tighter"], "a saved preset joins the list");
    });
    bar.update(cx, |bar, cx| bar.delete(cx));
    assert_eq!(sink.last()["action"], json!("delete"));
    bar.update(cx, |bar, _| assert!(!bar.presets().contains(&"tighter".to_string())));
}

#[gpui_kit::test]
fn toolchain_list_edits_a_cell(cx: &mut TestAppContext) {
    let sink = Sink::default();
    let list = cx.update(|cx| {
        let sink = sink.callback();
        cx.new(|cx| {
            ToolchainList::new(
                json!({"toolchains": [{"name": "nightly", "command": "rustc +nightly", "probe": "ok"}]}),
                sink,
                cx,
            )
        })
    });
    list.update(cx, |list, _| {
        assert_eq!(
            list.toolchains(),
            &[Toolchain { name: "nightly".into(), command: "rustc +nightly".into(), probe: "ok".into() }]
        );
    });
    list.update(cx, |list, cx| list.set_cell(0, 1, "rustc +beta", cx));
    assert_eq!(sink.last()["toolchains"][0]["command"], json!("rustc +beta"));
    assert_eq!(sink.last()["toolchains"][0]["probe"], json!("ok"), "the probe is the host's, not a cell");
    list.update(cx, |list, cx| list.add_row(cx));
    list.update(cx, |list, _| assert_eq!(list.toolchains().len(), 2));
}

#[gpui_kit::test]
fn bands_table_edits_and_keeps_a_threshold_that_is_not_a_number(cx: &mut TestAppContext) {
    let sink = Sink::default();
    let table = cx.update(|cx| {
        let sink = sink.callback();
        cx.new(|cx| BandsTable::new(json!({"bands": [{"name": "low", "low": 0.0, "high": 0.3}]}), sink, cx))
    });
    table.update(cx, |table, cx| table.set_cell(0, 2, "0.5", cx));
    assert_eq!(sink.last()["bands"][0]["high"], json!(0.5));
    table.update(cx, |table, cx| table.set_cell(0, 2, "not a number", cx));
    table.update(cx, |table, _| {
        assert_eq!(table.bands(), &[Band { name: "low".into(), low: 0.0, high: 0.5 }]);
    });
    table.update(cx, |table, cx| table.add_band(cx));
    assert_eq!(sink.last()["bands"][1]["low"], json!(0.5), "a new band starts above the last");
}

#[gpui_kit::test]
fn model_picker_searches_and_selects(cx: &mut TestAppContext) {
    let sink = Sink::default();
    let models = vec![
        ModelRow::new("mistral/large", 128_000, 2.0, 6.0),
        ModelRow::new("mistral/small", 32_000, 0.2, 0.6),
    ];
    let picker = cx.update(|cx| {
        let sink = sink.callback();
        cx.new(|cx| ModelPicker::new(models, json!({}), sink, cx))
    });
    picker.update(cx, |picker, cx| picker.set_search("small", cx));
    assert_eq!(sink.last()["search"], json!("small"));
    picker.update(cx, |picker, _| assert_eq!(picker.visible(), ["mistral/small"]));
    picker.update(cx, |picker, cx| picker.select_row(0, cx));
    assert_eq!(sink.last()["model"], json!("mistral/small"));
    picker.update(cx, |picker, _| {
        assert_eq!(picker.selected(), Some("mistral/small"));
    });
}

#[gpui_kit::test]
fn node_whitelist_toggles_a_kind_and_a_category(cx: &mut TestAppContext) {
    let sink = Sink::default();
    let groups = vec![
        ("Silk".to_string(), vec!["silk.agent".to_string(), "silk.prompt".to_string()]),
        ("Weave".to_string(), vec!["weave.core.constant".to_string()]),
    ];
    let list = cx.update(|cx| {
        let sink = sink.callback();
        cx.new(|cx| NodeWhitelist::new(groups, json!({}), sink, cx))
    });
    list.update(cx, |list, _| assert_eq!(list.allowed().len(), 3, "no value means every kind is placeable"));
    list.update(cx, |list, cx| list.set_kind("silk.prompt", false, cx));
    assert_eq!(sink.last()["kinds"], json!(["silk.agent", "weave.core.constant"]));
    list.update(cx, |list, cx| list.set_group("Silk", false, cx));
    assert_eq!(sink.last()["kinds"], json!(["weave.core.constant"]));
    list.update(cx, |list, cx| list.set_search("prompt", cx));
    list.update(cx, |list, _| assert_eq!(list.visible(), ["silk.prompt"]));
}

/// A window holding any view, so the item views inside it are laid out.
struct Host<V> {
    view: gpui_kit::Entity<V>,
}

impl<V: Render> Render for Host<V> {
    fn render(
        &mut self,
        _window: &mut gpui_kit::Window,
        _cx: &mut gpui_kit::Context<Self>,
    ) -> impl gpui_kit::IntoElement {
        self.view.clone()
    }
}

#[gpui_kit::test]
fn the_controls_draw_their_lace_widgets(cx: &mut TestAppContext) {
    use gpui_kit::VisualTestContext;

    let callback = Sink::default().callback();
    let win = cx.add_window(move |_window, cx| {
        let tree = cx.new(|cx| ToolTree::new(catalog(), json!({}), callback, cx));
        Host { view: tree }
    });
    let mut vcx = VisualTestContext::from_window(win.into(), cx);
    vcx.run_until_parked();
    assert!(vcx.debug_bounds("silk.control.tool_tree").is_some(), "the control draws its frame");
    assert!(vcx.debug_bounds("silk.control.tool_tree.search").is_some(), "and its search box");
}
