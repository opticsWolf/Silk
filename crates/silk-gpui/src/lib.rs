// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! # silk-gpui: Silk's GPUI front end (SILK_RUST_PLAN §16)
//!
//! **Retired (OKFGRAPH plan M7, §8.3 step 6).** Silk now runs as the
//! `silk-weave-plugin` service process, and Weave draws its agent surfaces
//! natively over `weave-agent-ui`; `weave-silk`, the one crate that built these
//! views, is deleted from Weave. Nothing in Silk's plugin or CLI depends on this
//! crate. It is a non-default workspace member, so `cargo test` at the root does
//! not build it, and it is kept compiling only until it is removed. Its GUI
//! libraries are no longer pinned to Weave's (`cargo xtask pins`).
//!
//! Python Silk's `widgets/` (3.7k lines) and the Qt halves of `nodes/` become
//! this crate: the views a Weave window draws for Silk's nodes, the six
//! `x-silk.*` custom controls, and the two docks. Everything is built on
//! `gpui-kit` (GPUI itself, its components and its test platform),
//! `lace-gpui`'s theme engine and `lace-widgets`' LaceStyle controls -- the
//! GPUI widget mapping rule: every control is its Lace counterpart, and there
//! is no hand-drawn input, button, tree or table here.
//!
//! What this crate is *not* is as important as what it is:
//!
//! * **no `weave-*` crate.** The views read and write through
//!   [`backend::SilkUiBackend`], and `weave-silk` (Weave's `crates/weave-silk`,
//!   M-S9c) implements that trait over `ExtensionHost::call_control("silk.*",
//!   …)`. A `BodyRenderer` and a `ControlRenderer` there build these views; the
//!   six controls emit through a [`backend::ParamCallback`], which is three
//!   lines to wire to `ExtensionHost::set_param` and needs no knowledge of an
//!   extension host here.
//! * **no `silk-runtime`.** A view holds ids and JSON, never a run, a ledger or
//!   a pool (§5). `silk-wire` supplies the one type that crosses a wire, and
//!   [`backend::RunOutcome`] reads `run.finished`'s ending JSON, so `silk-core`
//!   is not a dependency either.
//! * **no `ort`, `lbug`, `pyo3`, `rusqlite` or Qt.** `cargo xtask pins` holds
//!   that line for every crate §3.3 names.
//!
//! ## The views
//!
//! | View | Where | Registered as (in `weave-silk`) |
//! | --- | --- | --- |
//! | [`agent_body::AgentBodyView`] | `silk.agent`, `silk.orchestrator` bodies | `BodyRenderer`, `BodyPlacement::BelowForm` |
//! | [`run_queue::RunQueueView`] | inside the body | — |
//! | [`decision_strip::DecisionStrip`] | inside the body | — |
//! | [`stop_escalation::StopEscalation`] | inside the body | — |
//! | [`prompt_composer::PromptComposer`] | `silk.prompt` body | `BodyRenderer`, `BodyPlacement::Full` |
//! | [`controls::ToolTree`] and five more | `x-silk.*` fields | `ControlRenderer` |
//! | [`docks::DecisionInboxDock`] | a window dock | `DockExtension` `silk.decision_inbox` |
//! | [`docks::GrantManagerDock`] | a window dock | `DockExtension` `silk.grant_manager` |
//! | [`whitelist::NodeWhitelist`] | a dialog | opened from the ToolBox node |
//! | [`access_menu::AgentAccessMenu`] | a context menu | `ContextMenu` contribution |
//!
//! ## How big a view is
//!
//! [`layout`] is the one place the numbers live: each control and body carries
//! `PREFERRED_WIDTH` and `PREFERRED_HEIGHT` -- the pixel footprint it actually
//! draws, padding and gaps included, with a little headroom -- so `weave-silk`
//! asks a node how big it wants to be instead of handing it a rectangle and
//! watching a row spill out of the border.
//!
//! ## Testing
//!
//! [`backend::FakeBackend`] is the test double: every read answers from
//! memory, every write is recorded in its [`backend::Call`] order and notifies
//! its subscribers, so a view's test drives the code a host drives. The tests
//! in `tests/` run under GPUI's own test platform (`gpui_kit::TestAppContext`)
//! and assert what was sent, not that a click hit a rectangle.
//!
//! ## Design notes §16.2 asks to be reported
//!
//! * **`StopEscalation` double-press.** The first press is a soft stop; the
//!   second is a force stop when it comes within three seconds or while the run
//!   is still going ([`stop_escalation::STOP_WINDOW`]). The three-second window
//!   is new: Python had two buttons, and an operator who presses twice means
//!   it.
//! * **`PromptComposer`'s keyboard.** Enter submits in the selected mode,
//!   Shift+Enter inserts a newline, Up and Down walk the history. Enter's
//!   meaning is the composer's, not the text engine's, which is why the
//!   textarea is built with `submit_on_enter(true)`.
//! * **`DecisionStrip`'s 1-4.** Deny, Allow once, Allow this run, Always allow,
//!   in the buttons' order, drawn on the buttons.
//! * **The Inbox's click-to-focus.** A click on a row calls
//!   [`backend::SilkUiBackend::focus_node`], which brings the asking node into
//!   view; the row's four buttons answer without moving the canvas.

pub mod access_menu;
pub mod agent_body;
pub mod backend;
pub mod controls;
pub mod decision_strip;
pub mod docks;
pub mod items;
pub mod layout;
pub mod prompt_composer;
pub mod run_queue;
pub mod stop_escalation;
pub mod whitelist;

pub use backend::{
    Call, Changed, Decision, DecisionId, DecisionRequest, FakeBackend, Floor, GrantId, GrantRow,
    HookCatalogEntry, McpServerView, ParamCallback, PendingItem, PinId, PinRow, QueueMode, RunAction,
    RunOutcome, SilkUiBackend, SubmitMode, ToolCatalogView, ToolEntry, ToolGroup, UiError, WorkerItem,
    WorkerOp, WorkerState,
};
pub use decision_strip::DecisionStrip;
pub use stop_escalation::{StopEscalation, StopKind};

/// A debug selector, in the shape `gpui_kit`'s `.debug_selector(..)` takes:
/// the headless tests find what a user clicks by name (`silk.stop`,
/// `silk.decision.deny`, `silk.control.tool_tree`) instead of by pixel.
pub(crate) fn sel(id: impl Into<String>) -> impl FnOnce() -> String {
    let id: String = id.into();
    move || id
}

/// Lace's widget style, so a view drawn in a bare window (a test's, or a host
/// that has not themed anything yet) still paints: every LaceStyle control
/// reads one installed global, and `ActiveStyle::style()` panics without it.
pub mod style {
    use gpui_kit::App;
    use lace_widgets::LaceStyle;

    /// The palette a bare window starts at, Lace's own neutral dark
    /// (`lace_widgets::LaceStyle::preset`'s name).
    pub const DEFAULT_PRESET: &str = "midnight";

    /// Install GPUI Kit's layers and [`DEFAULT_PRESET`], unless a host already
    /// has them. A host's own `gpui_kit::init` and `lace_widgets::install(..)`
    /// (Weave's window does both) always win: this only fills the hole, so a
    /// view drawn in a bare window -- a test's, or a host that styles last --
    /// still paints instead of panicking on a missing global.
    pub fn ensure(cx: &mut App) {
        if !cx.has_global::<gpui_kit::component::Theme>() {
            gpui_kit::init(cx);
        }
        if !cx.has_global::<LaceStyle>() {
            lace_widgets::install_preset(DEFAULT_PRESET, cx);
        }
    }

    /// The style now installed, if one is.
    pub fn installed(cx: &App) -> Option<LaceStyle> {
        cx.try_global::<LaceStyle>().cloned()
    }
}
