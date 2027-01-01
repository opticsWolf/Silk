// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Lifecycle hooks (SILK_RUST_PLAN §6.7, Python `hooks.py`).
//!
//! The 16 hook names are kept exactly. A hook says which events it wants
//! and answers each with a [`HookFlow`]. A panicking hook is caught and
//! skipped: a hook never kills a run, and never stops `after_run` firing
//! (I2).
//!
//! A hook may be *bound* to some tools. The binding narrows only the
//! tool-level events; the run-level half (run, model, compaction, output)
//! always reaches it, so configuring a binding never silences a hook's
//! run-level events (G22).

use std::collections::BTreeSet;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use serde_json::{Map, Value as J};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HookEvent {
    BeforeModelRequest,
    AfterModelRequest,
    AfterModelResponse,
    OnModelRequestError,
    AfterCompaction,
    BeforeToolExecute,
    AfterToolExecute,
    ToolDenied,
    OnToolValidateError,
    OnToolExecuteError,
    OnOutputValidateError,
    OnOutputProcessError,
    BeforeRun,
    AfterRun,
    WrapToolValidate,
    WrapToolExecute,
}

impl HookEvent {
    /// In Python's `HOOK_EVENTS` order.
    pub const ALL: [HookEvent; 16] = [
        HookEvent::BeforeModelRequest,
        HookEvent::AfterModelRequest,
        HookEvent::AfterModelResponse,
        HookEvent::OnModelRequestError,
        HookEvent::AfterCompaction,
        HookEvent::BeforeToolExecute,
        HookEvent::AfterToolExecute,
        HookEvent::ToolDenied,
        HookEvent::OnToolValidateError,
        HookEvent::OnToolExecuteError,
        HookEvent::OnOutputValidateError,
        HookEvent::OnOutputProcessError,
        HookEvent::BeforeRun,
        HookEvent::AfterRun,
        HookEvent::WrapToolValidate,
        HookEvent::WrapToolExecute,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            HookEvent::BeforeModelRequest => "before_model_request",
            HookEvent::AfterModelRequest => "after_model_request",
            HookEvent::AfterModelResponse => "after_model_response",
            HookEvent::OnModelRequestError => "on_model_request_error",
            HookEvent::AfterCompaction => "after_compaction",
            HookEvent::BeforeToolExecute => "before_tool_execute",
            HookEvent::AfterToolExecute => "after_tool_execute",
            HookEvent::ToolDenied => "tool_denied",
            HookEvent::OnToolValidateError => "on_tool_validate_error",
            HookEvent::OnToolExecuteError => "on_tool_execute_error",
            HookEvent::OnOutputValidateError => "on_output_validate_error",
            HookEvent::OnOutputProcessError => "on_output_process_error",
            HookEvent::BeforeRun => "before_run",
            HookEvent::AfterRun => "after_run",
            HookEvent::WrapToolValidate => "wrap_tool_validate",
            HookEvent::WrapToolExecute => "wrap_tool_execute",
        }
    }

    pub fn parse(s: &str) -> Option<HookEvent> {
        HookEvent::ALL.into_iter().find(|e| e.as_str() == s)
    }

    /// Fired per tool call (Python's `TOOL_EVENTS`); a binding narrows these.
    pub const fn is_tool_level(self) -> bool {
        matches!(
            self,
            HookEvent::BeforeToolExecute
                | HookEvent::AfterToolExecute
                | HookEvent::ToolDenied
                | HookEvent::OnToolValidateError
                | HookEvent::OnToolExecuteError
                | HookEvent::WrapToolValidate
                | HookEvent::WrapToolExecute
        )
    }
}

/// What a hook sees: the event and its keyword arguments, as Python passes
/// them (`tool_name`, `round_index`, `final_text`, ...).
#[derive(Clone, Debug, PartialEq)]
pub struct HookCtx {
    pub event: HookEvent,
    pub data: Map<String, J>,
    notes: Vec<String>,
}

impl HookCtx {
    pub fn tool_name(&self) -> Option<&str> {
        self.text("tool_name")
    }

    /// The call a tool-level event is about; parallel calls of one tool
    /// differ only in it.
    pub fn call_id(&self) -> Option<&str> {
        self.text("call_id")
    }

    /// One of the event's text arguments.
    pub fn text(&self, key: &str) -> Option<&str> {
        self.data.get(key).and_then(J::as_str)
    }

    /// Tell the person watching the run something: it becomes a `hook.note`
    /// event. The model never sees it.
    pub fn note(&mut self, text: impl Into<String>) {
        self.notes.push(text.into());
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum HookFlow {
    Continue,
    /// Replace the value under consideration (a tool's result or its error).
    /// The hooks after this one see the replacement.
    Replace(J),
    /// Refuse (a tool call, at `before_tool_execute` / `wrap_tool_*`).
    Deny(String),
}

pub trait Hook: Send + Sync {
    fn id(&self) -> &str;
    fn events(&self) -> &[HookEvent];
    fn on(&self, ctx: &mut HookCtx) -> HookFlow;
}

/// Something a hook said about the run ([`HookCtx::note`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HookNote {
    /// The hook's id.
    pub hook: String,
    pub text: String,
}

/// The combined answer of every hook that saw an event.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HookOutcome {
    /// The first denial, with the hook's reason.
    pub denied: Option<String>,
    /// The last replacement.
    pub replaced: Option<J>,
    /// Hooks that panicked and were skipped.
    pub failed: Vec<String>,
    /// What the hooks had to say, in order.
    pub notes: Vec<HookNote>,
}

#[derive(Clone)]
struct Bound {
    hook: Arc<dyn Hook>,
    tools: Option<BTreeSet<String>>,
}

#[derive(Clone, Default)]
pub struct HookChain {
    hooks: Vec<Bound>,
}

impl std::fmt::Debug for HookChain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.hooks.iter().map(|b| b.hook.id().to_string())).finish()
    }
}

impl HookChain {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, hook: Arc<dyn Hook>) -> &mut Self {
        self.hooks.push(Bound { hook, tools: None });
        self
    }

    /// Add a hook whose tool-level events fire only for `tools` (G22: its
    /// run-level events still fire).
    pub fn add_bound(&mut self, hook: Arc<dyn Hook>, tools: impl IntoIterator<Item = String>) -> &mut Self {
        self.hooks.push(Bound { hook, tools: Some(tools.into_iter().collect()) });
        self
    }

    pub fn extend(&mut self, other: &HookChain) {
        self.hooks.extend(other.hooks.iter().cloned());
    }

    pub fn is_empty(&self) -> bool {
        self.hooks.is_empty()
    }

    pub fn len(&self) -> usize {
        self.hooks.len()
    }

    pub fn emit(&self, event: HookEvent, data: Map<String, J>) -> HookOutcome {
        let mut out = HookOutcome::default();
        let mut ctx = HookCtx { event, data, notes: Vec::new() };
        // The argument a replacement stands in for, so that hooks chain: a
        // log after a mask must log the masked text.
        let subject = match event {
            HookEvent::AfterToolExecute => Some("result"),
            HookEvent::OnToolExecuteError => Some("error"),
            _ => None,
        };
        for b in &self.hooks {
            if !b.hook.events().contains(&event) {
                continue;
            }
            if event.is_tool_level() {
                if let (Some(tools), Some(name)) = (&b.tools, ctx.tool_name()) {
                    if !tools.contains(name) {
                        continue;
                    }
                }
            }
            match std::panic::catch_unwind(AssertUnwindSafe(|| b.hook.on(&mut ctx))) {
                Ok(HookFlow::Continue) => {}
                Ok(HookFlow::Replace(v)) => {
                    if let Some(key) = subject {
                        ctx.data.insert(key.to_string(), v.clone());
                    }
                    out.replaced = Some(v);
                }
                Ok(HookFlow::Deny(reason)) => {
                    out.denied.get_or_insert(reason);
                }
                Err(_) => out.failed.push(b.hook.id().to_string()),
            }
            out.notes
                .extend(ctx.notes.drain(..).map(|text| HookNote { hook: b.hook.id().to_string(), text }));
        }
        out
    }
}

/// Build a hook's keyword arguments: `kw!{"tool_name" => name, ...}`.
#[macro_export]
macro_rules! kw {
    ($($k:expr => $v:expr),* $(,)?) => {{
        #[allow(unused_mut)]
        let mut m = serde_json::Map::new();
        $( m.insert($k.to_string(), serde_json::json!($v)); )*
        m
    }};
}
