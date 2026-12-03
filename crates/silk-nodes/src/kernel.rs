// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The kernel seam (SILK_RUST_PLAN §15.2): what one Silk node kind computes,
//! and the two things it may touch while it does.
//!
//! Silk does not depend on Weave, but Weave has to run these nodes. So the seam
//! is JSON and three borrowed values, and `weave-silk` adapts it to
//! `weave_core::Kernel` one for one:
//!
//! | here | `weave_core` |
//! |---|---|
//! | [`SilkKernel::compute`] | `Kernel::compute` |
//! | [`PortValues`] | `ValueMap` (inputs) |
//! | [`Outputs`] | `KernelOutput::Map` |
//! | [`NodeError`] | `KernelError::new(message)` |
//! | [`SilkKernel::get_state`] / [`set_state`](SilkKernel::set_state) | `Kernel::get_state` / `set_state` |
//! | [`SilkCx::display`] | `Context::display` |
//! | [`SilkCx::stream`] | `Context::stream` |
//! | [`SilkCx::progress`] | `Context::progress` |
//! | [`ActionOutcome::Reevaluate`] | `ui.execute()` |
//!
//! A kernel is `Send` because the engine may move it to a worker thread for one
//! computation and back (§15.3); it is not `Sync`, and it holds no socket, no
//! pool and no ledger handle. What a run needs it names on a port and looks up
//! in [`SilkCx::runtime`] (§5).

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::Value;
use silk_runtime::SilkRuntime;

use crate::ports::PortError;

/// One node kind's logic.
///
/// Every method but [`compute`](SilkKernel::compute) has a default, so a pure
/// declaration with no state of its own implements one function.
pub trait SilkKernel: Send {
    /// The kind's `weave-declaration-1` declaration, `supersedes` included
    /// (§15.1, R3). An associated function rather than a method: a declaration
    /// describes the kind, not this instance, and Weave registers it once.
    fn declaration() -> Value
    where
        Self: Sized;

    /// Compute one evaluation: the node's `compute(inputs, ctx)`.
    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError>;

    /// The state this instance keeps between evaluations, saved as
    /// `logic_state`. `Null` for a kind that keeps none.
    fn get_state(&self) -> Value {
        Value::Null
    }

    /// Restore what [`get_state`](SilkKernel::get_state) wrote.
    fn set_state(&mut self, _state: &Value) {}

    /// A V6 saved state at *from_version*, as this kind's state now.
    ///
    /// §18: the tables live in [`crate::migrate`], one module per kind. The
    /// registry holds the same function as a plain pointer
    /// ([`crate::registry::KindEntry::migrate`]) because a `&dyn SilkKernel`
    /// cannot call an associated function with `where Self: Sized`.
    fn migrate_state(_from_version: u32, state: Value) -> Value
    where
        Self: Sized,
    {
        state
    }

    /// Run a control's action (`Action` role): a button, a menu item.
    fn on_action(&mut self, _action: &str, _cx: &mut SilkCx<'_>) -> Result<ActionOutcome, NodeError> {
        Ok(ActionOutcome::Continue)
    }

    /// What decides a dynamic node's shape (§15.1 row 22: the fallback node's
    /// `×N` inputs), or `None` for a static one.
    fn facts(&self, _inputs: &PortValues) -> Option<Value> {
        None
    }
}

/// The values on a node's input ports, by port name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PortValues(BTreeMap<String, Value>);

impl PortValues {
    /// No inputs at all.
    pub fn new() -> Self {
        Self::default()
    }

    /// This map plus one more port.
    #[must_use]
    pub fn with(mut self, port: impl Into<String>, value: impl Into<Value>) -> Self {
        self.insert(port, value);
        self
    }

    /// Set one port's value, returning what was there.
    pub fn insert(&mut self, port: impl Into<String>, value: impl Into<Value>) -> Option<Value> {
        self.0.insert(port.into(), value.into())
    }

    /// The value on *port*, or `None` when nothing is wired.
    pub fn get(&self, port: &str) -> Option<&Value> {
        self.0.get(port)
    }

    /// *port* as trimmed text: `""` when absent or blank.
    ///
    /// Python's `text_input` (`functions/port_text.py`), kept: a String port
    /// also accepts pass-through wires, so `str(inputs.get(key) or "")` would
    /// fail twice over — truth-testing an array raises, and `str()` of a
    /// container is a repr that would go out as a command or a prompt.
    pub fn text(&self, port: &str) -> Result<String, NodeError> {
        match self.0.get(port) {
            None | Some(Value::Null) => Ok(String::new()),
            Some(Value::String(text)) => Ok(text.trim().to_string()),
            Some(other) => Err(NodeError::new(format!("'{port}' needs text, got {}", kind_of(other)))),
        }
    }

    /// *port* as a list of paths: `[]` when absent, every entry trimmed and
    /// blanks dropped (Python's `resolve_root`).
    pub fn paths(&self, port: &str) -> Result<Vec<String>, NodeError> {
        match self.0.get(port) {
            None | Some(Value::Null) => Ok(Vec::new()),
            Some(Value::Array(items)) => items
                .iter()
                .map(|item| match item {
                    Value::String(text) => Ok(text.trim().to_string()),
                    other => Err(NodeError::new(format!(
                        "'{port}' needs folder paths, got a list holding {}",
                        kind_of(other)
                    ))),
                })
                .collect::<Result<Vec<_>, _>>()
                .map(|paths| paths.into_iter().filter(|p| !p.is_empty()).collect()),
            Some(other) => {
                Err(NodeError::new(format!("'{port}' needs a list of folder paths, got {}", kind_of(other))))
            }
        }
    }

    /// Every port, in name order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.0.iter().map(|(name, value)| (name.as_str(), value))
    }

    /// How many ports carry a value.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether no port carries a value.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The JSON object form: what `weave-silk` hands to `Kernel::compute`.
    pub fn to_value(&self) -> Value {
        Value::Object(self.0.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
    }

    /// From a JSON object; `Null` (a node that has never been evaluated) is the
    /// empty set, and anything else is a mistake to report rather than guess at.
    pub fn from_value(value: &Value) -> Result<Self, NodeError> {
        match value {
            Value::Null => Ok(Self::new()),
            Value::Object(map) => Ok(Self(map.iter().map(|(k, v)| (k.clone(), v.clone())).collect())),
            other => Err(NodeError::new(format!("inputs must be an object, got {}", kind_of(other)))),
        }
    }
}

impl From<BTreeMap<String, Value>> for PortValues {
    fn from(map: BTreeMap<String, Value>) -> Self {
        Self(map)
    }
}

impl FromIterator<(String, Value)> for PortValues {
    fn from_iter<I: IntoIterator<Item = (String, Value)>>(iter: I) -> Self {
        Self(iter.into_iter().collect())
    }
}

/// A node's output values, by port name: `KernelOutput::Map`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outputs(BTreeMap<String, Value>);

impl Outputs {
    /// A node that produces nothing.
    pub fn new() -> Self {
        Self::default()
    }

    /// This map plus one more port.
    #[must_use]
    pub fn with(mut self, port: impl Into<String>, value: impl Into<Value>) -> Self {
        self.insert(port, value);
        self
    }

    /// Set one port's value, returning what was there.
    pub fn insert(&mut self, port: impl Into<String>, value: impl Into<Value>) -> Option<Value> {
        self.0.insert(port.into(), value.into())
    }

    /// The value on *port*.
    pub fn get(&self, port: &str) -> Option<&Value> {
        self.0.get(port)
    }

    /// Every output, in name order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.0.iter().map(|(name, value)| (name.as_str(), value))
    }

    /// How many ports carry a value.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether no port carries a value.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The JSON object form: what `weave-silk` hands to `KernelOutput::Map`.
    pub fn to_value(&self) -> Value {
        Value::Object(self.0.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
    }
}

impl From<BTreeMap<String, Value>> for Outputs {
    fn from(map: BTreeMap<String, Value>) -> Self {
        Self(map)
    }
}

impl FromIterator<(String, Value)> for Outputs {
    fn from_iter<I: IntoIterator<Item = (String, Value)>>(iter: I) -> Self {
        Self(iter.into_iter().collect())
    }
}

/// What a kernel may do while it computes: show, stream, report progress, pulse.
///
/// §15.2's four effects, in the order `weave_core::Context` has them. A sink is
/// borrowed for the length of one `compute`, so it can hold the engine's context
/// mutably; nothing is queued behind the kernel's back.
///
/// * `weave-silk` implements it over `weave_core::Context` (a `LiveFrame`);
/// * [`crate::sinks::PrintSink`] is `silk-cli`'s: one line per effect;
/// * [`crate::sinks::RecordingSink`] is a test's: every effect, in order.
pub trait LiveSink {
    /// Show *value* under *name*: a display control, a table, a decision strip.
    fn display(&mut self, name: &str, value: Value);
    /// Append *value* to output port *port*'s stream (coalesced to ≤ 30 Hz by
    /// the host, §15.3).
    fn stream(&mut self, port: &str, value: Value);
    /// Report *percent* done (0–100), with an optional message.
    fn progress(&mut self, percent: f64, message: Option<&str>);
    /// Fire *port*'s pulse with *value*: a button's click, a `done` signal.
    fn pulse(&mut self, port: &str, value: Value);
}

/// The context one `compute` gets: the process's runtime, the node's uid, and
/// the sink to show things on.
pub struct SilkCx<'a> {
    runtime: Option<&'a Arc<SilkRuntime>>,
    node_uid: &'a str,
    live: &'a mut dyn LiveSink,
}

impl<'a> SilkCx<'a> {
    /// The context a node in a running app gets: §15.2's three fields.
    pub fn new(runtime: &'a Arc<SilkRuntime>, node_uid: &'a str, live: &'a mut dyn LiveSink) -> Self {
        Self { runtime: Some(runtime), node_uid, live }
    }

    /// The context a kind that holds no resource needs: no runtime attached.
    ///
    /// §5 is why this exists: a port value *names* the runtime resource it
    /// wants, and a kind with none (`silk.task` reads a directory) must not
    /// force a `SilkRuntime` — or its pools and ledgers — into existence in
    /// order to be tested or run in a CLI that has none.
    pub fn detached(node_uid: &'a str, live: &'a mut dyn LiveSink) -> Self {
        Self { runtime: None, node_uid, live }
    }

    /// The process's runtime, when this context has one.
    pub fn runtime(&self) -> Option<&'a SilkRuntime> {
        self.runtime.map(|runtime| runtime.as_ref())
    }

    /// The process's runtime, or the error a kind that needs one reports.
    pub fn require_runtime(&self) -> Result<&'a SilkRuntime, NodeError> {
        self.runtime().ok_or_else(|| {
            NodeError::new(format!("'{}' needs Silk's runtime and was computed without one", self.node_uid))
        })
    }

    /// The node's uid: what a runtime resource is keyed by (§5, D19).
    pub fn node_uid(&self) -> &'a str {
        self.node_uid
    }

    /// [`LiveSink::display`], through the context.
    pub fn display(&mut self, name: &str, value: Value) {
        self.live.display(name, value);
    }

    /// [`LiveSink::stream`], through the context.
    pub fn stream(&mut self, port: &str, value: Value) {
        self.live.stream(port, value);
    }

    /// [`LiveSink::progress`], through the context.
    pub fn progress(&mut self, percent: f64, message: Option<&str>) {
        self.live.progress(percent, message);
    }

    /// [`LiveSink::pulse`], through the context.
    pub fn pulse(&mut self, port: &str, value: Value) {
        self.live.pulse(port, value);
    }
}

/// A failed computation: one message, as `weave_core::KernelError` carries it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeError {
    /// What went wrong, in a sentence a person on the canvas can act on.
    pub message: String,
}

impl NodeError {
    /// An error with *message*.
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into() }
    }
}

impl std::fmt::Display for NodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for NodeError {}

impl From<PortError> for NodeError {
    fn from(error: PortError) -> Self {
        NodeError::new(error.to_string())
    }
}

/// What an action asked for beyond itself: nothing, or another evaluation.
///
/// §15.3's queued prompts: a run that ends with something in the queue asks for
/// re-evaluation, which is Python's "the node takes queued prompts when the run
/// ends". A display is not here — the action has the sink and shows it as it
/// goes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActionOutcome {
    /// The action did what it did.
    #[default]
    Continue,
    /// Run the node again, now.
    Reevaluate,
}

/// The JSON kind of *value*, for an error message ("got array").
pub(crate) fn kind_of(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(number) if number.is_f64() => "a number",
        Value::Number(_) => "an integer",
        Value::String(_) => "text",
        Value::Array(_) => "a list",
        Value::Object(_) => "a map",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::{Frame, RecordingSink};

    #[test]
    fn text_reads_a_string_and_trims_it() {
        let inputs = PortValues::new().with("root", "  /tmp/plans  ");
        assert_eq!(inputs.text("root").unwrap(), "/tmp/plans");
        assert_eq!(inputs.text("absent").unwrap(), "");
        assert_eq!(PortValues::new().with("root", Value::Null).text("root").unwrap(), "");
    }

    #[test]
    fn text_refuses_what_is_not_text_and_names_it() {
        let inputs = PortValues::new().with("root", serde_json::json!({"a": 1}));
        let error = inputs.text("root").unwrap_err();
        assert_eq!(error.message, "'root' needs text, got a map");
    }

    #[test]
    fn paths_keeps_the_non_blank_entries() {
        let inputs = PortValues::new().with("roots", serde_json::json!([" a ", "", "b"]));
        assert_eq!(inputs.paths("roots").unwrap(), vec!["a".to_string(), "b".to_string()]);
        assert!(PortValues::new().paths("roots").unwrap().is_empty());
    }

    #[test]
    fn a_port_value_map_round_trips_through_json() {
        let inputs = PortValues::new().with("root", "x").with("plan", Value::Null);
        assert_eq!(PortValues::from_value(&inputs.to_value()).unwrap(), inputs);
        assert_eq!(PortValues::from_value(&Value::Null).unwrap(), PortValues::new());
        assert!(PortValues::from_value(&serde_json::json!([1])).is_err());
    }

    #[test]
    fn outputs_are_a_map_in_name_order() {
        let outputs = Outputs::new().with("plan", serde_json::json!({"label": "p"}));
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs.iter().next().map(|(port, _)| port), Some("plan"));
        assert_eq!(outputs.to_value()["plan"]["label"], serde_json::json!("p"));
    }

    #[test]
    fn a_context_without_a_runtime_says_so_when_asked_for_one() {
        let mut sink = RecordingSink::new();
        let cx = SilkCx::detached("uid-1", &mut sink);
        assert!(cx.runtime().is_none());
        assert_eq!(cx.node_uid(), "uid-1");
        let error = cx.require_runtime().unwrap_err();
        assert!(error.message.contains("'uid-1' needs Silk's runtime"), "{error}");
    }

    #[test]
    fn a_context_shows_through_the_sink() {
        let mut sink = RecordingSink::new();
        {
            let mut cx = SilkCx::detached("uid-1", &mut sink);
            cx.display("status", serde_json::json!("ok"));
            cx.stream("response", serde_json::json!("a"));
            cx.progress(50.0, Some("half"));
            cx.pulse("done", serde_json::json!(true));
        }
        assert_eq!(
            sink.frames(),
            &[
                Frame::Display { name: "status".into(), value: serde_json::json!("ok") },
                Frame::Stream { port: "response".into(), value: serde_json::json!("a") },
                Frame::Progress { percent: 50.0, message: Some("half".into()) },
                Frame::Pulse { port: "done".into(), value: serde_json::json!(true) },
            ]
        );
    }

    #[test]
    fn a_port_error_becomes_a_node_error() {
        let error = NodeError::from(PortError::new("model_handle", "needs \"backend\""));
        assert_eq!(error.message, "model_handle needs \"backend\"");
    }
}
